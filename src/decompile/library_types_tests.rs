//! Tests of the library typing pass on synthetic functions of each image
//! kind. The prototypes are the embedded database's rows (looked up by
//! name as the name source does) and the built-in rows of `known`.

use super::*;
use crate::decompile::calls::{CalleeSource, Prototype};
use crate::decompile::emit::tests::{check_citations, side};
use crate::decompile::pipeline::{self, Output};
use crate::decompile::profile;
use crate::decompile::ssa_build::tests::{
    absolute, add, based, constant, instruction, load, location, memory, read, read_bits,
    straight_line, write,
};
use crate::ir::{ControlTarget, Effect, FunctionIr, LiftStatus, Value};
use crate::pe_import_calls::{PeImportTransfer, PeImportUse};
use crate::pe_metadata::{PeImportTable, PeImportTarget, PeString};

/// A name source with the embedded prototype database behind it.
struct Library {
    format: &'static str,
    architecture: &'static str,
    /// Named function starts and whether each is a library call (an ELF
    /// PLT stub) rather than a statically linked symbol.
    symbols: Vec<(u64, &'static str, bool)>,
    entry: Option<u32>,
    /// The function's own name, as a PE export the database declares.
    own: Option<&'static str>,
    /// The function's own name, as a symbol table gives it.
    own_symbol: Option<&'static str>,
    /// What the texts of the image's own functions say of their
    /// signatures (the callee-types layer), by entry.
    bodies: Vec<(u64, BodySignature)>,
}

impl Library {
    fn new(format: &'static str, architecture: &'static str) -> Self {
        Library {
            format,
            architecture,
            symbols: Vec::new(),
            entry: None,
            own: None,
            own_symbol: None,
            bodies: Vec::new(),
        }
    }

    fn row(&self, library: Option<&str>, name: &str) -> Option<Prototype> {
        let family = protos::Family::for_format(self.format)?;
        let found = protos::lookup(family, library, name)?;
        crate::decompile::callees::convert(found.prototype, self.format, self.architecture)
    }
}

impl CalleeSource for Library {
    fn defined_name(&self, address: u64) -> Option<String> {
        (address == 0).then_some(self.own_symbol?.to_owned())
    }

    fn name(&self, address: u64) -> Option<String> {
        self.symbols
            .iter()
            .find(|(start, ..)| *start == address)
            .map(|(_, name, _)| (*name).to_owned())
    }

    fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
        match *callee {
            Callee::Import {
                library,
                name: Some(name),
                ..
            } => self.row(Some(library), name),
            Callee::Address(0) if self.own.is_some() => self.row(None, self.own?),
            Callee::Slot(0) => self.entry.map(|row| Prototype {
                parameters: 2,
                variadic: false,
                row,
            }),
            Callee::Address(address) => {
                let (_, name, library) =
                    self.symbols.iter().find(|(start, ..)| *start == address)?;
                library.then(|| self.row(None, name)).flatten()
            }
            _ => None,
        }
    }

    fn body_signature(
        &self,
        address: u64,
        profile: &'static profile::SemanticProfile,
    ) -> Option<Arc<BodySignature>> {
        // Callees are read under the profile without the layer.
        assert!(!profile.has_callee_types());
        self.bodies
            .iter()
            .find(|(entry, _)| *entry == address)
            .map(|(_, body)| Arc::new(body.clone()))
    }
}

fn import(slot: u64, library: &str, name: &str) -> PeImportTransfer {
    PeImportTransfer {
        use_site: PeImportUse {
            slot_address: slot,
            load_address: 0,
            setup_address: None,
        },
        target: PeImportTarget {
            slot_address: slot,
            iat_file_offset: 0x800,
            descriptor_file_offset: 0x700,
            lookup_file_offset: 0x780,
            library: PeString {
                text: library.to_owned(),
                file_offset: 0x900,
            },
            name: Some(PeString {
                text: name.to_owned(),
                file_offset: 0x910,
            }),
            ordinal: None,
            table: PeImportTable::Ordinary,
        },
    }
}

/// Instructions at consecutive addresses from 0x1000.
struct Program {
    instructions: Vec<crate::ir::InstructionIr>,
}

impl Program {
    fn new() -> Self {
        Program {
            instructions: Vec::new(),
        }
    }

    fn next(&self) -> u64 {
        0x1000 + self.instructions.len() as u64
    }

    fn push(&mut self, effect: Effect) -> &mut Self {
        let status = match effect {
            Effect::AbiCall { .. } => LiftStatus::Partial,
            _ => LiftStatus::Exact,
        };
        let address = self.next();
        self.instructions
            .push(instruction(address, status, vec![effect]));
        self
    }

    fn set(&mut self, root: &str, value: u64) -> &mut Self {
        self.push(write(root, constant(value)))
    }

    fn copy(&mut self, to: &str, from: &str) -> &mut Self {
        self.push(write(to, read(from)))
    }

    fn adjust(&mut self, root: &str, by: i64) -> &mut Self {
        self.push(write(root, add(read(root), constant(by as u64))))
    }

    /// `to = sp + offset` (`lea`).
    fn address(&mut self, to: &str, base: &str, offset: i64) -> &mut Self {
        self.push(write(to, add(read(base), constant(offset as u64))))
    }

    fn store(&mut self, base: &str, offset: i64, value: Value, bits: u16) -> &mut Self {
        self.push(Effect::Write {
            destination: memory(based(base, offset), bits),
            value,
            zero_extend_upper: false,
        })
    }

    /// `to = zero-extended 32-bit load at base + offset`.
    fn load32(&mut self, to: &str, base: &str, offset: i64) -> &mut Self {
        self.push(Effect::Write {
            destination: location(to, 0, 32),
            value: Value::Read {
                location: Box::new(memory(based(base, offset), 32)),
            },
            zero_extend_upper: true,
        })
    }

    fn import_call(&mut self, slot: u64, library: &str, name: &str) -> &mut Self {
        let address = self.next();
        let mut call = instruction(
            address,
            LiftStatus::Partial,
            vec![Effect::AbiCall {
                target: ControlTarget::Indirect {
                    value: load(absolute(slot)),
                },
                convention: CallConvention::MicrosoftX64,
                link_address: None,
                go_evidence: None,
            }],
        );
        call.pe_import = Some(Box::new(import(slot, library, name)));
        self.instructions.push(call);
        self
    }

    fn direct_call(&mut self, target: u64, convention: CallConvention) -> &mut Self {
        let link = (convention == CallConvention::Aapcs64).then(|| self.next() + 1);
        self.push(Effect::AbiCall {
            target: ControlTarget::Direct { address: target },
            convention,
            link_address: link,
            go_evidence: None,
        })
    }

    fn indirect_call(&mut self, target: Value, convention: CallConvention) -> &mut Self {
        self.push(Effect::AbiCall {
            target: ControlTarget::Indirect { value: target },
            convention,
            link_address: None,
            go_evidence: None,
        })
    }

    fn ret(&mut self) -> &mut Self {
        self.push(Effect::Return { stack_pop_bytes: 0 })
    }

    fn arm64_ret(&mut self) -> &mut Self {
        self.push(Effect::RegisterReturn {
            target: read("x30"),
        })
    }

    fn ir(&self) -> FunctionIr {
        straight_line(self.instructions.clone())
    }
}

fn typed_profile() -> &'static profile::SemanticProfile {
    profile::with_library_types(profile::native())
}

fn decompile(
    ir: &FunctionIr,
    source: &Library,
    profile: &'static profile::SemanticProfile,
) -> Output {
    let options = crate::decompile::ssa_build::BuildOptions {
        call_results: true,
        ..Default::default()
    };
    pipeline::native(
        ir.clone(),
        Some(side(source.format, source.architecture)),
        profile,
        &options,
        source,
    )
}

/// The typed and the untyped output, after the checks every test makes:
/// the status does not change, the untyped text carries no metadata, and
/// every instruction the typed text prints is cited.
fn both(name: &str, ir: &FunctionIr, source: &Library) -> (Output, Output) {
    let typed = decompile(ir, source, typed_profile());
    let plain = decompile(ir, source, profile::native());
    assert_eq!(
        typed.decompilation.status, plain.decompilation.status,
        "{name}: typing changed the status"
    );
    assert!(plain.decompilation.library_types.is_none());
    check_citations(name, &typed);
    (typed, plain)
}

fn report(output: &Output) -> &LibraryTypes {
    output
        .decompilation
        .library_types
        .as_ref()
        .expect("library types reported")
}

fn typed_name<'a>(report: &'a LibraryTypes, name: &str) -> Option<&'a TypedName> {
    report
        .variables
        .iter()
        .chain(&report.memory)
        .find(|row| row.name == name)
}

#[test]
fn pe_x64_windows_api_types_handles_strings_and_counts() {
    let mut program = Program::new();
    program
        .adjust("rsp", -0x58)
        .set("rdx", 0x8000_0000)
        .set("r8", 1)
        .set("r9", 0)
        .store("rsp", 0x20, constant(3), 64)
        .store("rsp", 0x28, constant(0x80), 64)
        .store("rsp", 0x30, constant(0), 64)
        .import_call(0x0001_4000_3000, "KERNEL32.dll", "CreateFileW")
        .copy("rbx", "rax")
        .copy("rcx", "rbx")
        .address("rdx", "rsp", 0x40)
        .set("r8", 0x10)
        .address("r9", "rsp", 0x38)
        .store("rsp", 0x20, constant(0), 64)
        .import_call(0x0001_4000_3008, "KERNEL32.dll", "ReadFile")
        .load32("rsi", "rsp", 0x38)
        .copy("rcx", "rbx")
        .import_call(0x0001_4000_3010, "KERNEL32.dll", "CloseHandle")
        .copy("rax", "rsi")
        .adjust("rsp", 0x58)
        .ret();
    let ir = program.ir();
    let source = Library::new("pe", "x86_64");
    let (typed, plain) = both("pe", &ir, &source);
    let text = typed.decompilation.text();
    let before = plain.decompilation.text();
    assert!(!before.contains("HANDLE"), "{before}");
    assert!(text.contains("(LPCWSTR rcx)"), "{text}");
    assert!(text.contains("HANDLE v1 = CreateFileW(rcx"), "{text}");
    // The count is read zero-extended: the 64-bit variable keeps its
    // integer type, the 32-bit load in it is the typed slot's.
    assert!(
        text.contains("uint64_t v2 = (uint64_t)*(uint32_t*)(rsp - 0x20);"),
        "{text}"
    );
    let report = report(&typed);
    let handle = typed_name(report, "v1").expect("v1 typed");
    assert_eq!(handle.ty, "HANDLE");
    assert_eq!(handle.c_type, "void *");
    assert_eq!(handle.source, "built_in_table");
    assert!(handle.via.contains(&"CreateFileW".to_owned()), "{handle:?}");
    assert!(handle.via.contains(&"CloseHandle".to_owned()), "{handle:?}");
    let count = typed_name(report, "rsp - 0x20").expect("the byte count slot");
    assert_eq!(count.ty, "DWORD");
    assert_eq!(count.kind, "stack_slot");
    assert_eq!(report.basis, "inferred");
    assert!(report.conflicts.is_empty(), "{report:?}");
    assert_eq!(report.counts.typed_parameters, 1);
}

#[test]
fn elf_x64_libc_types_file_pointers_and_sizes() {
    let mut program = Program::new();
    program
        .copy("rbx", "rdi")
        .set("rsi", 0x2000)
        .direct_call(0x9000, CallConvention::SysvAmd64)
        .copy("r12", "rax")
        .copy("rdi", "rbx")
        .direct_call(0x9010, CallConvention::SysvAmd64)
        .copy("r13", "rax")
        .copy("rdi", "r12")
        .direct_call(0x9020, CallConvention::SysvAmd64)
        .copy("rax", "r13")
        .ret();
    let ir = program.ir();
    let mut source = Library::new("elf", "x86_64");
    source.symbols = vec![
        (0x9000, "fopen", true),
        (0x9010, "strlen", true),
        (0x9020, "fclose", true),
    ];
    let (typed, _) = both("elf", &ir, &source);
    let text = typed.decompilation.text();
    assert!(text.contains("FILE *v1 = fopen("), "{text}");
    assert!(text.contains("size_t v2 = strlen(rdi)"), "{text}");
    // `const char *` from fopen's path and strlen's string agree.
    assert!(text.contains("(const char *rdi)"), "{text}");
}

#[test]
fn macho_arm64_bio_chain_from_symbol_names() {
    let mut program = Program::new();
    program
        .copy("x19", "x0")
        .set("x1", 0x3000)
        .direct_call(0x9000, CallConvention::Aapcs64)
        .copy("x0", "x19")
        .set("x1", 0x3010)
        .set("x2", 6)
        .direct_call(0x9010, CallConvention::Aapcs64)
        .arm64_ret();
    let ir = program.ir();
    let mut source = Library::new("macho", "aarch64");
    source.symbols = vec![(0x9000, "BIO_printf", false), (0x9010, "BIO_write", false)];
    let (typed, _) = both("macho", &ir, &source);
    let text = typed.decompilation.text();
    assert!(text.contains("(BIO *x0)"), "{text}");
    let report = report(&typed);
    let bio = typed_name(report, "x0").expect("x0 typed");
    assert_eq!(bio.source, "symbol");
    assert_eq!(bio.c_type, "struct bio_st *");
    assert_eq!(bio.via, ["BIO_printf", "BIO_write"]);
}

#[test]
fn incompatible_declarations_leave_the_value_untyped_and_are_reported() {
    // One value is both `strlen`'s string and `malloc`'s size.
    let mut program = Program::new();
    program
        .copy("rbx", "rdi")
        .direct_call(0x9000, CallConvention::SysvAmd64)
        .copy("rdi", "rbx")
        .direct_call(0x9010, CallConvention::SysvAmd64)
        .ret();
    let ir = program.ir();
    let mut source = Library::new("elf", "x86_64");
    source.symbols = vec![(0x9000, "strlen", true), (0x9010, "malloc", true)];
    let (typed, plain) = both("conflict", &ir, &source);
    let text = typed.decompilation.text();
    assert!(text.contains("(uint64_t rdi)"), "{text}");
    let report = report(&typed);
    assert_eq!(report.counts.conflicts, 1, "{report:?}");
    let conflict = &report.conflicts[0];
    assert_eq!(conflict.name, "rdi");
    assert_eq!(conflict.types, ["const char *", "size_t"]);
    // Only the conflicting parameter's declaration could have changed.
    assert_eq!(
        text.lines().skip(1).collect::<Vec<_>>(),
        plain
            .decompilation
            .text()
            .lines()
            .skip(1)
            .collect::<Vec<_>>()
    );
}

#[test]
fn a_variadic_call_types_its_fixed_parameters_only() {
    let mut program = Program::new();
    program
        .set("rax", 0)
        .direct_call(0x9000, CallConvention::SysvAmd64)
        .ret();
    let ir = program.ir();
    let mut source = Library::new("elf", "x86_64");
    source.symbols = vec![(0x9000, "printf", true)];
    let (typed, _) = both("printf", &ir, &source);
    let text = typed.decompilation.text();
    let header = text
        .lines()
        .find(|line| line.contains("sub_"))
        .unwrap_or_default();
    assert!(header.contains("const char *rdi"), "{text}");
    assert!(!header.contains("const char *rsi"), "{text}");
}

#[test]
fn pointer_arithmetic_keeps_the_integer_type() {
    // `p = fopen(...); fclose(p); return p + 8`: C would scale `p + 8`.
    let mut program = Program::new();
    program
        .direct_call(0x9000, CallConvention::SysvAmd64)
        .copy("rbx", "rax")
        .copy("rdi", "rax")
        .direct_call(0x9010, CallConvention::SysvAmd64)
        .push(write("rax", add(read("rbx"), constant(8))))
        .ret();
    let ir = program.ir();
    let mut source = Library::new("elf", "x86_64");
    source.symbols = vec![(0x9000, "fopen", true), (0x9010, "fclose", true)];
    let (typed, plain) = both("arithmetic", &ir, &source);
    let text = typed.decompilation.text();
    // fopen's own parameters are typed; the stream it returns is not.
    assert!(
        text.contains("(const char *rdi, const char *rsi)"),
        "{text}"
    );
    assert_eq!(
        text.lines().skip(2).collect::<Vec<_>>(),
        plain
            .decompilation
            .text()
            .lines()
            .skip(2)
            .collect::<Vec<_>>()
    );
    assert!(text.contains("uint64_t v1 = fopen(rdi, rsi);"), "{text}");
    let report = report(&typed);
    assert!(
        report
            .not_rendered
            .iter()
            .any(|row| row.reason == NotRenderedReason::PointerArithmetic),
        "{report:?}"
    );
}

#[test]
fn a_driver_entry_prints_its_dispatch_table_as_fields() {
    let mut program = Program::new();
    program
        .store("rcx", 0x70, constant(0x1_c000_1120), 64)
        .store("rcx", 0x80, constant(0x1_c000_1120), 64)
        .store("rcx", 0xe0, constant(0x1_c000_1200), 64)
        .store("rcx", 0x68, constant(0x1_c000_1300), 64)
        .set("rax", 0)
        .ret();
    let ir = program.ir();
    let mut source = Library::new("pe", "x86_64");
    source.entry = Some(DRIVER_ENTRY_ROW);
    let (typed, plain) = both("driver", &ir, &source);
    let text = typed.decompilation.text();
    let before = plain.decompilation.text();
    // The two stores of one constant print as one chained assignment.
    assert!(
        before.contains("*(uint64_t*)(rcx + 0x70) = *(uint64_t*)(rcx + 0x80) = 0x1c0001120;"),
        "{before}"
    );
    assert!(text.contains("(PDRIVER_OBJECT DriverObject)"), "{text}");
    assert!(text.contains("NTSTATUS sub_"), "{text}");
    assert!(
        text.contains("DriverObject->MajorFunction[IRP_MJ_CREATE] = DriverObject->MajorFunction"),
        "{text}"
    );
    assert!(
        text.contains("DriverObject->MajorFunction[IRP_MJ_CLOSE] = 0x1c0001120;"),
        "{text}"
    );
    assert!(
        text.contains("DriverObject->MajorFunction[IRP_MJ_DEVICE_CONTROL] = 0x1c0001200;"),
        "{text}"
    );
    assert!(
        text.contains("DriverObject->DriverUnload = 0x1c0001300;"),
        "{text}"
    );
    let entry = report(&typed).entry.as_ref().expect("entry signature");
    assert!(entry.entry.starts_with("observed"), "{entry:?}");
    assert!(entry.application.starts_with("inferred"), "{entry:?}");
}

#[test]
fn an_efi_entry_reaches_boot_services_through_the_system_table() {
    let mut program = Program::new();
    program
        .adjust("rsp", -0x28)
        .push(write("rax", load(based("rdx", 0x60))))
        .set("rcx", 4)
        .set("rdx", 0x100)
        .address("r8", "rsp", 0x20)
        .indirect_call(load(based("rax", 0x40)), CallConvention::MicrosoftX64)
        .set("rax", 0)
        .adjust("rsp", 0x28)
        .ret();
    let ir = program.ir();
    let mut source = Library::new("pe", "x86_64");
    source.entry = Some(EFI_ENTRY_ROW);
    let (typed, _) = both("efi", &ir, &source);
    let text = typed.decompilation.text();
    assert!(text.contains("EFI_SYSTEM_TABLE *SystemTable"), "{text}");
    assert!(text.contains("SystemTable->BootServices"), "{text}");
    assert!(text.contains("->AllocatePool)(4, 0x100"), "{text}");
    let report = report(&typed);
    let buffer = report
        .memory
        .iter()
        .find(|row| row.role.contains("Buffer"))
        .expect("the pool buffer slot");
    assert_eq!(buffer.ty, "VOID *");
}

#[test]
fn a_pointer_to_struct_from_the_prototype_database_reaches_its_fields() {
    // `RtlInitUnicodeString(PUNICODE_STRING DestinationString, PCWSTR)`:
    // the string's length is read back through the typed pointer.
    let mut program = Program::new();
    program
        .copy("rbx", "rcx")
        .set("rdx", 0x5000)
        .import_call(0x0001_4000_3000, "ntdll.dll", "RtlInitUnicodeString")
        .push(Effect::Write {
            destination: location("rax", 0, 16),
            value: Value::Read {
                location: Box::new(memory(based("rbx", 0), 16)),
            },
            zero_extend_upper: false,
        })
        .push(write("rdx", read_bits("rbx", 64)))
        .push(write("rax", load(based("rdx", 8))))
        .ret();
    let ir = program.ir();
    let source = Library::new("pe", "x86_64");
    let (typed, _) = both("unicode string", &ir, &source);
    let text = typed.decompilation.text();
    assert!(text.contains("PUNICODE_STRING rcx"), "{text}");
    assert!(text.contains("rcx->Buffer"), "{text}");
}

#[test]
fn an_export_the_database_declares_types_its_own_parameters() {
    // RtlUniform(PULONG Seed): `*seed = *seed * 3 + 1; return it`.
    let mut program = Program::new();
    program
        .load32("rax", "rcx", 0)
        .push(write(
            "rax",
            Value::Binary {
                op: crate::ir::BinaryOp::Multiply,
                left: Box::new(read("rax")),
                right: Box::new(constant(3)),
                bits: 64,
            },
        ))
        .store("rcx", 0, read_bits("rax", 32), 32)
        .ret();
    let ir = program.ir();
    let mut source = Library::new("pe", "x86_64");
    source.own = Some("RtlUniform");
    let (typed, _) = both("own export", &ir, &source);
    let text = typed.decompilation.text();
    assert!(text.contains("(PULONG rcx)"), "{text}");
    let report = report(&typed);
    let seed = typed_name(report, "rcx").expect("rcx typed");
    assert!(seed.role.starts_with("own parameter 0"), "{seed:?}");
    assert_eq!(seed.c_type, "uint32_t *");
}

/// The library-types layer over row 83, the first row whose emitter scales
/// a typed pointer's steps (`SemanticProfile::scales_typed_pointer_steps`).
fn stepping_profile() -> &'static profile::SemanticProfile {
    profile::with_callee_types(profile::with_library_types(profile::system_float_values()))
}

/// The output under `stepping_profile`, every instruction cited.
fn stepping(name: &str, ir: &FunctionIr, source: &Library) -> Output {
    assert!(stepping_profile().scales_typed_pointer_steps());
    let output = decompile(ir, source, stepping_profile());
    check_citations(name, &output);
    output
}

/// `RtlUniform(PULONG Seed)` returning `seed + 4 + rdx` (bytes): the four
/// bytes are one element, but `rcx + 1 + rdx` would make C scale `rdx`
/// by four as well. The byte arithmetic on the element step is printed
/// through `(char*)`.
#[test]
fn arithmetic_on_a_typed_pointer_step_is_not_scaled_again() {
    let mut program = Program::new();
    program
        .push(write(
            "rax",
            add(add(read("rcx"), constant(4)), read("rdx")),
        ))
        .ret();
    let ir = program.ir();
    let mut source = Library::new("pe", "x86_64");
    source.own = Some("RtlUniform");
    let typed = stepping("element step plus bytes", &ir, &source);
    let text = typed.decompilation.text();
    assert!(text.contains("(PULONG rcx"), "{text}");
    assert!(text.contains("return (char*)(rcx + 1) + rdx;"), "{text}");
    assert!(!text.contains("rcx + 4"), "{text}");

    // The element step alone prints in elements.
    let mut program = Program::new();
    program
        .push(write("rax", add(read("rcx"), constant(4))))
        .ret();
    let ir = program.ir();
    let typed = stepping("element step", &ir, &source);
    let text = typed.decompilation.text();
    assert!(text.contains("return rcx + 1;"), "{text}");

    // `seed + 8 * rdx`: a step that is no constant is byte arithmetic. The
    // factor is kept, and the pointer is either left untyped or taken
    // through `(char*)`.
    let mut program = Program::new();
    program
        .push(write(
            "rax",
            add(
                read("rcx"),
                Value::Binary {
                    op: crate::ir::BinaryOp::Multiply,
                    left: Box::new(read("rdx")),
                    right: Box::new(constant(8)),
                    bits: 64,
                },
            ),
        ))
        .ret();
    let ir = program.ir();
    let typed = stepping("element step times bytes", &ir, &source);
    let text = typed.decompilation.text();
    assert!(text.contains("rdx * 8"), "{text}");
    assert!(
        !text.contains("PULONG rcx") || text.contains("(char*)rcx + rdx * 8"),
        "{text}"
    );
}

/// A row before 83 keeps the text its stored artifacts show: a pointer the
/// body steps by a constant is not typed, so its byte arithmetic stays
/// integer arithmetic and nothing is scaled.
#[test]
fn a_row_before_83_keeps_a_stepped_pointer_an_integer() {
    let mut program = Program::new();
    program
        .push(write(
            "rax",
            add(add(read("rcx"), constant(4)), read("rdx")),
        ))
        .ret();
    let ir = program.ir();
    let mut source = Library::new("pe", "x86_64");
    source.own = Some("RtlUniform");
    assert!(!typed_profile().scales_typed_pointer_steps());
    let (typed, _) = both("element step under row 39", &ir, &source);
    let text = typed.decompilation.text();
    assert!(text.contains("(uint64_t rcx"), "{text}");
    assert!(text.contains("return rcx + 4 + rdx;"), "{text}");
    assert!(!text.contains("char*"), "{text}");
    assert!(
        report(&typed)
            .not_rendered
            .iter()
            .any(|row| row.reason == NotRenderedReason::PointerArithmetic),
        "{text}"
    );
}

#[test]
fn the_profile_without_library_types_keeps_its_bytes() {
    // The untyped profile runs no part of the pass.
    let mut program = Program::new();
    program
        .copy("rbx", "rdi")
        .direct_call(0x9000, CallConvention::SysvAmd64)
        .ret();
    let ir = program.ir();
    let mut source = Library::new("elf", "x86_64");
    source.symbols = vec![(0x9000, "strlen", true)];
    let first = decompile(&ir, &source, profile::native());
    let second = decompile(&ir, &source, profile::native());
    assert_eq!(
        serde_json::to_string(&first.decompilation).unwrap(),
        serde_json::to_string(&second.decompilation).unwrap()
    );
    assert!(
        !serde_json::to_string(&first.decompilation)
            .unwrap()
            .contains("library_types")
    );
    assert!(typed_profile().has_library_types());
    assert!(!profile::native().has_library_types());
    assert!(profile::current().has_library_types());
    assert!(!profile::before_library_types().has_library_types());
    assert_eq!(
        profile::without_library_types(profile::before_readable_text()),
        profile::before_library_types()
    );
}

/// Measurement on a stored sweep: every function decompiled under the
/// dispatcher before library types and under `current()`, from the same
/// stored graph and names. Set `ZWORD_TYPES_STORE`, `ZWORD_TYPES_BINARY`,
/// `ZWORD_TYPES_ADDRESSES` (a file whose lines start with a hexadecimal
/// address, as `sweep-export` rows do), `ZWORD_TYPES_OUT` (a directory)
/// and optionally `ZWORD_TYPES_TARGETS` (comma-separated addresses whose
/// texts are written out).
#[test]
#[ignore = "measures a real store; see the doc comment"]
fn measure_stored_sweep() {
    use std::time::Instant;
    let env = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("{name} is not set"));
    let root = std::path::PathBuf::from(env("ZWORD_TYPES_STORE"));
    let binary = env("ZWORD_TYPES_BINARY");
    let out = std::path::PathBuf::from(env("ZWORD_TYPES_OUT"));
    std::fs::create_dir_all(&out).unwrap();
    let parse = |text: &str| u64::from_str_radix(text.trim().trim_start_matches("0x"), 16).ok();
    let addresses: Vec<u64> = std::fs::read_to_string(env("ZWORD_TYPES_ADDRESSES"))
        .unwrap()
        .lines()
        .filter_map(|line| parse(line.split('\t').next().unwrap_or_default()))
        .collect();
    let targets: Vec<u64> = std::env::var("ZWORD_TYPES_TARGETS")
        .unwrap_or_default()
        .split(',')
        .filter_map(parse)
        .collect();
    let callees = crate::decompile::callees::for_binary(&root, &binary, None);
    // `ZWORD_TYPES_BEFORE=readable_text` measures the readable-text layer
    // (`readable_text`) against the profile before it.
    let before = pipeline::Context::for_profile(
        if std::env::var("ZWORD_TYPES_BEFORE").as_deref() == Ok("readable_text") {
            profile::before_readable_text()
        } else {
            profile::before_library_types()
        },
    );
    let after = pipeline::Context::current();
    let mut totals = serde_json::Map::new();
    let mut count = |key: &str, by: usize| {
        let entry = totals.entry(key.to_owned()).or_insert(serde_json::json!(0));
        *entry = serde_json::json!(entry.as_u64().unwrap_or(0) + by as u64);
    };
    let (mut before_time, mut after_time) = (0.0_f64, 0.0_f64);
    let mut status_changes = Vec::new();
    let mut conflicts = Vec::new();
    for &address in &addresses {
        let Ok((graph, _)) =
            crate::store::load_function_graph(&root, &binary, address, None, 1 << 20, 1 << 16)
        else {
            count("graph_unavailable", 1);
            continue;
        };
        let started = Instant::now();
        let old = pipeline::run_with(&graph, &before, callees.as_ref()).decompilation;
        before_time += started.elapsed().as_secs_f64();
        let started = Instant::now();
        let new = pipeline::run_with(&graph, &after, callees.as_ref()).decompilation;
        after_time += started.elapsed().as_secs_f64();
        count("functions", 1);
        count(&format!("before_{:?}", old.status).to_lowercase(), 1);
        count(&format!("after_{:?}", new.status).to_lowercase(), 1);
        if old.status != new.status {
            status_changes.push(format!(
                "{address:#x}: {:?} -> {:?}",
                old.status, new.status
            ));
        }
        let old_text = old.text();
        let new_text = new.text();
        if let Some(types) = &new.library_types {
            let counts = types.counts;
            count("variables", counts.variables);
            count("typed_variables", counts.typed_variables);
            count("parameters", counts.parameters);
            count("typed_parameters", counts.typed_parameters);
            count("typed_memory", counts.typed_memory);
            count("conflicts", counts.conflicts);
            for row in &types.not_rendered {
                count(
                    &format!("not_rendered_{:?}", row.reason).to_lowercase(),
                    row.groups,
                );
            }
            for conflict in types.conflicts.iter().take(2) {
                if conflicts.len() < 40 {
                    conflicts.push(format!(
                        "{address:#x} {}: {:?} via {:?}",
                        conflict.name, conflict.types, conflict.via
                    ));
                }
            }
            if counts.typed_variables + counts.typed_parameters > 0 {
                count("functions_with_types", 1);
            }
            let fields = new_text.matches("->").count();
            count("field_accesses", fields);
            if counts.typed_variables + counts.typed_parameters == 0
                && fields == 0
                && old_text != new_text
            {
                count("untyped_but_text_differs", 1);
            }
        }
        if old_text != new_text {
            count("texts_changed", 1);
        }
        if targets.contains(&address) {
            std::fs::write(out.join(format!("{address:x}.before.c")), &old_text).unwrap();
            std::fs::write(out.join(format!("{address:x}.after.c")), &new_text).unwrap();
            std::fs::write(
                out.join(format!("{address:x}.types.json")),
                serde_json::to_string_pretty(&new.library_types).unwrap(),
            )
            .unwrap();
        }
    }
    totals.insert("before_seconds".into(), serde_json::json!(before_time));
    totals.insert("after_seconds".into(), serde_json::json!(after_time));
    totals.insert("status_changes".into(), serde_json::json!(status_changes));
    totals.insert("conflict_examples".into(), serde_json::json!(conflicts));
    std::fs::write(
        out.join("summary.json"),
        serde_json::to_string_pretty(&totals).unwrap(),
    )
    .unwrap();
}

// The readable-text layer (`readable_text`), over library types.

fn readable_profile() -> &'static profile::SemanticProfile {
    profile::with_readable_text(typed_profile())
}

/// The readable and the typed output: the status is the same and every
/// instruction stays cited.
fn readable(name: &str, ir: &FunctionIr, source: &Library) -> (Output, Output) {
    let after = decompile(ir, source, readable_profile());
    let before = decompile(ir, source, typed_profile());
    assert_eq!(
        after.decompilation.status, before.decompilation.status,
        "{name}: the readable text changed the status"
    );
    assert!(readable_profile().has_readable_text() && !typed_profile().has_readable_text());
    check_citations(name, &after);
    (after, before)
}

fn binary(op: crate::ir::BinaryOp, left: Value, right: Value) -> Value {
    Value::Binary {
        op,
        left: Box::new(left),
        right: Box::new(right),
        bits: 64,
    }
}

fn return_effect() -> Effect {
    Effect::Return { stack_pop_bytes: 0 }
}

fn sysv_call(address: u64) -> Effect {
    Effect::AbiCall {
        target: ControlTarget::Direct { address },
        convention: CallConvention::SysvAmd64,
        link_address: None,
        go_evidence: None,
    }
}

#[test]
fn readable_text_joins_a_parameter_to_the_typed_value_a_phi_makes_of_it() {
    use crate::decompile::ssa_build::tests::{block, branch, compare, function};
    // `p = rsi == 0 ? 0x5000 : rdi; strlen(p)`: the phi of the entry value
    // and a constant is `const char *`.
    let ir = function(vec![
        block(
            0,
            &[0x10, 2],
            vec![compare(read("rsi"), constant(0)), branch(0x10, Some("e"))],
        ),
        block(
            2,
            &[0x20],
            vec![write("rbx", read("rdi")), branch(0x20, None)],
        ),
        block(
            0x10,
            &[0x20],
            vec![write("rbx", constant(0x5000)), branch(0x20, None)],
        ),
        block(
            0x20,
            &[],
            vec![
                write("rdi", read("rbx")),
                sysv_call(0x9000),
                return_effect(),
            ],
        ),
    ]);
    let mut source = Library::new("elf", "x86_64");
    source.symbols = vec![(0x9000, "strlen", true)];
    let (after, before) = readable("join", &ir, &source);
    let old = before.decompilation.text();
    let text = after.decompilation.text();
    assert!(old.contains("(uint64_t rdi, uint64_t rsi)"), "{old}");
    assert!(text.contains("(const char *rdi, uint64_t rsi)"), "{text}");
    // `size_t strlen(...)` is returned as the whole return register.
    assert!(text.contains("size_t sub_0("), "{text}");
    let report = report(&after);
    let rdi = typed_name(report, "rdi").expect("rdi typed");
    assert_eq!(rdi.kind, "parameter");
    assert_eq!(rdi.via, ["strlen"]);
    let returns = report.returns.as_ref().expect("the return type");
    assert_eq!(returns.ty, "size_t");
    assert_eq!(returns.via, ["strlen"]);
    // Only the header differs.
    assert_eq!(
        text.lines().skip(2).collect::<Vec<_>>(),
        old.lines().skip(2).collect::<Vec<_>>()
    );
}

#[test]
fn readable_text_returns_the_type_of_the_value_returned() {
    let mut program = Program::new();
    program.direct_call(0x9000, CallConvention::SysvAmd64).ret();
    let ir = program.ir();
    let mut source = Library::new("elf", "x86_64");
    source.symbols = vec![(0x9000, "fopen", true)];
    let (after, before) = readable("return", &ir, &source);
    let old = before.decompilation.text();
    let text = after.decompilation.text();
    assert!(old.contains("uint64_t sub_0(const char *rdi"), "{old}");
    assert!(
        text.contains("\nFILE *sub_0(const char *rdi")
            || text.starts_with("FILE *sub_0(const char *rdi"),
        "{text}"
    );
    assert!(report(&before).returns.is_none());
    let returns = report(&after).returns.as_ref().expect("the return type");
    // fopen at a PLT stub: the database's row, by the library call's name.
    assert_eq!(returns.source, "built_in_table");
    assert_eq!(returns.ty, "FILE *");
    assert_eq!(returns.via, ["fopen"]);
}

#[test]
fn readable_text_keeps_uint64_t_when_returns_disagree() {
    // `return fopen(...)` on one path and `return strlen(...)` on the other.
    use crate::decompile::ssa_build::tests::{block, branch, compare, function};
    let ir = function(vec![
        block(
            0,
            &[0x10, 2],
            vec![compare(read("rdx"), constant(0)), branch(0x10, Some("e"))],
        ),
        block(2, &[], vec![sysv_call(0x9000), return_effect()]),
        block(0x10, &[], vec![sysv_call(0x9010), return_effect()]),
    ]);
    let mut source = Library::new("elf", "x86_64");
    source.symbols = vec![(0x9000, "fopen", true), (0x9010, "strlen", true)];
    let (after, _) = readable("disagree", &ir, &source);
    let text = after.decompilation.text();
    assert!(text.contains("uint64_t sub_0("), "{text}");
    let report = report(&after);
    assert!(report.returns.is_none());
    let conflict = report
        .conflicts
        .iter()
        .find(|conflict| conflict.name == "return")
        .expect("the return conflict");
    assert_eq!(conflict.types, ["FILE *", "size_t"]);
}

#[test]
fn readable_text_names_a_stack_buffer_and_drops_implicit_conversions() {
    // The ReadFile fixture: `ReadFile(h, rsp - 0x18, 0x10, rsp - 0x20, 0)`,
    // then the buffer's first two bytes and its third are read.
    let mut program = Program::new();
    program
        .adjust("rsp", -0x58)
        .set("rdx", 0x8000_0000)
        .set("r8", 1)
        .set("r9", 0)
        .store("rsp", 0x20, constant(3), 64)
        .store("rsp", 0x28, constant(0x80), 64)
        .store("rsp", 0x30, constant(0), 64)
        .import_call(0x0001_4000_3000, "KERNEL32.dll", "CreateFileW")
        .copy("rbx", "rax")
        .copy("rcx", "rbx")
        .address("rdx", "rsp", 0x40)
        .set("r8", 0x10)
        .address("r9", "rsp", 0x38)
        .store("rsp", 0x20, constant(0), 64)
        .import_call(0x0001_4000_3008, "KERNEL32.dll", "ReadFile")
        .load32("rsi", "rsp", 0x38)
        .push(Effect::Write {
            destination: location("rdi", 0, 32),
            value: Value::Read {
                location: Box::new(memory(based("rsp", 0x40), 16)),
            },
            zero_extend_upper: true,
        })
        .push(Effect::Write {
            destination: location("r12", 0, 32),
            value: Value::Read {
                location: Box::new(memory(based("rsp", 0x42), 8)),
            },
            zero_extend_upper: true,
        })
        .push(Effect::Write {
            destination: memory(absolute(0x1_4000_5000), 64),
            value: read("rdi"),
            zero_extend_upper: false,
        })
        .copy("rcx", "rbx")
        .import_call(0x0001_4000_3010, "KERNEL32.dll", "CloseHandle")
        .push(write("rax", add(read("rsi"), read("r12"))))
        .adjust("rsp", 0x58)
        .ret();
    let ir = program.ir();
    let source = Library::new("pe", "x86_64");
    let (after, before) = readable("buffer", &ir, &source);
    let old = before.decompilation.text();
    let text = after.decompilation.text();
    assert!(old.contains("rsp - 0x18, 0x10, rsp - 0x20, 0)"), "{old}");
    assert!(
        text.contains("uint8_t buf_18[0x10]; /* rsp - 0x18, inferred: ReadFile argument 1"),
        "{text}"
    );
    assert!(text.contains("buf_18, 0x10, rsp - 0x20, 0)"), "{text}");
    assert!(text.contains("*(uint16_t*)buf_18"), "{text}");
    assert!(text.contains("*(uint8_t*)(buf_18 + 2)"), "{text}");
    // Only the declaration's comment still names the frame address.
    assert_eq!(text.matches("rsp - 0x18").count(), 1, "{text}");
    // A zero-extended value needs no cast where C converts it the same.
    assert!(
        old.contains("*(uint64_t*)0x140005000 = (uint64_t)*(uint16_t*)(rsp - 0x18);"),
        "{old}"
    );
    assert!(
        text.contains("*(uint64_t*)0x140005000 = *(uint16_t*)buf_18;"),
        "{text}"
    );
    assert!(
        text.contains("uint64_t v2 = *(uint32_t*)(rsp - 0x20);"),
        "{text}"
    );
    let report = report(&after);
    let buffer = typed_name(report, "buf_18").expect("the buffer");
    assert_eq!(buffer.kind, "stack_buffer");
    assert_eq!(buffer.ty, "uint8_t[0x10]");
    assert_eq!(buffer.via, ["ReadFile"]);
    assert!(buffer.role.contains("rsp - 0x18"), "{buffer:?}");
}

#[test]
fn frame_local_names_name_a_stack_buffer_as_a_frame_local() {
    // Semantic bit 125: the ReadFile buffer of the fixture above, in a
    // frame without a frame pointer, is `local_18`, as a slot there
    // would be. The comment keeps that it is a buffer and which call
    // sized it.
    let mut program = Program::new();
    program
        .adjust("rsp", -0x58)
        .set("rdx", 0x8000_0000)
        .set("r8", 1)
        .set("r9", 0)
        .store("rsp", 0x20, constant(3), 64)
        .store("rsp", 0x28, constant(0x80), 64)
        .store("rsp", 0x30, constant(0), 64)
        .import_call(0x0001_4000_3000, "KERNEL32.dll", "CreateFileW")
        .copy("rbx", "rax")
        .copy("rcx", "rbx")
        .address("rdx", "rsp", 0x40)
        .set("r8", 0x10)
        .address("r9", "rsp", 0x38)
        .store("rsp", 0x20, constant(0), 64)
        .import_call(0x0001_4000_3008, "KERNEL32.dll", "ReadFile")
        .push(Effect::Write {
            destination: location("rdi", 0, 32),
            value: Value::Read {
                location: Box::new(memory(based("rsp", 0x40), 16)),
            },
            zero_extend_upper: true,
        })
        .copy("rcx", "rbx")
        .import_call(0x0001_4000_3010, "KERNEL32.dll", "CloseHandle")
        .copy("rax", "rdi")
        .adjust("rsp", 0x58)
        .ret();
    let ir = program.ir();
    let source = Library::new("pe", "x86_64");
    let before = decompile(&ir, &source, readable_profile());
    let named = profile::with_frame_local_names(readable_profile());
    let after = decompile(&ir, &source, named);
    assert!(!readable_profile().has_frame_local_names() && named.has_frame_local_names());
    assert_eq!(after.decompilation.status, before.decompilation.status);
    let old = before.decompilation.text();
    let text = after.decompilation.text();
    assert!(old.contains("uint8_t buf_18[0x10];"), "{old}");
    assert!(
        text.contains("uint8_t local_18[0x10]; /* rsp - 0x18, inferred: ReadFile argument 1"),
        "{text}"
    );
    assert!(text.contains("*(uint16_t*)local_18"), "{text}");
    assert!(!text.contains("buf_"), "{text}");
    assert_eq!(old.replace("buf_18", "local_18"), text);
    let report = report(&after);
    let buffer = typed_name(report, "local_18").expect("the buffer");
    assert_eq!(buffer.kind, "stack_buffer");
    assert!(buffer.role.contains("rsp - 0x18"), "{buffer:?}");
}

#[test]
fn readable_text_declares_no_buffer_whose_address_is_kept_as_a_value() {
    // The buffer's address is also stored: an array would be assigned to
    // an integer, so it keeps its frame address.
    let mut program = Program::new();
    program
        .adjust("rsp", -0x58)
        .copy("rcx", "rdi")
        .address("rdx", "rsp", 0x40)
        .set("r8", 0x10)
        .address("r9", "rsp", 0x38)
        .store("rsp", 0x20, constant(0), 64)
        .import_call(0x0001_4000_3008, "KERNEL32.dll", "ReadFile")
        .address("rax", "rsp", 0x40)
        .store("rdi", 0x30, read("rax"), 64)
        .adjust("rsp", 0x58)
        .ret();
    let ir = program.ir();
    let source = Library::new("pe", "x86_64");
    let (after, _) = readable("kept address", &ir, &source);
    let text = after.decompilation.text();
    assert!(!text.contains("buf_"), "{text}");
    assert!(text.contains("rsp - 0x18"), "{text}");
}

#[test]
fn readable_text_prints_sign_extension_idioms_as_casts() {
    use crate::ir::BinaryOp;
    let mut program = Program::new();
    program
        // `mov eax, edi; xor rax, 0x80000000; sub rax, 0x80000000`
        .push(Effect::Write {
            destination: location("rax", 0, 32),
            value: read_bits("rdi", 32),
            zero_extend_upper: true,
        })
        .push(write(
            "rax",
            binary(BinaryOp::Xor, read("rax"), constant(0x8000_0000)),
        ))
        .push(write(
            "rax",
            binary(BinaryOp::Subtract, read("rax"), constant(0x8000_0000)),
        ))
        .store("rdx", 0, read("rax"), 64)
        // `lsl x8, x1, #32; asr x8, x8, #32`
        .push(write(
            "r8",
            binary(BinaryOp::ShiftLeft, read("rsi"), constant(32)),
        ))
        .push(write(
            "r8",
            binary(BinaryOp::ShiftArithmeticRight, read("r8"), constant(32)),
        ))
        .store("rdx", 8, read("r8"), 64)
        // Not an idiom: the wrong constant.
        .push(Effect::Write {
            destination: location("r9", 0, 32),
            value: read_bits("rcx", 32),
            zero_extend_upper: true,
        })
        .push(write(
            "r9",
            binary(BinaryOp::Xor, read("r9"), constant(0x4000_0000)),
        ))
        .push(write(
            "r9",
            binary(BinaryOp::Subtract, read("r9"), constant(0x4000_0000)),
        ))
        .store("rdx", 0x10, read("r9"), 64)
        .ret();
    let ir = program.ir();
    let source = Library::new("elf", "x86_64");
    let (after, before) = readable("sign extension", &ir, &source);
    let old = before.decompilation.text();
    let text = after.decompilation.text();
    assert!(
        old.contains("((uint64_t)(uint32_t)rdi ^ 0x80000000) - 0x80000000"),
        "{old}"
    );
    assert!(text.contains("= (uint64_t)(int32_t)rdi;"), "{text}");
    assert!(text.contains("= (uint64_t)(int32_t)rsi;"), "{text}");
    assert!(text.contains("0x40000000) - 0x40000000"), "{text}");
}

// The readable-declarations layer (`readable_declarations`).

fn structure_profile() -> &'static profile::SemanticProfile {
    profile::with_readable_structure(profile::with_inferred_types(readable_profile()))
}

fn declarations_profile() -> &'static profile::SemanticProfile {
    profile::with_readable_declarations(structure_profile())
}

/// The output with and without the readable-declarations layer: the status
/// is the same and every instruction stays cited.
fn declared(name: &str, ir: &FunctionIr, source: &Library) -> (Output, Output) {
    let after = decompile(ir, source, declarations_profile());
    let before = decompile(ir, source, structure_profile());
    assert_eq!(
        after.decompilation.status, before.decompilation.status,
        "{name}: the readable declarations changed the status"
    );
    assert!(declarations_profile().has_readable_declarations());
    assert!(!structure_profile().has_readable_declarations());
    check_citations(name, &after);
    (after, before)
}

#[test]
fn readable_declarations_forget_what_a_void_callee_leaves() {
    // `free(rdi); return;`: the register free leaves is no result.
    let mut program = Program::new();
    program.direct_call(0x9000, CallConvention::SysvAmd64).ret();
    let ir = program.ir();
    let mut source = Library::new("elf", "x86_64");
    source.symbols = vec![(0x9000, "free", true)];
    let (after, before) = declared("void", &ir, &source);
    let old = before.decompilation.text();
    let text = after.decompilation.text();
    assert!(old.contains("uint64_t sub_0("), "{old}");
    assert!(old.contains("return free("), "{old}");
    assert!(text.contains("void sub_0(void *rdi)"), "{text}");
    assert!(text.contains("free(rdi);"), "{text}");
    assert!(!text.contains("return free"), "{text}");
    let returns = report(&after).returns.as_ref().expect("the void return");
    assert_eq!(returns.ty, "void");
    assert_eq!(returns.via, ["free"]);
    assert_eq!(returns.source, "built_in_table");
}

#[test]
fn readable_declarations_keep_a_result_another_callee_may_pass_through() {
    // `return sub_9000(rdi);` of a callee without a prototype stays a value.
    let mut program = Program::new();
    program.direct_call(0x9000, CallConvention::SysvAmd64).ret();
    let ir = program.ir();
    let source = Library::new("elf", "x86_64");
    let (after, before) = declared("unknown", &ir, &source);
    assert_eq!(after.decompilation.text(), before.decompilation.text());
}

#[test]
fn readable_declarations_type_parameters_by_the_functions_own_symbol() {
    // A statically linked function its symbol names `free`: its own
    // declaration types rdi, which it hands to a callee of no prototype.
    // Its returns show that callee's result, so it stays `uint64_t`.
    let mut program = Program::new();
    program
        .copy("rbx", "rdi")
        .copy("rdi", "rbx")
        .direct_call(0x9000, CallConvention::SysvAmd64)
        .ret();
    let ir = program.ir();
    let mut source = Library::new("elf", "x86_64");
    source.own_symbol = Some("free");
    let (after, before) = declared("own", &ir, &source);
    let old = before.decompilation.text();
    let text = after.decompilation.text();
    assert!(!old.contains("void *rdi"), "{old}");
    assert!(text.contains("uint64_t free(void *rdi)"), "{text}");
    let rdi = typed_name(report(&after), "rdi").expect("rdi typed");
    assert_eq!(rdi.source, "symbol");
    assert_eq!(rdi.via, ["free"]);
}

// The named-types layer (`PassSet::NAMED_TYPES`).

fn named_profile() -> &'static profile::SemanticProfile {
    profile::with_named_types(declarations_profile())
}

/// The output with and without the named-types layer: the status is the
/// same and every instruction stays cited.
fn named(name: &str, ir: &FunctionIr, source: &Library) -> (Output, Output) {
    let after = decompile(ir, source, named_profile());
    let before = decompile(ir, source, declarations_profile());
    assert_eq!(
        after.decompilation.status, before.decompilation.status,
        "{name}: the named types changed the status"
    );
    assert!(named_profile().has_named_types());
    assert!(!declarations_profile().has_named_types());
    check_citations(name, &after);
    (after, before)
}

#[test]
fn named_types_print_a_signed_result_only_returned() {
    // `return DefWindowProcW(...)`: the LRESULT is returned as it is, which
    // reads its 64 bits alike as signed or unsigned.
    let mut program = Program::new();
    program
        .adjust("rsp", -0x28)
        .import_call(0x0001_4000_3000, "USER32.dll", "DefWindowProcW")
        .adjust("rsp", 0x28)
        .ret();
    let ir = program.ir();
    let source = Library::new("pe", "x86_64");
    let (after, before) = named("lresult", &ir, &source);
    let old = before.decompilation.text();
    let text = after.decompilation.text();
    assert!(!old.contains("LRESULT"), "{old}");
    assert!(text.contains("LRESULT sub_0("), "{text}");
    let returns = report(&after).returns.as_ref().expect("the return type");
    assert_eq!(returns.ty, "LRESULT");
    assert_eq!(returns.via, ["DefWindowProcW"]);
}

#[test]
fn named_types_keep_a_signed_result_read_as_unsigned() {
    // `lstrlenW(rcx) + 1` is arithmetic on an `int`: C's signed addition
    // is not the text's modular one, so the value keeps its width type.
    let mut program = Program::new();
    program
        .adjust("rsp", -0x28)
        .import_call(0x0001_4000_3000, "KERNEL32.dll", "lstrlenW")
        .push(Effect::Write {
            destination: location("rax", 0, 32),
            value: add(read_bits("rax", 32), constant(1)),
            zero_extend_upper: true,
        })
        .adjust("rsp", 0x28)
        .ret();
    let ir = program.ir();
    let source = Library::new("pe", "x86_64");
    let (after, _) = named("int arithmetic", &ir, &source);
    let text = after.decompilation.text();
    assert!(!text.contains("int v"), "{text}");
    assert!(!text.contains("int sub_0"), "{text}");
}

#[test]
fn named_types_spell_a_narrow_parameter_with_its_library_type() {
    // `Sleep(ecx)`: rcx is read only as its low 32 bits, the DWORD
    // dwMilliseconds.
    let mut program = Program::new();
    program
        .adjust("rsp", -0x28)
        .push(Effect::Write {
            destination: location("rcx", 0, 32),
            value: read_bits("rcx", 32),
            zero_extend_upper: true,
        })
        .import_call(0x0001_4000_3000, "KERNEL32.dll", "Sleep")
        .adjust("rsp", 0x28)
        .ret();
    let ir = program.ir();
    let source = Library::new("pe", "x86_64");
    let (after, before) = named("narrow", &ir, &source);
    let old = before.decompilation.text();
    let text = after.decompilation.text();
    assert!(old.contains("uint32_t rcx"), "{old}");
    assert!(text.contains("DWORD rcx"), "{text}");
    let rcx = typed_name(report(&after), "rcx").expect("rcx typed");
    assert_eq!(rcx.ty, "DWORD");
    assert_eq!(rcx.c_type, "uint32_t");
    assert_eq!(rcx.via, ["Sleep"]);
    // Only the spelling changes.
    assert_eq!(old.replace("uint32_t rcx", "DWORD rcx"), text);
}

#[test]
fn a_join_with_an_entry_value_no_argument_holds_links_no_types() {
    use crate::decompile::ssa_build::tests::{block, branch, compare, function};
    // Two joins each take the entry `rax` on one path: one with the
    // result of `getpwuid` (0x30), the other with the result of an
    // unknown call (0x40), which is passed on. No caller gives the
    // function `rax`, so the second join holds no `struct passwd *`
    // (the propagated-types layer); earlier profiles keep their text.
    let ir = function(vec![
        block(
            0,
            &[0x10, 2],
            vec![compare(read("rsi"), constant(0)), branch(0x10, Some("e"))],
        ),
        block(
            2,
            &[0x20, 4],
            vec![compare(read("rdx"), constant(0)), branch(0x20, Some("e"))],
        ),
        block(4, &[0x30], vec![sysv_call(0x9000), branch(0x30, None)]),
        block(0x20, &[0x30], vec![branch(0x30, None)]),
        block(0x30, &[], vec![return_effect()]),
        block(
            0x10,
            &[0x40, 0x12],
            vec![compare(read("rcx"), constant(0)), branch(0x40, Some("e"))],
        ),
        block(0x12, &[0x40], vec![sysv_call(0x9100), branch(0x40, None)]),
        block(
            0x40,
            &[],
            vec![
                write("rdi", read("rax")),
                sysv_call(0x9100),
                return_effect(),
            ],
        ),
    ]);
    let mut source = Library::new("elf", "x86_64");
    source.symbols = vec![(0x9000, "getpwuid", true), (0x9100, "sub_9100", false)];
    let before = decompile(&ir, &source, profile::before_propagated_types());
    let after = decompile(&ir, &source, profile::current());
    assert_eq!(after.decompilation.status, before.decompilation.status);
    check_citations("entry join", &after);
    let old = before.decompilation.text();
    let text = after.decompilation.text();
    assert!(old.contains("struct passwd *v1;"), "{old}");
    assert!(!text.contains("struct passwd"), "{text}");
    assert!(text.contains("uint64_t v1;"), "{text}");
    assert!(text.contains("sub_9100(v1)"), "{text}");
}

// The callee-types layer (`PassSet::CALLEE_TYPES`), over propagated types.

/// What the text of `ir`, decompiled on its own under the profile without
/// the layer, says of its signature.
fn body_of(ir: &FunctionIr, source: &Library) -> BodySignature {
    let output = decompile(ir, source, profile::before_callee_types());
    crate::decompile::callee_reads::signature_of_output(
        &output,
        0x7000,
        source.format,
        source.architecture,
    )
    .unwrap_or_else(|| {
        panic!(
            "the callee's text says something: status {:?}, emitted {}, unknowns {:?}, text {:?}",
            output.decompilation.status,
            output.emitted.is_some(),
            output.decompilation.unknowns,
            output.decompilation.text()
        )
    })
}

/// A callee that gives its first parameter to `strlen` and returns the
/// length.
fn strlen_wrapper(source: &Library) -> BodySignature {
    let mut program = Program::new();
    program.direct_call(0x9000, CallConvention::SysvAmd64).ret();
    let body = body_of(&program.ir(), source);
    assert_eq!(
        body.params
            .iter()
            .map(|ty| ty.as_ref().map(SharedType::spelling))
            .collect::<Vec<_>>(),
        [Some("const char *"), None, None, None, None, None]
    );
    assert!(matches!(&body.returns, BodyReturn::Typed(ty) if ty.spelling() == "size_t"));
    body
}

#[test]
fn a_call_to_an_own_function_takes_the_types_its_text_gives_itself() {
    let mut source = Library::new("elf", "x86_64");
    source.symbols = vec![(0x9000, "strlen", true)];
    let wrapper = strlen_wrapper(&source);
    source.bodies = vec![(0x7000, wrapper)];
    // `return sub_7000(rsi);`
    let mut program = Program::new();
    program
        .copy("rdi", "rsi")
        .direct_call(0x7000, CallConvention::SysvAmd64)
        .ret();
    let ir = program.ir();
    let before = decompile(&ir, &source, profile::before_callee_types());
    let after = decompile(&ir, &source, profile::current());
    assert_eq!(after.decompilation.status, before.decompilation.status);
    check_citations("callee types", &after);
    let old = before.decompilation.text();
    let text = after.decompilation.text();
    assert!(old.contains("uint64_t rsi"), "{old}");
    assert!(!old.contains("size_t"), "{old}");
    assert!(text.contains("const char *rsi"), "{text}");
    assert!(
        text.starts_with("size_t sub_0(") || text.contains("\nsize_t sub_0("),
        "{text}"
    );
    let report = report(&after);
    let rsi = typed_name(report, "rsi").expect("rsi typed");
    assert_eq!(rsi.source, "callee_body");
    assert_eq!(rsi.via, ["sub_7000"]);
    let returns = report.returns.as_ref().expect("the return type");
    assert_eq!(returns.ty, "size_t");
    assert_eq!(returns.source, "callee_body");
    // Without the layer, no callee is read.
    let mut unread = Library::new("elf", "x86_64");
    unread.symbols = vec![(0x9000, "strlen", true)];
    assert_eq!(
        decompile(&ir, &unread, profile::current())
            .decompilation
            .text(),
        old
    );
}

#[test]
fn a_documented_type_is_kept_over_what_a_callee_text_says() {
    let mut source = Library::new("elf", "x86_64");
    source.symbols = vec![(0x9000, "strlen", true), (0x9010, "fclose", true)];
    let wrapper = strlen_wrapper(&source);
    source.bodies = vec![(0x7000, wrapper)];
    // `fclose(rsi); sub_7000(rsi);`: rsi is the `FILE *` fclose documents.
    let mut program = Program::new();
    program
        .copy("rbx", "rsi")
        .copy("rdi", "rbx")
        .direct_call(0x9010, CallConvention::SysvAmd64)
        .copy("rdi", "rbx")
        .direct_call(0x7000, CallConvention::SysvAmd64)
        .ret();
    let after = decompile(&program.ir(), &source, profile::current());
    let text = after.decompilation.text();
    assert!(text.contains("FILE *rsi"), "{text}");
    assert!(!text.contains("const char *"), "{text}");
    let report = report(&after);
    assert_eq!(
        typed_name(report, "rsi").expect("rsi typed").via,
        ["fclose"]
    );
    assert!(
        report
            .conflicts
            .iter()
            .all(|conflict| conflict.name != "rsi"),
        "{:?}",
        report.conflicts
    );
}

#[test]
fn a_callee_whose_text_is_void_leaves_no_result() {
    let mut source = Library::new("elf", "x86_64");
    source.symbols = vec![(0x9010, "fclose", true)];
    // The callee: `fclose(rdi);` and nothing returned.
    let mut callee = Program::new();
    callee
        .direct_call(0x9010, CallConvention::SysvAmd64)
        .set("rax", 0)
        .ret();
    let body = body_of(&callee.ir(), &source);
    assert_eq!(
        body.params[0].as_ref().map(SharedType::spelling),
        Some("FILE *")
    );
    let mut quiet = Program::new();
    quiet.ret();
    let void = body_of(&quiet.ir(), &source);
    assert_eq!(void.returns, BodyReturn::Void, "{void:?}");
    source.bodies = vec![(0x7000, void)];
    // `return sub_7000();`
    let mut program = Program::new();
    program.direct_call(0x7000, CallConvention::SysvAmd64).ret();
    let ir = program.ir();
    let before = decompile(&ir, &source, profile::before_callee_types());
    let after = decompile(&ir, &source, profile::current());
    check_citations("void callee", &after);
    let old = before.decompilation.text();
    let text = after.decompilation.text();
    assert!(!old.contains("void sub_0("), "{old}");
    assert!(text.contains("void sub_0("), "{text}");
    let returns = report(&after).returns.as_ref().expect("void reported");
    assert_eq!(returns.ty, "void");
    assert_eq!(returns.source, "callee_body");
    assert_eq!(returns.via, ["sub_7000"]);
}

// The wrapper-pointer layer (`PassSet::WRAPPER_STRUCT_POINTERS`), over
// callee types.

/// The signature of a callee that passes its RDI and RSI unchanged to
/// `clock_gettime`, read as the callee-types layer of `caller` reads it:
/// under `caller` without that layer.
fn clock_wrapper(
    source: &Library,
    caller: &'static profile::SemanticProfile,
) -> Option<BodySignature> {
    let mut program = Program::new();
    program.direct_call(0x9000, CallConvention::SysvAmd64).ret();
    let output = decompile(&program.ir(), source, profile::without_callee_types(caller));
    crate::decompile::callee_reads::signature_of_output(
        &output,
        0x7000,
        source.format,
        source.architecture,
    )
}

#[test]
fn a_wrapper_passes_a_structure_pointer_to_its_callers_only_under_the_layer() {
    let mut source = Library::new("elf", "x86_64");
    source.symbols = vec![(0x9000, "clock_gettime", true)];
    let prior = profile::before_wrapper_struct_pointers();
    let current = profile::before_caller_structs();
    assert!(!prior.has_wrapper_struct_pointers());
    assert!(current.has_wrapper_struct_pointers());
    assert_eq!(current.id ^ prior.id, 1 << 107);

    let old = clock_wrapper(&source, prior).expect("the old wrapper signature");
    let new = clock_wrapper(&source, current).expect("the new wrapper signature");
    assert_eq!(old.params[1], None, "{old:?}");
    assert_eq!(
        new.params[1].as_ref().map(SharedType::spelling),
        Some("struct timespec *"),
        "{new:?}"
    );
    // Only the structure pointer changes; the rest of the signature is the
    // one the profile before reads.
    let mut same = new.clone();
    same.params[1] = None;
    assert_eq!(same, old);
    // The callee log keeps the layout by its tag and size.
    let json = serde_json::to_string(&new).unwrap();
    assert!(json.contains(r#"{"tag":"timespec","size":16}"#), "{json}");
    assert_eq!(serde_json::from_str::<BodySignature>(&json).unwrap(), new);
    let unknown = json.replace(r#""size":16"#, r#""size":17"#);
    assert!(serde_json::from_str::<BodySignature>(&unknown).is_err());

    // `sub_7000(1, rdi)`: the caller moves its RDI to RSI and sets EDI,
    // as the linked wrapper fixture's callers do.
    let mut program = Program::new();
    program
        .copy("rsi", "rdi")
        .set("rdi", 1)
        .direct_call(0x7000, CallConvention::SysvAmd64)
        .ret();
    let ir = program.ir();
    let mut old_source = Library::new("elf", "x86_64");
    old_source.symbols = source.symbols.clone();
    old_source.bodies = vec![(0x7000, old)];
    source.bodies = vec![(0x7000, new)];
    let before = decompile(&ir, &old_source, prior);
    let after = decompile(&ir, &source, current);
    assert_eq!(after.decompilation.status, before.decompilation.status);
    check_citations("wrapper structure pointer", &after);
    let old_text = before.decompilation.text();
    let text = after.decompilation.text();
    assert!(!old_text.contains("struct timespec"), "{old_text}");
    assert!(text.contains("struct timespec *rdi"), "{text}");
    let rdi = typed_name(report(&after), "rdi").expect("rdi typed");
    assert_eq!(rdi.source, "callee_body");
    assert_eq!(rdi.via, ["sub_7000"]);
    // The prior profile reads the same text from the new signature too:
    // the layer decides what a callee's signature says, not what its
    // callers take from one.
    assert_eq!(
        decompile(&ir, &old_source, current).decompilation.text(),
        decompile(&ir, &old_source, prior).decompilation.text()
    );
}

#[test]
fn a_frame_object_passed_to_a_wrapper_takes_the_structure_its_callee_reads() {
    let mut source = Library::new("elf", "x86_64");
    source.symbols = vec![(0x9000, "clock_gettime", true)];
    let prior = profile::before_wrapper_struct_pointers();
    let current = profile::current();
    // The wrapper reads its timespec pointer in RSI.
    let old = clock_wrapper(&source, prior).unwrap();
    let new = clock_wrapper(&source, current).unwrap();
    // `sub_7000(1, &object); return object.tv_sec;`
    let mut program = Program::new();
    program
        .adjust("rsp", -0x28)
        .address("rsi", "rsp", 0x10)
        .set("rdi", 1)
        .direct_call(0x7000, CallConvention::SysvAmd64)
        .load32("rax", "rsp", 0x10)
        .adjust("rsp", 0x28)
        .ret();
    let ir = program.ir();
    let mut old_source = Library::new("elf", "x86_64");
    old_source.symbols = source.symbols.clone();
    old_source.bodies = vec![(0x7000, old)];
    source.bodies = vec![(0x7000, new)];
    let before = decompile(&ir, &old_source, prior);
    let after = decompile(&ir, &source, current);
    assert_eq!(after.decompilation.status, before.decompilation.status);
    check_citations("wrapper frame object", &after);
    let old_text = before.decompilation.text();
    let text = after.decompilation.text();
    assert!(!old_text.contains("struct timespec"), "{old_text}");
    assert!(text.contains("struct timespec "), "{text}");
    assert!(text.contains(".tv_sec"), "{text}");
    // A signature without the structure leaves the object as it was.
    assert_eq!(
        decompile(&ir, &old_source, current).decompilation.text(),
        old_text
    );
}

// The array-types layer (`PassSet::ARRAY_TYPES`), over callee types.

#[test]
fn a_size_compared_as_signed_is_no_size_t() {
    use crate::decompile::ssa_build::tests::{block, branch, compare, function};
    // `n = strlen(rdi); if ((int64_t)n < 0) return n; return 7`: a value
    // the code tests as signed is no unsigned size, so the layer leaves it
    // untyped rather than `size_t`; the profile before keeps its text.
    let ir = function(vec![
        block(0, &[4], vec![sysv_call(0x9000), branch(4, None)]),
        block(
            4,
            &[0x10, 6],
            vec![compare(read("rax"), constant(0)), branch(0x10, Some("l"))],
        ),
        block(6, &[], vec![write("rax", constant(7)), return_effect()]),
        block(0x10, &[], vec![return_effect()]),
    ]);
    let mut source = Library::new("elf", "x86_64");
    source.symbols = vec![(0x9000, "strlen", true)];
    let before = decompile(&ir, &source, profile::before_array_types());
    let after = decompile(&ir, &source, profile::current());
    assert_eq!(after.decompilation.status, before.decompilation.status);
    check_citations("signed size", &after);
    let old = before.decompilation.text();
    let text = after.decompilation.text();
    assert!(old.contains("size_t"), "{old}");
    assert!(!text.contains("size_t"), "{text}");
    assert!(text.contains("strlen(rdi)"), "{text}");
}

#[test]
fn a_getpwuid_result_reads_its_fields_by_name_on_lp64_linux() {
    // `p = getpwuid(rdi); return p->pw_dir` (the pointer at 0x20).
    let mut program = Program::new();
    program
        .direct_call(0x9000, CallConvention::SysvAmd64)
        .push(write("rax", load(based("rax", 0x20))));
    program.ret();
    let ir = program.ir();
    let mut source = Library::new("elf", "x86_64");
    source.symbols = vec![(0x9000, "getpwuid", true)];
    let before = decompile(&ir, &source, profile::before_array_types());
    let after = decompile(&ir, &source, profile::current());
    assert_eq!(after.decompilation.status, before.decompilation.status);
    check_citations("passwd field", &after);
    let old = before.decompilation.text();
    let text = after.decompilation.text();
    assert!(!old.contains("pw_dir"), "{old}");
    assert!(text.contains("->pw_dir"), "{text}");
    // On Windows the same tag has no layout: no field is named.
    let mut windows = Library::new("pe", "x86_64");
    windows.symbols = source.symbols.clone();
    let text = decompile(&ir, &windows, profile::current())
        .decompilation
        .text();
    assert!(!text.contains("pw_dir"), "{text}");
}

#[test]
fn a_frame_buffer_given_to_stat_reads_no_field_through_its_address() {
    // `stat(rdi, rsp + 0x10); return *(uint64_t*)(rsp + 0x10)`: the buffer
    // is a frame address printed in place. `(rsp + 0x10)->st_dev` would
    // apply `->` to an integer sum; the load keeps its cast.
    let mut program = Program::new();
    program
        .adjust("rsp", -0xa8)
        .address("rsi", "rsp", 0x10)
        .direct_call(0x9000, CallConvention::SysvAmd64)
        .push(write("rax", load(based("rsp", 0x10))))
        .adjust("rsp", 0xa8)
        .ret();
    let ir = program.ir();
    let mut source = Library::new("elf", "x86_64");
    source.symbols = vec![(0x9000, "stat", true)];
    let before = decompile(&ir, &source, profile::before_array_types());
    let after = decompile(&ir, &source, profile::before_named_objects());
    assert_eq!(after.decompilation.status, before.decompilation.status);
    let text = after.decompilation.text();
    assert!(!text.contains(")->st_"), "{text}");
    assert!(text.contains("*(uint64_t*)(rsp - 0x98)"), "{text}");
    // The named-objects layer declares the buffer as the structure.
    let named = decompile(&ir, &source, profile::current());
    assert_eq!(named.decompilation.status, before.decompilation.status);
    check_citations("named object", &named);
    let text = named.decompilation.text();
    assert!(text.contains("stat(rdi, &local_98)"), "{text}");
    assert!(text.contains("return local_98.st_dev;"), "{text}");
}

/// The dropped-return evidence a flat-listing fallback stores is the same
/// value the typed emitter stores: call sites only, the same wording.
#[test]
fn the_unread_return_evidence_matches_the_emitted_form() {
    let mut typing = Typing::default();
    typing.unread_by_callers(Some(crate::decompile::return_uses::UnreadResult {
        calls: vec![0x1000, 0x1010],
        jumps: vec![0x1004],
        float_handed_on: false,
        reached_calls: Default::default(),
        vector: None,
        handed_on: Vec::new(),
        leftover: None,
    }));
    let returns = typing.unread_return().expect("the dropped result");
    assert_eq!(returns.ty, "void");
    assert_eq!(returns.source, "callers");
    // A jump to the function's own entry is no call site.
    assert_eq!(returns.via, ["0x1000", "0x1010"]);
    assert!(returns.role.contains("(2 sites)"), "{}", returns.role);
}
