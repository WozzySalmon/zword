//! Tests of the class model helpers. The RTTI readers are tested on real
//! compiler output in `tests/classes.rs`.

use super::*;

fn class(name: &str, bases: &[(&str, bool)]) -> Class {
    Class {
        name: name.to_owned(),
        raw_name: None,
        demangled: true,
        source: Source::ItaniumRtti,
        type_info: None,
        kind: None,
        hierarchy: None,
        bases: bases
            .iter()
            .map(|&(base, virtual_base)| Base {
                name: base.to_owned(),
                class: None,
                offset: 0,
                virtual_base,
                public: true,
                direct: true,
                evidence: 0,
            })
            .collect(),
        bases_partial: false,
        vtables: Vec::new(),
        derived: Vec::new(),
        constructors: Vec::new(),
        destructors: Vec::new(),
        methods: Vec::new(),
    }
}

fn table(address: u64, class: usize, slots: &[u64]) -> Vtable {
    Vtable {
        address,
        class: Some(class),
        offset: 0,
        header: None,
        slots: slots.iter().map(|&s| SlotTarget::Code(s)).collect(),
        end: "non_code_word",
        source: Source::ItaniumRtti,
        stores: Vec::new(),
    }
}

fn model() -> ClassModel {
    let mut model = ClassModel {
        format: "elf".into(),
        architecture: "x86_64".into(),
        abi: Abi::Itanium,
        classes: vec![
            class("Animal", &[]),
            class("Dog", &[("Animal", false)]),
            class("Puppy", &[("Dog", false)]),
        ],
        vtables: vec![
            table(0x3000, 1, &[0x1010, 0x1020]),
            table(0x2000, 0, &[0x1000, 0x1020]),
            table(0x4000, 2, &[0x1030, 0x1020]),
        ],
        slot_functions: HashMap::new(),
        by_address: BTreeMap::new(),
        by_name: HashMap::new(),
        partial_reasons: Vec::new(),
        stores_read: false,
        base_only: 0,
        unsupported: None,
    };
    model.finish();
    model
}

#[test]
fn finish_links_bases_derived_tables_and_slots() {
    let model = model();
    let dog = model.class("Dog").unwrap();
    let animal = model.class("Animal").unwrap();
    assert_eq!(model.classes[dog].bases[0].class, Some(animal));
    assert_eq!(model.classes[animal].derived, vec![dog]);
    assert_eq!(model.descendants(animal, 10).len(), 2);
    // Sorted by address; each class has its table.
    assert_eq!(model.vtables[0].address, 0x2000);
    assert_eq!(model.vtable_of(dog, 0).unwrap().address, 0x3000);
    assert_eq!(model.slot_functions[&0x1020].len(), 3);
    assert_eq!(model.class_at(0x3008), Some(dog));
    assert_eq!(model.class_at(0x3010), None);
    assert_eq!(model.slot_name(0, 1), "Animal::slot_1");
}

#[test]
fn pointer_spellings_name_classes() {
    let model = model();
    let dog = model.class("Dog");
    for spelled in [
        "Dog*",
        "Dog const*",
        "struct Dog *",
        "const struct Dog *const volatile",
        "const Dog &",
        "Dog&&",
        "class Dog*",
    ] {
        assert_eq!(
            virtual_calls::pointee_class(spelled, &model),
            dog,
            "{spelled}"
        );
    }
    for spelled in ["Dog", "Dog**", "Dog*&", "Dog**x", "int*", "Cat*", "", "*"] {
        assert_eq!(
            virtual_calls::pointee_class(spelled, &model),
            None,
            "{spelled}"
        );
    }
}

#[test]
fn descendants_are_bounded_and_cycle_safe() {
    let mut model = model();
    // A hostile hierarchy that names itself as a base.
    model.classes[0].bases.push(Base {
        name: "Puppy".into(),
        class: None,
        offset: 0,
        virtual_base: false,
        public: true,
        direct: true,
        evidence: 0,
    });
    model.finish();
    let animal = model.class("Animal").unwrap();
    assert!(model.descendants(animal, 100).len() <= 3);
    assert_eq!(model.descendants(animal, 1).len(), 1);
}

/// P2-M16: linking derived classes and the constructors, destructors and
/// methods that symbols name does not rescan a list per entry.
#[test]
fn derived_and_member_lists_are_linked_without_rescanning() {
    const COUNT: usize = 3000;
    let mut classes = vec![class("Base", &[])];
    for index in 0..COUNT {
        // A base named twice is still one derived entry.
        classes.push(class(
            &format!("D{index}"),
            &[("Base", false), ("Base", false)],
        ));
    }
    let mut model = ClassModel {
        format: "elf".into(),
        architecture: "x86_64".into(),
        abi: Abi::Itanium,
        classes,
        vtables: Vec::new(),
        slot_functions: HashMap::new(),
        by_address: BTreeMap::new(),
        by_name: HashMap::new(),
        partial_reasons: Vec::new(),
        stores_read: false,
        base_only: 0,
        unsupported: None,
    };
    SCAN_WORK.with(|work| work.set(0));
    model.finish();
    model.finish();
    let work = SCAN_WORK.with(std::cell::Cell::get);
    assert_eq!(model.classes[0].derived, (1..=COUNT).collect::<Vec<_>>());
    assert!(work <= 16 * COUNT as u64, "{work} steps linking derived");

    let mut functions = Vec::new();
    for index in 0..COUNT as u64 {
        functions.push((0x1000 + index, "_ZN4BaseC1Ev".to_owned()));
        functions.push((0x10_0000 + index, "_ZN4BaseD1Ev".to_owned()));
        functions.push((0x20_0000 + index, "_ZN4Base3runEv".to_owned()));
    }
    // A symbol table may name one address twice.
    functions.push((0x1000, "_ZN4BaseC2Ev".to_owned()));
    functions.push((0x10_0000, "_ZN4BaseD2Ev".to_owned()));
    functions.push((0x20_0000, "_ZN4Base3runEv".to_owned()));
    let symbols = Symbols {
        data: HashMap::new(),
        imports: HashMap::new(),
        functions,
    };
    SCAN_WORK.with(|work| work.set(0));
    itanium::symbol_members(&symbols, &mut model);
    itanium::symbol_members(&symbols, &mut model);
    let work = SCAN_WORK.with(std::cell::Cell::get);
    let base = &model.classes[0];
    assert_eq!(base.constructors.len(), COUNT);
    assert_eq!(base.destructors.len(), COUNT);
    assert_eq!(base.methods.len(), COUNT);
    assert_eq!(base.constructors[0], (0x1000, Source::Symbol));
    assert_eq!(base.methods[1].0, 0x20_0001);
    assert!(work <= 64 * COUNT as u64, "{work} steps linking members");
}

/// Minimal PE32 (i386) at base 0x0040_0000 with `.text` at RVA 0x1000 and
/// `.rdata` at RVA 0x2000 containing MSVC x86 RTTI (single + multiple
/// inheritance, adjacent 4-byte vftables, and a decoy zero-signature block).
#[test]
fn msvc_x86_rtti_recovers_classes_bases_vtables_and_rejects_noise() {
    const BASE: u32 = 0x0040_0000;
    let mut b = vec![0_u8; 0x2400];
    let put = |buf: &mut [u8], at: usize, value: &[u8]| {
        buf[at..at + value.len()].copy_from_slice(value);
    };
    let word = |buf: &mut [u8], at: usize, value: u32| {
        buf[at..at + 4].copy_from_slice(&value.to_le_bytes());
    };

    // DOS + PE32 headers (i386, optional header magic 0x10b, size 0xe0).
    put(&mut b, 0, b"MZ");
    word(&mut b, 0x3c, 0x80);
    put(&mut b, 0x80, b"PE\0\0");
    put(&mut b, 0x84, &0x014c_u16.to_le_bytes());
    put(&mut b, 0x86, &2_u16.to_le_bytes());
    put(&mut b, 0x94, &0xe0_u16.to_le_bytes());
    put(&mut b, 0x96, &0x0102_u16.to_le_bytes());
    let opt = 0x98;
    put(&mut b, opt, &0x010b_u16.to_le_bytes());
    word(&mut b, opt + 16, 0x1000); // AddressOfEntryPoint
    word(&mut b, opt + 20, 0x1000); // BaseOfCode
    word(&mut b, opt + 24, 0x2000); // BaseOfData
    word(&mut b, opt + 28, BASE); // ImageBase
    word(&mut b, opt + 32, 0x1000); // SectionAlignment
    word(&mut b, opt + 36, 0x200); // FileAlignment
    put(&mut b, opt + 40, &6_u16.to_le_bytes());
    put(&mut b, opt + 48, &6_u16.to_le_bytes());
    word(&mut b, opt + 56, 0x3000); // SizeOfImage
    word(&mut b, opt + 60, 0x400); // SizeOfHeaders
    put(&mut b, opt + 68, &3_u16.to_le_bytes());
    word(&mut b, opt + 92, 16); // NumberOfRvaAndSizes

    for (index, (name, rva, raw, flags)) in [
        (b".text\0\0\0", 0x1000_u32, 0x400_u32, 0x6000_0020_u32),
        (b".rdata\0\0", 0x2000, 0x1400, 0x4000_0040),
    ]
    .into_iter()
    .enumerate()
    {
        let at = 0x178 + index * 40;
        put(&mut b, at, name);
        word(&mut b, at + 8, 0x1000);
        word(&mut b, at + 12, rva);
        word(&mut b, at + 16, 0x1000);
        word(&mut b, at + 20, raw);
        word(&mut b, at + 36, flags);
    }

    let text = |rva: usize| 0x400 + rva - 0x1000;
    let rdata = |rva: usize| 0x1400 + rva - 0x2000;
    let va = |rva: u32| BASE + rva;

    // Three functions in .text (`ret`).
    b[text(0x1000)] = 0xc3;
    b[text(0x1010)] = 0xc3;
    b[text(0x1020)] = 0xc3;

    // TypeDescriptors in .rdata (2 * u32 header + name at +8).
    put(&mut b, rdata(0x2000) + 8, b".?AVAnimal@@\0");
    put(&mut b, rdata(0x2020) + 8, b".?AVNamed@@\0");
    put(&mut b, rdata(0x2040) + 8, b".?AVDog@@\0");

    // BaseClassDescriptors (28 bytes each).
    // 0x2100: Dog itself (numContainedBases = 2)
    word(&mut b, rdata(0x2100), va(0x2040));
    word(&mut b, rdata(0x2100) + 4, 2);
    word(&mut b, rdata(0x2100) + 8, 0);
    word(&mut b, rdata(0x2100) + 12, u32::MAX);
    // 0x2120: Animal at offset 0
    word(&mut b, rdata(0x2120), va(0x2000));
    word(&mut b, rdata(0x2120) + 4, 0);
    word(&mut b, rdata(0x2120) + 8, 0);
    word(&mut b, rdata(0x2120) + 12, u32::MAX);
    // 0x2140: Named at offset 8
    word(&mut b, rdata(0x2140), va(0x2020));
    word(&mut b, rdata(0x2140) + 4, 0);
    word(&mut b, rdata(0x2140) + 8, 8);
    word(&mut b, rdata(0x2140) + 12, u32::MAX);

    // BaseClassArray for Dog at 0x2200: [Dog, Animal, Named].
    word(&mut b, rdata(0x2200), va(0x2100));
    word(&mut b, rdata(0x2200) + 4, va(0x2120));
    word(&mut b, rdata(0x2200) + 8, va(0x2140));

    // ClassHierarchyDescriptor for Dog at 0x2220: sig=0, attrs=1 (multiple), count=3.
    word(&mut b, rdata(0x2220), 0);
    word(&mut b, rdata(0x2220) + 4, 1);
    word(&mut b, rdata(0x2220) + 8, 3);
    word(&mut b, rdata(0x2220) + 12, va(0x2200));

    // Primary locator for Dog at 0x2240 (offset 0).
    word(&mut b, rdata(0x2240), 0);
    word(&mut b, rdata(0x2240) + 4, 0);
    word(&mut b, rdata(0x2240) + 8, 0);
    word(&mut b, rdata(0x2240) + 12, va(0x2040));
    word(&mut b, rdata(0x2240) + 16, va(0x2220));

    // Secondary locator for Dog's Named subobject at 0x2260 (offset 8).
    word(&mut b, rdata(0x2260), 0);
    word(&mut b, rdata(0x2260) + 4, 8);
    word(&mut b, rdata(0x2260) + 8, 0);
    word(&mut b, rdata(0x2260) + 12, va(0x2040));
    word(&mut b, rdata(0x2260) + 16, va(0x2220));

    // Decoy locator at 0x2280: points at Animal's descriptor with Dog's
    // hierarchy (entry0 is Dog, not Animal) -> must be rejected.
    word(&mut b, rdata(0x2280), 0);
    word(&mut b, rdata(0x2280) + 4, 0);
    word(&mut b, rdata(0x2280) + 8, 0);
    word(&mut b, rdata(0x2280) + 12, va(0x2000));
    word(&mut b, rdata(0x2280) + 16, va(0x2220));

    // Two adjacent 4-byte vftables at 0x2304 (2 slots) and 0x2310 (1 slot).
    word(&mut b, rdata(0x2300), va(0x2240));
    word(&mut b, rdata(0x2304), va(0x1000));
    word(&mut b, rdata(0x2308), va(0x1010));
    word(&mut b, rdata(0x230c), va(0x2260));
    word(&mut b, rdata(0x2310), va(0x1020));

    let scratch = crate::strings::fixtures::Scratch::new("msvc-x86-rtti");
    let path = scratch.0.join("dog-x86.exe");
    std::fs::write(&path, &b).expect("writing PE32 fixture");
    let image = crate::image::Image::open(&path).expect("opening PE32 fixture");
    let data = Data::read(&image);
    assert_eq!(data.pointer_bytes, 4);
    let mut model = ClassModel::empty(&image);
    msvc::read(&image, &data, u64::from(BASE), &mut model);
    model.finish();

    assert!(model.unsupported.is_none(), "{:?}", model.unsupported);
    assert_eq!(model.abi, Abi::Msvc);
    assert_eq!(model.pointer_bytes(), 4);
    let dog = model.class("Dog").expect("Dog class recovered");
    assert_eq!(model.classes[dog].kind, Some("multiple"));
    assert_eq!(model.classes[dog].bases.len(), 2);
    assert_eq!(model.classes[dog].bases[0].name, "Animal");
    assert_eq!(model.classes[dog].bases[0].offset, 0);
    assert!(model.classes[dog].bases[0].direct);
    assert_eq!(model.classes[dog].bases[1].name, "Named");
    assert_eq!(model.classes[dog].bases[1].offset, 8);
    assert!(model.classes[dog].bases[1].direct);

    // Adjacent 4-byte vftables split cleanly at next_table.
    assert_eq!(model.vtables.len(), 2);
    let primary = model.vtable_of(dog, 0).expect("primary vftable");
    assert_eq!(primary.address, u64::from(va(0x2304)));
    assert_eq!(primary.slots.len(), 2);
    assert_eq!(primary.end, "next_table");
    let secondary = model.vtable_of(dog, 8).expect("secondary vftable");
    assert_eq!(secondary.address, u64::from(va(0x2310)));
    assert_eq!(secondary.slots.len(), 1);

    // 4-byte class_at bounds check.
    assert_eq!(model.class_at(u64::from(va(0x2308))), Some(dog));
    assert_eq!(model.class_at(u64::from(va(0x2314))), None);

    // Decoy locator was rejected: Animal is base-only (no vtables of its own).
    let animal = model.class("Animal").expect("Animal base class");
    assert!(model.classes[animal].vtables.is_empty());
    assert_eq!(model.base_only, 2);
}
