//! MSVC x64 and x86 RTTI: complete object locators, type descriptors, class
//! hierarchy descriptors and base class arrays, and the vftables that
//! point to the locators.
//!
//! Layouts (offsets are 32-bit RVAs from the image base in x64 images, and
//! 32-bit virtual addresses in x86 images):
//!
//! ```text
//! x64 locator:  u32 signature (1), u32 offset, u32 cd_offset,
//!               u32 type_descriptor, u32 hierarchy, u32 self
//! x86 locator:  u32 signature (0), u32 offset, u32 cd_offset,
//!               u32 type_descriptor, u32 hierarchy
//! descriptor:   ptr vftable of type_info, ptr spare, char name[] (".?AV...")
//! hierarchy:    u32 signature (0), u32 attributes (1 multiple, 2 virtual),
//!               u32 base_count, u32 base_array
//! base array:   u32 base_descriptor[base_count]   (entry 0 is the class)
//! base:         u32 type_descriptor, u32 contained_bases,
//!               i32 mdisp, i32 pdisp, i32 vdisp, u32 attributes, u32 hierarchy
//! ```
//!
//! On x64, a locator is accepted when its signature is 1, its self RVA is its
//! own RVA, and its type descriptor holds a `.?A` name. On x86, there is no
//! self RVA, so a locator (signature 0) is accepted only when its hierarchy
//! has signature 0, valid attribute bits and a non-empty base array whose
//! entry 0 points back to the same `.?A` type descriptor. Every class yielded
//! is read from those structures (observed). A vftable starts after a
//! pointer-sized word that holds a locator's address; its slots run while the
//! words point into code (where it ends is inferred).

use std::collections::{BTreeMap, HashMap};

use super::{
    Base, Class, ClassModel, Data, MAX_BASES, MAX_CLASSES, MAX_SLOTS, MAX_VTABLES, SlotTarget,
    Source, Vtable, demangle,
};
use crate::image::Image;

/// Upper bound on plausible subobject and constructor-displacement offsets
/// in an x86 complete object locator (where signature is 0).
const MAX_X86_LOCATOR_OFFSET: u32 = 0x0100_0000;
/// Upper bound on plausible `numBaseClasses` when validating an x86 hierarchy.
const MAX_X86_BASE_COUNT: u32 = 4096;

struct Locator {
    offset: i64,
    descriptor: u64,
    hierarchy: u64,
}

/// The class a type descriptor at `address` names: `(shown, raw,
/// demangled)`. `name_offset` is `2 * pointer_bytes` (16 on x64, 8 on x86).
fn descriptor_name(
    image: &Image,
    data: &Data,
    address: u64,
    name_offset: u64,
) -> Option<(String, String, bool)> {
    let raw = data.c_string(image, address.checked_add(name_offset)?)?;
    if !raw.starts_with(".?A") {
        return None;
    }
    Some(match demangle::msvc_type_descriptor(&raw) {
        Some(name) => (name, raw, true),
        None => (raw.clone(), raw, false),
    })
}

pub(super) fn read(image: &Image, data: &Data, base: u64, model: &mut ClassModel) {
    let word = data.pointer_bytes;
    let is_x86 = word == 4;
    let name_offset = 2 * word;
    let rva = |address: u64| {
        address
            .checked_sub(base)
            .and_then(|rva| u32::try_from(rva).ok())
    };
    let resolve = |raw: u32| -> Option<u64> {
        if is_x86 {
            (raw != 0).then_some(u64::from(raw))
        } else {
            base.checked_add(u64::from(raw))
        }
    };
    // Locators.
    let locator_size = if is_x86 { 20u64 } else { 24u64 };
    let parse_locator = |at: u64| -> Option<Locator> {
        if is_x86 {
            if data.u32(at) != Some(0) {
                return None;
            }
            let offset = data.u32(at + 4)?;
            let cd_offset = data.u32(at + 8)?;
            if offset >= MAX_X86_LOCATOR_OFFSET || cd_offset >= MAX_X86_LOCATOR_OFFSET {
                return None;
            }
            let descriptor_raw = data.u32(at + 12)?;
            let hierarchy_raw = data.u32(at + 16)?;
            let descriptor = resolve(descriptor_raw)?;
            let hierarchy = resolve(hierarchy_raw)?;
            if data.u32(hierarchy) != Some(0)
                || data.u32(hierarchy + 4)? & !7 != 0
                || !(1..=MAX_X86_BASE_COUNT).contains(&data.u32(hierarchy + 8)?)
            {
                return None;
            }
            let array = data.u32(hierarchy + 12).and_then(resolve)?;
            let entry0 = data.u32(array).and_then(resolve)?;
            if data.u32(entry0) != Some(descriptor_raw) {
                return None;
            }
            descriptor_name(image, data, descriptor, name_offset)?;
            return Some(Locator {
                offset: i64::from(offset as i32),
                descriptor,
                hierarchy,
            });
        }
        if data.u32(at) != Some(1) || data.u32(at + 20) != rva(at) {
            return None;
        }
        let descriptor = data.u32(at + 12).and_then(resolve)?;
        let hierarchy = data.u32(at + 16).and_then(resolve)?;
        if data.u32(hierarchy) != Some(0) {
            return None;
        }
        descriptor_name(image, data, descriptor, name_offset)?;
        Some(Locator {
            offset: i64::from(data.i32(at + 4).unwrap_or(0)),
            descriptor,
            hierarchy,
        })
    };
    let mut locators: BTreeMap<u64, Locator> = BTreeMap::new();
    for (start, bytes) in &data.blocks {
        let first = start.next_multiple_of(4);
        let end = start + bytes.len() as u64;
        let mut at = first;
        while at + locator_size <= end {
            if let Some(locator) = parse_locator(at) {
                locators.insert(at, locator);
                if locators.len() >= MAX_VTABLES {
                    model.reason("more complete object locators than are read");
                    break;
                }
            }
            at += 4;
        }
    }
    if locators.is_empty() {
        return;
    }
    model.abi = super::Abi::Msvc;
    let mut classes: HashMap<u64, usize> = HashMap::new();
    let mut class_of = |model: &mut ClassModel, descriptor: u64, hierarchy: Option<u64>| {
        if let Some(&index) = classes.get(&descriptor) {
            if model.classes[index].hierarchy.is_none() && hierarchy.is_some() {
                model.classes[index].hierarchy = hierarchy;
            }
            return Some(index);
        }
        if model.classes.len() >= MAX_CLASSES {
            return None;
        }
        let (name, raw, demangled) = descriptor_name(image, data, descriptor, name_offset)?;
        model.classes.push(Class {
            name,
            raw_name: Some(raw),
            demangled,
            source: Source::MsvcRtti,
            type_info: Some(descriptor),
            kind: None,
            hierarchy,
            bases: Vec::new(),
            bases_partial: false,
            vtables: Vec::new(),
            derived: Vec::new(),
            constructors: Vec::new(),
            destructors: Vec::new(),
            methods: Vec::new(),
        });
        classes.insert(descriptor, model.classes.len() - 1);
        Some(model.classes.len() - 1)
    };
    let own: Vec<(u64, u64)> = locators
        .values()
        .map(|locator| (locator.descriptor, locator.hierarchy))
        .collect();
    for (descriptor, hierarchy) in own {
        let Some(index) = class_of(model, descriptor, Some(hierarchy)) else {
            model.reason(format!("more than {MAX_CLASSES} classes"));
            break;
        };
        if !model.classes[index].bases.is_empty() || model.classes[index].kind.is_some() {
            continue;
        }
        // Hierarchy.
        let attributes = data.u32(hierarchy + 4).unwrap_or(0);
        model.classes[index].kind = Some(if attributes & 2 != 0 {
            "virtual"
        } else if attributes & 1 != 0 {
            "multiple"
        } else {
            "single"
        });
        let count = data.u32(hierarchy + 8).unwrap_or(0) as usize;
        let array = data.u32(hierarchy + 12).and_then(resolve);
        let (Some(array), true) = (array, count >= 1) else {
            model.classes[index].bases_partial = true;
            continue;
        };
        if count > MAX_BASES + 1 {
            model.classes[index].bases_partial = true;
        }
        let entries: Vec<u64> = (0..count.min(MAX_BASES + 1) as u64)
            .map_while(|slot| data.u32(array + 4 * slot).and_then(resolve))
            .collect();
        if entries.len() < count.min(MAX_BASES + 1) {
            model.classes[index].bases_partial = true;
        }
        let mut next_direct = 1usize;
        for (position, &entry) in entries.iter().enumerate().skip(1) {
            let (Some(base_descriptor), Some(contained), Some(mdisp), Some(pdisp), Some(vdisp)) = (
                data.u32(entry).and_then(resolve),
                data.u32(entry + 4),
                data.i32(entry + 8),
                data.i32(entry + 12),
                data.i32(entry + 16),
            ) else {
                model.classes[index].bases_partial = true;
                continue;
            };
            let base_attributes = data.u32(entry + 20).unwrap_or(0);
            let direct = position == next_direct;
            if direct {
                next_direct = position + 1 + contained as usize;
            }
            let base_class = class_of(model, base_descriptor, None);
            let Some(base_class) = base_class else {
                model.classes[index].bases_partial = true;
                continue;
            };
            let virtual_base = pdisp != -1;
            let name = model.classes[base_class].name.clone();
            model.classes[index].bases.push(Base {
                name,
                class: Some(base_class),
                offset: if virtual_base {
                    i64::from(vdisp)
                } else {
                    i64::from(mdisp)
                },
                virtual_base,
                // BCD_NOTVISIBLE (1) and BCD_PRIVORPROTBASE (4).
                public: base_attributes & 5 == 0,
                direct,
                evidence: entry,
            });
        }
    }
    let with_locator: std::collections::HashSet<usize> = locators
        .values()
        .filter_map(|locator| classes.get(&locator.descriptor).copied())
        .collect();
    model.base_only = model.classes.len() - with_locator.len();
    // Vftables: the word before slot 0 holds a locator's address.
    let locator_at: HashMap<u64, u64> = locators.keys().map(|&at| (at, at)).collect();
    let mut tables = Vec::new();
    for slot_word in data.words() {
        let Some(value) = data.raw_pointer(slot_word) else {
            continue;
        };
        if locator_at.contains_key(&value) {
            tables.push((slot_word + word, value));
        }
    }
    let headers: std::collections::HashSet<u64> =
        tables.iter().map(|(table, _)| table - word).collect();
    for (table, locator_address) in tables {
        if model.vtables.len() >= MAX_VTABLES {
            model.reason(format!("more than {MAX_VTABLES} vtables"));
            break;
        }
        let locator = &locators[&locator_address];
        let mut slots = Vec::new();
        let mut end = "non_code_word";
        for slot in 0..=MAX_SLOTS as u64 {
            if slot == MAX_SLOTS as u64 {
                end = "slot_bound";
                break;
            }
            let at = table + word * slot;
            if headers.contains(&at) {
                end = "next_table";
                break;
            }
            match data.raw_pointer(at) {
                Some(value) if data.is_code(value) => slots.push(SlotTarget::Code(value)),
                Some(_) => break,
                None => {
                    end = "unreadable";
                    break;
                }
            }
        }
        model.vtables.push(Vtable {
            address: table,
            class: classes.get(&locator.descriptor).copied(),
            offset: locator.offset,
            header: Some(locator_address),
            slots,
            end,
            source: Source::MsvcRtti,
            stores: Vec::new(),
        });
    }
}
