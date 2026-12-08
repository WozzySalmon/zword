//! The class tools: `list_classes` (paged, with hierarchy) and
//! `read_class` (bases, vtables and slots, constructors, destructors,
//! methods, and where each fact came from).

use std::sync::Arc;

use anyhow::{Result, ensure};
use serde_json::{Value, json};

use super::{ClassModel, SlotTarget, Source, demangle};
use crate::{
    function_index::FunctionIndex,
    onecall::{Detail, Session, hex},
};

pub const DEFAULT_LIMIT: usize = 50;
pub const MAX_LIMIT: usize = 500;
pub const DEFAULT_SLOT_LIMIT: usize = 64;
pub const MAX_SLOT_LIMIT: usize = 1024;
const MAX_LISTED: usize = 64;

const OBSERVED: &str = "Class names, bases (offsets, virtual, public), the tables' addresses and the \
    values in their slots are read from the image's RTTI structures (msvc_rtti: complete object \
    locators, type descriptors, class hierarchy descriptors, base class arrays; itanium_rtti: \
    typeinfo objects and vtable headers) and symbol tables.";
const INFERRED: &str = "Where a vtable ends, tables found only from code that stores their \
    address (source vtable_store, named vtable_<address>), constructors and destructors without \
    symbols (functions that write a table's address: a constructor or destructor, or code one \
    was inlined into), and Class::slot_N names are inferred.";
const NO_RTTI: &str = "No RTTI was found. Images built without RTTI (-fno-rtti, /GR-) or with \
    their type information stripped still have classes: absence here is not evidence that the \
    image has none.";

/// The function index and the class model for a session. The reference
/// index adds constructors and tables without RTTI; it is built when
/// `with_refs` (and may answer `preparing`), otherwise used only when
/// already stored. The model is read from the store when a process built
/// it before for the same inputs ([`super::persist`]), and built (and
/// stored) otherwise.
pub(crate) fn prepared(
    session: &Session<'_>,
    with_refs: bool,
) -> Result<std::result::Result<(Arc<FunctionIndex>, Arc<ClassModel>), Value>> {
    let index = match session.functions(0, if with_refs { 2 } else { 1 })? {
        Ok(index) => index,
        Err(response) => return Ok(Err(response)),
    };
    if with_refs {
        let refs = match session.references(&index, 1, 2, &|_| Value::Null)? {
            Ok(refs) => refs,
            Err(response) => return Ok(Err(response)),
        };
        return Ok(obtain(session, &index, Some(&refs))?.map(|model| (index, model)));
    }
    if let Some(model) = super::cached_model(session.binary_id, index.index_id()) {
        return Ok(Ok((index, model)));
    }
    // A stored reference index is used when it is there.
    if super::persist::refs_state(session.root, session.binary_id) != "absent" {
        if let Some(model) = stored(session, &index, true) {
            return Ok(Ok((index, model)));
        }
        if let Ok(crate::quick_refs::Stored::Ready(refs)) =
            crate::quick_refs::load(session.root, session.binary_id, index.index_id())
        {
            return Ok(obtain(session, &index, Some(&refs))?.map(|model| (index, model)));
        }
    }
    Ok(obtain(session, &index, None)?.map(|model| (index, model)))
}

/// The model the store holds for these inputs, kept by this process.
fn stored(
    session: &Session<'_>,
    index: &FunctionIndex,
    with_refs: bool,
) -> Option<Arc<ClassModel>> {
    let model =
        super::persist::load_model(session.root, session.binary_id, index.index_id(), with_refs)
            .ok()??;
    let model = Arc::new(model);
    super::remember(
        session.binary_id,
        index.index_id(),
        with_refs,
        model.clone(),
    );
    Some(model)
}

/// The model built with `refs` (or without): this process's, the store's,
/// or built now and stored.
fn obtain(
    session: &Session<'_>,
    index: &Arc<FunctionIndex>,
    refs: Option<&crate::quick_refs::QuickRefs>,
) -> Result<std::result::Result<Arc<ClassModel>, Value>> {
    let with_refs = refs.is_some();
    if let Some(model) = super::cached_exact(session.binary_id, index.index_id(), with_refs) {
        return Ok(Ok(model));
    }
    if let Some(model) = stored(session, index, with_refs) {
        return Ok(Ok(model));
    }
    let image = match session.image()? {
        Ok((_, image)) => image.clone(),
        Err(message) => return Ok(Err(unsupported(session, message))),
    };
    let model = super::model_for(session.binary_id, &image, index, refs);
    // A store that cannot be written still gets its answer; the next
    // process builds the model again.
    let _ = super::persist::save_model(
        session.root,
        session.binary_id,
        index.index_id(),
        with_refs,
        &model,
    );
    Ok(Ok(model))
}

fn unsupported(session: &Session<'_>, message: &str) -> Value {
    json!({"status": "unsupported", "binary_id": session.binary_id, "message": message})
}

/// The name of the function at `address` as the image's tables spell it,
/// demangled when the decoder reads it.
pub fn function_label(index: &FunctionIndex, address: u64, macho: bool) -> Option<String> {
    let function = index.at_entry(address)?;
    let name = index.function_name(&function)?;
    if name.inferred_from.is_some() {
        return None;
    }
    let raw = if macho {
        name.name.strip_prefix('_').unwrap_or(name.name)
    } else {
        name.name
    };
    if raw.starts_with("_Z")
        && let Some(symbol) = demangle::itanium_symbol(raw)
    {
        return Some(symbol.text);
    }
    if raw.starts_with('?')
        && let Some(name) = crate::demangle_msvc::qualified_name(raw)
    {
        return Some(name);
    }
    Some(name.name.to_owned())
}

fn status_of(model: &ClassModel) -> &'static str {
    if model.partial() {
        "partial"
    } else {
        "complete"
    }
}

fn envelope(session: &Session<'_>, model: &ClassModel) -> Value {
    let mut out = json!({
        "status": status_of(model),
        "binary_id": session.binary_id,
        "abi": model.abi,
    });
    if model.partial() {
        out["partial_reasons"] = json!(model.partial_reasons);
    }
    if !model.stores_read {
        out["constructors"] = json!(
            "not read: the reference index is not built yet, so constructors, destructors \
             without symbols and tables without RTTI are not listed"
        );
    }
    out
}

fn base_rows(model: &ClassModel, class: usize, full: bool) -> Vec<Value> {
    model.classes[class]
        .bases
        .iter()
        .filter(|base| full || base.direct)
        .map(|base| {
            let mut row = json!({
                "name": base.name,
                "offset": base.offset,
                "virtual": base.virtual_base,
            });
            if !base.public {
                row["public"] = json!(false);
            }
            if full {
                row["direct"] = json!(base.direct);
                row["evidence"] = json!(hex(base.evidence));
                if base.class.is_none() {
                    row["defined_here"] = json!(false);
                }
            }
            row
        })
        .collect()
}

fn source_name(source: Source) -> &'static str {
    match source {
        Source::MsvcRtti => "msvc_rtti",
        Source::ItaniumRtti => "itanium_rtti",
        Source::Symbol => "symbol",
        Source::VtableStore => "vtable_store",
    }
}

/// `list_classes`: a page of classes (and of tables without RTTI).
pub fn list_classes(
    session: &Session<'_>,
    query: Option<&str>,
    offset: usize,
    limit: usize,
    detail: Detail,
) -> Result<Value> {
    ensure!(
        (1..=MAX_LIMIT).contains(&limit),
        "limit must be between 1 and {MAX_LIMIT}"
    );
    if let Some(query) = query {
        ensure!(query.len() <= 1024, "query must be at most 1024 bytes");
    }
    let (_, model) = match prepared(session, true)? {
        Ok(prepared) => prepared,
        Err(response) => return Ok(response),
    };
    let mut out = envelope(session, &model);
    if let Some(reason) = &model.unsupported {
        out["status"] = json!("unsupported");
        out["message"] = json!(reason);
        return Ok(out);
    }
    let full = detail == Detail::Full;
    let needle = query.map(str::to_lowercase);
    let matches = |text: &str| {
        needle
            .as_ref()
            .is_none_or(|n| text.to_lowercase().contains(n))
    };
    let mut order: Vec<usize> = (0..model.classes.len())
        .filter(|&class| {
            let class = &model.classes[class];
            matches(&class.name) || class.raw_name.as_deref().is_some_and(matches)
        })
        .collect();
    order.sort_by(|&a, &b| model.classes[a].name.cmp(&model.classes[b].name));
    let unowned: Vec<usize> = (0..model.vtables.len())
        .filter(|&table| model.vtables[table].class.is_none())
        .filter(|&table| matches(&format!("vtable_{:x}", model.vtables[table].address)))
        .collect();
    let total = order.len() + unowned.len();
    ensure!(offset <= total, "offset exceeds total {total}");
    let end = offset.saturating_add(limit).min(total);
    let mut rows = Vec::new();
    for position in offset..end {
        if let Some(&class) = order.get(position) {
            let entry = &model.classes[class];
            let slots: usize = entry
                .vtables
                .iter()
                .map(|&table| model.vtables[table].slots.len())
                .sum();
            let mut row = json!({
                "name": entry.name,
                "source": source_name(entry.source),
                "bases": base_rows(&model, class, false),
                "vtables": entry.vtables.len(),
                "slots": slots,
                "derived": entry.derived.len(),
            });
            if let Some(kind) = entry.kind {
                row["kind"] = json!(kind);
            }
            if !entry.demangled {
                row["demangled"] = json!(false);
            }
            if full {
                row["raw_name"] = json!(entry.raw_name);
                row["type_info"] = json!(entry.type_info.map(hex));
                row["constructors"] = json!(entry.constructors.len());
                row["destructors"] = json!(entry.destructors.len());
                row["methods"] = json!(entry.methods.len());
                row["vtable_list"] = json!(
                    entry
                        .vtables
                        .iter()
                        .take(MAX_LISTED)
                        .map(|&table| {
                            let table = &model.vtables[table];
                            json!({
                                "address": hex(table.address),
                                "offset": table.offset,
                                "slots": table.slots.len(),
                            })
                        })
                        .collect::<Vec<_>>()
                );
                row["derived_classes"] = json!(
                    entry
                        .derived
                        .iter()
                        .take(MAX_LISTED)
                        .map(|&d| model.classes[d].name.as_str())
                        .collect::<Vec<_>>()
                );
            }
            rows.push(row);
        } else {
            let table = &model.vtables[unowned[position - order.len()]];
            rows.push(json!({
                "name": format!("vtable_{:x}", table.address),
                "source": source_name(table.source),
                "inferred": true,
                "vtables": 1,
                "slots": table.slots.len(),
                "stored_by": table.stores.iter().take(8).map(|&f| hex(f)).collect::<Vec<_>>(),
            }));
        }
    }
    out["total"] = json!(total);
    out["classes_with_rtti"] = json!(model.classes.len());
    out["vtables"] = json!(model.vtables.len());
    out["offset"] = json!(offset);
    out["classes"] = json!(rows);
    out["next_offset"] = if end < total { json!(end) } else { Value::Null };
    if model.classes.is_empty() && model.vtables.is_empty() {
        out["note"] = json!(NO_RTTI);
    }
    if full {
        out["observed"] = json!(OBSERVED);
        out["inferred"] = json!(INFERRED);
        out["base_only_classes"] = json!(model.base_only);
    } else {
        out["inferred"] = json!("vtable ends, vtable_store tables, constructors without symbols");
    }
    Ok(out)
}

/// `read_class`: one class by name, type descriptor, typeinfo or vtable
/// address.
pub fn read_class(
    session: &Session<'_>,
    subject: &str,
    slot_offset: usize,
    slot_limit: usize,
    detail: Detail,
) -> Result<Value> {
    ensure!(
        !subject.is_empty() && subject.len() <= 1024,
        "class must be 1..=1024 bytes"
    );
    ensure!(
        (1..=MAX_SLOT_LIMIT).contains(&slot_limit),
        "slot_limit must be between 1 and {MAX_SLOT_LIMIT}"
    );
    let (index, model) = match prepared(session, true)? {
        Ok(prepared) => prepared,
        Err(response) => return Ok(response),
    };
    let mut out = envelope(session, &model);
    if let Some(reason) = &model.unsupported {
        out["status"] = json!("unsupported");
        out["message"] = json!(reason);
        return Ok(out);
    }
    let macho = model.format == "macho";
    let full = detail == Detail::Full;
    let address = subject
        .strip_prefix("0x")
        .and_then(|digits| u64::from_str_radix(digits, 16).ok());
    let class = model
        .class(subject)
        .or_else(|| {
            model
                .classes
                .iter()
                .position(|class| class.name.eq_ignore_ascii_case(subject))
        })
        .or_else(|| address.and_then(|address| model.class_at(address)));
    let table_only = class
        .is_none()
        .then(|| {
            let address = address.or_else(|| {
                subject
                    .strip_prefix("vtable_")
                    .and_then(|digits| u64::from_str_radix(digits, 16).ok())
            })?;
            let (_, &table) = model.by_address.range(..=address).next_back()?;
            let entry = &model.vtables[table];
            let word = model.pointer_bytes();
            (entry.class.is_none()
                && address < entry.address + word * entry.slots.len().max(1) as u64)
                .then_some(table)
        })
        .flatten();
    let label = |address: u64| function_label(&index, address, macho);
    let slot_rows = |table: usize| {
        let word = model.pointer_bytes();
        let entry = &model.vtables[table];
        let end = slot_offset
            .saturating_add(slot_limit)
            .min(entry.slots.len());
        let rows: Vec<Value> = entry
            .slots
            .iter()
            .enumerate()
            .skip(slot_offset)
            .take(end.saturating_sub(slot_offset))
            .map(|(slot, target)| {
                let mut row = json!({"index": slot, "offset": hex(word * slot as u64)});
                match target {
                    SlotTarget::Code(function) => {
                        row["target"] = json!(hex(*function));
                        match label(*function) {
                            Some(name) => {
                                if name == "_purecall" || name == "__cxa_pure_virtual" {
                                    row["pure"] = json!(true);
                                }
                                row["name"] = json!(name);
                                row["name_source"] = json!("symbol");
                            }
                            None => {
                                row["name"] = json!(model.slot_name(table, slot));
                                row["name_source"] = json!("inferred");
                            }
                        }
                    }
                    SlotTarget::Import(name) => {
                        row["import"] = json!(name);
                        if super::itanium::pure_routine(name) {
                            row["pure"] = json!(true);
                        }
                    }
                    SlotTarget::Null => {
                        row["null"] = json!(true);
                    }
                }
                row
            })
            .collect();
        let mut out = json!({
            "address": hex(entry.address),
            "offset": entry.offset,
            "source": source_name(entry.source),
            "slot_count": entry.slots.len(),
            "slots": rows,
            "next_slot_offset": if end < entry.slots.len() { json!(end) } else { Value::Null },
        });
        if full {
            out["header"] = json!(entry.header.map(hex));
            out["end"] = json!(entry.end);
            out["stored_by"] = json!(entry.stores.iter().map(|&f| hex(f)).collect::<Vec<_>>());
        }
        out
    };
    let functions = |list: &[(u64, Source)]| -> Vec<Value> {
        list.iter()
            .take(MAX_LISTED)
            .map(|&(address, source)| {
                let mut row = json!({"address": hex(address), "source": source_name(source)});
                if let Some(name) = label(address) {
                    row["name"] = json!(name);
                }
                if source.inferred() {
                    row["inferred"] = json!(true);
                }
                row
            })
            .collect()
    };
    if let Some(table) = table_only {
        out["class"] = json!({
            "name": format!("vtable_{:x}", model.vtables[table].address),
            "source": "vtable_store",
            "inferred": true,
            "note": "A table of code pointers whose address code stores; no RTTI names its class.",
            "vtables": [slot_rows(table)],
        });
        out["observed"] = json!(OBSERVED);
        out["inferred"] = json!(INFERRED);
        return Ok(out);
    }
    let Some(class) = class else {
        let needle = subject.to_lowercase();
        let similar: Vec<&str> = model
            .classes
            .iter()
            .filter(|class| class.name.to_lowercase().contains(&needle))
            .take(8)
            .map(|class| class.name.as_str())
            .collect();
        out["status"] = json!("not_found");
        out["message"] = json!(format!(
            "No class named {subject}. Use list_classes with a query to search; a class is \
             named as list_classes prints it, by its raw name, or by the address of its type \
             descriptor, typeinfo or one of its vtables."
        ));
        if !similar.is_empty() {
            out["similar"] = json!(similar);
        }
        return Ok(out);
    };
    let entry = &model.classes[class];
    let mut row = json!({
        "name": entry.name,
        "source": source_name(entry.source),
        "bases": base_rows(&model, class, true),
        "derived": entry.derived.iter().take(MAX_LISTED).map(|&d| model.classes[d].name.as_str()).collect::<Vec<_>>(),
        "vtables": entry.vtables.iter().map(|&table| slot_rows(table)).collect::<Vec<_>>(),
        "constructors": functions(&entry.constructors),
        "destructors": functions(&entry.destructors),
        "methods": entry.methods.iter().take(MAX_LISTED).map(|(address, name)| json!({"address": hex(*address), "name": name, "source": "symbol"})).collect::<Vec<_>>(),
    });
    if let Some(kind) = entry.kind {
        row["kind"] = json!(kind);
    }
    if entry.bases_partial {
        row["bases_partial"] = json!(true);
    }
    if entry.derived.len() > MAX_LISTED || entry.methods.len() > MAX_LISTED {
        row["lists_cut_at"] = json!(MAX_LISTED);
    }
    row["raw_name"] = json!(entry.raw_name);
    if !entry.demangled {
        row["demangled"] = json!(false);
    }
    row["evidence"] = json!({
        "type_info": entry.type_info.map(hex),
        "hierarchy": entry.hierarchy.map(hex),
    });
    out["class"] = row;
    out["observed"] = json!(OBSERVED);
    out["inferred"] = json!(INFERRED);
    Ok(out)
}
