//! Virtual call resolution in one function.
//!
//! The decompiler's SSA values of the function are read (the same pipeline
//! the data-flow tools run, in memory; nothing is stored). An indirect call
//! is a virtual call when its target is `load(load(obj + o) + k)`: the
//! object's vtable pointer at subobject offset `o`, slot `k / 8`. Frame
//! slots are followed from a load to the store that wrote them (unoptimised
//! code keeps `this` on the stack), assuming, as the data-flow tools do,
//! that a frame slot whose address is never taken is written only by the
//! function itself.
//!
//! The object's class comes from, in order:
//! 1. `vtable_store`: a store of a known vtable address point reaches the
//!    vtable-pointer load, for example after an inlined constructor.
//! 2. `constructor`: the vtable-pointer load reads memory from a known
//!    constructor called with the object as its first argument.
//! 3. `this_of_method`: the object is the first parameter of a function that
//!    a class's vtable holds or whose symbol names it a member: a static
//!    type.
//! 4. `parameter_type`: the object is a parameter whose type the function's
//!    mangled name states (`use(Animal const*)`): a static type.
//! 5. `applied_type`: a parameter type applied through the annotation layer
//!    (`type.function_signature` entries, read by their C spelling): a static
//!    type.
//!
//! Everything here is inferred and says so.

use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Result, bail};

use super::{ClassModel, SlotTarget};
use crate::decompile::{
    callees,
    calls::{self, CalleeSource},
    condense_alias::Aliasing,
    hir::{self, Op, Target, ValueId, VarId},
    pipeline::{self, SsaDocument},
};
use crate::function_index::FunctionIndex;
use crate::ir::BinaryOp;
use crate::lookup::{self, OpenedImage, QuickOutcome};
use crate::onecall::Session;
use crate::ssa::Variable;

/// Virtual call sites read per function.
pub const MAX_SITES: usize = 4096;
/// Overriders listed per call.
pub const MAX_OVERRIDERS: usize = 16;
const MAX_GRAPH_INSTRUCTIONS: usize = 65_536;
const MAX_GRAPH_BLOCKS: usize = 4_096;
const MAX_FOLLOW: usize = 16;
const MAX_STORE_WALK: usize = 256;
const MAX_CACHED: usize = 64;

/// How the object's class was found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Basis {
    VtableStore { at: u64 },
    Constructor { call: u64, function: u64 },
    ThisOfMethod,
    ParameterType { index: u32, spelled: String },
    AppliedType { index: u32, spelled: String },
}

impl VirtualCall {
    /// `Class::slot_N` for the call's slot.
    pub fn slot_name(&self, model: &ClassModel) -> String {
        match (self.table, self.class) {
            (Some(table), _) => model.slot_name(table, self.slot),
            (None, Some(class)) => format!("{}::slot_{}", model.classes[class].name, self.slot),
            (None, None) => format!("slot_{}", self.slot),
        }
    }
}

impl Basis {
    pub fn name(&self) -> &'static str {
        match self {
            Basis::VtableStore { .. } => "vtable_store",
            Basis::Constructor { .. } => "constructor",
            Basis::ThisOfMethod => "this_of_method",
            Basis::ParameterType { .. } => "parameter_type",
            Basis::AppliedType { .. } => "applied_type",
        }
    }

    /// The basis gives the object's dynamic class, not only a static type.
    pub fn dynamic(&self) -> bool {
        matches!(self, Basis::VtableStore { .. } | Basis::Constructor { .. })
    }
}

/// One resolved virtual call.
#[derive(Debug, Clone)]
pub struct VirtualCall {
    /// The call instruction.
    pub site: u64,
    /// The object's class; `None` for a table without RTTI.
    pub class: Option<usize>,
    /// The table read; `None` when the class has no table at that
    /// subobject offset in this image (only derived classes' tables exist).
    pub table: Option<usize>,
    pub slot: usize,
    /// Subobject offset of the vtable pointer used.
    pub offset: i64,
    pub target: Option<SlotTarget>,
    pub basis: Basis,
    /// Other functions the slot holds in classes derived from a static type.
    pub overriders: Vec<(usize, u64)>,
}

/// The virtual calls of one function.
#[derive(Debug, Clone, Default)]
pub struct Resolution {
    pub entry: u64,
    pub calls: Vec<VirtualCall>,
    /// Indirect calls of the vtable shape whose class is not known.
    pub unresolved: Vec<(u64, usize)>,
    /// Indirect calls seen.
    pub indirect: usize,
    pub truncated: bool,
}

type CacheKey = (String, String, u64, BTreeMap<u32, String>);

fn cache() -> &'static Mutex<Vec<(CacheKey, Arc<Resolution>)>> {
    static CACHE: OnceLock<Mutex<Vec<(CacheKey, Arc<Resolution>)>>> = OnceLock::new();
    CACHE.get_or_init(Default::default)
}

/// Resolve the virtual calls of the function at `entry`. `Ok(Err(reason))`
/// when the function cannot be analysed.
pub fn resolve(
    session: &Session<'_>,
    index: &FunctionIndex,
    model: &ClassModel,
    entry: u64,
) -> Result<std::result::Result<Arc<Resolution>, String>> {
    // Types applied to the parameters are an input: a later apply_type
    // gives another resolution.
    let applied = applied_parameter_types(session, entry);
    let key = (
        session.binary_id.to_owned(),
        index.index_id().to_owned(),
        entry,
        applied.clone(),
    );
    if let Some((_, hit)) = cache()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .iter()
        .find(|(known, _)| *known == key)
    {
        return Ok(Ok(hit.clone()));
    }
    let function = match ssa_of(session, entry)? {
        Ok(function) => function,
        Err(reason) => return Ok(Err(reason)),
    };
    let symbol = own_symbol(index, entry, model.format == "macho");
    let (function, convention, callees) = function;
    let resolution = Arc::new(Walk::new(&function, convention, model).resolve(
        entry,
        symbol.as_ref(),
        &applied,
        &*callees,
    ));
    let mut cache = cache().lock().unwrap_or_else(|error| error.into_inner());
    if cache.len() >= MAX_CACHED {
        cache.remove(0);
    }
    cache.push((key, resolution.clone()));
    Ok(Ok(resolution))
}

/// The SSA function and its calling convention's stack pointer and
/// argument registers.
fn ssa_of(
    session: &Session<'_>,
    entry: u64,
) -> Result<
    std::result::Result<
        (
            hir::Function,
            Option<crate::ir::CallConvention>,
            Arc<callees::CalleeNames>,
        ),
        String,
    >,
> {
    let outcome = lookup::decompile_at(session.root, session.binary_id, entry, 1, || match session
        .image(
    )? {
        Ok((snapshot, _)) => {
            let snapshot = snapshot.clone();
            lookup::open_image(&snapshot, |path| {
                crate::native_view::ImageSource::resolve_in_store(session.root, path)
            })
        }
        Err(message) => Ok(OpenedImage::Unsupported(message.clone())),
    });
    let quick = match outcome {
        Ok(QuickOutcome::Decompiled(quick)) => *quick,
        Ok(QuickOutcome::Unsupported { message, .. }) => return Ok(Err(message)),
        Err(error) => return Ok(Err(format!("{error:#}"))),
    };
    let graph = match crate::store::load_function_graph(
        session.root,
        session.binary_id,
        quick.address,
        Some(&quick.graph.artifact_id),
        MAX_GRAPH_INSTRUCTIONS,
        MAX_GRAPH_BLOCKS,
    ) {
        Ok((graph, _)) => graph,
        Err(error) => return Ok(Err(format!("{error:#}"))),
    };
    let image = match session.image()? {
        Ok((_, image)) => Some(image.clone()),
        Err(_) => None,
    };
    let names = callees::for_binary(session.root, session.binary_id, image.as_deref());
    let context = pipeline::Context::current();
    let output = pipeline::run_owned_with(graph, &context, names.as_ref());
    if context.is_cancelled() {
        bail!("the analysis was cancelled before it finished");
    }
    let convention = calls::function_convention(&output.ir, output.side.as_ref());
    match output.ssa {
        SsaDocument::Pruned(ssa) => Ok(Ok((ssa.function, convention, names))),
        SsaDocument::Legacy(_) => Ok(Err(
            "the decompiler has no SSA value graph for this function".to_owned(),
        )),
    }
}

/// The function's own symbol, decoded.
fn own_symbol(
    index: &FunctionIndex,
    entry: u64,
    macho: bool,
) -> Option<super::demangle::ItaniumSymbol> {
    let function = index.at_entry(entry)?;
    let name = index.function_name(&function)?;
    let raw = if macho {
        name.name.strip_prefix('_').unwrap_or(name.name)
    } else {
        name.name
    };
    raw.starts_with("_Z")
        .then(|| super::demangle::itanium_symbol(raw))
        .flatten()
}

/// Parameter types applied to the function through the annotation layer,
/// by parameter number (1-based), as their C spelling.
pub(crate) fn applied_parameter_types(session: &Session<'_>, entry: u64) -> BTreeMap<u32, String> {
    let mut out = BTreeMap::new();
    let Ok(set) = crate::annotations::load(session.root, session.binary_id) else {
        return out;
    };
    let Some(signature) = set.get(
        "type.function_signature",
        &crate::annotations::address_key(entry),
    ) else {
        return out;
    };
    if let Some(params) = signature.value["params"].as_array() {
        for (position, param) in params.iter().take(32).enumerate() {
            let spelled = param["type"]["c"]
                .as_str()
                .or_else(|| param["c"].as_str())
                .or_else(|| param["type"].as_str());
            if let Some(spelled) = spelled {
                out.insert(position as u32 + 1, spelled.chars().take(256).collect());
            }
        }
    }
    out
}

/// The class a pointer or reference type spelling names: `Animal const*`,
/// `struct Animal *const`, `const ns::Foo &`.
pub fn pointee_class(spelled: &str, model: &ClassModel) -> Option<usize> {
    let text = spelled.trim();
    let object = if let Some((object, qualifiers)) = text.rsplit_once('*')
        && qualifiers
            .split_whitespace()
            .all(|word| matches!(word, "const" | "volatile" | "restrict"))
    {
        object
    } else {
        text.strip_suffix("&&").or_else(|| text.strip_suffix('&'))?
    };
    let mut words = object
        .split_whitespace()
        .filter(|word| !matches!(*word, "const" | "volatile" | "struct" | "class" | "union"));
    let name = words.next()?;
    if name.ends_with(['*', '&']) || words.next().is_some() {
        return None;
    }
    model.class(name)
}

/// A value as a root and a constant offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Root {
    Sp,
    Value(ValueId),
}

struct VptrLoad {
    root: Root,
    offset: i64,
    slot: usize,
    value: ValueId,
    mem: hir::MemId,
}

struct Walk<'a> {
    f: &'a hir::Function,
    model: &'a ClassModel,
    convention: Option<crate::ir::CallConvention>,
    aliasing: OnceCell<Aliasing>,
    sp: Option<VarId>,
    args: Vec<Option<VarId>>,
    /// x86-64 rax when it is not an argument register (CFG dispatch).
    rax: Option<VarId>,
}

fn register(function: &hir::Function, root: &str) -> Option<VarId> {
    function
        .vars
        .iter()
        .position(|var| matches!(&var.variable, Variable::Register { root: name } if name == root))
        .map(|index| index as VarId)
}

impl<'a> Walk<'a> {
    fn new(
        f: &'a hir::Function,
        convention: Option<crate::ir::CallConvention>,
        model: &'a ClassModel,
    ) -> Self {
        let sp = convention
            .and_then(calls::stack_pointer)
            .and_then(|root| register(f, root));
        let args: Vec<Option<VarId>> = convention
            .map(calls::argument_registers)
            .unwrap_or_default()
            .iter()
            .map(|root| register(f, root))
            .collect();
        let rax = (!args
            .iter()
            .flatten()
            .any(|&var| Some(var) == register(f, "rax")))
        .then(|| register(f, "rax"))
        .flatten();
        Self {
            f,
            model,
            convention,
            aliasing: OnceCell::new(),
            sp,
            args,
            rax,
        }
    }

    fn op(&self, id: ValueId) -> Option<&'a Op> {
        self.f.values.get(id as usize).map(|value| &value.op)
    }

    fn bits(&self, id: ValueId) -> u16 {
        self.f.values.get(id as usize).map_or(0, |value| value.bits)
    }

    fn aliasing(&self) -> &Aliasing {
        self.aliasing
            .get_or_init(|| Aliasing::new(self.f, self.convention))
    }

    /// The first instruction a value was computed by.
    fn insn(&self, id: ValueId) -> Option<u32> {
        let value = self.f.values.get(id as usize)?;
        self.f.origins.members(value.origin).first().copied()
    }

    fn address(&self, id: ValueId) -> Option<u64> {
        self.f
            .insns
            .get(self.insn(id)? as usize)
            .map(|insn| insn.address)
    }

    fn constant(&self, id: ValueId, depth: u32) -> Option<u64> {
        let value = self.f.values.get(id as usize)?;
        match &value.op {
            Op::Const(constant) => Some(constant.get() as u64),
            _ if depth == 0 => None,
            Op::Bin(BinaryOp::Add, a, b) => Some(
                self.constant(*a, depth - 1)?
                    .wrapping_add(self.constant(*b, depth - 1)?),
            ),
            Op::Ext { signed: false, v } | Op::Extract { lo: 0, v } => self.constant(*v, depth - 1),
            _ => None,
        }
    }

    fn signed(&self, constant: u64, id: ValueId) -> i64 {
        match self.bits(id) {
            32 => i64::from(constant as u32 as i32),
            16 => i64::from(constant as u16 as i16),
            8 => i64::from(constant as u8 as i8),
            _ => constant as i64,
        }
    }

    /// `id` as a root and an offset, through additions of constants.
    fn parts(&self, mut id: ValueId) -> (Root, i64) {
        let mut offset = 0i64;
        for _ in 0..32 {
            match self.op(id) {
                Some(Op::LiveIn(var)) if Some(*var) == self.sp => return (Root::Sp, offset),
                Some(Op::Bin(BinaryOp::Add, a, b)) => {
                    if let Some(c) = self.constant(*b, 4) {
                        offset = offset.wrapping_add(self.signed(c, *b));
                        id = *a;
                    } else if let Some(c) = self.constant(*a, 4) {
                        offset = offset.wrapping_add(self.signed(c, *a));
                        id = *b;
                    } else {
                        break;
                    }
                }
                Some(Op::Bin(BinaryOp::Subtract, a, b)) => {
                    let Some(c) = self.constant(*b, 4) else {
                        break;
                    };
                    offset = offset.wrapping_sub(self.signed(c, *b));
                    id = *a;
                }
                Some(Op::Ext { v, .. } | Op::Extract { lo: 0, v }) if self.bits(*v) >= 32 => {
                    id = *v;
                }
                _ => break,
            }
        }
        (Root::Value(id), offset)
    }

    /// The value a frame slot load reads, following stores back.
    fn frame_value(&self, load: ValueId, mut mem: ValueId, offset: i64) -> Option<ValueId> {
        for _ in 0..MAX_STORE_WALK {
            match self.op(mem)? {
                Op::Store { mem_in, addr, v } => {
                    let (root, at) = self.parts(*addr);
                    if root == Root::Sp && at == offset && self.bits(*v) == self.bits(load) {
                        return Some(*v);
                    }
                    if !self.aliasing().store_misses_load(self.f, mem, load) {
                        return None;
                    }
                    mem = *mem_in;
                }
                Op::CallResult {
                    call,
                    loc: hir::RetLoc::Memory(_),
                } if self.aliasing().private_stack_access(self.f, load) => {
                    let Op::Call(site) = self.op(*call)? else {
                        return None;
                    };
                    mem = site.mem;
                }
                _ => return None,
            }
        }
        None
    }

    /// Follow loads of frame slots to the values stored there.
    fn follow(&self, mut id: ValueId) -> ValueId {
        for _ in 0..MAX_FOLLOW {
            match self.op(id) {
                Some(Op::Load { mem, addr }) => {
                    let (root, offset) = self.parts(*addr);
                    if root != Root::Sp {
                        break;
                    }
                    match self.frame_value(id, *mem, offset) {
                        Some(stored) => id = stored,
                        None => break,
                    }
                }
                Some(Op::Ext { v, .. } | Op::Extract { lo: 0, v }) if self.bits(*v) >= 32 => {
                    id = *v
                }
                Some(Op::Result { of, index }) => match self.authenticated(*of, *index) {
                    Some(pointer) => id = pointer,
                    None => break,
                },
                _ => break,
            }
        }
        id
    }

    /// The pointer operand of an AArch64 pointer authentication (`autda`,
    /// `autdza`, `xpacd`) whose result `index` is its destination register:
    /// authenticating a vtable pointer does not change what it points to.
    fn authenticated(&self, of: ValueId, index: u8) -> Option<ValueId> {
        let Op::Intrinsic { name, args } = self.op(of)? else {
            return None;
        };
        let hir::IntrinsicDef::Effect {
            effect,
            reads,
            writes,
            ..
        } = self.f.intrinsics.get(*name as usize)?
        else {
            return None;
        };
        let crate::ir::Effect::Aarch64PointerAuth {
            pointer: crate::ir::Value::Read { location },
            destination: Some(destination),
            ..
        } = effect.as_ref()
        else {
            return None;
        };
        let crate::ir::Location::Register { slice } = location.as_ref() else {
            return None;
        };
        let root = |var: VarId| match &self.f.vars.get(var as usize)?.variable {
            Variable::Register { root } => Some(root.as_str()),
            _ => None,
        };
        let written = *writes.get(usize::from(index))?;
        let written = root(written)?;
        if &*destination.root != written {
            return None;
        }
        let position = reads
            .iter()
            .position(|&var| root(var).is_some_and(|name| &*slice.root == name))?;
        args.get(position).copied()
    }

    /// A value's root object and offset, through frame slots.
    fn object(&self, id: ValueId) -> (Root, i64) {
        let (root, offset) = self.parts(self.follow(id));
        match root {
            Root::Value(base) => {
                let followed = self.follow(base);
                if followed != base {
                    let (inner, more) = self.parts(followed);
                    return (inner, offset.wrapping_add(more));
                }
                (root, offset)
            }
            Root::Sp => (root, offset),
        }
    }

    fn param_of(&self, root: Root) -> Option<u32> {
        let Root::Value(id) = root else {
            return None;
        };
        match self.op(id)? {
            Op::LiveIn(var) => self
                .args
                .iter()
                .position(|known| *known == Some(*var))
                .map(|position| position as u32 + 1),
            _ => None,
        }
    }

    /// The receiver, slot and memory of a call target `load(load(obj + o) + k)`.
    fn vtable_shape(&self, target: ValueId) -> Option<VptrLoad> {
        let target = self.follow(target);
        let Op::Load { addr, .. } = self.op(target)? else {
            return None;
        };
        let (Root::Value(table), slot) = self.parts(self.follow(*addr)) else {
            return None;
        };
        let table = self.follow(table);
        let Op::Load { addr, mem } = self.op(table)? else {
            return None;
        };
        let word = self.model.pointer_bytes() as i64;
        if self.bits(table) != (word * 8) as u16
            || slot < 0
            || slot % word != 0
            || slot >= word * super::MAX_SLOTS as i64
        {
            return None;
        }
        let (root, offset) = self.object(*addr);
        Some(VptrLoad {
            root,
            offset,
            slot: (slot / word) as usize,
            value: table,
            mem: *mem,
        })
    }

    /// Every memory path must reach the same write or constructor. A write
    /// with an unknown address or value can clobber the vptr, and an unknown
    /// call can clobber it as well.
    fn reaching_table(
        &self,
        load: &VptrLoad,
        mut mem: hir::MemId,
        ctors: &HashMap<u64, Option<usize>>,
        budget: &mut usize,
        depth: usize,
    ) -> Option<(usize, Basis)> {
        loop {
            *budget = budget.checked_sub(1)?;
            match self.op(mem)? {
                Op::Store { mem_in, addr, v } => {
                    let (root, offset) = self.object(*addr);
                    if root == load.root && offset == load.offset && self.bits(*v) == 64 {
                        let table = *self.model.by_address.get(&self.constant(*v, 4)?)?;
                        return Some((
                            table,
                            Basis::VtableStore {
                                at: self.address(mem)?,
                            },
                        ));
                    }
                    if !self.aliasing().store_misses_load(self.f, mem, load.value) {
                        return None;
                    }
                    mem = *mem_in;
                }
                Op::Phi { inputs, .. } => {
                    let depth = depth.checked_sub(1)?;
                    let ((_, first), rest) = inputs.split_first()?;
                    let evidence = self.reaching_table(load, *first, ctors, budget, depth)?;
                    return rest
                        .iter()
                        .all(|(_, input)| {
                            self.reaching_table(load, *input, ctors, budget, depth)
                                .as_ref()
                                == Some(&evidence)
                        })
                        .then_some(evidence);
                }
                Op::CallResult {
                    call,
                    loc: hir::RetLoc::Memory(_),
                } => {
                    return self.constructor_table(load, *call, ctors);
                }
                _ => return None,
            }
        }
    }

    fn constructor_table(
        &self,
        load: &VptrLoad,
        call: ValueId,
        ctors: &HashMap<u64, Option<usize>>,
    ) -> Option<(usize, Basis)> {
        let Op::Call(site) = self.op(call)? else {
            return None;
        };
        let Target::Direct { address } = site.target else {
            return None;
        };
        let class = (*ctors.get(&address)?)?;
        let first = self.args.first().copied().flatten()?;
        let arg = site
            .args
            .iter()
            .find(|arg| arg.loc == hir::ArgLoc::Register(first))?;
        let (root, offset) = self.object(arg.value);
        if root != load.root {
            return None;
        }
        let subobject = load.offset.checked_sub(offset)?;
        let mut tables = self.model.classes[class]
            .vtables
            .iter()
            .copied()
            .filter(|&table| self.model.vtables[table].offset == subobject);
        let table = tables.next()?;
        if tables.next().is_some() {
            return None;
        }
        Some((
            table,
            Basis::Constructor {
                call: self.address(call)?,
                function: address,
            },
        ))
    }

    fn resolve(
        &self,
        entry: u64,
        symbol: Option<&super::demangle::ItaniumSymbol>,
        applied: &BTreeMap<u32, String>,
        callees: &dyn CalleeSource,
    ) -> Resolution {
        let mut out = Resolution {
            entry,
            ..Default::default()
        };
        let mut ctors = HashMap::new();
        for (class, entry) in self.model.classes.iter().enumerate() {
            for &(function, _) in &entry.constructors {
                ctors
                    .entry(function)
                    .and_modify(|known| {
                        if *known != Some(class) {
                            *known = None;
                        }
                    })
                    .or_insert(Some(class));
            }
        }
        let mut sites = Vec::new();
        for (id, value) in self.f.values.iter().enumerate() {
            let id = id as ValueId;
            let Op::Call(site) = &value.op else {
                continue;
            };
            // A Control Flow Guard dispatch (`call [__guard_dispatch_icall_fptr]`)
            // takes the real target in rax.
            let target = self.guard_target(site, callees).or(match site.target {
                Target::Indirect { value } => Some(value),
                Target::Direct { .. } => None,
            });
            if let (Some(at), Some(target)) = (self.address(id), target) {
                sites.push((at, target));
            }
        }
        // Indirect tail calls and jumps out of the function.
        for block in &self.f.blocks {
            let target = match &block.term {
                hir::Terminator::TailCall { site, .. } => match site.target {
                    Target::Indirect { value } => value,
                    Target::Direct { .. } => continue,
                },
                hir::Terminator::IndirectJump {
                    target, targets, ..
                } if targets.is_empty() => *target,
                _ => continue,
            };
            let Some(last) = (block.first_insn + block.insn_count).checked_sub(1) else {
                continue;
            };
            if let Some(insn) = self.f.insns.get(last as usize) {
                sites.push((insn.address, target));
            }
        }
        out.indirect = sites.len();
        // `this` of a method: the classes whose tables hold this function,
        // or whose member the symbol names.
        let method_class = self.method_class(entry, symbol);
        let mut seen = HashSet::new();
        for (site, target) in sites {
            if out.calls.len() + out.unresolved.len() >= MAX_SITES {
                out.truncated = true;
                break;
            }
            if !seen.insert(site) {
                continue;
            }
            let Some(load) = self.vtable_shape(target) else {
                continue;
            };
            let VptrLoad {
                root,
                offset,
                slot,
                mem,
                ..
            } = load;
            // 1 and 2. A store or constructor that wrote the loaded vptr.
            let mut budget = MAX_STORE_WALK;
            if let Some((table, basis)) =
                self.reaching_table(&load, mem, &ctors, &mut budget, MAX_FOLLOW)
            {
                let entry_table = &self.model.vtables[table];
                out.calls.push(VirtualCall {
                    site,
                    class: entry_table.class,
                    table: Some(table),
                    slot,
                    offset: entry_table.class.map_or(offset, |_| entry_table.offset),
                    target: entry_table.slots.get(slot).cloned(),
                    basis,
                    overriders: Vec::new(),
                });
                continue;
            }
            let param = self.param_of(root);
            // 3. `this` of a method.
            let mut found = None;
            if param == Some(1)
                && let Some((class, this_offset)) = method_class
            {
                found = Some((class, this_offset + offset, Basis::ThisOfMethod));
            }
            // 3b. `this` of a function that only a table without RTTI holds:
            // the call reads that same table.
            if found.is_none()
                && param == Some(1)
                && offset == 0
                && method_class.is_none()
                && let Some(table) = self.anonymous_table(entry)
            {
                out.calls.push(VirtualCall {
                    site,
                    class: None,
                    table: Some(table),
                    slot,
                    offset,
                    target: self.model.vtables[table].slots.get(slot).cloned(),
                    basis: Basis::ThisOfMethod,
                    overriders: Vec::new(),
                });
                continue;
            }
            // 4. The parameter's type in the mangled name.
            if found.is_none()
                && let (Some(index), Some(symbol)) = (param, symbol)
            {
                let member = symbol
                    .scope
                    .as_deref()
                    .is_some_and(|scope| self.model.class(scope).is_some());
                let position = if member {
                    index.checked_sub(2)
                } else {
                    index.checked_sub(1)
                };
                if let Some(spelled) = position.and_then(|p| symbol.params.get(p as usize))
                    && let Some(class) = pointee_class(spelled, self.model)
                {
                    found = Some((
                        class,
                        offset,
                        Basis::ParameterType {
                            index,
                            spelled: spelled.clone(),
                        },
                    ));
                }
            }
            // 5. A type applied to the parameter.
            if found.is_none()
                && let Some(index) = param
                && let Some(spelled) = applied.get(&index)
                && let Some(class) = pointee_class(spelled, self.model)
            {
                found = Some((
                    class,
                    offset,
                    Basis::AppliedType {
                        index,
                        spelled: spelled.clone(),
                    },
                ));
            }
            let Some((class, subobject, basis)) = found else {
                out.unresolved.push((site, slot));
                continue;
            };
            let table = self.model.classes[class]
                .vtables
                .iter()
                .copied()
                .find(|&table| self.model.vtables[table].offset == subobject);
            let target = table.and_then(|table| self.model.vtables[table].slots.get(slot).cloned());
            if table.is_none() && subobject != 0 {
                out.unresolved.push((site, slot));
                continue;
            }
            let overriders = self.overriders(class, subobject, slot, target.as_ref());
            if table.is_none() && overriders.is_empty() {
                out.unresolved.push((site, slot));
                continue;
            }
            out.calls.push(VirtualCall {
                site,
                class: Some(class),
                table,
                slot,
                offset: subobject,
                target,
                basis,
                overriders,
            });
        }
        out
    }

    /// Functions other classes derived from `class` put in the same slot.
    fn overriders(
        &self,
        class: usize,
        offset: i64,
        slot: usize,
        base: Option<&SlotTarget>,
    ) -> Vec<(usize, u64)> {
        let mut out = Vec::new();
        let mut seen = BTreeSet::new();
        if let Some(SlotTarget::Code(function)) = base {
            seen.insert(*function);
        }
        // Only the primary path (offset 0 in derived classes too) is
        // followed: other subobject offsets depend on the derived layout.
        if offset != 0 {
            return out;
        }
        for derived in self.model.descendants(class, 256) {
            if let Some(table) = self.model.vtable_of(derived, 0)
                && let Some(SlotTarget::Code(function)) = table.slots.get(slot)
                && seen.insert(*function)
            {
                out.push((derived, *function));
                if out.len() == MAX_OVERRIDERS {
                    break;
                }
            }
        }
        out
    }

    /// The target a verified CFG dispatch call carries in rax.
    fn guard_target(&self, site: &hir::CallSite, callees: &dyn CalleeSource) -> Option<ValueId> {
        let rax = self.rax?;
        let value = site.args.iter().find_map(|arg| {
            let hir::ArgLoc::Register(var) = arg.loc;
            (var == rax).then_some(arg.value)
        })?;
        self.vtable_shape(value)?;
        let name = match site.target {
            Target::Direct { address } => callees.name(address),
            Target::Indirect { value } => {
                let Op::Load { addr, .. } = self.op(value)? else {
                    return None;
                };
                callees.slot_name(self.constant(*addr, 4)?)
            }
        };
        (name.as_deref() == Some("_guard_dispatch_icall")).then_some(value)
    }

    /// The one table without RTTI that holds `entry` (and no table with
    /// RTTI does).
    fn anonymous_table(&self, entry: u64) -> Option<usize> {
        let held = self.model.slot_functions.get(&entry)?;
        let mut tables = held.iter().map(|&(table, _)| table);
        let first = tables.next()?;
        (self.model.vtables[first].class.is_none() && tables.all(|table| table == first))
            .then_some(first)
    }

    /// The class a method's `this` points into, and the subobject offset it
    /// points at: from the vtables that hold the function (the defining
    /// class is the one every other holder derives from), else from its
    /// symbol's scope.
    fn method_class(
        &self,
        entry: u64,
        symbol: Option<&super::demangle::ItaniumSymbol>,
    ) -> Option<(usize, i64)> {
        if let Some(symbol) = symbol
            && symbol.structor.is_none()
            && let Some(scope) = &symbol.scope
            && let Some(class) = self.model.class(scope)
        {
            return Some((class, 0));
        }
        let held = self.model.slot_functions.get(&entry)?;
        let holders: Vec<(usize, i64)> = held
            .iter()
            .filter_map(|&(table, _)| {
                let table = &self.model.vtables[table];
                Some((table.class?, table.offset))
            })
            .collect();
        let classes: BTreeSet<usize> = holders.iter().map(|(class, _)| *class).collect();
        let defining = classes.iter().copied().find(|&candidate| {
            classes.iter().all(|&other| {
                other == candidate || self.model.descendants(candidate, 4096).contains(&other)
            })
        })?;
        holders.into_iter().find(|(class, _)| *class == defining)
    }
}
