//! Types inferred from use (semantic profiles with
//! `PassSet::INFERRED_TYPES`, the twin at id offset 0x2000000 over the
//! readable-text layer; docs/pseudocode-semantics.md "Inferred types").
//!
//! The analysis half of the layer: which variables and parameters the text
//! can declare narrower than their width, as `bool`, or as a pointer,
//! without changing a value. The printing half is `emit_text_inferred.rs`.
//!
//! - **Narrow integers.** A variable (or parameter) whose every printed read
//!   is a cut to its low N bits or fewer (N of 8, 16 or 32, below its
//!   width) is declared `uintN_t`. C converts what is assigned to it modulo
//!   2^N, which keeps exactly the bits the reads take; a read of N bits is
//!   then the variable itself.
//! - **Booleans.** A variable every assignment of which is 0 or 1 (a
//!   comparison, a one-bit value, a constant 0 or 1, an unsigned extension
//!   or cut of one of those, a join of them), and which is read only by
//!   comparisons, cuts, unsigned extensions, stores and returns, is declared
//!   `bool`. C converts 0 and 1 to `bool` and back unchanged.
//! - **Signed 32-bit variables.** A 32-bit variable whose 32-bit reads are
//!   signed comparisons and sign extensions (at least one), equalities with
//!   a constant, 32-bit stores and cuts is declared `int32_t`; those reads
//!   take the same 32 bits without an `(int32_t)` cast.
//! - **Pointers.** A 64-bit variable or header parameter joined and
//!   stepped with others into a group is declared `uintN_t *` for the N
//!   that saves the most casts, when that is more than it costs: an access
//!   of N bits at the pointer or a step of whole elements saves its cast
//!   (`*p`, `p[k]`); a step of whole elements is printed in elements (C
//!   scales it by the element's size, so every address is the same byte
//!   address); a read as an integer costs a cast (`(uint64_t)p`), as does
//!   an access at a step that is no whole number of elements and an
//!   assignment that is not a load of the pointer (`*(uintN_t **)address`),
//!   a step or join of the group, or 0. A call argument and an equality
//!   with 0 take the pointer as it is.
//!
//! - **Frame slots and globals** (`Pass::named_memory`): a frame slot
//!   accessed at one offset and width, stored before every load, in a frame
//!   whose addresses are only accessed, stepped or let go of as whole
//!   objects, is `local_<offset>`; a constant address no symbol names,
//!   accessed at one width, is `extern uintN_t g_<address>`.
//!
//! Every type the layer gives is inferred; the reply's `library_types`
//! metadata lists each with its evidence (`inferred_from_use`). A variable
//! that a library type already types keeps its type.

use std::collections::HashMap;

use super::id_hash::{IdMap, IdSet};

use super::calls::CallTable;
use super::emit::{self, Node, Tree, VarIx};
use super::hir::{Class, Function, Op, Pred, Target, Terminator, ValueId, VarId};
use crate::ir::BinaryOp;
pub use argument_slots::{ArgumentInputs, ArgumentSlot};
pub use frame::{FrameInputs, Named, Place};
pub use propagated::{
    CODE_POINTER_TYPE, PropagateInputs, STRING_TYPE, function_designator, is_string_constant,
    string_choice,
};
pub use rules::bare_data_address;
pub use structs::{StructDef, StructField};

/// A declaration the layer infers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decl {
    /// `uintN_t`, narrower than the value.
    Uint(u16),
    /// `bool`, for a value that is only ever 0 or 1.
    Bool,
    /// `uintN_t *`: a pointer with element width inferred from accesses
    /// or, for bytes, from argument flow across calls.
    Pointer(u16),
    /// A parameter used as a field base or passed as a pointer across a
    /// call. The pointed-to type is unknown.
    VoidPointer,
    /// A byte-string cursor or output parameter on SysV x86-64.
    StringSlot,
    /// `int32_t`: a 32-bit value read as a signed number.
    Int32,
    /// `int64_t`: a 64-bit value read as a signed number (the cast-types
    /// layer).
    Int64,
    /// `struct s_<entry>_<n> *`: a pointer to the structure of this index
    /// (`Inferred::structs`, the struct-types layer).
    Struct(u16),
    /// `const char *`: a variable given only strings and read only as a
    /// pointer (the propagated-types layer).
    String,
}

impl Decl {
    pub fn spelling(self) -> String {
        match self {
            Decl::Uint(bits) => format!("uint{bits}_t"),
            Decl::Bool => "bool".to_owned(),
            Decl::Pointer(bits) => format!("uint{bits}_t *"),
            Decl::VoidPointer => "void *".to_owned(),
            Decl::StringSlot => "char **".to_owned(),
            Decl::Int32 => "int32_t".to_owned(),
            Decl::Int64 => "int64_t".to_owned(),
            // Spelled by `Inferred::spelling`, which knows the name.
            Decl::Struct(index) => format!("struct s_{index} *"),
            Decl::String => STRING_TYPE.to_owned(),
        }
    }

    /// What the reply's metadata says the type rests on.
    pub fn evidence(self) -> &'static str {
        match self {
            Decl::Uint(_) => "every read takes only these low bits",
            Decl::Bool => "every value given is 0 or 1",
            Decl::Pointer(_) => "every access through it is of this width",
            Decl::VoidPointer => "a reloaded parameter addresses memory at a field offset",
            Decl::StringSlot => {
                "a prototype here or in a direct callee identifies a byte-string pointer written at offset zero. Qualifiers and any enclosing object are unknown"
            }
            Decl::Int32 | Decl::Int64 => "its reads are signed comparisons and sign extensions",
            Decl::Struct(_) => "every access is a field at a constant offset",
            Decl::String => "every value given is a string and every read a pointer",
        }
    }
}

/// How far a pointer step goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    /// A constant number of elements (negative for a step back).
    Elements(i64),
    /// A byte pointer plus an integer value.
    Bytes(ValueId),
    /// A pointer plus an index scaled by exactly the size of its elements
    /// (the array-types layer): the value is the index, `p[i]`, `p + i`.
    Index(ValueId),
}

/// What the layer infers for one function's tree.
#[derive(Debug, Clone, Default)]
pub struct Inferred {
    /// The inferred declaration of each variable of the tree, by index.
    pub vars: Vec<Option<Decl>>,
    /// The inferred declaration of each parameter, by its register.
    pub params: IdMap<VarId, Decl>,
    /// Only these functions need to check for stores to a char **.
    pub string_slots: bool,
    /// Arithmetic on a typed pointer, printed in its elements: the value,
    /// the pointer it steps from, and the step.
    pub steps: IdMap<ValueId, (ValueId, Step)>,
    /// Loads of the value of a typed pointer variable, with the width of
    /// the pointer's elements (`*(uintN_t **)address`).
    pub pointer_loads: IdMap<ValueId, u16>,
    /// The frame slots and globals the text names (`local_28`, `g_6b094`).
    pub named: Vec<Named>,
    /// The address values of their accesses, with the slot.
    pub named_at: IdMap<ValueId, usize>,
    /// The exact-casts layer: accesses of a frame slot reused at several
    /// widths, by address value and width, with the slot (`local_28_32`).
    pub split_at: IdMap<(ValueId, u16), usize>,
    /// The use-types layer: loads narrower than the frame slot they read
    /// (its low bits, the slot holding only stores of its own width), by
    /// address value and width, with the slot: `(uint32_t)local_208`.
    pub narrow_at: IdMap<(ValueId, u16), usize>,
    /// The use-types layer: loads of a frame slot whose one store spills
    /// an entry value, by load, with that entry value: the load prints as
    /// the entry value, which never changes (`frame::forward_spills`).
    pub forwarded: IdMap<ValueId, ValueId>,
    /// The stores of those slots, which then print nothing.
    pub forwarded_stores: Vec<ValueId>,
    /// Address values of slots passed to a call (`&local_20`).
    pub taken: IdSet<ValueId>,
    /// Whether naming the frame rests on the assumption that a callee
    /// given a frame address touches only the object there.
    pub escapes_assumed: bool,
    /// The structures the struct-types layer declares (`struct_types`).
    pub structs: Vec<StructDef>,
    /// The address values of their field accesses: the pointer the field
    /// is relative to, the structure and the field's offset.
    pub fields: IdMap<ValueId, (ValueId, usize, u64)>,
    /// The propagated-types layer: the declared types of named slots and
    /// globals that hold only strings or values of one library type, by
    /// slot.
    pub named_types: IdMap<usize, String>,
    /// The array-types layer: loads of a typed pointer's value from a
    /// named global only ever so loaded, which is declared that pointer
    /// (`extern uint16_t *g_6b094;`) and printed by its name.
    pub named_pointers: IdSet<ValueId>,
    /// The array-types layer: arrays at fixed addresses no symbol names,
    /// each with the width of its elements (`extern uint64_t g_78bda0[];`).
    pub global_arrays: Vec<(u64, u16)>,
    /// The address values of their accesses: the array and the index
    /// (`g_78bda0[i]` for the 64 bits at `0x78bda0 + i * 8`).
    pub array_at: IdMap<ValueId, (usize, ValueId)>,
    /// The cast-types layer: named slots and globals that hold only one
    /// inferred pointer type, declared with it, by slot.
    pub named_decls: IdMap<usize, Decl>,
    /// The use-types layer: the data symbols that name globals and arrays,
    /// by address (`PyExc_TypeError` for `g_a37200`).
    pub symbols: HashMap<u64, String>,
    /// The use-types layer: the frame objects of several fields
    /// (`frame::frame_object`), by slot, with their structure.
    pub objects: HashMap<usize, usize>,
    /// The address values of their field accesses: the slot and the
    /// field's offset in the object.
    pub object_at: HashMap<ValueId, (usize, u64)>,
    /// The use-types layer: stores of 0 that write several fields or
    /// objects of the frame (`frame::split_zero_stores`), by store, with
    /// what each piece is printed as: a taken slot, or a field of an
    /// object (`local_110 = local_10c = 0;`).
    pub zero_stores: HashMap<ValueId, Vec<(usize, Option<StructField>)>>,
    /// The use-types layer: frame addresses inside an object that a
    /// prototype sizes, which the function lets go of, with the field
    /// that starts there (`&local_b8.field_20`).
    pub inner_fields: HashMap<ValueId, StructField>,
    /// The slot-types layer: the named slots declared with a library
    /// pointer type (`library_types::Rendered::library_slot`), by slot.
    pub library_slots: IdMap<usize, super::library_types::LibrarySlot>,
    /// The argument-slots layer: the stack arguments the header declares,
    /// in order (`argument_slots`).
    pub argument_slots: Vec<ArgumentSlot>,
    /// The address values of the accesses of the named ones, with the slot.
    pub argument_at: IdMap<ValueId, usize>,
    /// The argument-slots layer: whether addresses have 32 bits, so that a
    /// typed pointer read as an integer is `(uint32_t)p`.
    pub word32: bool,
    /// Semantic bit 126: the named frame slots that the one memory operand
    /// of an x86 divide, one-operand multiply or SSE scalar operation reads
    /// (`frame::EffectRead`), by the operand's base register value, its
    /// displacement and its width: the operand prints as the slot.
    pub effect_slots: HashMap<(ValueId, i64, u16), usize>,
    /// Semantic bit 124: the parameters whose width is what the functions
    /// they are passed to read.
    pub call_widths: smallvec::SmallVec<[VarId; 2]>,
    /// Semantic bit 95: the ARM32 parameters whose width is what every
    /// direct caller extends them from.
    pub caller_widths: smallvec::SmallVec<[VarId; 2]>,
}

impl Inferred {
    pub fn var(&self, var: VarIx) -> Option<Decl> {
        self.vars.get(var as usize).copied().flatten()
    }

    pub fn param(&self, var: VarId) -> Option<Decl> {
        self.params.get(&var).copied()
    }

    /// The named slot or global an access of `bits` at `address` reads or
    /// writes, with its index.
    pub fn named_access(&self, address: ValueId, bits: u16) -> Option<(usize, &Named)> {
        if let Some(&index) = self.split_at.get(&(address, bits)) {
            return Some((index, self.named.get(index)?));
        }
        let &index = self.named_at.get(&address)?;
        let named = self.named.get(index)?;
        (named.bits == bits).then_some((index, named))
    }

    /// The slot whose address `address` is, when it is passed to a call.
    pub fn taken_slot(&self, address: ValueId) -> Option<(usize, &Named)> {
        if !self.taken.contains(&address) {
            return None;
        }
        let &index = self.named_at.get(&address)?;
        Some((index, self.named.get(index)?))
    }

    /// The pointer step `id` is, if any.
    pub fn step(&self, id: ValueId) -> Option<(ValueId, Step)> {
        self.steps.get(&id).copied()
    }

    /// The name the text gives a named slot or global: its data symbol's
    /// (the use-types layer), else `local_<hex>` or `g_<hex>`.
    pub fn named_name(&self, named: &Named) -> String {
        match named.place {
            Place::Global(address) => match self.symbols.get(&address) {
                Some(symbol) => symbol.clone(),
                None => named.name(),
            },
            Place::Frame(_) => named.name(),
        }
    }

    /// The name of the array at `base`: its data symbol's, else `g_<hex>`.
    pub fn array_name(&self, base: u64) -> String {
        match self.symbols.get(&base) {
            Some(symbol) => symbol.clone(),
            None => format!("g_{base:x}"),
        }
    }

    /// The type a named slot or global is declared with.
    pub fn named_spelling(&self, index: usize) -> String {
        match self.named_types.get(&index) {
            Some(ty) => ty.clone(),
            None => self.named[index].spelling(),
        }
    }
}

/// Who reads a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum User {
    Value(ValueId),
    /// A terminator (by its block), a switch, a register set for a call
    /// (`u32::MAX`), or anything else that prints the value as it is.
    Whole(u32),
    /// A call that passes the value as an argument.
    Argument,
}

/// The readers of each value of a function, in the order they were first
/// found and each once.
type Readers = super::by_value::ByValue<User>;

struct Pass<'a> {
    function: &'a Function,
    tree: &'a Tree,
    /// The entry-spill-types layer: whether the library-types pass prints
    /// a value as a pointer. An addition with such a value is no step of an
    /// integer: C has no pointer plus pointer.
    library_pointer: Option<&'a dyn Fn(ValueId) -> bool>,
    users: Readers,
    /// The readers the text prints: `users` without the operands the HIR
    /// keeps for state the text does not show (a call's or a return's
    /// stack pointer and preserved registers).
    printed: Readers,
    /// The exact-casts layer: a narrow declaration reads only the readers
    /// the text prints.
    exact: bool,
    /// The array-types layer: a step by an index scaled by the element
    /// size is a whole number of elements.
    arrays: bool,
    /// The cast-types layer: a signed variable may also be compared for
    /// equality with another value of its width.
    casts: bool,
    /// The use-types layer: the declaration rules of that layer (signed
    /// parameters, 128-bit elements, data names as pointers, arithmetic
    /// shifts as signed reads).
    uses: bool,
    /// The use-types layer over the cast-types layer: data symbols read and
    /// written at one width are named globals and arrays (`globals.rs`).
    symbols: bool,
}

/// A variable or a parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Owner {
    Var(VarIx),
    Param(VarId),
}

/// Infer the declarations of `tree`. `typed(var)` says whether a library
/// type already types a variable; `typed_param(register)` whether a
/// register's entry value cannot take a type: a library type types it, or
/// the header does not declare it as a parameter (any other entry value is
/// the register `include/zword.h` declares, whatever the text says).
pub fn infer(
    function: &Function,
    calls: &CallTable,
    tree: &Tree,
    typed: impl Fn(VarIx) -> bool,
    typed_param: impl Fn(VarId) -> bool,
    pointers: bool,
    frame: Option<FrameInputs<'_>>,
    exact: bool,
    structs: Option<u64>,
    propagate: Option<PropagateInputs<'_>>,
    arrays: bool,
    casts: bool,
    uses: bool,
    library_pointer: Option<&dyn Fn(ValueId) -> bool>,
    prototype_widths: Option<&super::library_types::Rendered<'_>>,
    byte_runs: bool,
    spill_widths: bool,
    call_width: Option<&dyn Fn(VarId) -> Option<(u16, u16, bool)>>,
    arguments: Option<ArgumentInputs>,
) -> Inferred {
    let mut pass = Pass {
        function,
        tree,
        library_pointer,
        users: Readers::default(),
        printed: Readers::default(),
        exact,
        arrays,
        casts,
        uses,
        symbols: uses && casts,
    };
    pass.index(calls);
    let mut members: Vec<Vec<ValueId>> = vec![Vec::new(); tree.vars.len()];
    for (id, _) in function.values.iter().enumerate() {
        if let Some(var) = tree.var(id as ValueId)
            && let Some(slot) = members.get_mut(var as usize)
        {
            slot.push(id as ValueId);
        }
    }
    let mut vars: Vec<Option<Decl>> = members
        .iter()
        .enumerate()
        .map(|(var, values)| {
            let info = tree.vars[var];
            if info.class != Class::Int || values.is_empty() || typed(var as VarIx) {
                return None;
            }
            if info.bits > 1 && pass.boolean(var as VarIx, values) {
                return Some(Decl::Bool);
            }
            pass.narrow(info.bits, values, Some(var as VarIx))
                .map(Decl::Uint)
        })
        .collect();
    // Signed 32-bit variables, among the 32-bit ones.
    for (var, values) in members.iter().enumerate() {
        let info = tree.vars[var];
        let width = match vars[var] {
            Some(Decl::Uint(32)) => 32,
            None if info.class == Class::Int && info.bits == 32 && !typed(var as VarIx) => 32,
            _ => continue,
        };
        if width == 32 && !values.is_empty() && pass.signed(var as VarIx, values, 32, false) {
            vars[var] = Some(Decl::Int32);
        }
    }
    // The cast-types layer: signed 64-bit variables, among the 64-bit ones
    // no rule above typed, by the same rule.
    if casts {
        for (var, values) in members.iter().enumerate() {
            let info = tree.vars[var];
            if vars[var].is_none()
                && info.class == Class::Int
                && info.bits == 64
                && !typed(var as VarIx)
                && !values.is_empty()
                && pass.signed(var as VarIx, values, 64, false)
            {
                vars[var] = Some(Decl::Int64);
            }
        }
    }
    // Most registers have one entry value: the lists stay inline.
    let mut entry: Vec<(VarId, smallvec::SmallVec<[ValueId; 2]>)> = Vec::new();
    for (id, value) in function.values.iter().enumerate() {
        if let Op::LiveIn(var) = value.op
            && value.class == Class::Int
        {
            match entry.iter_mut().find(|(register, _)| *register == var) {
                Some((_, values)) => values.push(id as ValueId),
                None => entry.push((var, smallvec::smallvec![id as ValueId])),
            }
        }
    }
    let mut inferred = Inferred::default();
    // The spill-widths rule reads frame addresses from the entry stack
    // pointer.
    let entry_sp = spill_widths
        .then(|| {
            (0..function.vars.len())
                .filter_map(|index| VarId::try_from(index).ok())
                .find(|&var| function.var_is(var, "rsp"))
        })
        .flatten();
    for (var, values) in &entry {
        if typed_param(*var) {
            continue;
        }
        let bits = function.value(values[0]).bits;
        if values.iter().any(|&id| function.value(id).bits != bits) {
            continue;
        }
        if byte_runs && pointers && bits == 32 && pass.byte_run(values, &mut inferred) {
            inferred.params.insert(*var, Decl::Pointer(8));
            continue;
        }
        if let Some(width) = pass.narrow(bits, values, None) {
            inferred.params.insert(*var, Decl::Uint(width));
        } else if bits == 64
            && let Some(types) = prototype_widths
            && pass.prototype_low32(calls, types, values)
        {
            inferred.params.insert(*var, Decl::Uint(32));
        } else if bits == 64
            && let Some(sp) = entry_sp
            && let Some(width) = pass.spill_width(calls, *var, values, sp)
        {
            inferred.params.insert(*var, Decl::Uint(width));
        } else if let Some((width, callers)) = call_width
            .and_then(|width| width(*var))
            .and_then(|(register, width, callers)| (register == bits).then_some((width, callers)))
        {
            // Bit 95: the callers' extension holds zeros above the width.
            if callers && pass.extended_width(values, width) {
                inferred.params.insert(*var, Decl::Uint(width));
                inferred.caller_widths.push(*var);
            } else if !callers && pass.forwarded_width(values, width) {
                inferred.params.insert(*var, Decl::Uint(width));
                inferred.call_widths.push(*var);
            }
        }
        // The use-types layer: a parameter of 32 bits (or read only at its
        // low 32) or of 64 bits, read as a signed number by the rule of the
        // variables, is `int32_t` (`int64_t`). No join takes it: a phi
        // reader refuses it.
        if uses {
            let width = match inferred.params.get(var) {
                Some(Decl::Uint(32)) => 32,
                None if bits == 32 => 32,
                None if bits == 64 => 64,
                _ => continue,
            };
            if pass.signed(VarIx::MAX, values, width, true) {
                let decl = if width == 32 {
                    Decl::Int32
                } else {
                    Decl::Int64
                };
                inferred.params.insert(*var, decl);
            }
        }
    }
    // Pointers, among the variables and parameters no rule above typed.
    let mut nodes: Vec<(Owner, Vec<ValueId>)> = Vec::new();
    // The argument-slots layer: the variables and argument registers of 32
    // bits, which no pointer rule below takes.
    let mut word_variables: Vec<(VarIx, Vec<ValueId>)> = Vec::new();
    let mut word_registers: Vec<(VarId, Vec<ValueId>)> = Vec::new();
    for (var, values) in members.into_iter().enumerate() {
        let info = tree.vars[var];
        if arguments.is_some() && info.class == Class::Int && info.bits == 32 {
            if !typed(var as VarIx) {
                word_variables.push((var as VarIx, values));
            }
            continue;
        }
        if info.class == Class::Int
            && info.bits == 64
            && vars[var].is_none()
            && !values.is_empty()
            && !typed(var as VarIx)
        {
            nodes.push((Owner::Var(var as VarIx), values));
        }
    }
    for (register, values) in entry {
        if arguments.is_some() && !typed_param(register) {
            word_registers.push((register, values.to_vec()));
            continue;
        }
        if !inferred.params.contains_key(&register)
            && !typed_param(register)
            && values.iter().all(|&id| function.value(id).bits == 64)
        {
            nodes.push((Owner::Param(register), values.into_vec()));
        }
    }
    if !pointers {
        nodes.clear();
    }
    // The argument-slots layer, for code with 32-bit addresses: no value of
    // it is in `nodes`, which holds 64-bit ones.
    if let Some(inputs) = arguments.filter(|_| pointers) {
        inferred.word32 = true;
        pass.argument_slots(&inputs, &mut inferred);
        if !inputs.registers {
            word_registers.clear();
        }
    }
    // Pointers to structures (struct-types layer), before the pointer rule,
    // which then skips them. `structs` is the function's entry address,
    // which names them.
    if let Some(entry) = structs {
        // The use-types layer: candidates a global joins.
        let joins = if uses && casts {
            pass.global_joins(calls, &nodes)
        } else {
            globals::GlobalJoins::default()
        };
        let typed = pass.structs(&nodes, entry, &joins, &mut inferred);
        for &(owner, index) in &typed {
            let decl = Decl::Struct(index as u16);
            match owner {
                Owner::Var(var) => vars[var as usize] = Some(decl),
                Owner::Param(register) => {
                    inferred.params.insert(register, decl);
                }
            }
        }
        nodes.retain(|(owner, _)| !typed.iter().any(|(typed, _)| typed == owner));
    }
    for (owner, bits) in pass.pointers(calls, &nodes, &mut inferred) {
        match owner {
            Owner::Var(var) => vars[var as usize] = Some(Decl::Pointer(bits)),
            Owner::Param(register) => {
                inferred.params.insert(register, Decl::Pointer(bits));
            }
        }
    }
    // The frame pass only needs the resolved types. Release the candidate
    // sets before it constructs the per-block store states.
    drop(nodes);
    inferred.vars = vars;
    if pointers {
        let arm32 = frame.as_ref().is_some_and(|frame| frame.arm32_stack);
        let sp = (0..function.vars.len())
            .filter_map(|index| VarId::try_from(index).ok())
            .find(|&var| {
                // `r5900_r29`: the PS2 R5900 stack pointer, whose frame
                // addresses `calls::entry_stack_offset` reads through the
                // 128-bit register's 32-bit address.
                ["rsp", "sp", "esp", "r5900_r29"]
                    .iter()
                    .any(|name| function.var_is(var, name))
                    || (arm32 && function.var_is(var, "arm_r13"))
            });
        pass.named_memory(
            calls,
            sp,
            frame.as_ref(),
            exact,
            uses,
            structs.filter(|_| uses),
            &mut inferred,
        );
        // The argument-slots layer: pointers of 32 bits, among what the
        // arguments and the frame slots their values are kept in hold.
        let word = |values: &[ValueId]| {
            !values.is_empty() && values.iter().all(|&id| function.value(id).bits == 32)
        };
        word_registers
            .retain(|(register, values)| !inferred.params.contains_key(register) && word(values));
        if !inferred.argument_at.is_empty() || !word_registers.is_empty() {
            let variables = word_variables
                .into_iter()
                .filter(|(var, values)| inferred.vars[*var as usize].is_none() && word(values))
                .map(|(var, values)| (Owner::Var(var), values))
                .collect();
            let registers = word_registers
                .into_iter()
                .map(|(register, values)| (Owner::Param(register), values))
                .collect();
            for (owner, bits) in pass.argument_pointers(registers, variables, &mut inferred) {
                let decl = Decl::Pointer(bits);
                match owner {
                    Owner::Var(var) => inferred.vars[var as usize] = Some(decl),
                    Owner::Param(register) => {
                        inferred.params.insert(register, decl);
                    }
                }
            }
        }
        pass.symbol_names(calls, &mut inferred);
    }
    // The propagated-types layer, over what the rules above decided.
    if let Some(inputs) = propagate {
        pass.propagate(calls, &inputs, &typed, &mut inferred);
    }
    if arrays {
        pass.pointer_globals(&mut inferred);
        pass.global_arrays(calls, &mut inferred);
    }
    if casts && pointers {
        pass.pointer_slots(&mut inferred);
    }
    inferred
}

mod argument_slots;
mod byte_run;
mod frame;
mod globals;
mod rules;

#[path = "struct_types.rs"]
mod structs;

#[path = "propagated_types.rs"]
mod propagated;

#[path = "cast_slots.rs"]
mod cast_slots;

/// Union-find root.
fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

impl Pass<'_> {
    fn index(&mut self, calls: &CallTable) {
        let function = self.function;
        let (_, upper_observed) = emit::r5900_upper_observed_map(function);
        let push = |users: &mut Readers, operand: ValueId, user: User| users.push(operand, user);
        let mut operands = Vec::new();
        for (index, block) in function.blocks.iter().enumerate() {
            for &id in block.phis.iter().chain(&block.body) {
                let value = function.value(id);
                value
                    .op
                    .for_each_operand(|operand| push(&mut self.users, operand, User::Value(id)));
                if let Op::Phi { inputs, .. } = &value.op {
                    for &(_, input) in inputs.iter() {
                        push(&mut self.users, input, User::Value(id));
                        push(&mut self.printed, input, User::Value(id));
                    }
                } else {
                    emit::printed_operands_with_r5900(
                        function,
                        calls,
                        &upper_observed,
                        id,
                        &mut operands,
                    );
                    for &operand in &operands {
                        push(&mut self.users, operand, User::Value(id));
                        push(&mut self.printed, operand, User::Value(id));
                    }
                }
            }
            // A tail call's arguments are arguments; anything else a
            // terminator reads it reads whole.
            let tail = match &block.term {
                Terminator::TailCall { site, .. } => Some((
                    calls.of_block(index as u32),
                    match site.target {
                        Target::Indirect { value } => Some(value),
                        Target::Direct { .. } => None,
                    },
                )),
                _ => None,
            };
            match tail {
                Some((call, target)) => {
                    if let Some(call) = call {
                        for arg in &call.args {
                            push(&mut self.users, arg.value, User::Argument);
                            push(&mut self.printed, arg.value, User::Argument);
                        }
                    }
                    if let Some(target) = target {
                        push(&mut self.users, target, User::Whole(index as u32));
                        push(&mut self.printed, target, User::Whole(index as u32));
                    }
                    block.term.for_each_operand(|operand| {
                        if !call
                            .is_some_and(|call| call.args.iter().any(|arg| arg.value == operand))
                        {
                            push(&mut self.users, operand, User::Whole(index as u32));
                        }
                    });
                }
                None => {
                    block.term.for_each_operand(|operand| {
                        push(&mut self.users, operand, User::Whole(index as u32))
                    });
                    emit::terminator_operands(function, calls, index as u32, &mut operands);
                    for &operand in &operands {
                        push(&mut self.users, operand, User::Whole(index as u32));
                        push(&mut self.printed, operand, User::Whole(index as u32));
                    }
                }
            }
        }
        // A call whose arguments are hidden still passes them whole; a
        // register set for a call is no argument.
        for call in &calls.calls {
            for arg in &call.args {
                push(&mut self.users, arg.value, User::Argument);
                push(&mut self.printed, arg.value, User::Argument);
            }
            if let Some(arg) = call.carried {
                push(&mut self.users, arg.value, User::Whole(u32::MAX));
                push(&mut self.printed, arg.value, User::Whole(u32::MAX));
            }
        }
        let mut sels = Vec::new();
        switch_selectors(&self.tree.nodes, &mut sels);
        for sel in sels {
            push(&mut self.users, sel, User::Whole(u32::MAX));
            push(&mut self.printed, sel, User::Whole(u32::MAX));
        }
        self.users.settle_unique();
        self.printed.settle_unique();
    }

    fn users(&self, id: ValueId) -> &[User] {
        self.users.of(id)
    }

    /// A constant printed as a literal, as a signed number of bytes.
    fn constant(&self, id: ValueId) -> Option<i64> {
        match self.function.value(id).op {
            Op::Const(constant) if self.tree.var(id).is_none() => {
                Some(constant.get() as u64 as i64)
            }
            _ => None,
        }
    }

    /// How `reader` steps from `pointer`: a constant number of bytes, or
    /// an integer value added.
    fn step_of(
        &self,
        reader: ValueId,
        pointer: ValueId,
        node_of: &IdMap<ValueId, usize>,
    ) -> Option<Stepped> {
        match self.function.value(reader).op {
            Op::Bin(BinaryOp::Add, a, b) if (a == pointer) != (b == pointer) => {
                let other = if a == pointer { b } else { a };
                if node_of.contains_key(&other) {
                    return None;
                }
                Some(match self.constant(other) {
                    Some(bytes) => Stepped::Bytes(bytes),
                    None => Stepped::Integer(other),
                })
            }
            Op::Bin(BinaryOp::Subtract, a, b) if a == pointer && b != pointer => self
                .constant(b)
                .map(|bytes| Stepped::Bytes(bytes.wrapping_neg())),
            _ => None,
        }
    }

    /// The array-types layer: a named global every access of which is a
    /// load of a typed pointer's value, all of one element width, is
    /// declared that pointer; its loads print as its name, without the
    /// `*(uintN_t **)` they would need otherwise. A global any store
    /// writes, or loaded as pointers of two widths, is left as it is.
    fn pointer_globals(&self, inferred: &mut Inferred) {
        let mut loads: IdMap<usize, (Option<u16>, Vec<ValueId>)> = IdMap::default();
        for (index, value) in self.function.values.iter().enumerate() {
            let id = index as ValueId;
            let (address, load) = match value.op {
                Op::Load { addr, .. } => (addr, true),
                Op::Store { addr, .. } => (addr, false),
                _ => continue,
            };
            let Some(&slot) = inferred.named_at.get(&address) else {
                continue;
            };
            let entry = loads.entry(slot).or_insert((None, Vec::new()));
            match inferred.pointer_loads.get(&id) {
                Some(&width) if load && entry.0.is_none_or(|known| known == width) => {
                    entry.0 = Some(width);
                    entry.1.push(id);
                }
                // A store, a plain load or another width: refused.
                _ => entry.0 = Some(0),
            }
        }
        // Slot decisions are independent. The printer follows named order.
        for (slot, (width, ids)) in loads {
            let Some(width @ (8 | 16 | 32 | 64)) = width else {
                continue;
            };
            let Some(named) = inferred.named.get(slot) else {
                continue;
            };
            if !matches!(named.place, Place::Global(_))
                || named.bits != 64
                || named.split
                || inferred.named_types.contains_key(&slot)
                || inferred.split_at.values().any(|&other| other == slot)
            {
                continue;
            }
            inferred
                .named_types
                .insert(slot, format!("uint{width}_t *"));
            inferred.named_pointers.extend(ids);
        }
    }

    /// The array-types layer: `value` as an index scaled by 2, 4 or 8 bytes
    /// (`i * 4`, `i << 2`), printed only where it is added to a pointer:
    /// the index and the scale. The scaled value has no variable and one
    /// printed reader, so printing `p[i]` leaves nothing of it out.
    fn scaled_index(&self, value: ValueId) -> Option<(ValueId, u64)> {
        self.scaled_index_of(value, 64)
    }

    /// [`Pass::scaled_index`] in code whose addresses have `word` bits.
    fn scaled_index_of(&self, value: ValueId, word: u16) -> Option<(ValueId, u64)> {
        if !self.arrays || self.tree.var(value).is_some() {
            return None;
        }
        let shown = self.function.value(value);
        if shown.class != Class::Int || shown.bits != word {
            return None;
        }
        let (index, bytes) = match shown.op {
            Op::Bin(BinaryOp::Multiply, a, b) => match (self.constant(a), self.constant(b)) {
                (None, Some(c)) => (a, c),
                (Some(c), None) => (b, c),
                _ => return None,
            },
            Op::Bin(BinaryOp::ShiftLeft | BinaryOp::X86ShiftLeft, a, b) => {
                match (self.constant(a), self.constant(b)) {
                    (None, Some(k @ 1..=3)) => (a, 1i64 << k),
                    _ => return None,
                }
            }
            _ => return None,
        };
        if !matches!(bytes, 2 | 4 | 8) || self.function.value(index).bits != word {
            return None;
        }
        match self.printed.of(value) {
            [User::Value(_)] => Some((index, bytes as u64)),
            _ => None,
        }
    }

    /// Whether a value read as an address by `access` is its address (not
    /// the value stored), and the width of the access.
    fn access_width(&self, access: ValueId, address: ValueId) -> Option<u16> {
        let value = self.function.value(access);
        match value.op {
            Op::Load { addr, .. } if addr == address => Some(value.bits),
            Op::Store { addr, v, .. } if addr == address && v != address => {
                Some(self.function.value(v).bits)
            }
            _ => None,
        }
    }

    /// Whether `id` is an integer operation the text prints as one: given to
    /// a pointer variable, it is converted by a cast.
    fn integer(&self, id: ValueId) -> bool {
        let value = self.function.value(id);
        value.class == Class::Int
            && value.bits == 64
            && matches!(
                value.op,
                Op::Bin(..)
                    | Op::Ext { .. }
                    | Op::Select { .. }
                    | Op::Const(_)
                    | Op::Load { .. }
                    | Op::LiveIn(_)
                    | Op::Not(_)
                    | Op::Neg(_)
                    | Op::Insert { .. }
            )
    }

    /// Whether `reader` passes `value` to a call, other than as the target.
    fn passes(&self, reader: ValueId, value: ValueId) -> bool {
        matches!(&self.function.value(reader).op, Op::Call(site)
            if !matches!(site.target, Target::Indirect { value: target } if target == value))
    }
}

/// How a pointer value steps from another.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stepped {
    /// A constant number of bytes.
    Bytes(i64),
    /// An integer value added.
    Integer(ValueId),
}

/// The selectors of every switch of the tree.
fn switch_selectors(nodes: &[Node], out: &mut Vec<ValueId>) {
    for node in nodes {
        match node {
            Node::Switch {
                sel,
                cases,
                default,
                ..
            } => {
                out.push(*sel);
                for case in cases {
                    switch_selectors(&case.body, out);
                }
                if let Some(default) = default {
                    switch_selectors(default, out);
                }
            }
            Node::If { then_, else_, .. } => {
                switch_selectors(then_, out);
                switch_selectors(else_, out);
            }
            Node::While { prelude, body, .. } => {
                switch_selectors(prelude, out);
                switch_selectors(body, out);
            }
            Node::DoWhile { body, .. } | Node::Loop { body, .. } => switch_selectors(body, out),
            _ => {}
        }
    }
}
