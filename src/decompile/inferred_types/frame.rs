//! Frame slots and named globals: `Named`, and the frame and escape
//! analysis of `Pass::named_memory`.

use super::super::calls::{self, CallTable};
use super::super::hir::{Class, Op, ValueId, VarId};
use super::structs::StructField;
use super::{Inferred, Pass, User};

/// A frame slot or a fixed-address global the text names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Named {
    /// Bytes from the entry stack pointer (negative), or the address.
    pub place: Place,
    /// The width of every access, in bits.
    pub bits: u16,
    /// Whether the slot's address is passed to a call (`&local_20`).
    pub taken: bool,
    /// The exact-casts layer: one of several widths a frame slot is reused
    /// at, every load of which reads the store of its own width; named
    /// with the width (`local_28_32`).
    pub split: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Place {
    Frame(i64),
    Global(u64),
}

impl Named {
    /// `local_<hex>` (the bytes below the entry stack pointer) or
    /// `g_<hex>` (the address).
    pub fn name(&self) -> String {
        match self.place {
            // A slot of the Microsoft x64 home space, above the return
            // address (use-types layer): `local_res<hex>`.
            Place::Frame(offset) if offset > 0 && self.split => {
                format!("local_res{offset:x}_{}", self.bits)
            }
            Place::Frame(offset) if offset > 0 => format!("local_res{offset:x}"),
            Place::Frame(offset) if self.split => {
                format!("local_{:x}_{}", offset.unsigned_abs(), self.bits)
            }
            Place::Frame(offset) => format!("local_{:x}", offset.unsigned_abs()),
            Place::Global(address) => format!("g_{address:x}"),
        }
    }

    /// The declaration's type.
    pub fn spelling(&self) -> String {
        format!("uint{}_t", self.bits)
    }

    fn bytes(&self) -> (i128, i128) {
        let start = match self.place {
            Place::Frame(offset) => i128::from(offset),
            Place::Global(address) => i128::from(address),
        };
        (start, start + i128::from(self.bits / 8))
    }
}

/// What the frame analysis needs from the library-types layer.
pub struct FrameInputs<'a> {
    /// Whether a frame address lies inside a declared stack buffer.
    pub in_buffer: &'a dyn Fn(ValueId) -> bool,
    /// The declared stack buffers: offset and size.
    pub buffers: Vec<(i64, u64)>,
    /// The width a typed pointer argument gives a stack slot.
    pub typed_slot: &'a dyn Fn(i64) -> Option<u16>,
    /// The use-types layer: the unsigned library type a typed pointer
    /// argument gives a stack slot, and its width.
    pub slot_type: &'a dyn Fn(i64) -> Option<(String, u16)>,
    /// Whether the convention is Microsoft x64, whose caller reserves the
    /// 32 bytes above the return address (entry offsets 8 to 0x28) for the
    /// callee's own use: the home space.
    pub home_space: bool,
    /// Whether the entry value of a register prints as a plain integer of
    /// its width: no library type or name of a parameter replaces it.
    pub plain_entry: &'a dyn Fn(VarId) -> bool,
    /// The use-types layer: the bytes of the aggregate that a prototype's
    /// structure pointer parameter says the frame address at an entry
    /// offset points to (a layout's size, or a documented one), the
    /// largest when several calls are given the address.
    pub aggregate: &'a dyn Fn(i64) -> Option<u64>,
}

/// The end of the Microsoft x64 home space, from the entry stack pointer.
const HOME_END: i64 = 0x28;

/// Whether the `bytes` at entry offset `offset` lie in the home space.
fn in_home(offset: i64, bytes: i64) -> bool {
    offset >= 8 && offset + bytes <= HOME_END
}

/// A sort key of a place.
fn place_key(place: Place) -> (u8, i128) {
    match place {
        Place::Frame(offset) => (0, i128::from(offset)),
        Place::Global(address) => (1, i128::from(address)),
    }
}

/// One load or store of the frame.
#[derive(Debug, Clone, Copy)]
struct FrameAccess {
    /// Bytes from the entry stack pointer.
    offset: i64,
    bits: u16,
    store: bool,
    /// The text prints nothing of it: a register save it hides, or a load
    /// nothing printed reads.
    silent: bool,
    address: ValueId,
    /// The load or store.
    id: ValueId,
    /// A store of the constant 0.
    zero: bool,
    /// A load kept in a typed pointer: it is printed under a cast to the
    /// pointer's type as a field too (`(uint32_t *)local_28.field_0`), so
    /// it saves none.
    pointer: bool,
    /// A piece of a split store of 0 (`split_zero_stores`): its first
    /// piece (1) or a later one (2); 0 for an access of the code.
    piece: u8,
}

/// A store of 0 printed as one store of 0 to each of its pieces.
struct ZeroSplit {
    store: ValueId,
    start: i64,
    end: i64,
    /// The pieces in address order: offset and width.
    pieces: Vec<(i64, u16)>,
}

/// The pieces one store of 0 may be split into.
const MAX_ZERO_PIECES: usize = 16;

/// The use-types layer: stores of 0 that lie inside the frame objects
/// (`extents`, in address order) and write more than one of them, or
/// bytes another access reads or writes in another shape: the stores of
/// 0 an `= {0}` initializer or a `memset` leaves, which write several
/// fields or objects at once. Such a store is replaced in `touches` by
/// its pieces, one for each run of bytes between two neighbouring
/// boundaries inside it (an object's start or end, an address `inner` to
/// an object that the function lets go of, another access's start or
/// end), cut further to aligned widths of 8 bytes or fewer.
/// A store of 0 of n bytes writes the same bytes as stores of 0 to
/// pieces that tile those n bytes, in any order: every byte written is 0.
/// Whether the text can print the pieces is decided where the objects
/// are (`named_memory`): each piece must be a field or a whole object,
/// or the store and everything it writes stays memory.
fn split_zero_stores(
    touches: &mut Vec<FrameAccess>,
    extents: &[(i64, i64)],
    inner: &[i64],
) -> Vec<ZeroSplit> {
    let mut found: Vec<(usize, ZeroSplit)> = Vec::new();
    for (index, store) in touches.iter().enumerate() {
        if !store.zero || store.silent || !matches!(store.bits, 16 | 32 | 64 | 128) {
            continue;
        }
        let (start, end) = (store.offset, store.offset + i64::from(store.bits / 8));
        // Every byte of the store lies in a frame object.
        let mut at = start;
        while at < end {
            match extents
                .iter()
                .find(|extent| extent.0 <= at && at < extent.1)
            {
                Some(extent) => at = extent.1,
                None => break,
            }
        }
        if at < end {
            continue;
        }
        let mut cuts: Vec<i64> = extents
            .iter()
            .flat_map(|&(from, to)| [from, to])
            .chain(inner.iter().copied())
            .chain(
                touches
                    .iter()
                    .enumerate()
                    .filter(|&(other, touch)| other != index && !touch.silent)
                    .flat_map(|(_, touch)| {
                        [
                            touch.offset,
                            touch.offset + i64::from(touch.bits.div_ceil(8)),
                        ]
                    }),
            )
            .filter(|&cut| cut > start && cut < end)
            .collect();
        if cuts.is_empty() {
            continue;
        }
        cuts.push(start);
        cuts.push(end);
        cuts.sort_unstable();
        cuts.dedup();
        let mut pieces: Vec<(i64, u16)> = Vec::new();
        for pair in cuts.windows(2) {
            let mut at = pair[0];
            while at < pair[1] {
                let bytes = [8i64, 4, 2, 1]
                    .into_iter()
                    .find(|&bytes| at + bytes <= pair[1] && at.rem_euclid(bytes) == 0)
                    .unwrap_or(1);
                pieces.push((at, (bytes * 8) as u16));
                at += bytes;
            }
        }
        if pieces.len() > MAX_ZERO_PIECES {
            continue;
        }
        found.push((
            index,
            ZeroSplit {
                store: store.id,
                start,
                end,
                pieces,
            },
        ));
    }
    // The pieces in place of their stores.
    for (index, split) in found.iter().rev() {
        let store = touches.remove(*index);
        for (position, &(offset, bits)) in split.pieces.iter().enumerate() {
            touches.push(FrameAccess {
                offset,
                bits,
                piece: if position == 0 { 1 } else { 2 },
                ..store
            });
        }
    }
    found.into_iter().map(|(_, split)| split).collect()
}

/// A frame object of several fields the text may declare.
struct ObjectPlan {
    offset: i64,
    end: i64,
    fields: Vec<StructField>,
    /// The address values the function lets go of.
    escapes: Vec<ValueId>,
    /// Addresses inside the object the function lets go of, with their
    /// frame offsets: the object's bytes are those a prototype sizes, and
    /// each is the address of the field that starts there.
    inner: Vec<(ValueId, i64)>,
}

/// The bytes of the largest frame object declared.
const MAX_OBJECT_BYTES: i64 = 0x10000;

/// The use-types layer: the fields of the frame object from `offset` to
/// `end`, when the object can be one C object of that many bytes:
///
/// - it lies below the entry stack pointer, or in the home space;
/// - every load and store that touches its bytes lies inside it (none
///   straddles its start or its end);
/// - at each offset accessed there is one field, of the widest access
///   there (8 to 128 bits): every store at the offset has that width, so
///   the field always holds a value of its own type, and a narrower access
///   is a load, which reads the field's low bits (little-endian code);
/// - no two fields overlap, and no address inside the object but its start
///   is compared;
/// - each address inside the object that the function lets go of (`inner`:
///   the object's bytes are then those a prototype sizes) is where a field
///   starts, `&local.field_20`;
/// - the accesses printed as fields, each a cast fewer, outnumber by two
///   or more the `uses` of the object's address as an integer (stored,
///   kept in a variable, compared), each a cast more, `(uint64_t)&local`.
///   An address given to a call is `&local` as it is.
///
/// Accesses the text prints nothing of make no field: their bytes are
/// padding of the definition.
fn frame_object(
    offset: i64,
    end: i64,
    home: bool,
    uses: usize,
    accesses: &[FrameAccess],
    compared: &[(i64, ValueId)],
    inner: &[i64],
) -> Option<Vec<StructField>> {
    let bytes = end.checked_sub(offset)?;
    if bytes <= 0 || bytes > MAX_OBJECT_BYTES || !(end <= 0 || (home && end <= HOME_END)) {
        return None;
    }
    if compared.iter().any(|&(at, _)| at > offset && at < end) {
        return None;
    }
    let mut fields: Vec<StructField> = Vec::new();
    let inside = |access: &FrameAccess| {
        let last = access.offset + i64::from(access.bits.div_ceil(8));
        last > offset && access.offset < end
    };
    for access in accesses.iter().filter(|access| inside(access)) {
        let last = access.offset + i64::from(access.bits.div_ceil(8));
        if access.offset < offset || last > end {
            return None;
        }
        if access.silent {
            continue;
        }
        if !matches!(access.bits, 8 | 16 | 32 | 64 | 128) {
            return None;
        }
        let at = (access.offset - offset) as u64;
        match fields.iter_mut().find(|field| field.offset == at) {
            Some(field) => field.bits = field.bits.max(access.bits),
            None => fields.push(StructField {
                offset: at,
                bits: access.bits,
                pointee: None,
            }),
        }
    }
    let mut saved = 0usize;
    for access in accesses
        .iter()
        .filter(|access| inside(access) && !access.silent)
    {
        let at = (access.offset - offset) as u64;
        let field = fields.iter().find(|field| field.offset == at)?;
        if access.bits == field.bits {
            // A split store of 0 is one cast fewer, not one for each piece.
            saved += usize::from(access.piece < 2 && !access.pointer);
        } else if access.store {
            return None;
        }
    }
    fields.sort_unstable_by_key(|field| field.offset);
    if fields.is_empty()
        || fields.len() > super::structs::MAX_FIELDS
        || fields
            .windows(2)
            .any(|pair| pair[0].offset + u64::from(pair[0].bits / 8) > pair[1].offset)
        || saved < uses + 2
        || inner.iter().any(|&at| {
            !fields
                .iter()
                .any(|field| field.offset == (at - offset) as u64)
        })
    {
        return None;
    }
    Some(fields)
}

impl Inferred {
    /// The use-types layer: the field of a frame object that an access of
    /// `bits` at `address` reads or writes: the object's slot, the field,
    /// and whether the access reads only the field's low bits.
    pub fn object_field(&self, address: ValueId, bits: u16) -> Option<(usize, StructField, bool)> {
        let &(index, offset) = self.object_at.get(&address)?;
        let structure = self.structs.get(*self.objects.get(&index)?)?;
        let field = structure
            .fields
            .iter()
            .find(|field| field.offset == offset && field.bits >= bits)?;
        Some((index, *field, field.bits > bits))
    }

    /// The use-types layer: what the piece of `bits` at frame offset `at`
    /// of a split store of 0 is printed as: a taken slot of that width, or
    /// the field of that width of a frame object.
    fn zero_target(&self, at: i64, bits: u16) -> Option<(usize, Option<StructField>)> {
        self.named.iter().enumerate().find_map(|(index, named)| {
            let Place::Frame(offset) = named.place else {
                return None;
            };
            match self.objects.get(&index) {
                None => (offset == at && named.taken && !named.split && named.bits == bits)
                    .then_some((index, None)),
                Some(&structure) => {
                    let within = u64::try_from(at - offset).ok()?;
                    self.structs
                        .get(structure)?
                        .fields
                        .iter()
                        .find(|field| field.offset == within && field.bits == bits)
                        .map(|field| (index, Some(*field)))
                }
            }
        })
    }
}

impl Pass<'_> {
    /// The frame slots and fixed-address globals the text can name, and
    /// the address values that name them.
    ///
    /// Frame slots: every value the function computes from the entry stack
    /// pointer must be read only as the address of a load or store, as a
    /// further constant step (itself such a value), as an argument inside a
    /// declared stack buffer, or as an argument to a call whose prototype
    /// types the slot it points at (the slot is then `&local_N`, of that
    /// type's width). Any other use (arithmetic, a store of the address, a
    /// comparison, an argument the prototype does not size) leaves the whole
    /// frame as memory: a callee could reach any slot through it. A slot is
    /// named when it lies below the entry stack pointer, every access to
    /// it has one offset and width, no other access or buffer overlaps it,
    /// and (unless its address is taken) every path to a load of it stores
    /// it first: C leaves an automatic variable read before any assignment
    /// undefined, where the machine reads what the stack held.
    ///
    /// Globals: a load or store at a constant address no symbol names,
    /// every access to it of one width and no other access overlapping it,
    /// is `g_<address>`, declared `extern`: the name stands for the object
    /// at that address, so other code's accesses to it are still the same
    /// memory.
    pub(super) fn named_memory(
        &self,
        calls: &CallTable,
        sp: Option<VarId>,
        frame: Option<&FrameInputs<'_>>,
        exact: bool,
        use_types: bool,
        structs: Option<u64>,
        inferred: &mut Inferred,
    ) {
        let function = self.function;
        // (place, width, address value) of each access.
        let mut accesses: Vec<(Place, u16, ValueId)> = Vec::new();
        // The use-types layer: every load and store of the frame, for the
        // objects of several fields (`frame_object`), and the frame
        // addresses the text compares.
        let with_objects = use_types && structs.is_some();
        let mut touches: Vec<FrameAccess> = Vec::new();
        let mut compared: Vec<(i64, ValueId)> = Vec::new();
        // The offsets of the frame addresses stored or joined into a
        // variable, once for each: an integer is wanted there, so a named
        // object's address is printed under a cast (`(uint64_t)&local`).
        let mut integer_uses: Vec<i64> = Vec::new();
        let mut taken: Vec<(i64, u16, ValueId)> = Vec::new();
        // Frame addresses passed to calls: the offset and the value.
        let mut escapes: Vec<(i64, ValueId)> = Vec::new();
        let mut frame_ok = sp.is_some() && frame.is_some();
        let mut seen: super::IdMap<ValueId, ()> = Default::default();
        // The use-types layer: the Microsoft x64 home space is this
        // function's own frame too.
        let home_space = use_types && frame.is_some_and(|frame| frame.home_space);
        // Frame offsets the text loads from.
        let mut read_places: Vec<i64> = Vec::new();
        self.global_accesses(calls, &mut accesses);
        // The use-types layer: the stack cookie, the cookie exclusive-or
        // the stack pointer, reads the frame address as a number
        // (`condense::cookie_masks`), and its slot is the cookie's, which
        // the text leaves out.
        let masks = match sp {
            Some(sp) if use_types && frame.is_some() => {
                super::super::condense::cookie_masks(function, calls, sp, &|id| {
                    calls.of_value(id).is_some_and(|call| call.keeps_result)
                })
            }
            _ => Vec::new(),
        };
        let mut cookie_slots: Vec<(i128, i128)> = Vec::new();
        if let Some(sp) = sp.filter(|_| !masks.is_empty()) {
            for value in &function.values {
                if let Op::Store { addr, v, .. } = value.op
                    && masks.binary_search(&v).is_ok()
                    && let Some(offset) = calls::entry_stack_offset(function, addr, sp)
                {
                    let start = i128::from(offset);
                    cookie_slots.push((start, start + i128::from(function.value(v).bits / 8)));
                }
            }
        }
        // Every frame address and how it is used.
        if let (Some(sp), Some(frame)) = (sp, frame) {
            let r5900 = function.var_is(sp, "r5900_r29");
            for (index, _) in function.values.iter().enumerate() {
                let id = index as ValueId;
                let Some(offset) = calls::entry_stack_offset(function, id, sp) else {
                    continue;
                };
                if seen.insert(id, ()).is_some() {
                    continue;
                }
                for &user in self.printed.of(id) {
                    match user {
                        User::Value(reader) => {
                            if let Some(bits) = self.access_width(reader, id) {
                                let store = matches!(function.value(reader).op, Op::Store { .. });
                                let kind = self.tree.kind.get(reader as usize).copied();
                                if !store
                                    && kind
                                        .is_some_and(|kind| kind != super::super::emit::Kind::Skip)
                                {
                                    read_places.push(offset);
                                }
                                if with_objects {
                                    touches.push(FrameAccess {
                                        offset,
                                        bits,
                                        store,
                                        // A register save the text hides and
                                        // a load nothing printed reads print
                                        // nothing.
                                        silent: match kind {
                                            Some(super::super::emit::Kind::HiddenSave) => store,
                                            Some(super::super::emit::Kind::Skip) => !store,
                                            // The stack cookie's slot, whose
                                            // store and check the text
                                            // leaves out.
                                            _ => {
                                                let start = i128::from(offset);
                                                let end = start + i128::from(bits.div_ceil(8));
                                                cookie_slots
                                                    .iter()
                                                    .any(|slot| start < slot.1 && slot.0 < end)
                                            }
                                        },
                                        address: id,
                                        id: reader,
                                        zero: matches!(
                                            function.value(reader).op,
                                            Op::Store { v, .. }
                                                if matches!(function.value(v).op, Op::Const(zero) if zero.get() == 0)
                                        ),
                                        pointer: !store
                                            && !inferred.pointer_loads.is_empty()
                                            && inferred.pointer_loads.contains_key(&reader),
                                        piece: 0,
                                    });
                                }
                                if matches!(bits, 8 | 16 | 32 | 64) {
                                    accesses.push((Place::Frame(offset), bits, id));
                                } else {
                                    // A vector access: the slot stays memory.
                                    accesses.push((Place::Frame(offset), bits, id));
                                }
                                continue;
                            }
                            // An add, or a width change that keeps the
                            // address: an R5900 frame address is the low 32
                            // bits of a 128-bit register, sign-extended and
                            // written back into it.
                            let step = match function.value(reader).op {
                                Op::Bin(..) => true,
                                Op::Ext { .. } | Op::Extract { lo: 0, .. } => r5900,
                                Op::Insert { lo: 0, v, .. } => r5900 && v == id,
                                _ => false,
                            } && calls::entry_stack_offset(function, reader, sp)
                                .is_some();
                            if step || masks.binary_search(&reader).is_ok() {
                                continue;
                            }
                            // The use-types layer: a comparison of the
                            // address (`p != rsp - 0x1008`) yields a bit or
                            // flags, nothing a callee could follow.
                            if use_types
                                && matches!(
                                    function.value(reader).op,
                                    Op::Cmp { .. } | Op::Flags { .. }
                                )
                            {
                                compared.push((offset, id));
                                continue;
                            }
                            // Passed to a call, stored, or joined into a
                            // variable: the address of one object.
                            let kept = match function.value(reader).op {
                                Op::Store { addr, v, .. } => v == id && addr != id,
                                Op::Phi { .. } => true,
                                _ => self.passes(reader, id),
                            };
                            if kept {
                                if !(frame.in_buffer)(id) {
                                    escapes.push((offset, id));
                                    if !self.passes(reader, id) {
                                        integer_uses.push(offset);
                                    }
                                }
                                continue;
                            }
                            frame_ok = false;
                        }
                        User::Argument => {
                            if !(frame.in_buffer)(id) {
                                escapes.push((offset, id));
                            }
                        }
                        User::Whole(_) => frame_ok = false,
                    }
                }
            }
            // A slot promoted to a value of its own is no plain memory, and
            // an instruction whose effects are not modeled may write any.
            if function
                .values
                .iter()
                .any(|value| matches!(value.op, Op::SlotAddr(_) | Op::OpaqueEffect { .. }))
            {
                frame_ok = false;
            }
        }
        if !frame_ok {
            accesses.retain(|(place, ..)| matches!(place, Place::Global(_)));
            escapes.clear();
            touches.clear();
        }
        // The use-types layer over the struct-types layer: the objects of
        // several fields, and the single slots read at their low bits.
        let mut objects: Vec<ObjectPlan> = Vec::new();
        let mut narrow_taken: Vec<i64> = Vec::new();
        let mut zero_splits: Vec<ZeroSplit> = Vec::new();
        let mut no_object: Vec<i64> = Vec::new();
        // A frame address passed to a call, stored or kept in a variable is
        // the address of one object. Where a prototype gives the pointer a
        // sized type, the object is that type's bytes. Otherwise it may be an
        // aggregate the callee fills: it reaches up to the next frame address
        // the function lets go of, or to the entry stack pointer, and every
        // byte of it stays memory, unless it is exactly the slot at the
        // address (one width, the next object starting right after it):
        // that slot is the object, `&local_N`. A callee is taken to write only the object
        // it is given (`a callee given a frame address touches only the
        // object there` in the text's assumptions).
        let mut refused: Vec<(i128, i128)> = cookie_slots;
        if !escapes.is_empty() {
            let mut lets_go: Vec<i64> = escapes.iter().map(|&(offset, _)| offset).collect();
            lets_go.sort_unstable();
            lets_go.dedup();
            // The use-types layer over the struct-types layer: the bytes a
            // prototype's structure gives an object
            // (`FrameInputs::aggregate`). A frame address let go of
            // strictly inside them is an address inside that object, not
            // the start of another.
            let sized: Vec<(i64, i64)> = match frame {
                Some(frame) if use_types && structs.is_some() => lets_go
                    .iter()
                    .filter_map(|&offset| {
                        let bytes = i64::try_from((frame.aggregate)(offset)?).ok()?;
                        Some((offset, offset.checked_add(bytes)?))
                    })
                    .collect(),
                _ => Vec::new(),
            };
            let outer_of = |offset: i64| {
                sized
                    .iter()
                    .copied()
                    .find(|&(from, to)| from < offset && offset < to)
            };
            let inner_all: Vec<(i64, i64, ValueId)> = escapes
                .iter()
                .filter_map(|&(offset, address)| {
                    outer_of(offset).map(|(outer, _)| (outer, offset, address))
                })
                .collect();
            let object_end = |offset: i64| {
                // The use-types layer: a pointer to a character (`char *`,
                // `WCHAR *`) is the start of a string buffer the callee may
                // fill, not one character: only a type of 4 bytes or more
                // sizes the object.
                let typed = frame
                    .and_then(|frame| (frame.typed_slot)(offset))
                    .filter(|&bits| !use_types || bits >= 32)
                    .map(|bits| i64::from(bits / 8));
                // The use-types layer: an object of the Microsoft x64 home
                // space ends at the next frame address let go or at the
                // home space's end, the bytes the caller reserved for this
                // function.
                let top = if home_space && in_home(offset, 1) {
                    HOME_END
                } else {
                    0
                };
                let aggregate = sized
                    .iter()
                    .find(|&&(from, _)| from == offset)
                    .map(|&(_, to)| to);
                match (typed, aggregate) {
                    (Some(bytes), _) => offset + bytes,
                    // At least the structure's bytes, and as before up
                    // to the next address let go of beyond them: the
                    // parameter may be the first of an array of the
                    // structure (`const struct timespec times[2]`).
                    (None, Some(end)) => lets_go
                        .iter()
                        .copied()
                        .find(|&other| other >= end)
                        .unwrap_or(top)
                        .min(top)
                        .max(end),
                    (None, None) => lets_go
                        .iter()
                        .copied()
                        .find(|&other| other > offset)
                        .unwrap_or(top)
                        .min(top),
                }
            };
            // The use-types layer over the struct-types layer: stores of 0
            // that write several fields or objects, as their pieces.
            if use_types && structs.is_some() {
                let extents: Vec<(i64, i64)> = lets_go
                    .iter()
                    .filter(|&&offset| outer_of(offset).is_none())
                    .map(|&offset| (offset, object_end(offset)))
                    .collect();
                let inner: Vec<i64> = inner_all.iter().map(|&(_, offset, _)| offset).collect();
                zero_splits = split_zero_stores(&mut touches, &extents, &inner);
                for split in &zero_splits {
                    let whole = touches
                        .iter()
                        .find(|touch| touch.id == split.store)
                        .map(|touch| touch.address);
                    let bits = ((split.end - split.start) * 8) as u16;
                    if let Some(position) = accesses.iter().position(|&(place, width, address)| {
                        place == Place::Frame(split.start)
                            && width == bits
                            && Some(address) == whole
                    }) {
                        accesses.remove(position);
                    }
                }
            }
            let frame_accesses: Vec<(i64, u16)> = accesses
                .iter()
                .filter_map(|&(place, bits, _)| match place {
                    Place::Frame(offset) => Some((offset, bits)),
                    Place::Global(_) => None,
                })
                .chain(
                    zero_splits
                        .iter()
                        .flat_map(|split| split.pieces.iter().copied()),
                )
                .collect();
            for &(offset, address) in &escapes {
                // An address inside a sized object is let go of with it.
                if outer_of(offset).is_some() {
                    continue;
                }
                let end = object_end(offset);
                let inner: Vec<i64> = inner_all
                    .iter()
                    .filter(|&&(outer, ..)| outer == offset)
                    .map(|&(_, at, _)| at)
                    .collect();
                let mut widths: Vec<u16> = Vec::new();
                let mut elsewhere = false;
                for &(at, bits) in &frame_accesses {
                    let last = at + i64::from(bits / 8);
                    if at == offset {
                        widths.push(bits);
                    } else if at < end && last > offset {
                        elsewhere = true;
                    }
                }
                widths.sort_unstable();
                widths.dedup();
                match widths[..] {
                    // The slot is the whole object: C passes the address
                    // of an object of exactly the bytes the callee may use.
                    [bits]
                        if !elsewhere
                            && offset + i64::from(bits / 8) == end
                            && inner.is_empty() =>
                    {
                        taken.push((offset, bits, address));
                    }
                    _ => {
                        let whole = (i128::from(offset), i128::from(end.max(offset + 1)));
                        if !use_types || structs.is_none() {
                            refused.push(whole);
                            continue;
                        }
                        if let Some(known) = objects.iter_mut().find(|known| known.offset == offset)
                        {
                            known.escapes.push(address);
                            continue;
                        }
                        // Decided for an earlier use of the address.
                        if no_object.contains(&offset) {
                            continue;
                        }
                        let home = home_space && in_home(offset, 1);
                        let uses = integer_uses
                            .iter()
                            .filter(|&&at| at == offset || inner.contains(&at))
                            .count()
                            + compared.iter().filter(|&&(at, _)| at == offset).count();
                        // An address inside whose own aggregate would
                        // reach past the object's end: the sizes disagree.
                        let fits = !sized
                            .iter()
                            .any(|&(from, to)| from > offset && from < end && to > end);
                        let plan = if fits {
                            frame_object(offset, end, home, uses, &touches, &compared, &inner)
                        } else {
                            None
                        };
                        match plan {
                            // One slot that is the whole object, read
                            // also at its low bits.
                            Some(fields)
                                if fields.len() == 1
                                    && fields[0].offset == 0
                                    && fields[0].bits <= 64
                                    && offset + i64::from(fields[0].bits / 8) == end =>
                            {
                                taken.push((offset, fields[0].bits, address));
                                if !narrow_taken.contains(&offset) {
                                    narrow_taken.push(offset);
                                }
                            }
                            Some(fields) => {
                                refused.push(whole);
                                objects.push(ObjectPlan {
                                    offset,
                                    end,
                                    fields,
                                    escapes: vec![address],
                                    inner: inner_all
                                        .iter()
                                        .filter(|&&(outer, ..)| outer == offset)
                                        .map(|&(_, at, address)| (address, at))
                                        .collect(),
                                });
                            }
                            None => {
                                refused.push(whole);
                                no_object.push(offset);
                            }
                        }
                    }
                }
            }
            inferred.escapes_assumed = true;
        }
        // The candidate places, each with one width.
        let mut named: Vec<Named> = Vec::new();
        // Further widths of frame places (exact casts).
        let mut multi: Vec<(Place, u16)> = Vec::new();
        // Places whose narrower loads read the low bits of one wide object.
        let mut narrowed: Vec<Place> = Vec::new();
        // A taken slot read also at its low bits: the object's width first.
        for &(offset, bits, _) in &taken {
            if narrow_taken.contains(&offset) && !narrowed.contains(&Place::Frame(offset)) {
                named.push(Named {
                    place: Place::Frame(offset),
                    bits,
                    taken: true,
                    split: false,
                });
                narrowed.push(Place::Frame(offset));
            }
        }
        let low_bits = narrowed.clone();
        let mut add = |place: Place, bits: u16, is_taken: bool| {
            let candidate = Named {
                place,
                bits,
                taken: is_taken,
                split: false,
            };
            match named.iter_mut().find(|known| known.place == place) {
                Some(known) if known.bits == bits => known.taken |= is_taken,
                // A narrower load of such a slot (`frame_object` saw that
                // every narrower access is a load).
                Some(known) if bits < known.bits && low_bits.contains(&place) => {}
                Some(known) => {
                    // The exact-casts layer: a frame slot reused at several
                    // integer widths is decided below, by what each load
                    // reads.
                    let reused = exact
                        && matches!(place, Place::Frame(_))
                        && !is_taken
                        && !known.taken
                        && matches!(bits, 8 | 16 | 32 | 64)
                        && matches!(known.bits, 8 | 16 | 32 | 64);
                    if reused {
                        multi.push((place, bits));
                    } else {
                        refused.push(known.bytes());
                        refused.push(candidate.bytes());
                    }
                }
                None => named.push(candidate),
            }
        };
        for &(place, bits, _) in &accesses {
            add(place, bits, false);
        }
        for &(offset, bits, ..) in &taken {
            add(Place::Frame(offset), bits, true);
        }
        // A place reused at several widths: each width is a slot of its
        // own, provided no access of it is taken and every load reads the
        // store of its own width (`reads_other_writes`, below).
        multi.sort_unstable_by_key(|&(place, bits)| (place_key(place), bits));
        multi.dedup();
        let mut splits: Vec<Named> = Vec::new();
        for known in named.iter_mut() {
            let extra: Vec<u16> = multi
                .iter()
                .filter(|&&(place, bits)| place == known.place && bits != known.bits)
                .map(|&(_, bits)| bits)
                .collect();
            if extra.is_empty() {
                continue;
            }
            if known.taken {
                refused.push(known.bytes());
                for &bits in &extra {
                    refused.push(Named { bits, ..*known }.bytes());
                }
                continue;
            }
            // The use-types layer: a slot every store of which has one
            // width, and every narrower access of which is a load, is one
            // object of that width; a narrower load reads its low bits
            // (little-endian, the only order `named_memory` runs for),
            // `(uint32_t)local_208`.
            let wide = extra.iter().copied().fold(known.bits, u16::max);
            if use_types
                && let (Some(sp), Place::Frame(offset)) = (sp, known.place)
                && self.stores_only_at(sp, offset, wide)
            {
                known.bits = wide;
                narrowed.push(known.place);
                continue;
            }
            known.split = true;
            for bits in extra {
                splits.push(Named {
                    place: known.place,
                    bits,
                    taken: false,
                    split: true,
                });
            }
        }
        named.extend(splits);
        if let Some(frame) = frame {
            for &(offset, size) in &frame.buffers {
                refused.push((i128::from(offset), i128::from(offset) + i128::from(size)));
            }
        }
        let overlaps = |a: (i128, i128), b: (i128, i128)| a.0 < b.1 && b.0 < a.1;
        let frame_part = |named: &Named| matches!(named.place, Place::Frame(_));
        let all = named.clone();
        named.retain(|candidate| {
            let bytes = candidate.bytes();
            let below = match candidate.place {
                // A home-space slot the text only stores to is kept as
                // memory: what reads it is outside the text, such as the
                // target of a thunk's jump, which finds the arguments
                // spilled there.
                Place::Frame(offset) => {
                    bytes.1 <= 0
                        || home_space
                            && in_home(offset, i64::from(candidate.bits / 8))
                            && (candidate.taken || read_places.contains(&offset))
                }
                Place::Global(_) => true,
            };
            // The use-types layer: a slot of 128 bits (a spilled vector
            // register) is a `uint128_t` local by the same rules.
            below
                && (matches!(candidate.bits, 8 | 16 | 32 | 64)
                    || (use_types && candidate.bits == 128))
                && !refused.iter().any(|&other| overlaps(bytes, other))
                && !all.iter().any(|other| {
                    other.place != candidate.place
                        && frame_part(other) == frame_part(candidate)
                        && overlaps(bytes, other.bytes())
                })
        });
        // Every load of a slot whose address is not taken is preceded on
        // every path by a store to it.
        let uninitialised = if exact {
            self.reads_other_writes(&named, sp)
        } else {
            self.read_before_written(&named, sp)
        };
        named.retain(|candidate| candidate.taken || !uninitialised.contains(&candidate.place));
        // The use-types layer: the objects that overlap nothing else, and
        // the split stores of 0 every piece of which is one of their
        // fields or a whole taken slot. A store with a piece that is
        // neither is printed whole, as memory, and so is all it writes.
        let mut objects = self.sound_objects(objects, &named, frame, inferred.structs.len());
        loop {
            let before = zero_splits.len();
            let mut memory: Vec<(i64, i64)> = Vec::new();
            zero_splits.retain(|split| {
                let printed = split.pieces.iter().all(|&(at, bits)| {
                    named.iter().any(|slot| {
                        slot.taken
                            && !slot.split
                            && slot.place == Place::Frame(at)
                            && slot.bits == bits
                    }) || objects.iter().any(|object| {
                        at >= object.offset
                            && at < object.end
                            && object.fields.iter().any(|field| {
                                field.offset == (at - object.offset) as u64 && field.bits == bits
                            })
                    })
                });
                if !printed {
                    memory.push((split.start, split.end));
                }
                printed
            });
            if zero_splits.len() == before {
                break;
            }
            let written =
                |from: i64, to: i64| memory.iter().any(|&(start, end)| from < end && start < to);
            named.retain(|slot| match slot.place {
                Place::Frame(offset) => !written(offset, offset + i64::from(slot.bits / 8)),
                Place::Global(_) => true,
            });
            objects.retain(|object| !written(object.offset, object.end));
        }
        for (index, candidate) in named.iter().enumerate() {
            for &(place, bits, address) in &accesses {
                if place == candidate.place && bits == candidate.bits {
                    if candidate.split {
                        inferred.split_at.insert((address, bits), index);
                    } else {
                        inferred.named_at.insert(address, index);
                    }
                } else if place == candidate.place
                    && bits < candidate.bits
                    && narrowed.contains(&place)
                {
                    inferred.narrow_at.insert((address, bits), index);
                }
            }
            for &(offset, _, address) in &taken {
                if Place::Frame(offset) == candidate.place {
                    inferred.named_at.insert(address, index);
                    inferred.taken.insert(address);
                }
            }
            // The use-types layer: a slot whose address is passed where a
            // prototype gives it an unsigned library type of the slot's
            // width (`LPDWORD`) is declared with that type (`DWORD`). Its
            // values are the same bits, read the same way.
            if let (Some(frame), Place::Frame(offset)) = (frame, candidate.place)
                && candidate.taken
                && !candidate.split
                && let Some((spelling, bits)) = (frame.slot_type)(offset)
                && bits == candidate.bits
            {
                inferred.named_types.insert(index, spelling);
            }
        }
        inferred.named = named;
        // The use-types layer: a frame address the text compares, at a
        // taken slot's start, is the slot's address there too.
        if use_types {
            for &(offset, address) in &compared {
                if let Some(index) = inferred
                    .named
                    .iter()
                    .position(|named| named.taken && named.place == Place::Frame(offset))
                {
                    inferred.named_at.insert(address, index);
                    inferred.taken.insert(address);
                }
            }
        }
        if let Some(entry) = structs {
            self.declare_objects(entry, objects, &touches, &compared, inferred);
            // Each piece of a split store of 0: a taken slot, or a field
            // of an object.
            for split in &zero_splits {
                let targets: Option<Vec<(usize, Option<StructField>)>> = split
                    .pieces
                    .iter()
                    .map(|&(at, bits)| inferred.zero_target(at, bits))
                    .collect();
                if let Some(targets) = targets {
                    inferred.zero_stores.insert(split.store, targets);
                }
            }
        }
        if use_types && let Some(frame) = frame {
            self.forward_spills(frame, &narrowed, inferred);
        }
    }

    /// The use-types layer over the struct-types layer: the planned frame
    /// objects that overlap no other object, no named slot and no stack
    /// buffer, as many as the function may still declare structures. The
    /// others stay memory.
    fn sound_objects(
        &self,
        objects: Vec<ObjectPlan>,
        named: &[Named],
        frame: Option<&FrameInputs<'_>>,
        declared: usize,
    ) -> Vec<ObjectPlan> {
        if objects.is_empty() {
            return objects;
        }
        let overlaps = |a: (i64, i64), b: (i64, i64)| a.0 < b.1 && b.0 < a.1;
        let mut others: Vec<(i64, i64)> = named
            .iter()
            .filter_map(|named| match named.place {
                Place::Frame(offset) => Some((offset, offset + i64::from(named.bits / 8))),
                Place::Global(_) => None,
            })
            .collect();
        if let Some(frame) = frame {
            others.extend(
                frame
                    .buffers
                    .iter()
                    .map(|&(offset, size)| (offset, offset.saturating_add(size as i64))),
            );
        }
        let extents: Vec<(i64, i64)> = objects
            .iter()
            .map(|object| (object.offset, object.end))
            .collect();
        let room = super::structs::MAX_STRUCTS.saturating_sub(declared);
        objects
            .into_iter()
            .enumerate()
            .filter(|&(position, _)| {
                let extent = extents[position];
                !others.iter().any(|&other| overlaps(extent, other))
                    && !extents
                        .iter()
                        .enumerate()
                        .any(|(other, &bytes)| other != position && overlaps(extent, bytes))
            })
            .map(|(_, object)| object)
            .take(room)
            .collect()
    }

    /// The use-types layer over the struct-types layer: the frame objects
    /// of several fields (`frame_object`, `sound_objects`) as the text
    /// declares them: one structure and one local each.
    fn declare_objects(
        &self,
        entry: u64,
        objects: Vec<ObjectPlan>,
        accesses: &[FrameAccess],
        compared: &[(i64, ValueId)],
        inferred: &mut Inferred,
    ) {
        for object in objects {
            let structure = inferred.structs.len();
            let name = format!("s_{entry:x}_{}", structure + 1);
            let index = inferred.named.len();
            inferred.named.push(Named {
                place: Place::Frame(object.offset),
                // No access is the whole object.
                bits: 0,
                taken: true,
                split: false,
            });
            inferred.named_types.insert(index, format!("struct {name}"));
            inferred.objects.insert(index, structure);
            let mut printed = 0;
            for access in accesses {
                if !access.silent && access.offset >= object.offset && access.offset < object.end {
                    // A piece of a split store is printed with its store
                    // (`Inferred::zero_stores`).
                    if access.piece == 0 {
                        let at = (access.offset - object.offset) as u64;
                        inferred.object_at.insert(access.address, (index, at));
                    }
                    printed += usize::from(access.piece < 2);
                }
            }
            for &address in object.escapes.iter().chain(
                compared
                    .iter()
                    .filter(|&&(at, _)| at == object.offset)
                    .map(|(_, address)| address),
            ) {
                inferred.named_at.insert(address, index);
                inferred.taken.insert(address);
            }
            // An address inside the object: the address of the field
            // that starts there.
            for &(address, at) in &object.inner {
                let within = (at - object.offset) as u64;
                if let Some(field) = object.fields.iter().find(|field| field.offset == within) {
                    inferred.named_at.insert(address, index);
                    inferred.taken.insert(address);
                    inferred.inner_fields.insert(address, *field);
                }
            }
            inferred.structs.push(super::structs::StructDef {
                name,
                fields: object.fields,
                accesses: printed,
                size: (object.end - object.offset) as u64,
            });
        }
    }

    /// The use-types layer: a named frame slot whose only store spills the
    /// entry value of a register, at the slot's width, is read as that
    /// entry value. The slot is no object any callee reaches (it is
    /// named), every load of it reads that store on every path (named
    /// slots are stored before they are read), and an entry value never
    /// changes; so each load prints as the entry value and the store
    /// prints nothing: `llistxattr(path, rdx, rcx)` for a spill of rdx.
    /// Only an entry value that prints as a plain integer of the slot's
    /// width is used, so the readers see the type they saw.
    fn forward_spills(&self, frame: &FrameInputs<'_>, narrowed: &[Place], inferred: &mut Inferred) {
        let function = self.function;
        for (index, named) in inferred.named.iter().enumerate() {
            if !matches!(named.place, Place::Frame(_))
                || named.taken
                || named.bits > 64
                || named.split
                || narrowed.contains(&named.place)
                || inferred.named_types.contains_key(&index)
                || inferred.named_decls.contains_key(&index)
            {
                continue;
            }
            let mut store: Option<(ValueId, ValueId)> = None;
            let mut loads: Vec<ValueId> = Vec::new();
            let mut refused = false;
            for (id, value) in function.values.iter().enumerate() {
                let id = id as ValueId;
                let (address, bits) = match value.op {
                    Op::Load { addr, .. } => (addr, value.bits),
                    Op::Store { addr, v, .. } => (addr, function.value(v).bits),
                    _ => continue,
                };
                if inferred.named_at.get(&address) != Some(&index) {
                    continue;
                }
                if bits != named.bits {
                    refused = true;
                    break;
                }
                match value.op {
                    Op::Load { .. } => loads.push(id),
                    Op::Store { v, .. } if store.is_none() => store = Some((id, v)),
                    _ => {
                        refused = true;
                        break;
                    }
                }
            }
            let Some((store, entry)) = store.filter(|_| !refused && !loads.is_empty()) else {
                continue;
            };
            let Op::LiveIn(register) = function.value(entry).op else {
                continue;
            };
            if function.value(entry).class != Class::Int
                || inferred.params.contains_key(&register)
                || !(frame.plain_entry)(register)
            {
                continue;
            }
            for load in loads {
                inferred.forwarded.insert(load, entry);
            }
            inferred.forwarded_stores.push(store);
        }
    }

    /// The exact-casts layer's form of [`Pass::read_before_written`]: the
    /// frame places among `named` some load of which reads, on some path,
    /// no store, or a last store to the place of another width. A place
    /// passes when every load of each width reads, on every path, a last
    /// store to the place made at that width: its widths then hold the
    /// values of separate objects, one per width.
    fn reads_other_writes(&self, named: &[Named], sp: Option<VarId>) -> Vec<Place> {
        const NONE: u16 = 0;
        const CONFLICT: u16 = u16::MAX;
        let Some(sp) = sp else {
            return Vec::new();
        };
        let function = self.function;
        // The places, each with its widths.
        let mut places: Vec<(i64, Vec<u16>)> = Vec::new();
        for candidate in named.iter().filter(|candidate| !candidate.taken) {
            if let Place::Frame(offset) = candidate.place {
                match places.iter_mut().find(|(at, _)| *at == offset) {
                    Some((_, widths)) => widths.push(candidate.bits),
                    None => places.push((offset, vec![candidate.bits])),
                }
            }
        }
        if places.is_empty() {
            return Vec::new();
        }
        let place_of = |address: ValueId, bits: u16| {
            let offset = calls::entry_stack_offset(function, address, sp)?;
            places
                .iter()
                .position(|(at, widths)| *at == offset && widths.contains(&bits))
        };
        // The width of the last store to each place, NONE before any, and
        // CONFLICT where paths disagree.
        let blocks = &function.blocks;
        let mut out: Vec<Option<Vec<u16>>> = vec![None; blocks.len()];
        let mut bad = vec![false; places.len()];
        for round in 0..=blocks.len() + 1 {
            let mut changed = false;
            for (index, block) in blocks.iter().enumerate() {
                let mut current = if index == 0 {
                    vec![NONE; places.len()]
                } else {
                    let mut meet: Option<Vec<u16>> = None;
                    for &pred in &block.preds {
                        if let Some(Some(set)) = out.get(pred as usize) {
                            meet = Some(match meet {
                                None => set.clone(),
                                Some(known) => known
                                    .iter()
                                    .zip(set)
                                    .map(|(a, b)| if a == b { *a } else { CONFLICT })
                                    .collect(),
                            });
                        }
                    }
                    match meet {
                        Some(meet) => meet,
                        None => continue,
                    }
                };
                for &id in &block.body {
                    let value = function.value(id);
                    match value.op {
                        Op::Store { addr, v, .. } => {
                            let bits = function.value(v).bits;
                            if let Some(place) = place_of(addr, bits) {
                                current[place] = bits;
                            }
                        }
                        Op::Load { addr, .. } => {
                            if let Some(place) = place_of(addr, value.bits)
                                && current[place] != value.bits
                                && round > 0
                            {
                                bad[place] = true;
                            }
                        }
                        _ => {}
                    }
                }
                if out[index].as_ref() != Some(&current) {
                    out[index] = Some(current);
                    changed = true;
                }
            }
            if !changed && round > 0 {
                break;
            }
        }
        places
            .iter()
            .zip(bad)
            .filter(|(_, bad)| *bad)
            .map(|(&(offset, _), _)| Place::Frame(offset))
            .collect()
    }

    /// Whether every store to the frame bytes at `offset` is a store of
    /// `wide` bits at exactly that offset, and every load at the offset,
    /// of `wide` bits or fewer, reads on every path a store made there
    /// before it: the narrower loads then read the low bits of the value
    /// the last store wrote.
    fn stores_only_at(&self, sp: VarId, offset: i64, wide: u16) -> bool {
        let function = self.function;
        let bytes = i64::from(wide / 8);
        let overlapping = |address: ValueId, width: u16| {
            calls::entry_stack_offset(function, address, sp).map(|at| {
                let end = at + i64::from(width.div_ceil(8));
                (at, at < offset + bytes && offset < end)
            })
        };
        for value in &function.values {
            match value.op {
                Op::Store { addr, v, .. } => {
                    let width = function.value(v).bits;
                    if let Some((at, true)) = overlapping(addr, width)
                        && (at != offset || width != wide)
                    {
                        return false;
                    }
                }
                Op::Load { addr, .. } => {
                    if let Some((at, true)) = overlapping(addr, value.bits)
                        && (at != offset || value.bits > wide)
                    {
                        return false;
                    }
                }
                _ => {}
            }
        }
        // Every load at the offset is preceded on every path by a store.
        let at_offset =
            |address: ValueId| calls::entry_stack_offset(function, address, sp) == Some(offset);
        let blocks = &function.blocks;
        let mut out: Vec<Option<bool>> = vec![None; blocks.len()];
        for round in 0..=blocks.len() + 1 {
            let mut changed = false;
            for (index, block) in blocks.iter().enumerate() {
                let mut stored = if index == 0 {
                    false
                } else {
                    let mut meet: Option<bool> = None;
                    for &pred in &block.preds {
                        if let Some(Some(set)) = out.get(pred as usize) {
                            meet = Some(meet.map_or(*set, |known| known && *set));
                        }
                    }
                    match meet {
                        Some(meet) => meet,
                        None => continue,
                    }
                };
                for &id in &block.body {
                    match function.value(id).op {
                        Op::Store { addr, .. } if at_offset(addr) => stored = true,
                        Op::Load { addr, .. } if at_offset(addr) && !stored && round > 0 => {
                            return false;
                        }
                        _ => {}
                    }
                }
                if out[index] != Some(stored) {
                    out[index] = Some(stored);
                    changed = true;
                }
            }
            if !changed && round > 0 {
                break;
            }
        }
        true
    }

    /// The frame slots among `named` some load reads on a path that has
    /// not stored them.
    fn read_before_written(&self, named: &[Named], sp: Option<VarId>) -> Vec<Place> {
        let Some(sp) = sp else {
            return Vec::new();
        };
        let function = self.function;
        let slots: Vec<(i64, u16)> = named
            .iter()
            .filter(|candidate| !candidate.taken)
            .filter_map(|candidate| match candidate.place {
                Place::Frame(offset) => Some((offset, candidate.bits)),
                Place::Global(_) => None,
            })
            .collect();
        if slots.is_empty() {
            return Vec::new();
        }
        let slot_of = |address: ValueId, bits: u16| {
            let offset = calls::entry_stack_offset(function, address, sp)?;
            slots.iter().position(|&slot| slot == (offset, bits))
        };
        let blocks = &function.blocks;
        let mut out: Vec<Option<Vec<bool>>> = vec![None; blocks.len()];
        let mut bad = vec![false; slots.len()];
        for round in 0..=blocks.len() + 1 {
            let mut changed = false;
            for (index, block) in blocks.iter().enumerate() {
                let mut current = if index == 0 {
                    vec![false; slots.len()]
                } else {
                    let mut meet: Option<Vec<bool>> = None;
                    for &pred in &block.preds {
                        if let Some(Some(set)) = out.get(pred as usize) {
                            meet = Some(match meet {
                                None => set.clone(),
                                Some(known) => {
                                    known.iter().zip(set).map(|(a, b)| *a && *b).collect()
                                }
                            });
                        }
                    }
                    match meet {
                        Some(meet) => meet,
                        None => continue,
                    }
                };
                for &id in &block.body {
                    let value = function.value(id);
                    match value.op {
                        Op::Store { addr, v, .. } => {
                            if let Some(slot) = slot_of(addr, function.value(v).bits) {
                                current[slot] = true;
                            }
                        }
                        Op::Load { addr, .. } => {
                            if let Some(slot) = slot_of(addr, value.bits)
                                && !current[slot]
                                && round > 0
                            {
                                bad[slot] = true;
                            }
                        }
                        _ => {}
                    }
                }
                if out[index].as_ref() != Some(&current) {
                    out[index] = Some(current);
                    changed = true;
                }
            }
            if !changed && round > 0 {
                break;
            }
        }
        slots
            .iter()
            .zip(bad)
            .filter(|(_, bad)| *bad)
            .map(|(&(offset, _), _)| Place::Frame(offset))
            .collect()
    }
}
