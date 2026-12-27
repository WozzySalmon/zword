//! Vector accesses of the Xbox 360 as what they are for: a slot of the
//! frame, an unaligned load, the load of three floats.
//!
//! `lvx` and `stvx` ignore the low four bits of their address, and the
//! compiler makes every other access from them and their relatives. This pass
//! runs after simplification and only rewrites values into equal ones.
//!
//! - The convention keeps `r1` a multiple of 16, so an access at a known
//!   offset from its entry value is an ordinary load or store.
//! - `vor(lvlx(p), lvrx(p + 16))`, and `vperm(lvx(p), lvx(p + 15), lvsl(p))`,
//!   are the 16 bytes at `p`.
//! - `vor(lvlx(p), vsldoi(r, r, 4))` with `r = lvrx(p + 12)` is the SDK's
//!   `XMLoadFloat3(p)`.
//! - A test of the bit a recording compare left in `cr6`, read with `mfocrf`
//!   and masked, is a test of the compare.

use crate::ir::{BinaryOp, CallConvention, PowerVectorKind as K, PowerVectorOp};

use super::calls::entry_stack_offset;
use super::emit::whole_byte_swap;
use super::hir::{Function, IntrinsicDef, IntrinsicId, Op, Pred, ValueId, ValueOp, VarId};

/// The vector operation a value is, with its arguments.
pub(crate) fn vector_operation(
    function: &Function,
    id: ValueId,
) -> Option<(PowerVectorOp, &[ValueId])> {
    let Op::Intrinsic { name, args } = &function.value(id).op else {
        return None;
    };
    match function.intrinsics.get(*name as usize) {
        Some(IntrinsicDef::Value {
            op: ValueOp::PowerVector { op },
        }) => Some((*op, args)),
        _ => None,
    }
}

fn constant(function: &Function, id: ValueId) -> Option<u128> {
    match function.value(id).op {
        Op::Const(value) => Some(value.get()),
        _ => None,
    }
}

/// `x` of an address `x & -bytes`.
fn group_of(function: &Function, address: ValueId, bytes: u16) -> Option<ValueId> {
    let value = function.value(address);
    let Op::Bin(BinaryOp::And, inner, mask) = value.op else {
        return None;
    };
    let wanted = u128::from(!u64::from(bytes - 1));
    (value.bits == 64 && constant(function, mask) == Some(wanted)).then_some(inner)
}

/// A vector store as the SDK's intrinsic has it: its name, the vector and
/// the address.
pub(crate) fn vector_store(
    function: &Function,
    id: ValueId,
) -> Option<(&'static str, ValueId, ValueId)> {
    let Op::Store { addr, v, .. } = function.value(id).op else {
        return None;
    };
    let bits = function.value(v).bits;
    let (stored, place) = if bits == 8 {
        (v, addr)
    } else {
        (
            whole_byte_swap(function, v)?,
            group_of(function, addr, bits / 8)?,
        )
    };
    let name = match vector_operation(function, stored) {
        Some((op, args)) if args.last() == Some(&place) => match op.kind {
            K::Stvebx => "__stvebx",
            K::Stvehx => "__stvehx",
            K::Stvewx => "__stvewx",
            K::Stvlx => "__stvlx",
            K::Stvrx => "__stvrx",
            _ => return None,
        },
        _ if bits == 128 => return Some(("__stvx", stored, place)),
        _ => return None,
    };
    let (_, args) = vector_operation(function, stored)?;
    // The vector is the argument before the address.
    Some((name, args[args.len().checked_sub(2)?], place))
}

/// What one bit of a value is.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Bit {
    Zero,
    /// What a recording vector compare left in `cr6`.
    Lanes(ValueId),
}

/// Bit `at` of `id`, looked for through shifts, masks and joins of bits;
/// `None` for anything else.
fn bit(function: &Function, id: ValueId, at: u16, depth: u8) -> Option<Bit> {
    let value = function.value(id);
    if at >= value.bits {
        return Some(Bit::Zero);
    }
    let depth = depth.checked_sub(1)?;
    let shift = |by: ValueId| constant(function, by).and_then(|by| u16::try_from(by).ok());
    match value.op {
        Op::Const(value) => (value.get() >> at & 1 == 0).then_some(Bit::Zero),
        Op::Bin(BinaryOp::Or, a, b) => {
            match (bit(function, a, at, depth)?, bit(function, b, at, depth)?) {
                (Bit::Zero, other) | (other, Bit::Zero) => Some(other),
                _ => None,
            }
        }
        Op::Bin(BinaryOp::And, a, mask) => match constant(function, mask)? >> at & 1 {
            0 => Some(Bit::Zero),
            _ => bit(function, a, at, depth),
        },
        Op::Bin(BinaryOp::ShiftLeft, a, by) => match at.checked_sub(shift(by)?) {
            None => Some(Bit::Zero),
            Some(at) => bit(function, a, at, depth),
        },
        Op::Bin(BinaryOp::ShiftRight, a, by) => {
            bit(function, a, at.checked_add(shift(by)?)?, depth)
        }
        Op::Ext { signed: false, v } => bit(function, v, at, depth),
        Op::Extract { lo, v } => bit(function, v, at + u16::from(lo), depth),
        Op::Intrinsic { .. } => match vector_operation(function, id)?.0.kind {
            K::AllLanes | K::NoLanes => Some(Bit::Lanes(id)),
            _ => None,
        },
        _ => None,
    }
}

/// The one compare bit a value is made of, when all of its others are zero.
fn only_bit(function: &Function, id: ValueId) -> Option<ValueId> {
    let mut found = None;
    for at in 0..function.value(id).bits {
        match (bit(function, id, at, 12)?, found) {
            (Bit::Zero, _) => {}
            (Bit::Lanes(lanes), None) => found = Some(lanes),
            (Bit::Lanes(_), Some(_)) => return None,
        }
    }
    found
}

/// An address as a value and a constant added to it.
fn split(function: &Function, address: ValueId) -> (Option<ValueId>, u64) {
    match function.value(address).op {
        Op::Const(value) => (None, value.get() as u64),
        Op::Bin(BinaryOp::Add, base, offset) => match constant(function, offset) {
            Some(offset) => (Some(base), offset as u64),
            None => (Some(address), 0),
        },
        _ => (Some(address), 0),
    }
}

/// `later - earlier`, when both are the same value and a constant.
fn distance(function: &Function, earlier: ValueId, later: ValueId) -> Option<u64> {
    let (a, x) = split(function, earlier);
    let (b, y) = split(function, later);
    (a == b).then(|| y.wrapping_sub(x))
}

/// What a value is to be replaced with.
enum Change {
    Forward(ValueId),
    Operation(Op),
    /// Whether this bit is zero.
    Clear(ValueId),
    /// A load in the target's byte order from this memory and address, made
    /// where the value `at` is: memory may change between there and here.
    Load {
        mem: ValueId,
        address: ValueId,
        at: ValueId,
    },
    /// The same with `XMLoadFloat3`.
    LoadFloat3 {
        mem: ValueId,
        address: ValueId,
        at: ValueId,
    },
}

pub(crate) fn run(function: &mut Function, convention: Option<CallConvention>) {
    if convention != Some(CallConvention::Xbox360)
        || !function.intrinsics.iter().any(|def| {
            matches!(
                def,
                IntrinsicDef::Value {
                    op: ValueOp::PowerVector { .. }
                }
            )
        })
    {
        return;
    }
    // Whether any vector compare is recorded.
    let lanes = function.intrinsics.iter().any(|def| {
        matches!(def, IntrinsicDef::Value { op: ValueOp::PowerVector { op } }
            if matches!(op.kind, K::AllLanes | K::NoLanes))
    });
    let sp = (0..function.vars.len() as VarId).find(|&var| function.var_is(var, "ppc_r1"));
    let offset = |function: &Function, address: ValueId| entry_stack_offset(function, address, sp?);
    let mut forward = std::collections::BTreeMap::new();
    // New values by the value they are placed before.
    let mut placed: std::collections::BTreeMap<ValueId, Vec<ValueId>> = Default::default();
    for id in 0..function.values.len() as ValueId {
        let change = match &function.value(id).op {
            Op::Bin(BinaryOp::And, inner, _) => {
                let inner = *inner;
                [16, 4, 2]
                    .into_iter()
                    .find(|&bytes| group_of(function, id, bytes).is_some())
                    .filter(|&bytes| {
                        offset(function, inner)
                            .is_some_and(|offset| offset.rem_euclid(i64::from(bytes)) == 0)
                    })
                    .map(|_| Change::Forward(inner))
            }
            Op::Cmp {
                pred: pred @ (Pred::Eq | Pred::Ne),
                a,
                b,
            } if lanes && constant(function, *b) == Some(0) => {
                only_bit(function, *a).map(|bit| match pred {
                    Pred::Ne => Change::Forward(bit),
                    _ => Change::Clear(bit),
                })
            }
            Op::Intrinsic { .. } => vector_operation(function, id)
                .and_then(|(op, args)| vector_change(function, id, op, args, &offset)),
            _ => None,
        };
        let mut place = |function: &mut Function, op: Op, bits: u16, at: ValueId| {
            let mut value = function.value(at).clone();
            value.op = op;
            value.bits = bits;
            let new = function.values.len() as ValueId;
            function.values.push(value);
            placed.entry(at).or_default().push(new);
            new
        };
        match change {
            None => {}
            Some(Change::Forward(target)) => {
                forward.insert(id, target);
            }
            Some(Change::Operation(op)) => function.values[id as usize].op = op,
            Some(Change::Clear(bit)) => {
                let zero = place(function, Op::constant(0), 1, id);
                function.values[id as usize].op = Op::Cmp {
                    pred: Pred::Eq,
                    a: bit,
                    b: zero,
                };
            }
            Some(Change::Load { mem, address, at }) => {
                let loaded = place(function, Op::Load { mem, addr: address }, 128, at);
                let name = intrinsic(function, ValueOp::ByteSwap { lane_bits: 128 });
                function.values[id as usize].op = Op::Intrinsic {
                    name,
                    args: Box::new([loaded]),
                };
            }
            Some(Change::LoadFloat3 { mem, address, at }) => {
                let op = PowerVectorOp::from(K::LoadFloat3);
                let name = intrinsic(function, ValueOp::PowerVector { op });
                let args = Box::new([mem, address]);
                let loaded = place(function, Op::Intrinsic { name, args }, 128, at);
                forward.insert(id, loaded);
            }
        }
    }
    if !placed.is_empty() {
        for block in &mut function.blocks {
            if block.body.iter().any(|id| placed.contains_key(id)) {
                block.body = std::mem::take(&mut block.body)
                    .into_iter()
                    .flat_map(|id| {
                        let mut run = placed.remove(&id).unwrap_or_default();
                        run.push(id);
                        run
                    })
                    .collect();
            }
        }
    }
    if !forward.is_empty() {
        let resolve = |mut id: ValueId| {
            while let Some(&target) = forward.get(&id) {
                id = target;
            }
            id
        };
        for value in &mut function.values {
            value.op.map_operands(resolve);
        }
        for block in &mut function.blocks {
            block.term.map_operands(resolve);
        }
    }
}

fn intrinsic(function: &mut Function, wanted: ValueOp) -> IntrinsicId {
    let known = function
        .intrinsics
        .iter()
        .position(|def| matches!(def, IntrinsicDef::Value { op } if *op == wanted));
    known.unwrap_or_else(|| {
        function.intrinsics.push(IntrinsicDef::Value { op: wanted });
        function.intrinsics.len() - 1
    }) as IntrinsicId
}

fn vector_change(
    function: &Function,
    id: ValueId,
    op: PowerVectorOp,
    args: &[ValueId],
    offset: &dyn Fn(&Function, ValueId) -> Option<i64>,
) -> Option<Change> {
    let part = |id: ValueId, kind: K| match vector_operation(function, id) {
        Some((op, args)) if op.kind == kind => Some(args),
        _ => None,
    };
    match (op.kind, args) {
        (K::Lvx, &[mem, address]) => {
            (offset(function, address)?.rem_euclid(16) == 0).then_some(Change::Load {
                mem,
                address,
                at: id,
            })
        }
        // The word of a vector at a known place of the frame.
        (K::Stvebx | K::Stvehx | K::Stvewx, &[vector, address]) => {
            let bits = op.result_bits();
            let place = offset(function, address)?.rem_euclid(16) as u16 & !(bits / 8 - 1);
            // Every element of a splat is the one it repeats.
            let (vector, place) = match vector_operation(function, vector) {
                Some((splat, &[source])) if splat.kind == K::Vspltw && bits == 32 => {
                    (source, 4 * (splat.immediates[0] as u16 & 3))
                }
                _ => (vector, place),
            };
            Some(Change::Operation(Op::Extract {
                lo: (128 - bits - 8 * place) as u8,
                v: vector,
            }))
        }
        (K::Vor, &[a, b]) => [(a, b), (b, a)].into_iter().find_map(|(left, right)| {
            let &[mem, from] = part(left, K::Lvlx)? else {
                return None;
            };
            if let Some(&[other, to]) = part(right, K::Lvrx) {
                return (other == mem && distance(function, from, to) == Some(16)).then_some(
                    Change::Load {
                        mem,
                        address: from,
                        at: left,
                    },
                );
            }
            // Rotated by one word: the third float's part.
            let rotated = part(right, K::Vsldoi)?;
            let (rotation, _) = vector_operation(function, right)?;
            let &[mem_right, to] = part(rotated[0], K::Lvrx)? else {
                return None;
            };
            (rotated[0] == rotated[1]
                && rotation.immediates[0] == 4
                && mem_right == mem
                && distance(function, from, to) == Some(12))
            .then_some(Change::LoadFloat3 {
                mem,
                address: from,
                at: left,
            })
        }),
        (K::Vperm, &[first, second, control]) => {
            let &[mem, from] = part(first, K::Lvx)? else {
                return None;
            };
            let &[other, to] = part(second, K::Lvx)? else {
                return None;
            };
            let &[place] = part(control, K::Lvsl)? else {
                return None;
            };
            // At 16 the second group is not looked at when `p` is aligned.
            (other == mem
                && distance(function, from, place) == Some(0)
                && matches!(distance(function, from, to), Some(15 | 16)))
            .then_some(Change::Load {
                mem,
                address: from,
                at: first,
            })
        }
        _ => None,
    }
}
