//! The return-types layer (`PassSet::RETURN_TYPES`, docs/pseudocode-semantics.md
//! "Return types"): a function whose every caller in the image ignores what
//! it leaves in the return registers is declared `void`.
//!
//! The value an x86-64 function leaves in RAX at a return is often no result
//! at all: the last store's source, a callee's result the function never
//! meant to pass on. Whether it is a result is decided at the callers, not in
//! the body, so the layer reads the callers' own instructions.
//!
//! The evidence is image-wide and observed ([`CallerIndex`]):
//!
//! - every direct call (`call rel32`) to the function's entry, found by
//!   scanning every executable byte of the image; a byte sequence that only
//!   looks like a call adds a call site to check, never removes one;
//! - every direct jump (`jmp`/`jcc` with an 8- or 32-bit displacement) to
//!   the entry: control reaching the entry by a jump returns to whoever
//!   called the jumping code, so each jump must be one of the function's own
//!   instructions (a loop back to its entry or its own tail recursion);
//! - every place that may take the entry's address: a RIP-relative `lea`, a
//!   64-bit immediate (`movabs`), a 32-bit immediate when the image's code
//!   lies below 4 GiB at a fixed address, any 64-bit value of the image's
//!   data segments, a PE relative virtual address in its data (exports,
//!   unwind handlers, exception tables) other than the exception directory's
//!   own function rows, the Control Flow Guard function table, an ELF
//!   relative relocation's addend, and the image's entry point. A function
//!   whose address may be taken has callers the image does not show (a
//!   callback, a virtual method, an export), so it gets no answer.
//!
//! At each call site the instructions after the call are followed on every
//! path (both arms of a branch, direct jumps, at most [`MAX_STEPS`]
//! instructions in all) until each of the registers a result may be returned
//! in (RAX, RDX, XMM0, XMM1, ST0) is overwritten or a call clobbers them. A
//! read of one of them before that is a use of the result; so is anything
//! the walk cannot follow: a return (the caller hands the value on), an
//! indirect jump, an undecodable byte, the end of the code, or the bound.
//! Only a function with at least one call site, no use at any of them and
//! no other way in is answered: its result is unread.
//!
//! Every `void` the layer prints is inferred and listed in the reply's
//! `library_types` metadata with the call sites it rests on (source
//! `callers`). A function the image's own name tables give a documented
//! prototype keeps it.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use iced_x86::{
    Code, Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory, Mnemonic,
    OpAccess, OpKind, Register,
};
use serde::{Deserialize, Serialize};

use crate::image::Image;

use super::calls::{Callee, CalleeSource};
use super::hir::{Function, RetLoc, Terminator};
use crate::ir::FunctionIr;

/// Executable bytes one index reads.
const MAX_CODE_BYTES: u64 = 256 << 20;
/// Data bytes one index reads.
const MAX_DATA_BYTES: u64 = 512 << 20;
/// ELF relative relocations one index reads; more leave no index.
const MAX_RELOCATIONS: usize = 1 << 24;
/// Rows of a PE Control Flow Guard function table one index reads.
const MAX_GUARD_ROWS: usize = 1 << 22;
/// Call sites one answer checks: a function called from more places gets
/// none.
pub const MAX_CALL_SITES: usize = 64;
/// Jumps to the entry one answer lists.
pub const MAX_JUMPS: usize = 16;
/// Instructions followed after one call site, on all paths together.
pub const MAX_STEPS: usize = 512;

/// Why a function's result is unread: the call sites the image holds, every
/// one of which overwrites the result registers before reading them, and the
/// jumps to its entry, which must be the function's own.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnreadResult {
    /// The addresses of the `call` instructions, ascending.
    pub calls: Vec<u64>,
    /// The addresses of the jumps to the entry, ascending.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub jumps: Vec<u64>,
    /// Some caller returns while XMM0 or ST0 may still hold what the
    /// function left there (`Outcome::float_handed_on`): the function is
    /// answered only if it never writes those registers itself.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub float_handed_on: bool,
}

/// The direct calls, direct jumps and possible address references of one
/// x86-64 image, read once from its bytes (see the module documentation).
#[derive(Debug, Default)]
pub struct CallerIndex {
    /// The executable segments' bytes, by start address, ascending.
    code: Vec<(u64, Vec<u8>)>,
    /// `(target, return address)` of every `call rel32`, sorted.
    calls: Vec<(u64, u64)>,
    /// `(target, jump address)` of every direct jump, sorted.
    jumps: Vec<(u64, u64)>,
    /// Addresses some instruction or datum may take, sorted.
    taken: Vec<u64>,
    /// The index of an R5900 or 32-bit PowerPC image, which answers in
    /// place of the x86-64 fields above (`console`).
    console: Option<Box<console::ConsoleIndex>>,
}

/// The facts of a PE32+ image the index needs: its base, and the exception
/// directory, whose rows name every function without taking its address.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeLayout {
    pub image_base: u64,
    pub exception_directory: Option<Range<u64>>,
}

impl CallerIndex {
    /// The index of an x86-64 PE or ELF image; `None` for any other image,
    /// or when a bound is reached or a read fails (no answer is then
    /// better than one that missed a caller).
    pub fn build(image: &Image) -> Option<Self> {
        if let Some(console) = console::ConsoleIndex::build(image) {
            return Some(Self {
                console: Some(Box::new(console)),
                ..Self::default()
            });
        }
        if image.info.architecture != "x86_64" {
            return None;
        }
        let pe = match image.info.format.as_str() {
            "pe" => Some(image.pe64_layout()?),
            "elf" => None,
            _ => return None,
        };
        let mut code: Vec<(u64, Vec<u8>)> = Vec::new();
        let mut data: Vec<(u64, Vec<u8>)> = Vec::new();
        let (mut code_bytes, mut data_bytes) = (0u64, 0u64);
        for (index, segment) in image.info.segments.iter().enumerate() {
            let backed = segment.file_size.min(segment.memory_size);
            if backed == 0 {
                continue;
            }
            if segment.executable {
                code_bytes = code_bytes.checked_add(backed)?;
                if code_bytes > MAX_CODE_BYTES {
                    return None;
                }
                let mut bytes = Vec::with_capacity(backed as usize);
                while (bytes.len() as u64) < backed {
                    let at = segment.address.checked_add(bytes.len() as u64)?;
                    let want = (backed - bytes.len() as u64).min(64 * 1024) as usize;
                    let chunk = image.read_code(at, want).ok()?;
                    if chunk.is_empty() {
                        break;
                    }
                    bytes.extend_from_slice(&chunk);
                }
                code.push((segment.address, bytes));
            } else if segment.readable {
                data_bytes = data_bytes.checked_add(backed)?;
                if data_bytes > MAX_DATA_BYTES {
                    return None;
                }
                let mut bytes = Vec::with_capacity(backed as usize);
                while (bytes.len() as u64) < backed {
                    let want = (backed - bytes.len() as u64).min(64 * 1024) as usize;
                    let chunk = image
                        .read_data_chunk(index, bytes.len() as u64, want)
                        .ok()?;
                    if chunk.is_empty() {
                        break;
                    }
                    bytes.extend_from_slice(&chunk);
                }
                data.push((segment.address, bytes));
            }
        }
        if code.is_empty() {
            return None;
        }
        code.sort_by_key(|(start, _)| *start);
        let lowest = image
            .info
            .segments
            .iter()
            .filter(|segment| segment.memory_size != 0)
            .map(|segment| segment.address)
            .min()
            .unwrap_or(0);
        let mut index = Self::scan(code, &data, pe.as_ref(), lowest);
        if let Some(entry) = image.info.entry {
            index.taken.push(entry);
        }
        if pe.is_some() {
            let (rows, more) = image.pe_guard_cf_functions(MAX_GUARD_ROWS).ok()?;
            if more {
                return None;
            }
            index
                .taken
                .extend(rows.into_iter().map(|(address, _)| address));
        } else {
            let (relocations, more) = image.elf_relative_relocations(MAX_RELOCATIONS).ok()?;
            if more {
                return None;
            }
            index
                .taken
                .extend(relocations.into_iter().map(|(_, addend)| addend));
        }
        index.taken.sort_unstable();
        index.taken.dedup();
        Some(index)
    }

    /// The index of the given executable and data bytes (see
    /// [`build`](Self::build)); `lowest` is the lowest mapped address.
    pub fn scan(
        code: Vec<(u64, Vec<u8>)>,
        data: &[(u64, Vec<u8>)],
        pe: Option<&PeLayout>,
        lowest: u64,
    ) -> Self {
        let ranges: Vec<Range<u64>> = code
            .iter()
            .map(|(start, bytes)| *start..start.saturating_add(bytes.len() as u64))
            .collect();
        let executable = |address: u64| ranges.iter().any(|range| range.contains(&address));
        let highest = ranges.iter().map(|range| range.end).max().unwrap_or(0);
        // Code at a fixed address below 4 GiB may name an address in a
        // 32-bit immediate (`mov edi, offset f`, `push offset f`).
        let absolute32 = lowest >= 0x10000 && highest <= u64::from(u32::MAX);
        let mut calls = Vec::new();
        let mut jumps = Vec::new();
        let mut taken = Vec::new();
        for (start, bytes) in &code {
            let at = |offset: usize| start.wrapping_add(offset as u64);
            let rel32 = |offset: usize| -> Option<i64> {
                Some(i64::from(i32::from_le_bytes(
                    bytes.get(offset..offset + 4)?.try_into().ok()?,
                )))
            };
            for offset in 0..bytes.len() {
                let byte = bytes[offset];
                match byte {
                    0xe8 | 0xe9 => {
                        if let Some(displacement) = rel32(offset + 1) {
                            let next = at(offset + 5);
                            let target = next.wrapping_add_signed(displacement);
                            if executable(target) {
                                if byte == 0xe8 {
                                    calls.push((target, next));
                                } else {
                                    jumps.push((target, at(offset)));
                                }
                            }
                        }
                    }
                    0xeb | 0x70..=0x7f => {
                        if let Some(&displacement) = bytes.get(offset + 1) {
                            let target =
                                at(offset + 2).wrapping_add_signed(i64::from(displacement as i8));
                            if executable(target) {
                                jumps.push((target, at(offset)));
                            }
                        }
                    }
                    0x0f => {
                        if let Some(0x80..=0x8f) = bytes.get(offset + 1)
                            && let Some(displacement) = rel32(offset + 2)
                        {
                            let target = at(offset + 6).wrapping_add_signed(displacement);
                            if executable(target) {
                                jumps.push((target, at(offset)));
                            }
                        }
                    }
                    // `lea r, [rip + disp32]`: the only way x86-64 code
                    // computes a code address relative to itself.
                    0x8d => {
                        if let Some(modrm) = bytes.get(offset + 1)
                            && modrm & 0xc7 == 0x05
                            && let Some(displacement) = rel32(offset + 2)
                        {
                            let target = at(offset + 6).wrapping_add_signed(displacement);
                            if executable(target) {
                                taken.push(target);
                            }
                        }
                    }
                    // `movabs r64, imm64`.
                    0x48..=0x4f => {
                        if let Some(0xb8..=0xbf) = bytes.get(offset + 1)
                            && let Some(value) = bytes.get(offset + 2..offset + 10)
                        {
                            let value = u64::from_le_bytes(value.try_into().expect("eight bytes"));
                            if executable(value) {
                                taken.push(value);
                            }
                        }
                    }
                    _ => {}
                }
                if absolute32 && let Some(value) = bytes.get(offset..offset + 4) {
                    let value =
                        u64::from(u32::from_le_bytes(value.try_into().expect("four bytes")));
                    if executable(value) {
                        taken.push(value);
                    }
                }
            }
        }
        for (start, bytes) in data {
            let mut offset = 0usize;
            while offset + 4 <= bytes.len() {
                let address = start.wrapping_add(offset as u64);
                if let Some(value) = bytes.get(offset..offset + 8) {
                    let value = u64::from_le_bytes(value.try_into().expect("eight bytes"));
                    if executable(value) {
                        taken.push(value);
                    }
                }
                if let Some(pe) = pe
                    && !pe
                        .exception_directory
                        .as_ref()
                        .is_some_and(|directory| directory.contains(&address))
                {
                    let rva = u32::from_le_bytes(
                        bytes[offset..offset + 4].try_into().expect("four bytes"),
                    );
                    let value = pe.image_base.wrapping_add(u64::from(rva));
                    if executable(value) {
                        taken.push(value);
                    }
                }
                offset += 4;
            }
        }
        calls.sort_unstable();
        jumps.sort_unstable();
        taken.sort_unstable();
        taken.dedup();
        Self {
            code,
            calls,
            jumps,
            taken,
            console: None,
        }
    }

    /// Whether the entry's result is unread (see the module documentation):
    /// the call sites and the jumps to the entry when it is, `None` when it
    /// may be read or the evidence does not say.
    pub fn unread_result(&self, entry: u64) -> Option<UnreadResult> {
        if let Some(console) = &self.console {
            return console.unread_result(entry);
        }
        if self.taken.binary_search(&entry).is_ok() {
            return None;
        }
        let sites = targeted(&self.calls, entry);
        if sites.is_empty() || sites.len() > MAX_CALL_SITES {
            return None;
        }
        let jumps = targeted(&self.jumps, entry);
        if jumps.len() > MAX_JUMPS {
            return None;
        }
        let mut calls = Vec::with_capacity(sites.len());
        let mut float_handed_on = false;
        for &(_, next) in sites {
            float_handed_on |= self.after_call(next)?.float_handed_on;
            calls.push(next - 5);
        }
        calls.sort_unstable();
        calls.dedup();
        let mut jumps: Vec<u64> = jumps.iter().map(|&(_, jump)| jump).collect();
        jumps.sort_unstable();
        jumps.dedup();
        Some(UnreadResult {
            calls,
            jumps,
            float_handed_on,
        })
    }

    /// The bytes from `address` to the end of its executable segment.
    fn code_at(&self, address: u64) -> Option<&[u8]> {
        let at = self.code.partition_point(|(start, _)| *start <= address);
        let (start, bytes) = self.code.get(at.checked_sub(1)?)?;
        bytes.get(usize::try_from(address - start).ok()?..)
    }

    /// What the code after a call that returns to `next` does with the
    /// result registers (see the module documentation): `None` when it may
    /// read one, the walk's outcome otherwise. Whatever the walk cannot
    /// follow is a read.
    pub fn after_call(&self, next: u64) -> Option<Outcome> {
        let mut factory = InstructionInfoFactory::new();
        let mut callees = HashMap::new();
        self.walk(next, LIVE_ALL, Mode::Caller, 0, &mut factory, &mut callees)
    }

    /// Follow every path from `start` with `live` result registers.
    ///
    /// In `Mode::Caller` a return with RAX live hands the result on: a
    /// read. In `Mode::Callee` (the body of a function the walk calls, with
    /// RAX alone live) a return with RAX live means the callee may leave
    /// RAX as it found it (`keeps`): compilers do call helpers that keep
    /// every register (`__security_check_cookie`) between a call and the
    /// return that hands its result on.
    fn walk(
        &self,
        start: u64,
        live: u8,
        mode: Mode,
        depth: usize,
        factory: &mut InstructionInfoFactory,
        callees: &mut HashMap<u64, Option<bool>>,
    ) -> Option<Outcome> {
        let mut outcome = Outcome::default();
        let mut seen: HashSet<(u64, u8)> = HashSet::new();
        let mut work: Vec<(u64, u8)> = vec![(start, live)];
        let mut steps = 0usize;
        while let Some((mut address, mut live)) = work.pop() {
            loop {
                if live == 0 || !seen.insert((address, live)) {
                    break;
                }
                steps += 1;
                if steps > MAX_STEPS {
                    // A callee too long to follow may keep RAX.
                    return match mode {
                        Mode::Caller => None,
                        Mode::Callee => {
                            outcome.keeps = true;
                            Some(outcome)
                        }
                    };
                }
                let bytes = self.code_at(address)?;
                let window = &bytes[..bytes.len().min(16)];
                let mut decoder = Decoder::with_ip(64, window, address, DecoderOptions::NONE);
                let instruction = decoder.decode();
                if instruction.code() == Code::INVALID {
                    return None;
                }
                live = step(factory, &instruction, live)?;
                match instruction.flow_control() {
                    FlowControl::Next => address = instruction.next_ip(),
                    FlowControl::ConditionalBranch => {
                        work.push((near_target(&instruction)?, live));
                        address = instruction.next_ip();
                    }
                    FlowControl::UnconditionalBranch => address = near_target(&instruction)?,
                    // A trap ends the path; ud2 and int3 have no
                    // continuation.
                    FlowControl::Exception => break,
                    FlowControl::Interrupt if instruction.mnemonic() == Mnemonic::Int3 => break,
                    FlowControl::Call | FlowControl::IndirectCall => {
                        // The convention lets every callee overwrite the
                        // result registers. A direct call of the image's
                        // own code is followed: it may keep RAX.
                        let keeps = live & RAX != 0
                            && match near_target(&instruction)
                                .filter(|target| self.code_at(*target).is_some())
                            {
                                Some(target) if depth < MAX_CALL_DEPTH => {
                                    let known = callees.get(&target).copied();
                                    let found = match known {
                                        Some(found) => found,
                                        None => {
                                            let found = self
                                                .walk(
                                                    target,
                                                    RAX,
                                                    Mode::Callee,
                                                    depth + 1,
                                                    factory,
                                                    callees,
                                                )
                                                .map(|inner| inner.keeps);
                                            callees.insert(target, found);
                                            found
                                        }
                                    };
                                    found?
                                }
                                // Too deep to follow: it may keep RAX.
                                Some(_) => true,
                                None => false,
                            };
                        live = if keeps { RAX } else { 0 };
                        address = instruction.next_ip();
                    }
                    FlowControl::Return => {
                        match mode {
                            Mode::Caller => {
                                if live & RAX != 0 {
                                    return None;
                                }
                                if live & (XMM0 | ST0) != 0 {
                                    outcome.float_handed_on = true;
                                }
                            }
                            Mode::Callee => outcome.keeps |= live & RAX != 0,
                        }
                        break;
                    }
                    // A callee's jump through an import slot is a call of
                    // the import, under the convention; any other indirect
                    // jump (a switch) may keep RAX.
                    FlowControl::IndirectBranch if mode == Mode::Callee => {
                        if !(instruction.op0_kind() == OpKind::Memory
                            && instruction.memory_base() == Register::RIP)
                        {
                            outcome.keeps = true;
                        }
                        break;
                    }
                    FlowControl::IndirectBranch
                    | FlowControl::Interrupt
                    | FlowControl::XbeginXabortXend => return None,
                }
            }
        }
        Some(outcome)
    }
}

/// How deep the walk follows direct calls of the image's own code.
const MAX_CALL_DEPTH: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// The code after a call of the function.
    Caller,
    /// The body of a function that code calls.
    Callee,
}

/// What a walk found, when it found no read.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Outcome {
    /// A path of a callee's body returns with RAX as it found it.
    pub keeps: bool,
    /// A path of a caller returns, with RAX overwritten, while XMM0 or ST0
    /// may still hold what the function left there: a caller returning a
    /// floating-point value would hand the function's on.
    pub float_handed_on: bool,
}

/// The rows of a sorted `(target, site)` list whose target is `entry`.
fn targeted(rows: &[(u64, u64)], entry: u64) -> &[(u64, u64)] {
    let from = rows.partition_point(|&(target, _)| target < entry);
    let to = rows.partition_point(|&(target, _)| target <= entry);
    &rows[from..to]
}

fn near_target(instruction: &Instruction) -> Option<u64> {
    matches!(
        instruction.op0_kind(),
        OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64
    )
    .then(|| instruction.near_branch_target())
}

/// The registers a result may be returned in, as bits of the walk's live
/// set: RAX, RDX (the high half of a 128-bit result), XMM0 and XMM1 (a
/// floating-point or vector result), and ST0 (a `long double`).
const RAX: u8 = 1;
const RDX: u8 = 2;
const XMM0: u8 = 4;
const XMM1: u8 = 8;
const ST0: u8 = 16;
const LIVE_ALL: u8 = RAX | RDX | XMM0 | XMM1 | ST0;

/// The bit of a register the walk follows.
fn result_bit(register: Register) -> u8 {
    if register.is_st() {
        return ST0;
    }
    match register.full_register() {
        Register::RAX => RAX,
        Register::RDX => RDX,
        Register::ZMM0 => XMM0,
        Register::ZMM1 => XMM1,
        _ => 0,
    }
}

/// The bit a write of `register` clears: a write of the whole register, or
/// of its low 32 bits (which zero the rest), or of a whole vector register.
fn overwritten_bit(register: Register) -> u8 {
    match register {
        Register::RAX | Register::EAX => RAX,
        Register::RDX | Register::EDX => RDX,
        Register::XMM0 | Register::YMM0 | Register::ZMM0 => XMM0,
        Register::XMM1 | Register::YMM1 | Register::ZMM1 => XMM1,
        _ => 0,
    }
}

/// The result registers still live after one instruction; `None` when it
/// reads one of them, or may.
fn step(factory: &mut InstructionInfoFactory, instruction: &Instruction, live: u8) -> Option<u8> {
    let mnemonic = instruction.mnemonic();
    // A `nop` with a memory operand accesses nothing.
    if matches!(mnemonic, Mnemonic::Nop) {
        return Some(live);
    }
    // The system call number is in RAX; whatever `syscall` reads, it is a
    // use.
    if matches!(
        mnemonic,
        Mnemonic::Syscall | Mnemonic::Sysenter | Mnemonic::Int | Mnemonic::Into
    ) {
        return None;
    }
    let info = factory.info(instruction);
    let mut after = live;
    for used in info.used_registers() {
        if result_bit(used.register()) & live == 0 {
            continue;
        }
        match used.access() {
            OpAccess::Read | OpAccess::CondRead | OpAccess::ReadWrite | OpAccess::ReadCondWrite => {
                return None;
            }
            OpAccess::Write => after &= !overwritten_bit(used.register()),
            _ => {}
        }
    }
    Some(after)
}

/// The layer's change to a built function, before it is summarised:
/// when every caller in the image ignores the function's result
/// (`CalleeSource::unread_result`), its returns show no value. Returns the
/// evidence when it applied; nothing changes otherwise.
///
/// A function some return of which shows no value already, and whose tail
/// calls (if any) are its only other exits, is left to the layers before.
/// So is a function whose own prototype the image documents.
pub(crate) fn forget_unread_result(
    ir: &FunctionIr,
    function: &mut Function,
    callees: &dyn CalleeSource,
) -> Option<UnreadResult> {
    let mut shows = false;
    for block in &function.blocks {
        match &block.term {
            Terminator::Return { values, .. } => {
                shows |= super::emit::returned(function, values).is_some();
            }
            Terminator::TailCall { .. } => shows = true,
            // An exit the function does not recover may return anything.
            Terminator::Unrecovered { .. } => return None,
            Terminator::IndirectJump { targets, .. } if targets.is_empty() => return None,
            _ => {}
        }
    }
    if !shows
        || callees
            .prototype(&Callee::Address(function.entry))
            .is_some()
    {
        return None;
    }
    let unread = callees.unread_result(function.entry)?;
    // A caller that returns while XMM0 or ST0 still hold what the function
    // left there would hand on a floating-point result the function made.
    if unread.float_handed_on && writes_float_result(ir) {
        return None;
    }
    // A jump to the entry must be the function's own.
    let own: HashSet<u64> = function.insns.iter().map(|insn| insn.address).collect();
    if !unread.jumps.iter().all(|jump| own.contains(jump)) {
        return None;
    }
    for block in &mut function.blocks {
        if let Terminator::Return { values, .. } = &mut block.term {
            values.retain(|(loc, _)| !matches!(loc, RetLoc::Integer(_) | RetLoc::Vector(_)));
        }
    }
    function.recount();
    Some(UnreadResult::clone(&unread))
}

/// Whether an instruction of the function writes XMM0 (or YMM0, ZMM0) or
/// an x87 register: where a floating-point result is returned. An
/// instruction whose bytes do not decode counts.
pub(crate) fn writes_float_result(ir: &FunctionIr) -> bool {
    ir.blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .any(|insn| match crate::ir::decode_hex(insn.bytes.as_str()) {
            Some(bytes) => bytes_write_float(insn.address, &bytes),
            None => true,
        })
}

/// Whether the instruction `bytes` at `address` decode to writes XMM0 (or
/// YMM0, ZMM0) or an x87 register, or push or pop the x87 stack; bytes
/// that do not decode count.
pub(crate) fn bytes_write_float(address: u64, bytes: &[u8]) -> bool {
    let mut decoder = Decoder::with_ip(64, bytes, address, DecoderOptions::NONE);
    let instruction = decoder.decode();
    if instruction.code() == Code::INVALID {
        return true;
    }
    // A push or pop of the x87 stack changes ST0 without naming it.
    if instruction.fpu_stack_increment_info().increment() != 0 {
        return true;
    }
    let mut factory = InstructionInfoFactory::new();
    factory
        .info(&instruction)
        .used_registers()
        .iter()
        .any(|used| {
            let register = used.register();
            (register.is_st() || register.full_register() == Register::ZMM0)
                && matches!(
                    used.access(),
                    OpAccess::Write
                        | OpAccess::CondWrite
                        | OpAccess::ReadWrite
                        | OpAccess::ReadCondWrite
                )
        })
}

#[path = "return_uses_console.rs"]
mod console;

#[cfg(test)]
#[path = "return_uses_tests.rs"]
mod tests;
