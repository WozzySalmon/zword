//! The return-types layer's caller index for console code: PlayStation 2
//! R5900 (little-endian MIPS with branch delay slots) and 32-bit big-endian
//! PowerPC (GameCube and Wii DOL executables, PowerPC ELF).
//!
//! The evidence and the answer are those of the x86-64 index (see the parent
//! module): every direct call of the entry (`jal`, `bl`), every direct jump
//! or branch to it, and every way its address may be taken must be known,
//! and after every call site each path must overwrite the result registers
//! before reading them. The result registers are `$v0`, `$v1` and `$f0` on
//! R5900 and `r3`, `r4` and `f1` on PowerPC.
//!
//! Console code builds addresses from two halves (`lui`+`addiu`/`ori`,
//! `lis`+`addi`/`ori`) that compilers may schedule far apart, so an entry
//! counts as taken when some register is loaded with its high half anywhere
//! and its low half is added to or or-ed into that register anywhere: more
//! taken addresses give fewer answers, never a wrong one. Any 32-bit word of the image's data that is a code
//! address is taken as well, and so is the image's entry.
//!
//! Every instruction the walk does not model counts as a read, and so does
//! every path it cannot follow.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use crate::image::Image;

use super::UnreadResult;

/// Executable bytes one index reads.
const MAX_CODE_BYTES: u64 = 64 << 20;
/// Data bytes one index reads.
const MAX_DATA_BYTES: u64 = 256 << 20;
/// Instructions followed after one call site, on all paths together.
const MAX_STEPS: usize = 512;
/// Instructions followed through a function's own body to see whether it
/// writes the floating-point result register.
const MAX_BODY_STEPS: usize = 8192;
/// Callees a walk follows into, nested.
const MAX_CALL_DEPTH: usize = 2;

/// The primary integer result register (`$v0`, `r3`).
const RESULT: u8 = 1;
/// The second integer result register (`$v1`, `r4`).
const RESULT_HIGH: u8 = 2;
/// The floating-point result register (`$f0`, `f1`).
const FLOAT: u8 = 4;
const LIVE_ALL: u8 = RESULT | RESULT_HIGH | FLOAT;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Isa {
    R5900,
    Ppc32,
}

/// How control leaves one instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Flow {
    Next,
    /// A conditional branch; `likely` (R5900) runs the delay slot only when
    /// taken.
    Branch {
        target: u64,
        likely: bool,
    },
    Jump(u64),
    /// A call, direct or not.
    Call(Option<u64>),
    Return,
    /// A PowerPC conditional return: one path returns, the other goes on.
    ConditionalReturn,
    /// An indirect jump (a switch, a tail call through a register).
    Indirect,
    /// A trap or system call: the path's end or anything at all.
    Unknown,
}

/// The tracked registers one instruction reads and writes, and its flow.
#[derive(Debug, Clone, Copy)]
struct Step {
    reads: u8,
    writes: u8,
    flow: Flow,
}

impl Step {
    const fn next(reads: u8, writes: u8) -> Self {
        Self {
            reads,
            writes,
            flow: Flow::Next,
        }
    }

    const fn unknown() -> Self {
        Self {
            reads: LIVE_ALL,
            writes: 0,
            flow: Flow::Unknown,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// After a call site: a return with the result live hands it on.
    Caller,
    /// Through a callee with only the result live: a return with it live
    /// means the callee may leave it as it was.
    Callee,
}

#[derive(Debug, Default)]
struct Outcome {
    keeps: bool,
    float_handed_on: bool,
}

/// The direct calls, direct jumps and possible address references of one
/// console image.
#[derive(Debug)]
pub(super) struct ConsoleIndex {
    isa: Isa,
    /// The code ranges' bytes, by start address, ascending.
    code: Vec<(u64, Vec<u8>)>,
    /// `(target, call address)` of every direct call, sorted.
    calls: Vec<(u64, u64)>,
    /// `(target, jump address)` of every direct jump and branch, sorted.
    jumps: Vec<(u64, u64)>,
    /// Code addresses some datum may hold, sorted.
    taken: Vec<u64>,
    /// `(register, half)` of every high half code loads (`lui`, `lis`).
    high_halves: HashSet<(u32, u16)>,
    /// `(source register, half)` of every low half code adds (`addiu`,
    /// `addi`), as its 16 bits.
    added_halves: HashSet<(u32, u16)>,
    /// `(source register, half)` of every low half code ors (`ori`).
    ored_halves: HashSet<(u32, u16)>,
}

impl ConsoleIndex {
    /// The index of an R5900 or 32-bit PowerPC image; `None` for any other
    /// image, or when a bound is reached or a read fails.
    pub(super) fn build(image: &Image) -> Option<Self> {
        let isa = match image.info.architecture.as_str() {
            crate::mips::R5900_ARCHITECTURE => Isa::R5900,
            crate::power::PPC32_ARCHITECTURE => Isa::Ppc32,
            _ => return None,
        };
        let ranges: Vec<Range<u64>> = match image.r5900_code_ranges() {
            Some(ranges) if isa == Isa::R5900 => ranges.to_vec(),
            _ => image
                .info
                .segments
                .iter()
                .filter(|segment| segment.executable && segment.readable)
                .map(|segment| {
                    segment.address
                        ..segment
                            .address
                            .saturating_add(segment.file_size.min(segment.memory_size))
                })
                .filter(|range| !range.is_empty())
                .collect(),
        };
        if ranges.is_empty() {
            return None;
        }
        let mut code: Vec<(u64, Vec<u8>)> = Vec::new();
        let mut code_bytes = 0u64;
        for range in &ranges {
            code_bytes = code_bytes.checked_add(range.end - range.start)?;
            if code_bytes > MAX_CODE_BYTES {
                return None;
            }
            let mut bytes = Vec::with_capacity((range.end - range.start) as usize);
            let mut cursor = range.start;
            while cursor < range.end {
                let wanted = ((range.end - cursor) as usize).min(64 * 1024);
                let chunk = image.read_code(cursor, wanted).ok()?;
                if chunk.is_empty() {
                    return None;
                }
                cursor += chunk.len() as u64;
                bytes.extend_from_slice(&chunk);
            }
            code.push((range.start, bytes));
        }
        code.sort_by_key(|(start, _)| *start);
        let executable = |address: u64| {
            address.is_multiple_of(4) && ranges.iter().any(|range| range.contains(&address))
        };
        let word = |chunk: &[u8]| -> u32 {
            let raw: [u8; 4] = chunk.try_into().expect("four bytes");
            match isa {
                Isa::R5900 => u32::from_le_bytes(raw),
                Isa::Ppc32 => u32::from_be_bytes(raw),
            }
        };

        let mut index = Self {
            isa,
            code: Vec::new(),
            calls: Vec::new(),
            jumps: Vec::new(),
            taken: Vec::new(),
            high_halves: HashSet::new(),
            added_halves: HashSet::new(),
            ored_halves: HashSet::new(),
        };
        for (start, bytes) in &code {
            for (row, chunk) in bytes.chunks_exact(4).enumerate() {
                let pc = start + 4 * row as u64;
                let word = word(chunk);
                index.note_halves(word);
                match decode(isa, pc, word).flow {
                    Flow::Call(Some(target)) if executable(target) => {
                        index.calls.push((target, pc));
                    }
                    Flow::Jump(target) | Flow::Branch { target, .. } if executable(target) => {
                        index.jumps.push((target, pc));
                    }
                    _ => {}
                }
            }
        }

        // Data: every readable file-backed byte outside the code ranges.
        let mut data_bytes = 0u64;
        for segment in &image.info.segments {
            if !segment.readable {
                continue;
            }
            let end = segment
                .address
                .saturating_add(segment.file_size.min(segment.memory_size));
            let mut spans = vec![segment.address..end];
            for range in &ranges {
                spans = spans
                    .into_iter()
                    .flat_map(|span| {
                        if range.end <= span.start || range.start >= span.end {
                            vec![span]
                        } else {
                            let mut parts = Vec::new();
                            if span.start < range.start {
                                parts.push(span.start..range.start);
                            }
                            if range.end < span.end {
                                parts.push(range.end..span.end);
                            }
                            parts
                        }
                    })
                    .collect();
            }
            for span in spans {
                let mut cursor = (span.start + 3) & !3;
                while cursor + 4 <= span.end {
                    let wanted =
                        ((span.end - cursor) as usize).min(crate::image::MAX_MAPPED_BYTE_READ);
                    let chunk = image.read_mapped_prefix(cursor, wanted).ok()?.bytes;
                    let usable = chunk.len() & !3;
                    if usable == 0 {
                        return None;
                    }
                    data_bytes += usable as u64;
                    if data_bytes > MAX_DATA_BYTES {
                        return None;
                    }
                    for value in chunk[..usable].chunks_exact(4) {
                        let value = u64::from(word(value));
                        if executable(value) {
                            index.taken.push(value);
                        }
                    }
                    cursor += usable as u64;
                }
            }
        }
        if let Some(entry) = image.info.entry {
            index.taken.push(entry);
        }
        index.calls.sort_unstable();
        index.jumps.sort_unstable();
        index.taken.sort_unstable();
        index.taken.dedup();
        index.code = code;
        Some(index)
    }

    /// Record the halves an address-building instruction loads or adds.
    fn note_halves(&mut self, word: u32) {
        let opcode = word >> 26;
        let (a, b) = ((word >> 21) & 31, (word >> 16) & 31);
        let immediate = (word & 0xffff) as u16;
        match (self.isa, opcode) {
            (Isa::R5900, 15) if a == 0 => {
                self.high_halves.insert((b, immediate));
            }
            (Isa::R5900, 9 | 25) => {
                self.added_halves.insert((a, immediate));
            }
            (Isa::R5900, 13) => {
                self.ored_halves.insert((a, immediate));
            }
            (Isa::Ppc32, 15) if b == 0 => {
                self.high_halves.insert((a, immediate));
            }
            (Isa::Ppc32, 14) => {
                self.added_halves.insert((b, immediate));
            }
            (Isa::Ppc32, 24) => {
                self.ored_halves.insert((a, immediate));
            }
            _ => {}
        }
    }

    /// Whether code may build `entry` from two halves.
    fn built(&self, entry: u64) -> bool {
        let low = (entry & 0xffff) as u16;
        let high = ((entry >> 16) & 0xffff) as u16;
        let adjusted = ((entry.wrapping_add(0x8000) >> 16) & 0xffff) as u16;
        (0..32).any(|register| {
            (self.high_halves.contains(&(register, adjusted))
                && self.added_halves.contains(&(register, low)))
                || (self.high_halves.contains(&(register, high))
                    && self.ored_halves.contains(&(register, low)))
        })
    }

    /// Whether the entry's result is unread (see the module documentation).
    pub(super) fn unread_result(&self, entry: u64) -> Option<UnreadResult> {
        if self.taken.binary_search(&entry).is_ok() || self.built(entry) {
            return None;
        }
        let sites = targeted(&self.calls, entry);
        if sites.is_empty() || sites.len() > super::MAX_CALL_SITES {
            return None;
        }
        let jumps = targeted(&self.jumps, entry);
        if jumps.len() > super::MAX_JUMPS {
            return None;
        }
        let after = match self.isa {
            Isa::R5900 => 8,
            Isa::Ppc32 => 4,
        };
        let mut callees = HashMap::new();
        let mut float_handed_on = false;
        let mut calls = Vec::with_capacity(sites.len());
        for &(_, site) in sites {
            let outcome = self.walk(site + after, LIVE_ALL, Mode::Caller, 0, &mut callees)?;
            float_handed_on |= outcome.float_handed_on;
            calls.push(site);
        }
        // A caller that returns while the float result register still holds
        // what the function left there hands on a float result, unless the
        // function never writes that register.
        if float_handed_on && self.body_writes_float(entry) {
            return None;
        }
        calls.sort_unstable();
        calls.dedup();
        let mut jumps: Vec<u64> = jumps.iter().map(|&(_, jump)| jump).collect();
        jumps.sort_unstable();
        jumps.dedup();
        Some(UnreadResult {
            calls,
            jumps,
            float_handed_on: false,
            handed_on: Vec::new(),
            reached_calls: super::ReachedCalls::default(),
            vector: None,
        })
    }

    fn word_at(&self, address: u64) -> Option<u32> {
        let at = self.code.partition_point(|(start, _)| *start <= address);
        let (start, bytes) = self.code.get(at.checked_sub(1)?)?;
        let offset = usize::try_from(address.checked_sub(*start)?).ok()?;
        let raw: [u8; 4] = bytes.get(offset..offset + 4)?.try_into().ok()?;
        Some(match self.isa {
            Isa::R5900 => u32::from_le_bytes(raw),
            Isa::Ppc32 => u32::from_be_bytes(raw),
        })
    }

    fn step_at(&self, address: u64) -> Option<Step> {
        Some(decode(self.isa, address, self.word_at(address)?))
    }

    /// Follow every path from `start` with `live` result registers (see
    /// the parent module's `walk`).
    fn walk(
        &self,
        start: u64,
        live: u8,
        mode: Mode,
        depth: usize,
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
                    return match mode {
                        Mode::Caller => None,
                        Mode::Callee => {
                            outcome.keeps = true;
                            Some(outcome)
                        }
                    };
                }
                let step = self.step_at(address)?;
                if step.reads & live != 0 {
                    return match mode {
                        Mode::Caller => None,
                        // A callee that reads its own result register before
                        // writing it is not one this walk can judge.
                        Mode::Callee => {
                            outcome.keeps = true;
                            Some(outcome)
                        }
                    };
                }
                // The delay slot of an R5900 transfer runs before it lands.
                let transfer = step.flow != Flow::Next && step.flow != Flow::Unknown;
                let (after_slot, next) = if self.isa == Isa::R5900 && transfer {
                    let slot = self.step_at(address + 4)?;
                    if slot.flow != Flow::Next || slot.reads & live != 0 {
                        return match mode {
                            Mode::Caller => None,
                            Mode::Callee => {
                                outcome.keeps = true;
                                Some(outcome)
                            }
                        };
                    }
                    (live & !slot.writes & !step.writes, address + 8)
                } else {
                    (live & !step.writes, address + 4)
                };
                match step.flow {
                    Flow::Next => {
                        live = after_slot;
                        address = next;
                    }
                    Flow::Branch { target, likely } => {
                        work.push((target, after_slot));
                        // A likely branch skips its delay slot when not taken.
                        live = if likely {
                            live & !step.writes
                        } else {
                            after_slot
                        };
                        address = next;
                    }
                    Flow::Jump(target) => {
                        live = after_slot;
                        address = target;
                    }
                    Flow::Call(target) => {
                        // The convention lets every callee overwrite the
                        // result registers; a direct call of the image's own
                        // code is followed, since it may keep the result.
                        let keeps = after_slot & RESULT != 0
                            && match target.filter(|&target| self.word_at(target).is_some()) {
                                Some(target) if depth < MAX_CALL_DEPTH => {
                                    let found = match callees.get(&target).copied() {
                                        Some(found) => found,
                                        None => {
                                            let found = self
                                                .walk(
                                                    target,
                                                    RESULT,
                                                    Mode::Callee,
                                                    depth + 1,
                                                    callees,
                                                )
                                                .map(|inner| inner.keeps);
                                            callees.insert(target, found);
                                            found
                                        }
                                    };
                                    found?
                                }
                                // Too deep, or not the image's own code.
                                _ => true,
                            };
                        live = if keeps { RESULT } else { 0 };
                        address = next;
                    }
                    Flow::Return | Flow::ConditionalReturn => {
                        match mode {
                            Mode::Caller => {
                                if after_slot & RESULT != 0 {
                                    return None;
                                }
                                if after_slot & FLOAT != 0 {
                                    outcome.float_handed_on = true;
                                }
                            }
                            Mode::Callee => outcome.keeps |= after_slot & RESULT != 0,
                        }
                        if step.flow == Flow::Return {
                            break;
                        }
                        live = after_slot;
                        address = next;
                    }
                    Flow::Indirect | Flow::Unknown => match mode {
                        Mode::Caller => return None,
                        Mode::Callee => {
                            outcome.keeps = true;
                            break;
                        }
                    },
                }
            }
        }
        Some(outcome)
    }

    /// Whether the function at `entry` may write the floating-point result
    /// register on some path through its own instructions (calls are not
    /// followed). A path the walk cannot follow counts as a write.
    fn body_writes_float(&self, entry: u64) -> bool {
        let mut seen: HashSet<u64> = HashSet::new();
        let mut work = vec![entry];
        while let Some(mut address) = work.pop() {
            loop {
                if !seen.insert(address) {
                    break;
                }
                if seen.len() > MAX_BODY_STEPS {
                    return true;
                }
                let Some(step) = self.step_at(address) else {
                    return true;
                };
                let transfer = step.flow != Flow::Next && step.flow != Flow::Unknown;
                let mut writes = step.writes;
                let next = if self.isa == Isa::R5900 && transfer {
                    let Some(slot) = self.step_at(address + 4) else {
                        return true;
                    };
                    if slot.flow != Flow::Next {
                        return true;
                    }
                    writes |= slot.writes;
                    address + 8
                } else {
                    address + 4
                };
                if writes & FLOAT != 0 {
                    return true;
                }
                match step.flow {
                    Flow::Next | Flow::Call(_) => address = next,
                    Flow::Branch { target, .. } => {
                        work.push(target);
                        address = next;
                    }
                    Flow::Jump(target) => address = target,
                    Flow::ConditionalReturn => address = next,
                    Flow::Return => break,
                    Flow::Indirect | Flow::Unknown => return true,
                }
            }
        }
        false
    }
}

/// The rows of a sorted `(target, site)` list whose target is `entry`.
fn targeted(rows: &[(u64, u64)], entry: u64) -> &[(u64, u64)] {
    let start = rows.partition_point(|&(target, _)| target < entry);
    let end = rows.partition_point(|&(target, _)| target <= entry);
    &rows[start..end]
}

fn decode(isa: Isa, pc: u64, word: u32) -> Step {
    match isa {
        Isa::R5900 => decode_r5900(pc, word),
        Isa::Ppc32 => decode_ppc32(pc, word),
    }
}

/// R5900 general registers: `$v0` and `$v1`.
fn mips_gpr(register: u32) -> u8 {
    match register {
        2 => RESULT,
        3 => RESULT_HIGH,
        _ => 0,
    }
}

/// R5900 floating-point registers: `$f0`.
fn mips_fpr(register: u32) -> u8 {
    if register == 0 { FLOAT } else { 0 }
}

fn decode_r5900(pc: u64, word: u32) -> Step {
    let opcode = word >> 26;
    let (rs, rt, rd) = ((word >> 21) & 31, (word >> 16) & 31, (word >> 11) & 31);
    let funct = word & 63;
    let gpr = mips_gpr;
    let fpr = mips_fpr;
    let branch = |likely: bool| {
        let offset = i64::from((word & 0xffff) as u16 as i16) << 2;
        Flow::Branch {
            target: pc.wrapping_add(4).wrapping_add_signed(offset),
            likely,
        }
    };
    let region = |word: u32| {
        (pc.wrapping_add(4) & 0xffff_ffff_f000_0000) | u64::from((word & 0x03ff_ffff) << 2)
    };
    match opcode {
        0 => match funct {
            8 => Step {
                reads: gpr(rs),
                writes: 0,
                flow: if rs == 31 {
                    Flow::Return
                } else {
                    Flow::Indirect
                },
            },
            9 => Step {
                reads: gpr(rs),
                writes: gpr(rd),
                flow: Flow::Call(None),
            },
            12 | 13 => Step::unknown(),
            15 => Step::next(0, 0),
            16 | 18 | 40 => Step::next(0, gpr(rd)),
            17 | 19 | 41 => Step::next(gpr(rs), 0),
            // movz, movn: a conditional write keeps the old value.
            10 | 11 => Step::next(gpr(rs) | gpr(rt) | gpr(rd), 0),
            0
            | 2
            | 3
            | 4
            | 6
            | 7
            | 20
            | 22
            | 23
            | 24..=27
            | 32..=39
            | 42..=47
            | 56
            | 58
            | 59
            | 60
            | 62
            | 63 => Step::next(gpr(rs) | gpr(rt), gpr(rd)),
            _ => Step::unknown(),
        },
        1 => match rt {
            0 | 1 => Step {
                reads: gpr(rs),
                writes: 0,
                flow: branch(false),
            },
            2 | 3 => Step {
                reads: gpr(rs),
                writes: 0,
                flow: branch(true),
            },
            24 | 25 => Step::next(gpr(rs), 0),
            _ => Step::unknown(),
        },
        2 => Step {
            reads: 0,
            writes: 0,
            flow: Flow::Jump(region(word)),
        },
        3 => Step {
            reads: 0,
            writes: 0,
            flow: Flow::Call(Some(region(word))),
        },
        4 | 5 => Step {
            reads: gpr(rs) | gpr(rt),
            writes: 0,
            flow: branch(false),
        },
        6 | 7 => Step {
            reads: gpr(rs),
            writes: 0,
            flow: branch(false),
        },
        20 | 21 => Step {
            reads: gpr(rs) | gpr(rt),
            writes: 0,
            flow: branch(true),
        },
        22 | 23 => Step {
            reads: gpr(rs),
            writes: 0,
            flow: branch(true),
        },
        8..=14 | 24 | 25 => Step::next(gpr(rs), gpr(rt)),
        15 => Step::next(0, gpr(rt)),
        // Unaligned loads merge into their destination.
        26 | 27 | 34 | 38 => Step::next(gpr(rs) | gpr(rt), gpr(rt)),
        30 | 32 | 33 | 35 | 36 | 37 | 39 | 55 => Step::next(gpr(rs), gpr(rt)),
        31 | 40..=46 | 63 => Step::next(gpr(rs) | gpr(rt), 0),
        47 => Step::next(gpr(rs), 0),
        49 => Step::next(gpr(rs), fpr(rt)),
        57 => Step::next(gpr(rs) | fpr(rt), 0),
        // lqc2, sqc2, and pref.
        51 | 54 | 62 => Step::next(gpr(rs), 0),
        // COP0: mfc0 writes rt, mtc0 reads it, ei/di and the rest touch no
        // tracked register.
        16 => match rs {
            0 => Step::next(0, gpr(rt)),
            4 => Step::next(gpr(rt), 0),
            // eret leaves for wherever the exception came from.
            16 if funct == 0x18 => Step::unknown(),
            16 => Step::next(0, 0),
            _ => Step::unknown(),
        },
        17 => {
            let (fs, ft, fd) = (rd, rt, (word >> 6) & 31);
            match rs {
                0 => Step::next(fpr(fs), gpr(rt)),
                2 => Step::next(0, gpr(rt)),
                4 => Step::next(gpr(rt), fpr(fs)),
                6 => Step::next(gpr(rt), 0),
                8 => Step {
                    reads: 0,
                    writes: 0,
                    flow: branch(rt & 2 != 0),
                },
                16 => match funct {
                    0..=7 | 0x16 | 0x1c | 0x1d | 0x24 | 0x28 | 0x29 => {
                        Step::next(fpr(fs) | fpr(ft), fpr(fd))
                    }
                    0x18..=0x1b | 0x1e | 0x1f | 0x30..=0x3f => Step::next(fpr(fs) | fpr(ft), 0),
                    _ => Step::unknown(),
                },
                20 if funct == 0x20 => Step::next(fpr(fs), fpr(fd)),
                _ => Step::unknown(),
            }
        }
        // COP2 (VU0 macro mode): only the moves touch general registers.
        18 => match rs {
            1 | 2 => Step::next(0, gpr(rt)),
            5 | 6 => Step::next(gpr(rt), 0),
            8 => Step {
                reads: 0,
                writes: 0,
                flow: branch(rt & 2 != 0),
            },
            _ if rs >= 16 => Step::next(0, 0),
            _ => Step::unknown(),
        },
        // MMI: operands rs and rt, result rd (zero when there is none).
        28 => Step::next(gpr(rs) | gpr(rt), gpr(rd)),
        _ => Step::unknown(),
    }
}

/// PowerPC general registers: `r3` and `r4`.
fn ppc_gpr(register: u32) -> u8 {
    match register {
        3 => RESULT,
        4 => RESULT_HIGH,
        _ => 0,
    }
}

/// PowerPC floating-point registers: `f1`.
fn ppc_fpr(register: u32) -> u8 {
    if register == 1 { FLOAT } else { 0 }
}

/// The general registers `lmw`/`stmw` move: `first` to r31.
fn ppc_gprs_from(first: u32) -> u8 {
    (first..32).map(ppc_gpr).fold(0, |all, bit| all | bit)
}

fn decode_ppc32(pc: u64, word: u32) -> Step {
    let opcode = word >> 26;
    let (a, b, c, d) = (
        (word >> 21) & 31,
        (word >> 16) & 31,
        (word >> 11) & 31,
        (word >> 6) & 31,
    );
    let gpr = ppc_gpr;
    let fpr = ppc_fpr;
    // `rA|0`: register 0 as a base is the number zero.
    let base = |register: u32| if register == 0 { 0 } else { gpr(register) };
    let xo10 = (word >> 1) & 0x3ff;
    let xo9 = (word >> 1) & 0x1ff;
    let xo5 = (word >> 1) & 31;
    let link = word & 1 != 0;
    match opcode {
        18 => {
            let mut offset = i64::from(word & 0x03ff_fffc);
            if offset & 0x0200_0000 != 0 {
                offset -= 0x0400_0000;
            }
            let target = if word & 2 != 0 {
                offset as u64 & 0xffff_ffff
            } else {
                pc.wrapping_add_signed(offset) & 0xffff_ffff
            };
            Step {
                reads: 0,
                writes: 0,
                flow: if link {
                    Flow::Call(Some(target))
                } else {
                    Flow::Jump(target)
                },
            }
        }
        16 => {
            if link {
                return Step::unknown();
            }
            let offset = i64::from((word & 0xfffc) as u16 as i16);
            let target = if word & 2 != 0 {
                offset as u64 & 0xffff_ffff
            } else {
                pc.wrapping_add_signed(offset) & 0xffff_ffff
            };
            // BO 1z1zz: branch always.
            let flow = if a & 0x14 == 0x14 {
                Flow::Jump(target)
            } else {
                Flow::Branch {
                    target,
                    likely: false,
                }
            };
            Step {
                reads: 0,
                writes: 0,
                flow,
            }
        }
        19 => match xo10 {
            16 if !link => Step {
                reads: 0,
                writes: 0,
                flow: if a & 0x14 == 0x14 {
                    Flow::Return
                } else {
                    Flow::ConditionalReturn
                },
            },
            528 if link => Step {
                reads: 0,
                writes: 0,
                flow: Flow::Call(None),
            },
            528 => Step {
                reads: 0,
                writes: 0,
                flow: Flow::Indirect,
            },
            // Condition register logic and isync.
            0 | 33 | 129 | 150 | 193 | 225 | 257 | 289 | 417 | 449 => Step::next(0, 0),
            _ => Step::unknown(),
        },
        3 => Step::next(gpr(b), 0),
        7 | 8 | 12 | 13 => Step::next(gpr(b), gpr(a)),
        10 | 11 => Step::next(gpr(b), 0),
        14 | 15 => Step::next(base(b), gpr(a)),
        20 => Step::next(gpr(a) | gpr(b), gpr(b)),
        21 | 24..=29 => Step::next(gpr(a), gpr(b)),
        23 => Step::next(gpr(a) | gpr(c), gpr(b)),
        32 | 34 | 40 | 42 => Step::next(base(b), gpr(a)),
        33 | 35 | 41 | 43 => Step::next(gpr(b), gpr(a) | gpr(b)),
        46 => Step::next(base(b), ppc_gprs_from(a)),
        36 | 38 | 44 => Step::next(gpr(a) | base(b), 0),
        37 | 39 | 45 => Step::next(gpr(a) | gpr(b), gpr(b)),
        47 => Step::next(ppc_gprs_from(a) | base(b), 0),
        48 | 50 | 56 => Step::next(base(b), fpr(a)),
        49 | 51 | 57 => Step::next(gpr(b), fpr(a) | gpr(b)),
        52 | 54 | 60 => Step::next(fpr(a) | base(b), 0),
        53 | 55 | 61 => Step::next(fpr(a) | gpr(b), gpr(b)),
        31 => {
            let ra_rb = base(b) | gpr(c);
            match xo10 {
                // Logic and shifts: rA from rS (and rB).
                28 | 60 | 124 | 284 | 316 | 412 | 444 | 476 | 24 | 536 | 792 => {
                    Step::next(gpr(a) | gpr(c), gpr(b))
                }
                824 | 26 | 922 | 954 => Step::next(gpr(a), gpr(b)),
                // Indexed loads.
                23 | 87 | 279 | 343 | 534 | 790 | 20 => Step::next(ra_rb, gpr(a)),
                55 | 119 | 311 | 375 => Step::next(gpr(b) | gpr(c), gpr(a) | gpr(b)),
                535 | 599 => Step::next(ra_rb, fpr(a)),
                567 | 631 => Step::next(gpr(b) | gpr(c), fpr(a) | gpr(b)),
                // Indexed stores.
                151 | 215 | 407 | 662 | 918 | 150 => Step::next(gpr(a) | ra_rb, 0),
                183 | 247 | 439 => Step::next(gpr(a) | gpr(b) | gpr(c), gpr(b)),
                663 | 727 | 983 => Step::next(fpr(a) | ra_rb, 0),
                695 | 759 => Step::next(fpr(a) | gpr(b) | gpr(c), gpr(b)),
                0 | 32 => Step::next(gpr(b) | gpr(c), 0),
                19 | 83 | 339 | 371 | 595 => Step::next(0, gpr(a)),
                144 | 146 | 467 => Step::next(gpr(a), 0),
                54 | 86 | 246 | 278 | 470 | 982 | 1014 => Step::next(ra_rb, 0),
                598 | 854 | 4 => Step::next(0, 0),
                _ => match xo9 {
                    // Arithmetic: rD from rA (and rB).
                    8 | 10 | 11 | 40 | 75 | 136 | 138 | 235 | 266 | 459 | 491 => {
                        Step::next(gpr(b) | gpr(c), gpr(a))
                    }
                    104 | 200 | 202 | 232 | 234 => Step::next(gpr(b), gpr(a)),
                    _ => Step::unknown(),
                },
            }
        }
        59 => match xo5 {
            18 | 20 | 21 | 24 | 25 | 28..=31 => Step::next(fpr(b) | fpr(c) | fpr(d), fpr(a)),
            _ => Step::unknown(),
        },
        63 => match xo5 {
            18 | 20..=23 | 25 | 26 | 28..=31 => Step::next(fpr(b) | fpr(c) | fpr(d), fpr(a)),
            _ => match xo10 {
                0 | 32 => Step::next(fpr(b) | fpr(c), 0),
                12 | 14 | 15 | 40 | 72 | 136 | 264 => Step::next(fpr(c), fpr(a)),
                583 => Step::next(0, fpr(a)),
                711 => Step::next(fpr(c), 0),
                38 | 64 | 70 | 134 => Step::next(0, 0),
                _ => Step::unknown(),
            },
        },
        // Gekko paired singles.
        4 => match xo5 {
            10..=15 | 18 | 20 | 21 | 23..=26 | 28..=31 => {
                Step::next(fpr(b) | fpr(c) | fpr(d), fpr(a))
            }
            6 => Step::next(ra_index(b, c), fpr(a)),
            7 => Step::next(fpr(a) | ra_index(b, c), 0),
            _ => match xo10 {
                40 | 72 | 136 | 264 | 528 | 560 | 592 | 624 => Step::next(fpr(b) | fpr(c), fpr(a)),
                0 | 32 | 64 | 96 => Step::next(fpr(b) | fpr(c), 0),
                38 => Step::next(gpr(b) | gpr(c), fpr(a) | gpr(b)),
                39 => Step::next(fpr(a) | gpr(b) | gpr(c), gpr(b)),
                1014 => Step::next(ra_index(b, c), 0),
                _ => Step::unknown(),
            },
        },
        _ => Step::unknown(),
    }
}

/// `rA|0` and `rB` of an indexed access.
fn ra_index(b: u32, c: u32) -> u8 {
    (if b == 0 { 0 } else { ppc_gpr(b) }) | ppc_gpr(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An R5900 ELF with one LOAD at 0x100100 holding `words`.
    fn r5900_image(words: &[(u64, u32)]) -> Image {
        let mut elf = vec![0_u8; 0x300];
        let put16 = |b: &mut [u8], o: usize, v: u16| b[o..o + 2].copy_from_slice(&v.to_le_bytes());
        let put32 = |b: &mut [u8], o: usize, v: u32| b[o..o + 4].copy_from_slice(&v.to_le_bytes());
        elf[..7].copy_from_slice(b"\x7fELF\x01\x01\x01");
        put16(&mut elf, 16, 2);
        put16(&mut elf, 18, 8);
        put32(&mut elf, 20, 1);
        put32(&mut elf, 24, 0x0010_0100);
        put32(&mut elf, 28, 52);
        put32(&mut elf, 36, 0x2092_4001);
        put16(&mut elf, 40, 52);
        put16(&mut elf, 42, 32);
        put16(&mut elf, 44, 1);
        for (at, value) in [
            (52, 1),
            (56, 0x100),
            (60, 0x0010_0100),
            (64, 0x0010_0100),
            (68, 0x200),
            (72, 0x200),
            (76, 7),
            (80, 0x10),
        ] {
            put32(&mut elf, at, value);
        }
        for &(address, word) in words {
            put32(&mut elf, 0x100 + (address - 0x0010_0100) as usize, word);
        }
        let path =
            std::env::temp_dir().join(format!("zword-return-uses-r5900-{}", std::process::id()));
        std::fs::write(&path, elf).unwrap();
        let image = Image::open(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        image
    }

    #[test]
    fn an_r5900_result_every_caller_overwrites_is_unread() {
        const JR_RA: u32 = 0x03e0_0008;
        let image = r5900_image(&[
            // The entry calls f, then g, and reads g's result.
            (0x0010_0100, 0x0c04_0050), // jal 0x100140 (f)
            (0x0010_0108, 0x0c04_0054), // jal 0x100150 (g)
            (0x0010_0110, 0x0040_202d), // daddu $a0, $v0, $zero
            (0x0010_0114, JR_RA),
            // f and g: jr $ra; addiu $v0, $zero, 1.
            (0x0010_0140, JR_RA),
            (0x0010_0144, 0x2402_0001),
            (0x0010_0150, JR_RA),
            (0x0010_0154, 0x2402_0001),
        ]);
        let index = ConsoleIndex::build(&image).expect("an R5900 index");
        // f's result is overwritten by the call of g, which writes $v0.
        assert_eq!(
            index.unread_result(0x0010_0140),
            Some(UnreadResult {
                calls: vec![0x0010_0100],
                jumps: Vec::new(),
                float_handed_on: false,
                handed_on: Vec::new(),
                reached_calls: Default::default(),
                vector: None,
            })
        );
        // g's result is read.
        assert_eq!(index.unread_result(0x0010_0150), None);
        // The image's entry may be called from anywhere.
        assert_eq!(index.unread_result(0x0010_0100), None);
    }

    #[test]
    fn r5900_steps_track_the_result_registers() {
        // addiu $v0, $zero, 1: writes $v0.
        let step = decode_r5900(0x1000, 0x2402_0001);
        assert_eq!(
            (step.reads, step.writes, step.flow),
            (0, RESULT, Flow::Next)
        );
        // move $a0, $v0 (daddu $a0, $v0, $zero): reads $v0.
        let step = decode_r5900(0x1000, 0x0040_202d);
        assert_eq!(step.reads, RESULT);
        // jal 0x100130; jr $ra.
        assert_eq!(
            decode_r5900(0x1000, 0x0c04_004c).flow,
            Flow::Call(Some(0x10_0130))
        );
        assert_eq!(decode_r5900(0x1000, 0x03e0_0008).flow, Flow::Return);
        // lwc1 $f0, 0($a0) writes $f0; mov.s $f12, $f0 reads it.
        assert_eq!(decode_r5900(0x1000, 0xc480_0000).writes, FLOAT);
        assert_eq!(decode_r5900(0x1000, 0x4600_0306).reads, FLOAT);
        // beql $a0, $zero, +2: a likely branch.
        assert_eq!(
            decode_r5900(0x1000, 0x5080_0002).flow,
            Flow::Branch {
                target: 0x100c,
                likely: true
            }
        );
    }

    #[test]
    fn ppc32_steps_track_the_result_registers() {
        // li r3, 1: writes r3. mr r31, r3 (or r31, r3, r3): reads r3.
        assert_eq!(decode_ppc32(0x8000_3100, 0x3860_0001).writes, RESULT);
        assert_eq!(decode_ppc32(0x8000_3100, 0x7c7f_1b78).reads, RESULT);
        // lwz r3, 8(r4): reads r4, writes r3.
        let step = decode_ppc32(0x8000_3100, 0x8064_0008);
        assert_eq!((step.reads, step.writes), (RESULT_HIGH, RESULT));
        // bl +0x10; blr; beqlr.
        assert_eq!(
            decode_ppc32(0x8000_3100, 0x4800_0011).flow,
            Flow::Call(Some(0x8000_3110))
        );
        assert_eq!(decode_ppc32(0x8000_3100, 0x4e80_0020).flow, Flow::Return);
        assert_eq!(
            decode_ppc32(0x8000_3100, 0x4d82_0020).flow,
            Flow::ConditionalReturn
        );
        // fmr f1, f2 writes f1; stfs f1, 0(r3) reads f1 and r3.
        assert_eq!(decode_ppc32(0x8000_3100, 0xfc20_1090).writes, FLOAT);
        assert_eq!(decode_ppc32(0x8000_3100, 0xd023_0000).reads, FLOAT | RESULT);
    }
}
