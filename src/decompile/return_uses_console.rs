//! The return-types layer's caller index for console code: PlayStation 2
//! R5900 (little-endian MIPS with branch delay slots) and 32-bit big-endian
//! PowerPC (GameCube and Wii DOL executables, PowerPC ELF).
//!
//! The answer is not the x86-64 index's (see the parent module), which
//! needs every caller to be known and to overwrite the result. Console
//! games call through tables of function pointers, and there most
//! functions would keep a result they do not have. Here the function's own
//! code is read as well: `return_uses_results` states the rule. The result
//! registers are `$v0` and `$f0` on R5900 and `r3` and `f1` on PowerPC.
//!
//! This module reads the image's code and direct calls (`jal`, `bl`) and
//! decodes what each instruction does with those registers. Every aligned
//! 32-bit word of the image's data that is a code address, and the image's
//! entry, may start a function.

use std::ops::Range;

use crate::image::Image;

use super::{Leftover, UnreadResult};

#[path = "return_uses_arguments.rs"]
mod arguments;
#[path = "return_uses_results.rs"]
mod results;

/// Executable bytes one index reads.
const MAX_CODE_BYTES: u64 = 64 << 20;
/// Data bytes one index reads.
const MAX_DATA_BYTES: u64 = 256 << 20;
/// The primary integer result register (`$v0`, `r3`).
const RESULT: u8 = 1;
/// The second integer result register (`$v1`, `r4`).
const RESULT_HIGH: u8 = 2;
/// The floating-point result register (`$f0`, `f1`).
const FLOAT: u8 = 4;
/// The vector result register of the Xbox 360 (`v1`).
const VECTOR: u8 = 8;
const LIVE_ALL: u8 = RESULT | RESULT_HIGH | FLOAT | VECTOR;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Isa {
    R5900,
    Ppc32,
    /// Xbox 360: PowerPC with 64-bit registers.
    Xenon,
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

/// The direct calls, direct jumps and possible address references of one
/// console image.
#[derive(Debug)]
pub(super) struct ConsoleIndex {
    isa: Isa,
    /// The code ranges' bytes, by start address, ascending.
    code: Vec<(u64, Vec<u8>)>,
    /// `(target, call address)` of every direct call, sorted.
    calls: Vec<(u64, u64)>,
    /// `(target, jump address)` of every direct unconditional jump.
    jumps: Vec<(u64, u64)>,
    /// Code addresses some datum may hold, sorted.
    taken: Vec<u64>,
    /// Which functions return nothing.
    results: results::Results,
    /// Xbox 360: what is known of arguments from outside the functions.
    arguments: arguments::Arguments,
}

impl ConsoleIndex {
    /// The index of an R5900 or 32-bit PowerPC image; `None` for any other
    /// image, or when a bound is reached or a read fails.
    pub(super) fn build(image: &Image) -> Option<Self> {
        let isa = match image.info.architecture.as_str() {
            crate::mips::R5900_ARCHITECTURE => Isa::R5900,
            crate::power::PPC32_ARCHITECTURE => Isa::Ppc32,
            crate::power::XENON_ARCHITECTURE => Isa::Xenon,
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
                Isa::Ppc32 | Isa::Xenon => u32::from_be_bytes(raw),
            }
        };

        let mut index = Self {
            isa,
            code: Vec::new(),
            calls: Vec::new(),
            jumps: Vec::new(),
            taken: Vec::new(),
            results: results::Results::default(),
            arguments: arguments::Arguments::default(),
        };
        for (start, bytes) in &code {
            for (row, chunk) in bytes.chunks_exact(4).enumerate() {
                let pc = start + 4 * row as u64;
                let word = word(chunk);
                match decode(isa, pc, word).flow {
                    Flow::Call(Some(target)) if executable(target) => {
                        index.calls.push((target, pc));
                    }
                    Flow::Jump(target) if executable(target) => index.jumps.push((target, pc)),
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
        index.taken.sort_unstable();
        index.taken.dedup();
        index.code = code;
        index.results = results::results(&index);
        index.arguments = arguments::Arguments::build(&index, image);
        Some(index)
    }

    /// Whether the function at `entry` returns nothing (`results`), with
    /// the calls the image holds. No answer is given for one that returns
    /// a value or that the walk does not know.
    pub(super) fn unread_result(&self, entry: u64) -> Option<UnreadResult> {
        let leftover = match self.results.leftover(self, entry) {
            Some(leftover) => leftover,
            None if self.isa != Isa::R5900 && self.results.makes(self, entry) => Leftover::Returned,
            None => return None,
        };
        let mut calls: Vec<u64> = targeted(&self.calls, entry)
            .iter()
            .map(|&(_, site)| site)
            .take(super::MAX_CALL_SITES)
            .collect();
        calls.sort_unstable();
        calls.dedup();
        Some(UnreadResult {
            calls,
            jumps: Vec::new(),
            float_handed_on: false,
            handed_on: Vec::new(),
            reached_calls: super::ReachedCalls::default(),
            vector: None,
            leftover: Some(leftover),
        })
    }

    /// The integer arguments the function at `entry` takes beyond those it
    /// `reads` (`arguments`).
    pub(super) fn unread_arguments(&self, entry: u64, reads: u8) -> u8 {
        self.arguments.unread(entry, reads)
    }

    fn word_at(&self, address: u64) -> Option<u32> {
        let at = self.code.partition_point(|(start, _)| *start <= address);
        let (start, bytes) = self.code.get(at.checked_sub(1)?)?;
        let offset = usize::try_from(address.checked_sub(*start)?).ok()?;
        let raw: [u8; 4] = bytes.get(offset..offset + 4)?.try_into().ok()?;
        Some(match self.isa {
            Isa::R5900 => u32::from_le_bytes(raw),
            Isa::Ppc32 | Isa::Xenon => u32::from_be_bytes(raw),
        })
    }

    /// Whether an Xbox 360 helper that stores a run of preserved registers
    /// for its caller starts at `address` (`std rN,-D(r1)`, `stfd` or `lfd
    /// fN,-D(r12)`, `li r11,-D` before `stvx` or `lvx vN,r11,r12`).
    fn saves_registers(&self, address: u64) -> bool {
        // `_RtlCheckStack12` leaves them as well.
        if self.isa == Isa::Xenon
            && self.word_at(address) == Some(0x7d6c_00d0)
            && self.word_at(address + 4) == Some(0x380b_0fff)
        {
            return true;
        }
        if self.isa == Isa::Xenon
            && self
                .word_at(address)
                .is_some_and(|word| word >> 16 == 0x3960)
            && self.word_at(address + 4).is_some_and(|word| {
                word >> 11 & 0x3ff == 11 << 5 | 12
                    && match word >> 26 {
                        4 => matches!(word & 0x7f3, 0x0c3 | 0x1c3),
                        31 => matches!(word & 0x7ff, 206 | 462),
                        _ => false,
                    }
            })
        {
            return true;
        }
        self.isa == Isa::Xenon
            && self.word_at(address).is_some_and(|word| {
                word >> 21 & 31 >= 14
                    && (word & 0xfc1f_8003 == 0xf801_8000
                        || word & 0xfc1f_8000 == 0xd80c_8000
                        || word & 0xfc1f_8000 == 0xc80c_8000)
                    // The next register, eight bytes further, or the end.
                    && self.word_at(address + 4).is_some_and(|next| {
                        next == word.wrapping_add(1 << 21 | 8)
                            || next == 0x9181_fff8
                            || next == 0x4e80_0020
                    })
            })
    }

    /// Whether the helper that loads them and returns (`__restgprlr_N`, `ld
    /// rN,-D(r1)`) does.
    fn loads_registers(&self, address: u64) -> bool {
        self.isa == Isa::Xenon
            && self
                .word_at(address)
                .is_some_and(|word| word & 0xfc1f_8003 == 0xe801_8000)
    }

    fn step_at(&self, address: u64) -> Option<Step> {
        Some(decode(self.isa, address, self.word_at(address)?))
    }
}

fn targeted(rows: &[(u64, u64)], entry: u64) -> &[(u64, u64)] {
    let start = rows.partition_point(|&(target, _)| target < entry);
    let end = rows.partition_point(|&(target, _)| target <= entry);
    &rows[start..end]
}

fn decode(isa: Isa, pc: u64, word: u32) -> Step {
    match isa {
        Isa::R5900 => decode_r5900(pc, word),
        Isa::Ppc32 => decode_ppc32(pc, word),
        Isa::Xenon => decode_xenon(pc, word),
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
        // `b`: a register always equals itself.
        4 if rs == rt => Step {
            reads: 0,
            writes: 0,
            flow: match branch(false) {
                Flow::Branch { target, .. } => Flow::Jump(target),
                flow => flow,
            },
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
                    // sqrt reads ft alone; abs, mov, neg and cvt.w fs alone.
                    4 => Step::next(fpr(ft), fpr(fd)),
                    5..=7 | 0x24 => Step::next(fpr(fs), fpr(fd)),
                    0..=3 | 0x16 | 0x1c | 0x1d | 0x28 | 0x29 => {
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

/// Xbox 360 code: the 32-bit instructions, the 64-bit ones, and the vector
/// ones.
fn decode_xenon(pc: u64, word: u32) -> Step {
    let mut step = decode_xenon_scalar(pc, word);
    if matches!(word >> 26, 4..=6 | 31) {
        let (reads, writes) = crate::power_ir::vector_register_use(word, 1);
        step.reads |= if reads { VECTOR } else { 0 };
        step.writes |= if writes { VECTOR } else { 0 };
    }
    step
}

fn decode_xenon_scalar(pc: u64, word: u32) -> Step {
    let (d, a, b) = (word >> 21 & 31, word >> 16 & 31, word >> 11 & 31);
    let gpr = ppc_gpr;
    let xo10 = word >> 1 & 0x3ff;
    let (opcode, low) = (word >> 26, word & 3);
    match opcode {
        4..=6 => {
            // The vector memory instructions of opcode 4 end in 0b0011.
            let memory = opcode == 4 && word & 15 & !12 == 3 && word & 0x30 == 0;
            Step::next(if memory { ra_index(a, b) } else { 0 }, 0)
        }
        // rldicl and the rest of its family; rldcl and rldcr shift by rB.
        30 => {
            let by = if word >> 1 & 8 != 0 { gpr(b) } else { 0 };
            let inserted = if word >> 2 & 7 == 3 { gpr(a) } else { 0 };
            Step::next(gpr(d) | by | inserted, gpr(a))
        }
        // ld, ldu, lwa; std, stdu.
        58 => Step::next(gpr(a), gpr(d) | if low == 1 { gpr(a) } else { 0 }),
        62 => Step::next(gpr(d) | gpr(a), if low == 1 { gpr(a) } else { 0 }),
        2 => Step::next(gpr(a), 0),
        31 => match xo10 {
            21 | 84 | 341 => Step::next(ra_index(a, b), gpr(d)),
            53 | 373 => Step::next(gpr(a) | gpr(b), gpr(d) | gpr(a)),
            149 | 214 => Step::next(gpr(d) | ra_index(a, b), 0),
            181 => Step::next(gpr(d) | gpr(a) | gpr(b), gpr(a)),
            27 | 539 | 794 => Step::next(gpr(d) | gpr(b), gpr(a)),
            58 | 826 | 827 | 986 => Step::next(gpr(d), gpr(a)),
            68 => Step::next(gpr(a) | gpr(b), 0),
            178 => Step::next(gpr(d), 0),
            // Vector loads, stores and shift controls.
            6 | 7 | 38 | 39 | 71 | 103 | 135 | 167 | 199 | 231 | 359 | 487 | 519 | 551 | 647
            | 679 | 775 | 807 | 903 | 935 => Step::next(ra_index(a, b), 0),
            _ => match word >> 1 & 0x1ff {
                9 | 73 | 233 | 457 | 489 => Step::next(gpr(a) | gpr(b), gpr(d)),
                _ => decode_ppc32(pc, word),
            },
        },
        59 if word >> 1 & 31 == 22 => Step::next(ppc_fpr(b), ppc_fpr(d)),
        63 if matches!(xo10, 814 | 815 | 846) || word >> 1 & 31 == 22 => {
            Step::next(ppc_fpr(b), ppc_fpr(d))
        }
        _ => decode_ppc32(pc, word),
    }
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
            // blrl and bctrl: calls through a register.
            16 | 528 if link => Step {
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
    fn an_r5900_function_returns_what_it_makes_for_the_return_or_a_caller_reads() {
        const JR_RA: u32 = 0x03e0_0008;
        const LW_V0: u32 = 0x8c82_0000; // lw $v0, 0($a0)
        const SW_V0: u32 = 0xac82_0004; // sw $v0, 4($a0)
        const LI_V0: u32 = 0x2402_0001; // addiu $v0, $zero, 1
        let image = r5900_image(&[
            // The entry calls 0x100140, 0x100150, 0x100160 and reads what
            // the last leaves, then 0x100170 and 0x100180.
            (0x0010_0100, 0x0c04_0050), // jal 0x100140
            (0x0010_0108, 0x0c04_0054), // jal 0x100150
            (0x0010_0110, 0x0c04_0058), // jal 0x100160
            (0x0010_0118, 0x0040_202d), // daddu $a0, $v0, $zero
            (0x0010_011c, 0x0c04_005c), // jal 0x100170
            (0x0010_0124, 0x0c04_0060), // jal 0x100180
            // `b 0x100138`: what follows is another path.
            (0x0010_012c, 0x1000_0002),
            (0x0010_0134, 0x0040_202d), // daddu $a0, $v0, $zero
            (0x0010_0138, JR_RA),
            // `return 1;`: nothing else reads the 1.
            (0x0010_0140, JR_RA),
            (0x0010_0144, LI_V0),
            // `p->b = p->a;`: `$v0` holds the copied value.
            (0x0010_0150, LW_V0),
            (0x0010_0154, JR_RA),
            (0x0010_0158, SW_V0),
            // The same code, whose caller reads `$v0`.
            (0x0010_0160, LW_V0),
            (0x0010_0164, JR_RA),
            (0x0010_0168, SW_V0),
            // Tail calls of the first two.
            (0x0010_0170, 0x0804_0050), // j 0x100140
            (0x0010_0180, 0x0804_0054), // j 0x100150
            // An endless loop: `b .`.
            (0x0010_0190, 0x1000_ffff),
        ]);
        let index = ConsoleIndex::build(&image).expect("an R5900 index");
        let left = |entry: u64| {
            index
                .unread_result(entry)
                .map(|unread| (unread.calls, unread.leftover))
        };
        assert_eq!(left(0x0010_0140), None);
        assert_eq!(
            left(0x0010_0150),
            Some((vec![0x0010_0108], Some(Leftover::Unset)))
        );
        assert_eq!(left(0x0010_0160), None);
        // `return f();` or `f();`: only a caller could tell.
        assert_eq!(
            left(0x0010_0170),
            Some((vec![0x0010_011c], Some(Leftover::CalleeResult)))
        );
        // The callee returns nothing, so neither does this.
        assert_eq!(
            left(0x0010_0180),
            Some((vec![0x0010_0124], Some(Leftover::Unset)))
        );
    }

    /// A GameCube executable whose text section, at 0x80003100, holds `words`.
    fn dol_image(words: &[(u32, u32)]) -> Image {
        let mut file = vec![0_u8; 0x200];
        let mut put = |offset: usize, word: u32| {
            file[offset..offset + 4].copy_from_slice(&word.to_be_bytes());
        };
        for (at, value) in [
            (0x00, 0x100),
            (0x48, 0x8000_3100),
            (0x90, 0x100),
            (0xe0, 0x8000_3100),
        ] {
            put(at, value);
        }
        for &(address, word) in words {
            put((address - 0x8000_3000) as usize, word);
        }
        let path =
            std::env::temp_dir().join(format!("zword-return-uses-dol-{}", std::process::id()));
        std::fs::write(&path, file).unwrap();
        let image = Image::open(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        image
    }

    #[test]
    fn a_powerpc_result_is_read_by_a_call_that_takes_it_as_its_argument() {
        const BLR: u32 = 0x4e80_0020;
        const LWZ: u32 = 0x8063_0000; // lwz r3, 0(r3)
        const STW: u32 = 0x907f_0000; // stw r3, 0(r31)
        let image = dol_image(&[
            // `g(f()); h(); k();` with g reading r3 and k ignoring it.
            (0x8000_3100, 0x4800_0041), // bl 0x80003140 (f)
            (0x8000_3104, 0x4800_004d), // bl 0x80003150 (g)
            (0x8000_3108, 0x4800_0059), // bl 0x80003160 (h)
            (0x8000_310c, 0x4800_0065), // bl 0x80003170 (k)
            (0x8000_3110, 0x4800_0071), // bl 0x80003180
            (0x8000_3114, 0x3860_0000), // li r3, 0
            (0x8000_3118, BLR),
            // f and h: a value the function itself stores.
            (0x8000_3140, LWZ),
            (0x8000_3144, STW),
            (0x8000_3148, BLR),
            (0x8000_3150, STW),
            (0x8000_3154, BLR),
            (0x8000_3160, LWZ),
            (0x8000_3164, STW),
            (0x8000_3168, BLR),
            // k writes r3 before anything reads it.
            (0x8000_3170, 0x3860_0001), // li r3, 1
            (0x8000_3174, STW),
            (0x8000_3178, BLR),
            // A virtual call: `li r3, 1; blrl`. The 1 is its argument.
            (0x8000_3180, 0x3860_0001),
            (0x8000_3184, 0x4e80_0021), // blrl
            (0x8000_3188, 0x3860_0001),
            (0x8000_318c, STW),
            (0x8000_3190, BLR),
        ]);
        let index = ConsoleIndex::build(&image).expect("a PowerPC index");
        let left = |entry: u64| {
            index
                .unread_result(entry)
                .and_then(|unread| unread.leftover)
        };
        assert_eq!(left(0x8000_3140), None);
        assert_eq!(left(0x8000_3160), Some(Leftover::Unset));
        assert_eq!(left(0x8000_3170), Some(Leftover::Unset));
        assert_eq!(left(0x8000_3180), Some(Leftover::Unset));
        // blrl is a call, not something unknown.
        assert_eq!(
            decode_ppc32(0x8000_3100, 0x4e80_0021).flow,
            Flow::Call(None)
        );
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
