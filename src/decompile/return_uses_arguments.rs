//! Xbox 360: the integer arguments a function takes but does not read, from
//! what the rest of the image shows.
//!
//! - A function in a table of code addresses in read-only data is a virtual
//!   function: it takes `this` in `r3`.
//! - A register every direct call of the function sets, and sets for the
//!   call alone (no instruction reads it in between), holds an argument.
//!
//! Both are inferred. A table can hold plain callbacks, and a register can
//! hold a leftover at every call of a function called once.

use std::collections::{HashMap, HashSet};

use super::{ConsoleIndex, Flow, Isa};
use crate::image::Image;

#[derive(Debug, Default)]
pub(super) struct Arguments {
    /// The functions in tables of read-only data.
    tables: HashSet<u64>,
    /// The argument registers set at every call of a function, `r3` as bit 0.
    set: HashMap<u64, u8>,
}

/// The integer argument registers among the general registers of `mask`.
const fn arguments(mask: u32) -> u8 {
    (mask >> 3) as u8
}

impl Arguments {
    pub(super) fn build(index: &ConsoleIndex, image: &Image) -> Self {
        let mut found = Self::default();
        if index.isa != Isa::Xenon {
            return found;
        }
        for segment in &image.info.segments {
            if segment.readable
                && !segment.writable
                && !segment.executable
                // The function table names every function.
                && segment.name.as_deref() != Some(".pdata")
            {
                let end = segment.address + segment.file_size.min(segment.memory_size);
                let mut cursor = (segment.address + 3) & !3;
                while cursor + 4 <= end {
                    let wanted = ((end - cursor) as usize).min(crate::image::MAX_MAPPED_BYTE_READ);
                    let Ok(read) = image.read_mapped_prefix(cursor, wanted) else {
                        break;
                    };
                    let usable = read.bytes.len() & !3;
                    if usable == 0 {
                        break;
                    }
                    found
                        .tables
                        .extend(read.bytes[..usable].chunks_exact(4).filter_map(|word| {
                            let word = u32::from_be_bytes(word.try_into().expect("four bytes"));
                            index.word_at(u64::from(word)).map(|_| u64::from(word))
                        }));
                    cursor += usable as u64;
                }
            }
        }
        found.calls(index);
        found
    }

    /// Follow the code in a line and note, at each call, the registers set
    /// since the last call, jump target or read.
    fn calls(&mut self, index: &ConsoleIndex) {
        let mut targets: HashSet<u64> = HashSet::new();
        let mut functions: HashSet<u64> = index.calls.iter().map(|&(target, _)| target).collect();
        functions.extend(self.tables.iter().copied());
        let steps = |visit: &mut dyn FnMut(u64, u32, Flow)| {
            for (start, bytes) in &index.code {
                for (row, word) in bytes.chunks_exact(4).enumerate() {
                    let address = start + 4 * row as u64;
                    let word = u32::from_be_bytes(word.try_into().expect("four bytes"));
                    visit(address, word, super::decode(index.isa, address, word).flow);
                }
            }
        };
        steps(&mut |_, _, flow| {
            if let Flow::Branch { target, .. } | Flow::Jump(target) = flow {
                targets.insert(target);
            }
        });
        let mut set = 0_u8;
        steps(&mut |address, word, flow| {
            if targets.contains(&address) || functions.contains(&address) {
                set = 0;
            }
            match flow {
                Flow::Next | Flow::Unknown | Flow::Branch { .. } | Flow::ConditionalReturn => {
                    let (reads, writes) = crate::power_ir::general_register_use(word);
                    set = set & !arguments(reads) | arguments(writes);
                }
                Flow::Call(Some(target)) if index.saves_registers(target) => {}
                Flow::Call(Some(target)) => {
                    self.note(target, set);
                    set = 0;
                }
                Flow::Jump(target) => {
                    if functions.contains(&target) {
                        self.note(target, set);
                    }
                    set = 0;
                }
                Flow::Call(None) | Flow::Return | Flow::Indirect => set = 0,
            }
        });
    }

    fn note(&mut self, target: u64, set: u8) {
        self.set
            .entry(target)
            .and_modify(|known| *known &= set)
            .or_insert(set);
    }

    /// The integer argument registers of the function at `entry` beyond
    /// those it reads (`reads`, `r3` as bit 0).
    pub(super) fn unread(&self, entry: u64, reads: u8) -> u8 {
        let mut taken = reads;
        if reads == 0 && self.tables.contains(&entry) {
            taken = 1;
        }
        // The next registers without a gap.
        let set = self.set.get(&entry).copied().unwrap_or(0);
        while taken != u8::MAX {
            let next = (8 - taken.leading_zeros()) as u8;
            if next > 7 || set & 1 << next == 0 {
                break;
            }
            taken |= 1 << next;
        }
        taken & !reads
    }
}
