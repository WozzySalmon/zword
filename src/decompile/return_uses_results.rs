//! Which functions of a console image return a value, from what their own
//! code leaves in the result registers and what the image's calls read.
//!
//! Compilers delete a write nothing reads. So an instruction that writes a
//! result register, that no instruction of the function reads and that
//! reaches a return, made the function's result: the function returns a
//! value, whether or not a caller looks at it. Where no return is reached
//! by such a write, what the result registers hold there is left over: the
//! value the function was entered with, a temporary other instructions
//! read, or what a callee left. Then only a call whose caller reads the
//! register afterwards shows a result. A function that ends in what a
//! callee returned (`return g();` or `g();`, the same code) is told apart
//! by its callers alone.
//!
//! The answer is inferred: a function that returns, on every path, a value
//! it also used (`if (!p) return p;`) reads as one that returns nothing
//! when no direct call reads the result.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use super::super::Leftover;
use super::{ConsoleIndex, FLOAT, Flow, Isa, RESULT, Step, VECTOR};

/// Instructions one function's walk visits.
const MAX_FUNCTION_STEPS: usize = 1 << 16;
/// Writes one register may hold at one place.
const MAX_WRITES: usize = 64;

/// The registers followed: the integer, the floating-point and the vector
/// result.
const LANES: [u8; 3] = [RESULT, FLOAT, VECTOR];

/// What put a value in a result register.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Write {
    /// Nothing in the function did.
    Entry,
    /// The instruction at the address.
    Instruction(u64),
    /// The callee of the call or the tail jump at the address.
    Call(u64),
}

type Writes = [BTreeSet<Write>; LANES.len()];

/// What one function does with the result registers.
#[derive(Debug, Default)]
struct Body {
    /// The writes that reach a return or a jump to another function.
    left: Writes,
    /// The writes some instruction of the function reads.
    read: [HashSet<Write>; LANES.len()],
    /// PowerPC: the writes in the first argument register at a call or a
    /// tail jump of a known function, which may read them.
    passed: [Vec<(Write, u64)>; LANES.len()],
    /// The callee of each call and tail jump, when it is known.
    callees: HashMap<u64, Option<u64>>,
    /// Some path returns or jumps to another function.
    exits: bool,
    /// A bound was reached: nothing is known.
    unknown: bool,
}

/// Which functions return nothing.
#[derive(Debug, Default)]
pub(super) struct Results {
    /// The functions found, by entry, with what those that return nothing
    /// leave.
    known: HashMap<u64, Option<Leftover>>,
    /// The functions an instruction of which makes the integer result.
    made: HashSet<u64>,
    /// The entries of functions that code names ([`entries`]).
    called: HashSet<u64>,
}

impl Results {
    /// Whether the function at `entry` makes its integer result itself.
    pub(super) fn makes(&self, index: &ConsoleIndex, entry: u64) -> bool {
        self.made.contains(&entry)
            || (!self.known.contains_key(&entry)
                && index.word_at(entry).is_some()
                && Walk::new(index, entry, &self.called).finish().0.made(0))
    }

    /// What the function at `entry` leaves when it returns nothing.
    pub(super) fn leftover(&self, index: &ConsoleIndex, entry: u64) -> Option<Leftover> {
        if let Some(known) = self.known.get(&entry) {
            return *known;
        }
        // A function only code that builds its address names, behind one
        // whose last call does not return: no direct call reads its result.
        index.word_at(entry)?;
        let (body, _) = Walk::new(index, entry, &self.called).finish();
        if body.exits && !body.returns() {
            Some(body.leaves(|callee| self.known.get(&callee).is_none_or(Option::is_none)))
        } else {
            None
        }
    }
}

impl Body {
    /// Whether an instruction made the value in register `lane` for the
    /// return alone.
    fn made(&self, lane: usize) -> bool {
        self.left[lane]
            .iter()
            .any(|write| matches!(write, Write::Instruction(_)) && !self.read[lane].contains(write))
    }

    /// Whether the body itself shows that it returns a value.
    fn returns(&self) -> bool {
        self.unknown || (0..LANES.len()).any(|lane| self.made(lane))
    }

    fn callee(&self, write: Write) -> Option<u64> {
        match write {
            Write::Call(site) => self.callees.get(&site).copied().flatten(),
            _ => None,
        }
    }

    /// What a function that returns nothing leaves, given which callees
    /// return a value.
    fn leaves(&self, valued: impl Fn(u64) -> bool) -> Leftover {
        let hands_on = self.left[0].iter().all(|&write| {
            matches!(write, Write::Call(_)) && self.callee(write).is_none_or(&valued)
        });
        if hands_on {
            Leftover::CalleeResult
        } else {
            Leftover::Unset
        }
    }
}

struct Walk<'a> {
    index: &'a ConsoleIndex,
    entry: u64,
    /// Entries of functions: what a jump goes to is a tail call there.
    called: &'a HashSet<u64>,
    body: Body,
    states: HashMap<u64, Writes>,
    visited: BTreeSet<u64>,
    indirect: Vec<u64>,
}

impl<'a> Walk<'a> {
    fn new(index: &'a ConsoleIndex, entry: u64, called: &'a HashSet<u64>) -> Self {
        Self {
            index,
            entry,
            called,
            body: Body::default(),
            states: HashMap::new(),
            visited: BTreeSet::new(),
            indirect: Vec::new(),
        }
    }

    fn step(&self, address: u64) -> Option<Step> {
        let mut step = self.index.step_at(address)?;
        // `movz` and `movn` make a value of the old one and another.
        if self.index.isa == Isa::R5900 {
            let word = self.index.word_at(address)?;
            if word >> 26 == 0 && matches!(word & 63, 10 | 11) {
                step.writes |= super::mips_gpr((word >> 11) & 31);
            }
            // `ldl` and `lwl` load the first part of an unaligned value,
            // whose rest the instruction behind them loads.
            if matches!(word >> 26, 26 | 34) {
                step.reads = super::mips_gpr((word >> 21) & 31);
            }
        }
        // An instruction the decoder does not model reads and writes
        // nothing known; the path goes on behind it.
        if step.flow == Flow::Unknown {
            step = Step::next(0, 0);
        }
        Some(step)
    }

    /// Whether the instruction ends the path (a trap), or asks the system
    /// for something and leaves its answer in the result register.
    fn system(&self, address: u64) -> Option<bool> {
        let word = self.index.word_at(address)?;
        match (self.index.isa, word >> 26) {
            (Isa::R5900, 0) if word & 63 == 12 => Some(true),
            (Isa::R5900, 0) if word & 63 == 13 => Some(false),
            (Isa::R5900, 16) if word == 0x4200_0018 => Some(false),
            (Isa::Ppc32 | Isa::Xenon, 17) => Some(true),
            (Isa::Ppc32 | Isa::Xenon, 19) if (word >> 1) & 0x3ff == 50 => Some(false),
            _ => None,
        }
    }

    fn apply(&mut self, address: u64, step: Step, state: &mut Writes) {
        for (lane, bit) in LANES.into_iter().enumerate() {
            if step.reads & bit != 0 {
                self.body.read[lane].extend(state[lane].iter().copied());
            }
        }
        for (lane, bit) in LANES.into_iter().enumerate() {
            if step.writes & bit != 0 {
                state[lane] = BTreeSet::from([Write::Instruction(address)]);
            }
        }
    }

    /// A call or a tail jump at `address` of `target`.
    fn call(&mut self, address: u64, target: Option<u64>, state: &mut Writes) {
        self.body.callees.insert(address, target);
        if self.index.isa != Isa::R5900 {
            // r3 and f1 are the first arguments as well. What is called
            // through a pointer is taken to read r3 (`this` of a virtual
            // call).
            match target {
                Some(target) => {
                    for (passed, state) in self.body.passed.iter_mut().zip(state.iter()) {
                        passed.extend(state.iter().map(|&write| (write, target)));
                    }
                }
                None => self.body.read[0].extend(state[0].iter().copied()),
            }
        }
        *state = std::array::from_fn(|_| BTreeSet::from([Write::Call(address)]));
    }

    fn leave(&mut self, state: &Writes) {
        self.body.exits = true;
        for (left, state) in self.body.left.iter_mut().zip(state) {
            left.extend(state.iter().copied());
        }
    }

    /// Follow every path from `start`.
    fn run(&mut self, start: u64, state: Writes) {
        let mut work = VecDeque::new();
        self.join(start, &state, &mut work);
        while let Some(address) = work.pop_front() {
            if self.visited.len() > MAX_FUNCTION_STEPS || self.body.unknown {
                self.body.unknown = true;
                return;
            }
            self.visited.insert(address);
            let mut state = self.states[&address].clone();
            let Some(step) = self.step(address) else {
                continue;
            };
            match self.system(address) {
                Some(true) => {
                    self.call(address, None, &mut state);
                    self.join(address + 4, &state, &mut work);
                    continue;
                }
                Some(false) => continue,
                None => {}
            }
            self.apply(address, step, &mut state);
            let slot = self.index.isa == Isa::R5900 && step.flow != Flow::Next;
            // A likely branch skips its delay slot when not taken.
            let before_slot = state.clone();
            let next = if slot {
                self.visited.insert(address + 4);
                if let Some(slot) = self.step(address + 4) {
                    self.apply(address + 4, slot, &mut state);
                }
                address + 8
            } else {
                address + 4
            };
            match step.flow {
                Flow::Next | Flow::Unknown => self.join(next, &state, &mut work),
                // An Xbox 360 register save helper leaves the result registers.
                Flow::Call(Some(target)) if self.index.saves_registers(target) => {
                    self.join(next, &state, &mut work);
                }
                Flow::Call(target) => {
                    self.call(address, target, &mut state);
                    self.join(next, &state, &mut work);
                }
                Flow::Branch { target, likely } => {
                    let other = if likely { before_slot } else { state.clone() };
                    self.join(next, &other, &mut work);
                    self.jump(address, target, state, &mut work);
                }
                Flow::Jump(target) => self.jump(address, target, state, &mut work),
                Flow::Return => self.leave(&state),
                Flow::ConditionalReturn => {
                    self.leave(&state);
                    self.join(next, &state, &mut work);
                }
                Flow::Indirect => self.indirect.push(address),
            }
        }
    }

    fn jump(&mut self, address: u64, target: u64, mut state: Writes, work: &mut VecDeque<u64>) {
        if self.index.loads_registers(target) {
            // The Xbox 360 helper that loads the preserved registers returns.
            self.leave(&state);
        } else if target != self.entry && self.called.contains(&target) {
            self.call(address, Some(target), &mut state);
            self.leave(&state);
        } else {
            self.join(target, &state, work);
        }
    }

    fn join(&mut self, address: u64, state: &Writes, work: &mut VecDeque<u64>) {
        let known = self.states.entry(address);
        let fresh = matches!(known, std::collections::hash_map::Entry::Vacant(_));
        let known = known.or_default();
        let mut grew = fresh;
        for lane in 0..LANES.len() {
            for &write in &state[lane] {
                grew |= known[lane].insert(write);
            }
            if known[lane].len() > MAX_WRITES {
                self.body.unknown = true;
            }
        }
        if grew {
            work.push_back(address);
        }
    }

    /// The function at `entry`, with the cases of its switches: code
    /// between its own instructions that no branch reaches.
    fn finish(mut self) -> (Body, BTreeSet<u64>) {
        let entered = std::array::from_fn(|_| BTreeSet::from([Write::Entry]));
        self.run(self.entry, entered);
        let mut inside = false;
        if !self.indirect.is_empty() {
            let mut address = self.entry;
            while !self.body.unknown && self.visited.last().is_some_and(|&last| address < last) {
                if !self.visited.contains(&address) {
                    if self.called.contains(&address) {
                        break;
                    }
                    if self.index.word_at(address).is_some_and(|word| word != 0) {
                        inside = true;
                        self.run(address, Writes::default());
                    }
                }
                address += 4;
            }
        }
        // An indirect jump with no such code is a tail call.
        if !inside {
            for address in std::mem::take(&mut self.indirect) {
                self.body.callees.insert(address, None);
                self.leave(&std::array::from_fn(|_| {
                    BTreeSet::from([Write::Call(address)])
                }));
            }
        }
        (self.body, self.visited)
    }
}

/// The entries of functions that code names: what direct calls call, and
/// what a jump past the entry of another function goes to (a function
/// reached by tail calls alone).
fn entries(index: &ConsoleIndex) -> BTreeSet<u64> {
    let mut entries: BTreeSet<u64> = index.calls.iter().map(|&(target, _)| target).collect();
    // An entry found may lie between another jump and its target.
    for _ in 0..4 {
        let found: Vec<u64> = index
            .jumps
            .iter()
            // A jump to itself (an endless loop) crosses nothing.
            .filter(|&&(target, site)| target != site)
            .filter(|&&(target, site)| {
                let between = target.min(site) + 1..=target.max(site);
                !entries.contains(&target)
                    && !index.loads_registers(target)
                    && entries.range(between).next().is_some()
            })
            .map(|&(target, _)| target)
            .collect();
        if found.is_empty() {
            break;
        }
        entries.extend(found);
    }
    entries
}

/// What the image's functions return, as far as their code and the
/// image's direct calls show.
pub(super) fn results(index: &ConsoleIndex) -> Results {
    let called: HashSet<u64> = entries(index).into_iter().collect();
    let mut starts: BTreeSet<u64> = called.iter().copied().collect();
    starts.extend(index.taken.iter().copied());
    let mut bodies: BTreeMap<u64, Body> = BTreeMap::new();
    let mut covered: HashSet<u64> = HashSet::new();
    let mut add = |entry: u64, covered: &mut HashSet<u64>| {
        let (body, visited) = Walk::new(index, entry, &called).finish();
        covered.extend(visited);
        bodies.insert(entry, body);
    };
    for &entry in &starts {
        add(entry, &mut covered);
    }
    // Code nothing names: functions reached through addresses code builds.
    for (start, bytes) in &index.code {
        for row in 0..bytes.len() / 4 {
            let address = start + 4 * row as u64;
            if !covered.contains(&address) && index.word_at(address).is_some_and(|word| word != 0) {
                add(address, &mut covered);
            }
        }
    }
    let known = decide(&bodies);
    let made = bodies
        .iter()
        .filter(|(_, body)| !body.unknown && body.made(0))
        .map(|(&entry, _)| entry)
        .collect();
    Results {
        known,
        made,
        called,
    }
}

fn decide(bodies: &BTreeMap<u64, Body>) -> HashMap<u64, Option<Leftover>> {
    // PowerPC: the functions that read their first argument register, by
    // themselves or by handing it on.
    let mut takes: [HashSet<u64>; LANES.len()] = Default::default();
    // The functions whose result some caller reads.
    let mut wanted: [HashSet<u64>; LANES.len()] = Default::default();
    for lane in 0..LANES.len() {
        let mut handers: HashMap<u64, Vec<u64>> = HashMap::new();
        let mut work: Vec<u64> = Vec::new();
        for (&entry, body) in bodies {
            if body.unknown || body.read[lane].contains(&Write::Entry) {
                work.push(entry);
            }
            for &(write, callee) in &body.passed[lane] {
                if write == Write::Entry {
                    handers.entry(callee).or_default().push(entry);
                }
            }
        }
        while let Some(entry) = work.pop() {
            if takes[lane].insert(entry) {
                work.extend(handers.get(&entry).into_iter().flatten());
            }
        }
        let mut work: Vec<u64> = Vec::new();
        for body in bodies.values() {
            work.extend(
                body.read[lane]
                    .iter()
                    .filter_map(|&write| body.callee(write)),
            );
            work.extend(
                body.passed[lane]
                    .iter()
                    .filter(|(_, callee)| takes[lane].contains(callee))
                    .filter_map(|&(write, _)| body.callee(write)),
            );
        }
        // A function whose result is read hands the wish on to the callees
        // whose result it returns.
        while let Some(entry) = work.pop() {
            if wanted[lane].insert(entry)
                && let Some(body) = bodies.get(&entry)
            {
                work.extend(
                    body.left[lane]
                        .iter()
                        .filter_map(|&write| body.callee(write)),
                );
            }
        }
    }
    let valued: HashSet<u64> = bodies
        .iter()
        .filter(|&(entry, body)| {
            body.returns()
                || wanted[0].contains(entry)
                || (1..LANES.len()).any(|lane| {
                    wanted[lane].contains(entry)
                        && body.left[lane].iter().any(|&write| write != Write::Entry)
                })
        })
        .map(|(&entry, _)| entry)
        .collect();
    bodies
        .iter()
        .map(|(&entry, body)| {
            let nothing = body.exits && !valued.contains(&entry);
            (
                entry,
                nothing.then(|| body.leaves(|callee| valued.contains(&callee))),
            )
        })
        .collect()
}
