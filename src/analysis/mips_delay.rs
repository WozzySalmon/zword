//! MIPS-I, R5900 and MIPS32/MIPS64 fetch order. Transfers and delay slots
//! retain their source addresses. R5900 and MIPS32/64 likely branches bypass
//! the slot when not taken. The MIPS32/64 profile reads words in the image's
//! byte order and uses 64-bit addresses for N64.
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use anyhow::{Result, bail};
use iced_x86::FlowControl;

use super::{
    CodeSource, CodeWindow, FunctionGraph, HARD_MAX_BLOCKS, HARD_MAX_INSTRUCTIONS,
    InstructionRecord, Limits, MAX_CACHED_WINDOWS, code_window, finalize, push_warning,
};
use crate::mips;

pub(crate) const BEFORE_SLOT: &str = "mips_delay";
pub(crate) const LOCAL_CALL: &str = "mips_delay_local_call";
pub(crate) const SLOT_END: &str = "mips_delay_end";

#[derive(Clone, Copy)]
enum Profile {
    MipsI { local_call_evidence: bool },
    R5900,
    Mips(crate::mips64::Variant),
}

impl Profile {
    fn name(self) -> &'static str {
        match self {
            Self::MipsI { .. } => "MIPS-I",
            Self::R5900 => "R5900",
            Self::Mips(variant) => variant.architecture(),
        }
    }

    fn decode(self, address: u64, raw: &[u8; 4]) -> Option<mips::Decoded> {
        match self {
            Self::MipsI { .. } => mips::decode(address, raw),
            Self::R5900 => crate::r5900::decode(address, raw),
            Self::Mips(variant) => crate::mips64::decode(variant, address, raw)
                .map(|insn| crate::mips64::traversal_view(variant, &insn)),
        }
    }

    /// The word in the image's byte order.
    fn word(self, raw: [u8; 4]) -> u32 {
        match self {
            Self::Mips(variant) => variant.word(raw),
            _ => u32::from_le_bytes(raw),
        }
    }

    fn advance(self, address: u64) -> u64 {
        match self {
            Self::Mips(variant) => variant.advance(address, 4),
            _ => u64::from((address as u32).wrapping_add(4)),
        }
    }

    fn address_space_end(self) -> u64 {
        match self {
            Self::Mips(variant) => variant.address_space_end(),
            _ => 1 << 32,
        }
    }

    /// A branch-likely transfer, whose slot runs only on the taken path.
    fn is_likely(self, address: u64, raw: [u8; 4]) -> bool {
        match self {
            Self::R5900 => crate::r5900::is_branch_likely(u32::from_le_bytes(raw)),
            Self::Mips(variant) => {
                crate::mips64::decode(variant, address, &raw).is_some_and(|insn| insn.likely)
            }
            Self::MipsI { .. } => false,
        }
    }

    fn conditional_call(self, instruction: &mips::Decoded) -> Option<u64> {
        if matches!(self, Self::R5900 | Self::Mips(_))
            && matches!(
                instruction.control,
                Some(mips::Control::Conditional { link: Some(_), .. })
            )
        {
            instruction.target
        } else {
            None
        }
    }
}

struct Traversal<'a, S> {
    source: &'a S,
    windows: VecDeque<CodeWindow>,
    cache_capacity: usize,
    records: BTreeMap<u64, InstructionRecord>,
    leaders: BTreeSet<u64>,
    slots: BTreeSet<u64>,
    resumed_syscalls: BTreeSet<u64>,
    exit_syscalls: BTreeSet<u64>,
    calls: BTreeMap<u64, u64>,
    queue: VecDeque<u64>,
    warnings: Vec<String>,
    partial: bool,
    limits: Limits,
    profile: Profile,
    tables: &'a [crate::jump_table::Dispatch],
    tail_jumps: &'a BTreeMap<u64, String>,
}

pub(super) fn analyze(
    source: &impl CodeSource,
    entry: u64,
    limits: Limits,
    local_call_evidence: bool,
) -> Result<FunctionGraph> {
    let empty = BTreeMap::new();
    analyze_profile(
        source,
        entry,
        limits,
        Profile::MipsI {
            local_call_evidence,
        },
        &[],
        &empty,
    )
}

pub(super) fn analyze_mips(
    source: &impl CodeSource,
    entry: u64,
    limits: Limits,
    variant: crate::mips64::Variant,
) -> Result<FunctionGraph> {
    let empty = BTreeMap::new();
    analyze_profile(source, entry, limits, Profile::Mips(variant), &[], &empty)
}

#[cfg(test)]
pub(super) fn analyze_r5900(
    source: &impl CodeSource,
    entry: u64,
    limits: Limits,
) -> Result<FunctionGraph> {
    let empty = BTreeMap::new();
    analyze_profile(source, entry, limits, Profile::R5900, &[], &empty)
}

pub(super) fn analyze_r5900_with_tables(
    source: &impl CodeSource,
    entry: u64,
    limits: Limits,
    tables: &[crate::jump_table::Dispatch],
    tail_jumps: &BTreeMap<u64, String>,
) -> Result<FunctionGraph> {
    analyze_profile(source, entry, limits, Profile::R5900, tables, tail_jumps)
}

fn analyze_profile(
    source: &impl CodeSource,
    entry: u64,
    limits: Limits,
    profile: Profile,
    tables: &[crate::jump_table::Dispatch],
    tail_jumps: &BTreeMap<u64, String>,
) -> Result<FunctionGraph> {
    let architecture = profile.name();
    if limits.max_instructions == 0
        || limits.max_blocks == 0
        || limits.max_instructions > HARD_MAX_INSTRUCTIONS
        || limits.max_blocks > HARD_MAX_BLOCKS
    {
        bail!("invalid {architecture} analysis limits");
    }
    if entry >= profile.address_space_end() || !entry.is_multiple_of(4) {
        bail!("0x{entry:x} is outside the aligned {architecture} address space");
    }
    if !source.is_executable_address(entry) {
        bail!("0x{entry:x} is not in file-backed executable memory");
    }
    let mut walk = Traversal {
        source,
        windows: VecDeque::new(),
        cache_capacity: if source.can_reuse_code_windows() {
            MAX_CACHED_WINDOWS
        } else {
            0
        },
        records: BTreeMap::new(),
        leaders: BTreeSet::from([entry]),
        slots: BTreeSet::new(),
        resumed_syscalls: BTreeSet::new(),
        exit_syscalls: BTreeSet::new(),
        calls: BTreeMap::new(),
        queue: VecDeque::from([entry]),
        warnings: Vec::new(),
        partial: false,
        limits,
        profile,
        tables,
        tail_jumps,
    };
    walk.run()?;
    Ok(finalize(
        entry,
        &[],
        walk.records,
        walk.leaders,
        walk.calls,
        walk.warnings,
        walk.partial,
        limits,
    ))
}

impl<S: CodeSource> Traversal<'_, S> {
    fn word(&mut self, address: u64) -> Result<Option<[u8; 4]>> {
        // A partial word leaves its bytes in the unexplored range.
        if !self.source.is_executable_address(address) {
            return Ok(None);
        }
        let bytes = code_window(
            self.source,
            &mut self.windows,
            address,
            self.cache_capacity,
            4,
        )?;
        Ok(bytes.get(..4).and_then(|word| word.try_into().ok()))
    }

    fn warn(&mut self, warning: String) {
        self.partial = true;
        push_warning(&mut self.warnings, warning);
    }

    fn room(&mut self, count: usize) -> bool {
        if count
            <= self
                .limits
                .max_instructions
                .saturating_sub(self.records.len())
        {
            return true;
        }
        self.warn(format!(
            "instruction limit {} reached",
            self.limits.max_instructions
        ));
        self.queue.clear();
        false
    }

    fn record(
        &mut self,
        address: u64,
        raw: [u8; 4],
        decoded: Option<mips::Decoded>,
        flow: &str,
        successors: Vec<u64>,
    ) {
        self.records.insert(
            address,
            InstructionRecord {
                address,
                size: 4,
                bytes: crate::analysis::RecordBytes::new(&raw),
                text: decoded.map_or_else(
                    || format!(".word 0x{:08x}", self.profile.word(raw)),
                    |i| i.text,
                ),
                flow: crate::analysis::Flow::from(flow.to_owned()),
                successors: successors.into(),
                thumb_it: None,
                jump_table: None,
                go_call: None,
                pe_import: None,
                xbe_kernel_import: None,
            },
        );
    }

    fn run(&mut self) -> Result<()> {
        let architecture = self.profile.name();
        while let Some(mut pc) = self.queue.pop_front() {
            if self.leaders.len() > self.limits.max_blocks {
                self.warn(format!("block limit {} reached", self.limits.max_blocks));
                break;
            }
            let mut previous = None;
            loop {
                if self.slots.contains(&pc) {
                    self.warn(format!(
                        "control enters {architecture} delay slot 0x{pc:x} directly"
                    ));
                    break;
                }
                if self.records.contains_key(&pc) || !self.room(1) {
                    break;
                }
                let Some(raw) = self.word(pc)? else {
                    self.warn(format!(
                        "missing {architecture} instruction word at 0x{pc:x}"
                    ));
                    break;
                };
                let Some(decoded) = self.profile.decode(pc, &raw) else {
                    self.warn(format!(
                        "unsupported {architecture} instruction at 0x{pc:x}"
                    ));
                    self.record(pc, raw, None, "opaque", Vec::new());
                    break;
                };
                if decoded.control.is_some() {
                    if decoded.flow == FlowControl::ConditionalBranch
                        && self.profile.is_likely(pc, raw)
                    {
                        self.likely_delay(pc, raw, decoded)?;
                    } else {
                        self.delay(pc, raw, decoded)?;
                    }
                    break;
                }
                if decoded.flow != FlowControl::Next {
                    if matches!(self.profile, Profile::R5900)
                        && !self.leaders.contains(&pc)
                        && let Some(code) = previous.and_then(|word| {
                            mips::r5900_setup_syscall(word, u32::from_le_bytes(raw))
                        })
                    {
                        // The previous instruction ran in this linear path.
                        // A BIOS exception/failure path remains unmodeled.
                        self.resumed_syscalls.insert(pc);
                        self.warn(format!(
                            "R5900 syscall {code} at 0x{pc:x} may resume; BIOS effects are unresolved"
                        ));
                        let next = self.profile.advance(pc);
                        self.record(pc, raw, Some(decoded), "r5900_syscall_resume", vec![next]);
                        previous = None;
                        pc = next;
                        continue;
                    }
                    // A MIPS32/64 trap (`break`, `sdbbp`, `eret`), or an R5900
                    // `break` (emitted by EE-GCC for division-by-zero checks),
                    // ends the path on purpose.
                    let raw_word = u32::from_le_bytes(raw);
                    let r5900_break = matches!(self.profile, Profile::R5900)
                        && (raw_word >> 26) == 0
                        && (raw_word & 63) == 0x0d;
                    // So does a PS2 kernel call that never returns (`Exit`,
                    // `ExitThread`, ...) right after its `$v1` setup.
                    let r5900_exit = matches!(self.profile, Profile::R5900)
                        && !self.leaders.contains(&pc)
                        && previous
                            .and_then(|word| mips::r5900_exit_syscall(word, raw_word))
                            .is_some();
                    if r5900_exit {
                        self.exit_syscalls.insert(pc);
                    }
                    if !matches!(self.profile, Profile::Mips(_)) && !r5900_break && !r5900_exit {
                        self.warn(format!("unresolved {architecture} exception at 0x{pc:x}"));
                    }
                    self.record(pc, raw, Some(decoded), "trap", Vec::new());
                    break;
                }
                let next = self.profile.advance(pc);
                self.record(pc, raw, Some(decoded), "next", vec![next]);
                previous = (next > pc).then_some(u32::from_le_bytes(raw));
                pc = next;
            }
        }
        Ok(())
    }

    fn delay(&mut self, pc: u64, raw: [u8; 4], decoded: mips::Decoded) -> Result<()> {
        let architecture = self.profile.name();
        let slot = self.profile.advance(pc);
        // Keep the pair in one block even when the preceding sequential
        // block reached its maximum packed instruction count.
        self.leaders.insert(pc);
        if !self.room(2) {
            self.record(pc, raw, Some(decoded), "opaque", Vec::new());
            return Ok(());
        }
        if slot < pc || self.leaders.contains(&slot) || self.records.contains_key(&slot) {
            self.warn(format!(
                "unrepresentable {architecture} delay-slot context at 0x{slot:x}"
            ));
            self.record(pc, raw, Some(decoded), "opaque", Vec::new());
            return Ok(());
        }
        let Some(slot_raw) = self.word(slot)? else {
            self.warn(format!("missing {architecture} delay slot at 0x{slot:x}"));
            self.record(pc, raw, Some(decoded), "opaque", Vec::new());
            return Ok(());
        };
        self.slots.insert(slot);
        let slot_instruction = self.profile.decode(slot, &slot_raw);
        let mut successors = Vec::with_capacity(2);
        let mut transfer_flow = BEFORE_SLOT;
        let mut jump_table = None;
        if slot_instruction
            .as_ref()
            .is_some_and(|i| i.flow == FlowControl::Next && i.control.is_none())
        {
            let continuations = match decoded.flow {
                FlowControl::Call => {
                    if let Some(target) = decoded.target {
                        self.calls.insert(pc, target);
                        if matches!(
                            self.profile,
                            Profile::MipsI {
                                local_call_evidence: true
                            }
                        ) && matches!(
                            decoded.control,
                            Some(mips::Control::Direct { link: Some(31) })
                        ) && target != slot
                            && target != self.profile.advance(slot)
                            && !self.slots.contains(&target)
                            && self
                                .word(target)?
                                .is_some_and(|bytes| mips::decode(target, &bytes).is_some())
                        {
                            transfer_flow = LOCAL_CALL;
                        }
                    }
                    [Some(self.profile.advance(slot)), None]
                }
                FlowControl::IndirectCall => {
                    self.warn(format!(
                        "unresolved {architecture} indirect call at 0x{pc:x}"
                    ));
                    [Some(self.profile.advance(slot)), None]
                }
                FlowControl::ConditionalBranch => {
                    if let Some(target) = self.profile.conditional_call(&decoded) {
                        self.calls.insert(pc, target);
                        [Some(self.profile.advance(slot)), None]
                    } else {
                        [decoded.target, Some(self.profile.advance(slot))]
                    }
                }
                FlowControl::UnconditionalBranch => {
                    if let Some(evidence) = self.tail_jumps.get(&slot) {
                        push_warning(&mut self.warnings, evidence.clone());
                        [None, None]
                    } else {
                        [decoded.target, None]
                    }
                }
                FlowControl::Return => [None, None],
                _ => {
                    if let Some(dispatch) = self.tables.iter().find(|t| t.jump_address == slot) {
                        for entry in &dispatch.evidence.entries {
                            if self.enqueue_successor(pc, entry.target_address) {
                                successors.push(entry.target_address);
                            }
                        }
                        jump_table = Some(dispatch.evidence.clone());
                    } else {
                        self.warn(format!(
                            "unresolved {architecture} indirect transfer at 0x{pc:x}"
                        ));
                    }
                    [None, None]
                }
            };
            for target in continuations.into_iter().flatten() {
                if self.enqueue_successor(pc, target) {
                    successors.push(target);
                }
            }
            successors.dedup();
        } else {
            self.warn(format!(
                "unmodeled instruction in {architecture} delay slot at 0x{slot:x}"
            ));
        }
        self.record(pc, raw, Some(decoded), transfer_flow, vec![slot]);
        self.record(slot, slot_raw, slot_instruction, SLOT_END, successors);
        if let Some(evidence) = jump_table
            && let Some(record) = self.records.get_mut(&slot)
        {
            record.jump_table = Some(Box::new(evidence));
        }
        Ok(())
    }

    /// Split the taken delay slot into a separate basic block. The branch's
    /// other edge goes directly to PC+8 and never executes the slot.
    fn likely_delay(&mut self, pc: u64, raw: [u8; 4], decoded: mips::Decoded) -> Result<()> {
        let slot = self.profile.advance(pc);
        let fallthrough = self.profile.advance(slot);
        if !self.room(2) {
            self.record(pc, raw, Some(decoded), "opaque", Vec::new());
            return Ok(());
        }
        let mut branch_edges = Vec::with_capacity(2);
        if slot < pc || self.leaders.contains(&slot) || self.records.contains_key(&slot) {
            self.warn(format!(
                "unrepresentable R5900 likely slot context at 0x{slot:x}"
            ));
        } else if let Some(slot_raw) = self.word(slot)? {
            self.slots.insert(slot);
            self.leaders.insert(slot);
            branch_edges.push(slot);
            let slot_instruction = self.profile.decode(slot, &slot_raw);
            let mut slot_edges = Vec::with_capacity(1);
            if slot_instruction
                .as_ref()
                .is_some_and(|i| i.flow == FlowControl::Next && i.control.is_none())
            {
                let target = if let Some(target) = self.profile.conditional_call(&decoded) {
                    self.calls.insert(pc, target);
                    Some(fallthrough)
                } else {
                    decoded.target
                };
                if let Some(target) = target
                    && self.enqueue_successor(pc, target)
                {
                    slot_edges.push(target);
                }
            } else if !matches!(self.profile, Profile::R5900)
                || u32::from_le_bytes(slot_raw) & 0xfc00_003f != 0x0d
            {
                // A `break` there ends the taken path on purpose: EE-GCC's
                // check for a zero divisor (`beql $v1, $zero; break 7`).
                self.warn(format!(
                    "unmodeled instruction in R5900 likely slot at 0x{slot:x}"
                ));
            }
            self.record(slot, slot_raw, slot_instruction, SLOT_END, slot_edges);
        } else {
            self.warn(format!("missing R5900 likely delay slot at 0x{slot:x}"));
        }
        if self.enqueue_successor(pc, fallthrough) {
            branch_edges.push(fallthrough);
        }
        self.record(pc, raw, Some(decoded), "conditional_branch", branch_edges);
        Ok(())
    }

    fn enqueue_successor(&mut self, pc: u64, target: u64) -> bool {
        if self.resumed_syscalls.contains(&target) || self.exit_syscalls.contains(&target) {
            self.warn(format!(
                "unexplored R5900 successor 0x{target:x} of 0x{pc:x} skips the syscall setup"
            ));
            return false;
        }
        let enters_slot = self.slots.contains(&target);
        if enters_slot || !self.source.is_executable_address(target) {
            let architecture = self.profile.name();
            self.warn(format!(
                "unexplored {architecture} successor 0x{target:x} of 0x{pc:x}"
            ));
            // A likely slot is a distinct block. An ordinary jump to that
            // address must not inherit the pending branch's destination.
            return !enters_slot || matches!(self.profile, Profile::MipsI { .. });
        } else if self.leaders.insert(target) {
            self.queue.push_back(target);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::AnalysisStatus;

    struct Fixture(Vec<u8>);

    const ENTRY: u64 = 0x1000;
    const JR_RA: u32 = 0x03e0_0008;

    impl CodeSource for Fixture {
        fn is_executable_address(&self, address: u64) -> bool {
            address
                .checked_sub(ENTRY)
                .is_some_and(|offset| offset < self.0.len() as u64)
        }

        fn read_code(&self, address: u64, max_len: usize) -> Result<Vec<u8>> {
            let offset = address.checked_sub(ENTRY).unwrap() as usize;
            Ok(self.0[offset..self.0.len().min(offset.saturating_add(max_len))].to_vec())
        }
    }

    fn graph(words: &[u32]) -> FunctionGraph {
        let source = Fixture(words.iter().flat_map(|word| word.to_le_bytes()).collect());
        let limits = Limits {
            max_instructions: 64,
            max_blocks: 16,
        };
        analyze_r5900(&source, ENTRY, limits).unwrap()
    }

    #[test]
    fn a_break_in_an_r5900_likely_slot_ends_the_taken_path_without_a_warning() {
        // div $zero, $v0, $v1; beql $v1, $zero, +1; break 7; mfhi $v0; jr $ra
        let graph = graph(&[0x0043_001a, 0x5060_0001, 0x0000_01cd, 0x0000_1010, JR_RA, 0]);
        assert_eq!(graph.warnings, Vec::<String>::new());
        assert_eq!(graph.status, AnalysisStatus::Complete);
        let trap = graph
            .blocks
            .iter()
            .find(|block| block.start == 0x1008)
            .expect("the slot's block");
        assert!(trap.successors.is_empty());
    }

    #[test]
    fn an_r5900_call_through_a_register_leaves_no_gap_in_the_ir() {
        let lift = |graph: &FunctionGraph| {
            crate::ir::lift_function_for_schema_x1(
                graph,
                crate::ir::R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION,
                false,
            )
        };
        // jalr $a0; nop; jr $ra; nop
        let mut called = graph(&[0x0080_f809, 0, JR_RA, 0]);
        // What the caller of the traversal fills in.
        called.format = "elf".into();
        called.architecture = mips::R5900_ARCHITECTURE.into();
        assert_eq!(called.status, AnalysisStatus::Partial);
        assert_eq!(lift(&called).status, AnalysisStatus::Complete);
        // Any other warning is a gap.
        called
            .warnings
            .push("unresolved R5900 indirect transfer at 0x1000".into());
        assert_eq!(lift(&called).status, AnalysisStatus::Partial);
    }

    #[test]
    fn r5900_likely_executes_the_original_slot_only_on_the_taken_path() {
        // beql a0,zero,0x1010; sq zero,0(v0).
        let graph = graph(&[0x5080_0003, 0x7c40_0000, JR_RA, 0, JR_RA, 0]);
        assert_eq!(graph.status, AnalysisStatus::Complete);
        assert_eq!(graph.blocks[0].start, ENTRY);
        assert_eq!(graph.blocks[0].successors[..], [0x1004, 0x1008]);
        assert_eq!(graph.blocks[1].start, 0x1004);
        assert_eq!(graph.blocks[1].successors[..], [0x1010]);
        assert_eq!(graph.blocks[1].instructions[0].bytes, "0000407c");
        assert!(graph.blocks[1].instructions[0].text.starts_with("sq "));
        assert_eq!(graph.blocks[2].start, 0x1008);
        assert_eq!(graph.blocks[3].start, 0x1010);
    }

    #[test]
    fn r5900_likely_retains_annulled_path_when_taken_slot_is_unmodeled() {
        let graph = graph(&[0x5080_0003, JR_RA, JR_RA, 0, JR_RA, 0]);
        assert_eq!(graph.status, AnalysisStatus::Partial);
        assert_eq!(graph.blocks[0].successors[..], [0x1004, 0x1008]);
        assert!(graph.blocks[1].successors.is_empty());
        assert_eq!(graph.blocks[2].start, 0x1008);
        assert!(!graph.blocks.iter().any(|block| block.start == 0x1010));
    }

    #[test]
    fn r5900_conditional_link_names_the_call_and_keeps_call_continuation() {
        // bgezall a0,0x1010 conditionally calls, returning to PC+8.
        let graph = graph(&[0x0493_0003, 0, JR_RA, 0, JR_RA, 0]);
        assert_eq!(graph.call_targets, [0x1010]);
        assert_eq!(graph.blocks[0].successors[..], [0x1004, 0x1008]);
        assert_eq!(graph.blocks[1].successors[..], [0x1008]);
        assert!(!graph.blocks.iter().any(|block| block.start == 0x1010));
    }

    #[test]
    fn r5900_direct_jump_into_a_likely_slot_does_not_reuse_the_taken_context() {
        // beql a0,zero,0x1014; nop; j 0x1004; nop.
        let graph = graph(&[0x5080_0004, 0, 0x0800_0401, 0, 0, JR_RA, 0]);
        assert_eq!(graph.status, AnalysisStatus::Partial);
        assert_eq!(graph.blocks[1].successors[..], [0x1014]);
        let ordinary_jump = graph
            .blocks
            .iter()
            .find(|block| block.start == 0x1008)
            .unwrap();
        assert!(ordinary_jump.successors.is_empty());
        assert!(
            graph
                .warnings
                .iter()
                .any(|warning| warning.contains("successor 0x1004"))
        );
    }

    #[test]
    fn r5900_only_qualified_sequential_setup_syscalls_get_possible_continuations() {
        let graph = graph(&[
            0x2403_003c,
            0x0000_000c, // SetupThread
            0x2403_003d,
            0x0000_000c, // SetupHeap
            0x2403_0064,
            0x0000_000c, // FlushCache
            0x2403_0004,
            0x0000_000c, // Exit
            JR_RA,
            0,
        ]);
        let rows = graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .collect::<Vec<_>>();
        assert_eq!(graph.status, AnalysisStatus::Partial);
        assert_eq!(rows.len(), 8);
        for index in [1, 3, 5] {
            assert_eq!(rows[index].flow, "r5900_syscall_resume");
            assert_eq!(rows[index].successors[..], [rows[index + 1].address]);
            assert_eq!(rows[index].bytes, "0c000000");
        }
        assert_eq!(rows[7].flow, "trap");
        assert!(rows[7].successors.is_empty());
    }

    #[test]
    fn r5900_exit_syscalls_end_the_path_without_a_warning() {
        for code in [4_u32, 6, 7, 35, 36, 0x7b] {
            let graph = graph(&[0x2403_0000 | code, 0x0000_000c, JR_RA, 0]);
            let rows = graph
                .blocks
                .iter()
                .flat_map(|block| &block.instructions)
                .collect::<Vec<_>>();
            assert_eq!(graph.status, AnalysisStatus::Complete, "{code}");
            assert!(graph.warnings.is_empty(), "{code}: {:?}", graph.warnings);
            assert_eq!(rows.len(), 2);
            assert_eq!(rows[1].flow, "trap");
            assert!(rows[1].successors.is_empty());
        }
        // Syscall 5 (`ResumeIntrDispatch`) is not a clean noreturn exit.
        let graph_5 = graph(&[0x2403_0005, 0x0000_000c, JR_RA, 0]);
        assert_eq!(graph_5.status, AnalysisStatus::Partial);
        // A jump straight to the syscall skips the `$v1` setup.
        let graph_jump = graph(&[0x0800_0404, 0, 0, 0x2403_0004, 0x0000_000c, JR_RA, 0]);
        assert_eq!(graph_jump.status, AnalysisStatus::Partial);
        // A branch discovered *after* the exit syscall was walked must still
        // warn and mark the graph Partial:
        // 0x1000: beq $a0, $zero, 0x1010 (taken -> 0x1010 li v1, 4; syscall)
        // 0x1004: nop
        // 0x1008: beq $zero, $zero, 0x1014 (jumps directly to syscall with v1=0x3c)
        // 0x100c: addiu $v1, $zero, 0x3c (delay slot)
        // 0x1010: addiu $v1, $zero, 4
        // 0x1014: syscall
        // 0x1018: jr $ra; nop
        let graph_late = graph(&[
            0x1080_0003,
            0x0000_0000,
            0x1000_0002,
            0x2403_003c,
            0x2403_0004,
            0x0000_000c,
            JR_RA,
            0x0000_0000,
        ]);
        assert_eq!(graph_late.status, AnalysisStatus::Partial);
        assert!(
            graph_late
                .warnings
                .iter()
                .any(|w| w.contains("skips the syscall setup")),
            "expected skipped-setup warning, got {:?}",
            graph_late.warnings
        );
    }

    #[test]
    fn r5900_jump_to_syscall_does_not_treat_the_preceding_word_as_executed() {
        // Jump over the apparent SetupThread immediate to the syscall.
        let graph = graph(&[0x0800_0404, 0, 0, 0x2403_003c, 0x0000_000c, JR_RA, 0]);
        let syscall = &graph.blocks.last().unwrap().instructions[0];
        assert_eq!(graph.status, AnalysisStatus::Partial);
        assert_eq!(syscall.address, 0x1010);
        assert_eq!(syscall.flow, "trap");
        assert!(syscall.successors.is_empty());
    }

    struct Based(u64, Vec<u8>);

    impl CodeSource for Based {
        fn is_executable_address(&self, address: u64) -> bool {
            address
                .checked_sub(self.0)
                .is_some_and(|offset| offset < self.1.len() as u64)
        }

        fn read_code(&self, address: u64, max_len: usize) -> Result<Vec<u8>> {
            let offset = (address - self.0) as usize;
            Ok(self.1[offset..self.1.len().min(offset.saturating_add(max_len))].to_vec())
        }
    }

    fn mips_graph(variant: crate::mips64::Variant, base: u64, words: &[u32]) -> FunctionGraph {
        let bytes = words
            .iter()
            .flat_map(|word| {
                if variant.big_endian {
                    word.to_be_bytes()
                } else {
                    word.to_le_bytes()
                }
            })
            .collect();
        let limits = Limits {
            max_instructions: 64,
            max_blocks: 16,
        };
        analyze_mips(&Based(base, bytes), base, limits, variant).unwrap()
    }

    #[test]
    fn mips32_big_endian_pairs_slots_and_ends_paths_at_returns_and_traps() {
        use crate::mips64::{Abi, Variant};
        // bnez $a0, +0xc ; addiu $v0, $zero, 1 ; jr $ra ; nop ; break 7
        let graph = mips_graph(
            Variant::new(Abi::O32, true),
            0x40_0000,
            &[0x1480_0003, 0x2402_0001, JR_RA, 0, 0x0007_000d],
        );
        assert_eq!(graph.status, AnalysisStatus::Complete);
        assert_eq!(graph.blocks[0].instructions[0].flow, BEFORE_SLOT);
        assert_eq!(graph.blocks[0].instructions[1].flow, SLOT_END);
        assert_eq!(graph.blocks[0].successors[..], [0x40_0010, 0x40_0008]);
        assert!(graph.blocks[0].instructions[0].text.starts_with("bnez $a0"));
        assert_eq!(graph.blocks[0].instructions[0].bytes, "14800003");
        let trap = graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .find(|record| record.address == 0x40_0010)
            .unwrap();
        assert_eq!(trap.flow, "trap");
    }

    #[test]
    fn mips64_addresses_above_four_gib_and_likely_slots() {
        use crate::mips64::{Abi, Variant};
        let base = 0x1_2000_0000;
        // beql $a0, $zero, +0xc ; daddiu $v0, $zero, 1 ; jr $ra ; nop ; jr $ra ; nop
        let graph = mips_graph(
            Variant::new(Abi::N64, false),
            base,
            &[0x5080_0003, 0x6402_0001, JR_RA, 0, JR_RA, 0],
        );
        assert_eq!(graph.status, AnalysisStatus::Complete);
        assert_eq!(graph.blocks[0].successors[..], [base + 4, base + 8]);
        assert_eq!(graph.blocks[1].start, base + 4);
        assert_eq!(graph.blocks[1].successors[..], [base + 0x10]);
        // A 32-bit variant rejects the same entry.
        let bytes = vec![0; 8];
        assert!(
            analyze_mips(
                &Based(base, bytes),
                base,
                Limits {
                    max_instructions: 8,
                    max_blocks: 4
                },
                Variant::new(Abi::O32, false)
            )
            .is_err()
        );
    }
}
