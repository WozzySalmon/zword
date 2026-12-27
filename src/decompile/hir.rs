//! High-level IR of the native decompiler pipeline.
//!
//! A function is a control-flow graph of blocks over one value arena in
//! pruned SSA form. Constants, live-in values and unknown values are leaves
//! without a position; every other value is listed once, in execution order,
//! in the phi list or body of its block. Each value records the instructions
//! it came from and whether it is derived, assumed or unknown.

use serde::{Deserialize, Serialize};

use crate::analysis::BoundaryConfidence;
use crate::ir::{
    Aarch64AesOp, Aarch64IntrinsicOp, BinaryOp, CallConvention, Effect, FlagRule, LiftStatus,
    PackedBinaryOp,
};
use crate::pe_import_calls::PeImportTransfer;
use crate::ssa::Variable;

use super::origin::{AssumptionId, Basis, Evidence, InsnIx, OriginId, OriginTable, RuleId};

pub type ValueId = u32;
pub type BlockId = u32;
pub type VarId = u16;
/// A memory state. Until memory is partitioned it is an ordinary value of
/// the single memory variable.
pub type MemId = ValueId;
pub type SlotId = u32;
pub type IntrinsicId = u32;
/// Index into `Function::symbols`.
pub type Symbol = u32;

pub const MAX_ISSUES: usize = 1_024;

/// The 128 bits of an integer constant, held as two 64-bit halves.
///
/// A `u128` is aligned to 16 bytes. As the payload of `Op::Const` it made
/// every operation 32 bytes and every value 64, where the halves leave them
/// at 24 and 48: the value arena of a large function is a quarter smaller.
/// It converts from and to `u128` and is stored as that number.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(from = "u128", into = "u128")]
pub struct Const128 {
    low: u64,
    high: u64,
}

impl Const128 {
    pub const ZERO: Self = Self::new(0);

    pub const fn new(value: u128) -> Self {
        Self {
            low: value as u64,
            high: (value >> 64) as u64,
        }
    }

    pub const fn get(self) -> u128 {
        (self.high as u128) << 64 | self.low as u128
    }
}

impl From<u128> for Const128 {
    fn from(value: u128) -> Self {
        Self::new(value)
    }
}

impl From<Const128> for u128 {
    fn from(value: Const128) -> Self {
        value.get()
    }
}

impl PartialEq<u128> for Const128 {
    fn eq(&self, other: &u128) -> bool {
        self.get() == *other
    }
}

impl std::ops::BitAnd<u128> for Const128 {
    type Output = u128;

    fn bitand(self, mask: u128) -> u128 {
        self.get() & mask
    }
}

impl std::fmt::Debug for Const128 {
    /// As the number prints.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.get(), formatter)
    }
}

impl std::fmt::LowerHex for Const128 {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::LowerHex::fmt(&self.get(), formatter)
    }
}

/// What a value holds.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum Class {
    /// An unsigned bit vector of `bits` bits.
    Int,
    /// A flag tuple: the x86 arithmetic flags or NZCV.
    Flags,
    /// A memory state token.
    Mem,
    /// The results of a call or intrinsic, read through `Op::Result`.
    Tuple,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Complete,
    Partial,
    Unsupported,
    Failed,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum IssueKind {
    /// The source IR covers the recorded graph only partially.
    SourcePartial,
    /// A recorded or decoded edge leaves the recovered blocks.
    MissingSuccessor,
    UnreachableBlock,
    /// An instruction without modeled semantics; its writes are unknown.
    UnmodeledInstruction,
    /// Two effects of one instruction write the same state.
    ConflictingWrites,
    /// An effect that violates the IR schema's own invariants.
    MalformedEffect,
    InferredCallAbi,
    /// An i386 call uses the callee's ret immediate without a proof of
    /// its stack depth. Keep the call site partial even with all arguments.
    UnprovenI386Stack,
    UnresolvedCallAbi,
    /// The block's continuation could not be derived from its last instruction.
    UnresolvedContinuation,
    /// A condition code this pipeline does not know.
    UnsupportedCondition,
    /// Simplification stopped at a resource cap. The function is valid and
    /// partially simplified.
    SimplifyLimit,
    /// A value the instruction at the address leaves in XMM0 reaches a
    /// return and the pseudocode does not show it (`xmm_results`).
    FloatReturnNotRendered,
    /// A value the instruction at the address leaves in XMM0 to XMM3
    /// reaches a call or a jump out of the function and the pseudocode does
    /// not show it (`xmm_results`).
    FloatCallArgumentNotRendered,
    /// The return at the address leaves a value the function wrote in X1,
    /// the AAPCS64 register of the second half of a 16-byte result, and no
    /// evidence says whether it is one (`pair_results`).
    SecondResultInX1,
    /// The same for RDX under System V AMD64 (`pair_results`).
    SecondResultInRdx,
    /// The 68000-family return at the address leaves a value the function
    /// wrote in a register other than D0, and nothing says whether a
    /// caller reads it (`m68k_results`).
    M68kValueLeftInRegister,
    /// The condition codes of a compare or test reach the 68000-family
    /// return at the address with nothing in the function reading them
    /// (`m68k_results`).
    M68kConditionCodesLeft,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Issue {
    pub kind: IssueKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub address: Option<u64>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AssumptionKind {
    /// The callee follows this convention and returns to the next instruction.
    CallAbi { convention: CallConvention },
    /// The observed Darwin import uses its documented register contract
    /// on returning paths. Authentication remains a checked operation.
    DarwinStackCheck { slot: u64 },
    /// A caller observes only the listed state at a return.
    ReturnObservation,
    /// Authentication of the return address the function signed on entry
    /// (PACIASP/PACIBSP paired with AUTIASP/AUTIBSP, RETAA or RETAB)
    /// succeeds, so it yields the entry value of the link register; see
    /// `pac`.
    AuthenticatedReturn,
    /// A store-exclusive retried until it succeeds (LDXR/STXR loop) is the
    /// store of its successful iteration, with status 0; see `atomic`.
    ExclusiveStoreSucceeds,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Assumption {
    pub id: AssumptionId,
    pub kind: AssumptionKind,
}

/// What became of a recorded instruction.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Fate {
    /// Its effects are represented by values or a terminator.
    Lowered,
    /// It has no register, memory or control effect (NOP, CET and BTI markers).
    NoEffect,
    /// It is represented only by an opaque effect and unknown results.
    Opaque,
    /// Its block is not reachable from the entry and was not lowered.
    Unreachable,
    /// It was lowered, and simplification left no value that cites it.
    Eliminated { reason: Elimination },
}

/// Why simplification left no value citing an instruction.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Elimination {
    /// Nothing reads any value it computed.
    Dead,
    /// A value it computed equals a value another instruction computed,
    /// and was replaced by that value.
    Forwarded,
    /// Its block cannot run: a branch that leads to it tests a constant.
    NeverExecuted,
    /// Its values are read only by state the output does not print: what
    /// an exit observes (a restored preserved register, the stack pointer,
    /// the memory state), or what a call found in a register its
    /// convention does not pass when that is a leftover of other work.
    Unobserved,
    /// A control transfer the layout of the output makes implicit: a jump
    /// to the statement that follows, or the back edge of a loop.
    Structured,
    /// The output reached its size limit before the instruction's
    /// statement was printed.
    OutputLimit,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Insn {
    pub address: u64,
    pub size: u32,
    pub status: LiftStatus,
    pub fate: Fate,
    /// Position in the source IR: block index and instruction index.
    pub ir_block: u32,
    pub ir_index: u32,
    /// Index into `Function::imports` for an observed import slot use.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub import: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Var {
    pub variable: Variable,
    pub bits: u16,
    pub class: Class,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum X86Cc {
    O,
    No,
    B,
    Ae,
    E,
    Ne,
    Be,
    A,
    S,
    Ns,
    P,
    Np,
    L,
    Ge,
    Le,
    G,
}

impl X86Cc {
    /// The decoded condition-code names used by the IR.
    pub fn parse(code: &str) -> Option<Self> {
        Some(match code {
            "o" => Self::O,
            "no" => Self::No,
            "b" => Self::B,
            "ae" => Self::Ae,
            "e" => Self::E,
            "ne" => Self::Ne,
            "be" => Self::Be,
            "a" => Self::A,
            "s" => Self::S,
            "ns" => Self::Ns,
            "p" => Self::P,
            "np" => Self::Np,
            "l" => Self::L,
            "ge" => Self::Ge,
            "le" => Self::Le,
            "g" => Self::G,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::O => "o",
            Self::No => "no",
            Self::B => "b",
            Self::Ae => "ae",
            Self::E => "e",
            Self::Ne => "ne",
            Self::Be => "be",
            Self::A => "a",
            Self::S => "s",
            Self::Ns => "ns",
            Self::P => "p",
            Self::Np => "np",
            Self::L => "l",
            Self::Ge => "ge",
            Self::Le => "le",
            Self::G => "g",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum CondCode {
    X86(X86Cc),
    /// A64 ConditionHolds encoding, 0 through 13.
    Aarch64(u8),
    /// Arm ConditionPassed encoding, 0 through 13.
    Arm32(u8),
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum Flag {
    Carry,
    Parity,
    Adjust,
    Zero,
    Sign,
    Overflow,
    Negative,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum Pred {
    Eq,
    Ne,
    Ult,
    Ule,
    Ugt,
    Uge,
    Slt,
    Sle,
    Sgt,
    Sge,
}

/// A floating-point relation between the two operands of a compare. The
/// ordered forms are false and the unordered forms are true when either
/// operand is a NaN.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum FloatPred {
    /// Equal.
    Oeq,
    /// Less than.
    Olt,
    /// Less than or equal.
    Ole,
    /// Greater than.
    Ogt,
    /// Greater than or equal.
    Oge,
    /// Neither operand is a NaN.
    Ord,
    /// Unordered, less than or greater than: not equal.
    Une,
    /// Unordered or less than: not greater than or equal.
    Ult,
    /// Unordered, less than or equal: not greater than.
    Ule,
    /// Unordered or greater than: not less than or equal.
    Ugt,
    /// Unordered, greater than or equal: not less than.
    Uge,
    /// Either operand is a NaN.
    Uno,
}

/// Pure IR value operators retained as intrinsics.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ValueOp {
    /// `Value::ByteSwap`: argument is the operand.
    ByteSwap { lane_bits: u16 },
    /// `Value::CountLeadingZeros`.
    CountLeadingZeros,
    /// `Value::MultiplyHigh` of two 64-bit operands.
    MultiplyHigh { signed: bool },
    /// A MIPS-I 32-bit quotient or remainder. A zero divisor and signed
    /// overflow leave the result undetermined.
    MipsDivide { signed: bool, remainder: bool },
    /// `Value::RepeatLane`.
    RepeatLane { lane_bits: u16 },
    /// `Value::PackedShiftLeft`.
    PackedShiftLeft { lane_bits: u16, amount: u8 },
    /// `Value::Arm32Add8Ge`: arguments are left and right.
    Arm32Add8Ge,
    /// `Value::Arm32Select8`: arguments are left, right and GE.
    Arm32Select8,
    /// `Value::PackedBinary`.
    PackedBinary { op: PackedBinaryOp, lane_bits: u16 },
    /// Exactly 128 bits. Arguments are the old state and any round key.
    Aarch64Aes { op: Aarch64AesOp },
    /// `Value::Aarch64Intrinsic`: arguments are the operands in order.
    Aarch64Intrinsic { op: Aarch64IntrinsicOp },
    /// `Value::PowerVector`: arguments are the memory state for the kinds
    /// that read memory, then the operands in order.
    PowerVector { op: crate::ir::PowerVectorOp },
    /// `Value::ReadMemoryLanes`: arguments are the memory state and address.
    LoadLanes { lane_bits: u16 },
    /// An `Effect::Arm32Float` other than `TransferFlags` (IR schema 61):
    /// arguments are its operands in order, then FPSCR's controls
    /// (`arm_fpscr`). The value is the operation's result (`exceptions`
    /// false: the destination's bits, or for a comparison the FPSCR word
    /// with NZCV in bits 31:28 and zeros elsewhere), or the FPSCR
    /// cumulative exception bits it raises (`exceptions` true).
    Arm32Float {
        op: crate::ir::Arm32FloatOp,
        bits: u16,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fixed_bits: Option<u8>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fraction_bits: Option<u8>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        exceptions: bool,
    },
    /// A PowerPC single-precision conversion of raw bits, exact as the
    /// Power ISA defines it: `widen` turns the 32-bit single a load reads
    /// into the 64-bit double an FPR holds (`lfs`, signalling NaNs kept);
    /// otherwise the FPR's double is narrowed to the 32-bit single a store
    /// writes (`stfs`, without rounding). The argument is the operand.
    PowerSingle { widen: bool },
}

/// An operation without a first-class `Op`. LDG retains its known input
/// and output registers even though the external allocation tag is unknown.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum IntrinsicDef {
    /// One IR effect applied to the listed variables. The arguments are the
    /// values of `reads` before the instruction, in that order. Result `n`
    /// is the value of `writes[n]` afterwards. Every other variable is
    /// unchanged by this effect.
    Effect {
        effect: Box<Effect>,
        reads: Vec<VarId>,
        writes: Vec<VarId>,
        /// It does something besides computing its results, so it is kept
        /// even when no result is used.
        side_effect: bool,
    },
    Value {
        op: ValueOp,
    },
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Target {
    Direct { address: u64 },
    Indirect { value: ValueId },
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ArgLoc {
    Register(VarId),
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct Arg {
    pub loc: ArgLoc,
    pub value: ValueId,
    /// A definition inside the function reaches the call: the register does
    /// not still hold what it held at function entry untouched.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub written: bool,
    /// An XMM argument register that an instruction of the function read
    /// after writing it (`xmm_results::Sites::spare`): it holds an argument
    /// or a temporary of the computation that read it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub spare: bool,
}

/// A call as recorded: the target and the state the callee may read. Argument
/// and result recovery belong to a later stage and extend this record.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CallSite {
    pub target: Target,
    /// Convention inferred from the image, absent when none was inferred.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub convention: Option<CallConvention>,
    /// Candidate argument registers with their values before the call.
    pub args: Vec<Arg>,
    /// Memory state before the call.
    pub mem: MemId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub link_address: Option<u64>,
    /// The convention is an assumption about the callee.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assumption: Option<AssumptionId>,
}

impl CallSite {
    pub(super) fn darwin_stack_check(&self, function: &Function) -> Option<u64> {
        match function.assumptions.get(self.assumption? as usize)?.kind {
            AssumptionKind::DarwinStackCheck { slot } => Some(slot),
            _ => None,
        }
    }

    fn map_operands(&mut self, mut apply: impl FnMut(&mut ValueId)) {
        if let Target::Indirect { value } = &mut self.target {
            apply(value);
        }
        self.args.iter_mut().for_each(|arg| apply(&mut arg.value));
        apply(&mut self.mem);
    }
}

/// Why an exit observes a value.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RetLoc {
    /// The scalar integer return register.
    Integer(VarId),
    /// The vector return register.
    Vector(VarId),
    /// The memory state.
    Memory(VarId),
    /// A register a caller may rely on being preserved, including the
    /// stack pointer.
    Preserved(VarId),
    /// Any other tracked state, observed because the continuation is
    /// outside the recovered function.
    Live(VarId),
    /// The second integer return register (RDX, X1) at a return of a
    /// function that leaves a value it wrote there (the pair-results
    /// layer, `pair_results`): the high half of a pair result.
    Second(VarId),
    /// A 68000-family register or condition code that reaches a return
    /// holding a value the function wrote, outside the shown result
    /// (`m68k_results`): it may be a result, and the text names it.
    Left(VarId),
}

impl RetLoc {
    pub fn var(self) -> VarId {
        match self {
            Self::Integer(var)
            | Self::Vector(var)
            | Self::Memory(var)
            | Self::Preserved(var)
            | Self::Live(var)
            | Self::Second(var)
            | Self::Left(var) => var,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum Op {
    /// An integer constant of the value's width.
    Const(Const128),
    /// The variable's value at function entry.
    LiveIn(VarId),
    /// One input per predecessor of the block, in predecessor order.
    Phi {
        var: VarId,
        inputs: Box<[(BlockId, ValueId)]>,
    },
    /// The variable after `cause` changed it in a way the IR does not model.
    /// Where paths that each left the variable unknown meet, one unknown
    /// stands for all of them: `cause` is then the earliest of those
    /// instructions and the value's origin lists every one.
    ///
    /// A one-bit integer unknown of a flag variable is one flag that the
    /// rule of `cause` leaves undefined.
    Unknown {
        var: VarId,
        cause: InsnIx,
    },
    /// Both operands have the value's width, except that the right operand
    /// of a shift, rotate or bit-field operator may be wider.
    Bin(BinaryOp, ValueId, ValueId),
    Not(ValueId),
    Neg(ValueId),
    /// Extend a narrower operand to the value's width.
    Ext {
        signed: bool,
        v: ValueId,
    },
    /// Bits `lo .. lo + bits` of a wider operand.
    Extract {
        lo: u8,
        v: ValueId,
    },
    /// `into` with bits `lo .. lo + width(v)` replaced by `v`.
    Insert {
        lo: u8,
        into: ValueId,
        v: ValueId,
    },
    /// The flag tuple a flag rule produces for two operands of the value's
    /// width. `prev` is the incoming tuple of a rule that reads it.
    Flags {
        rule: FlagRule,
        op: BinaryOp,
        a: ValueId,
        b: ValueId,
        prev: Option<ValueId>,
    },
    /// One flag of a tuple, as a 1-bit integer.
    FlagBit {
        which: Flag,
        flags: ValueId,
    },
    /// A condition code evaluated on a flag tuple, as a 1-bit integer.
    Cond {
        cc: CondCode,
        flags: ValueId,
    },
    /// A relational comparison of two operands of equal width, 1 bit.
    Cmp {
        pred: Pred,
        a: ValueId,
        b: ValueId,
    },
    /// A relation between the operands of a floating-point compare, 1 bit.
    /// `compare` is the compare instruction's intrinsic, which holds the
    /// operands.
    FloatCmp {
        pred: FloatPred,
        compare: ValueId,
    },
    /// `t` when the 1-bit `c` is one, otherwise `f`. Both are evaluated.
    Select {
        c: ValueId,
        t: ValueId,
        f: ValueId,
    },
    /// A little-endian load of the value's width.
    Load {
        mem: MemId,
        addr: ValueId,
    },
    /// A little-endian store of `v`. The value is the new memory state.
    Store {
        mem_in: MemId,
        addr: ValueId,
        v: ValueId,
    },
    /// A write to PSTATE.DIT, with its new value encoded in bit 24.
    Aarch64DitWrite {
        value: ValueId,
    },
    SlotAddr(SlotId),
    Call(Box<CallSite>),
    /// A result of a call, named by a later stage.
    CallResult {
        call: ValueId,
        loc: RetLoc,
    },
    Intrinsic {
        name: IntrinsicId,
        args: Box<[ValueId]>,
    },
    /// Result `index` of an intrinsic.
    Result {
        of: ValueId,
        index: u8,
    },
    /// An instruction whose effect is not modeled. The state it may change
    /// is unknown afterwards; `memory` says whether that includes memory.
    OpaqueEffect {
        reason: Symbol,
        memory: bool,
    },
}

impl Op {
    /// The integer constant `value`.
    pub const fn constant(value: u128) -> Self {
        Self::Const(Const128::new(value))
    }

    /// Visit every value this operation reads.
    pub fn for_each_operand(&self, mut visit: impl FnMut(ValueId)) {
        match self {
            Self::Const(_)
            | Self::LiveIn(_)
            | Self::Unknown { .. }
            | Self::SlotAddr(_)
            | Self::OpaqueEffect { .. } => {}
            Self::Phi { inputs, .. } => inputs.iter().for_each(|&(_, value)| visit(value)),
            Self::Bin(_, a, b) | Self::Cmp { a, b, .. } => {
                visit(*a);
                visit(*b);
            }
            Self::Not(v)
            | Self::Neg(v)
            | Self::Ext { v, .. }
            | Self::Extract { v, .. }
            | Self::Aarch64DitWrite { value: v }
            | Self::FlagBit { flags: v, .. }
            | Self::Cond { flags: v, .. }
            | Self::CallResult { call: v, .. }
            | Self::FloatCmp { compare: v, .. }
            | Self::Result { of: v, .. } => visit(*v),
            Self::Insert { into, v, .. } => {
                visit(*into);
                visit(*v);
            }
            Self::Flags { a, b, prev, .. } => {
                visit(*a);
                visit(*b);
                if let Some(prev) = prev {
                    visit(*prev);
                }
            }
            Self::Select { c, t, f } => {
                visit(*c);
                visit(*t);
                visit(*f);
            }
            Self::Load { mem, addr } => {
                visit(*mem);
                visit(*addr);
            }
            Self::Store { mem_in, addr, v } => {
                visit(*mem_in);
                visit(*addr);
                visit(*v);
            }
            Self::Call(site) => {
                if let Target::Indirect { value } = site.target {
                    visit(value);
                }
                site.args.iter().for_each(|arg| visit(arg.value));
                visit(site.mem);
            }
            Self::Intrinsic { args, .. } => args.iter().for_each(|&value| visit(value)),
        }
    }

    /// Replace every value this operation reads.
    pub fn map_operands(&mut self, mut map: impl FnMut(ValueId) -> ValueId) {
        let mut apply = |value: &mut ValueId| *value = map(*value);
        match self {
            Self::Const(_)
            | Self::LiveIn(_)
            | Self::Unknown { .. }
            | Self::SlotAddr(_)
            | Self::OpaqueEffect { .. } => {}
            Self::Phi { inputs, .. } => inputs.iter_mut().for_each(|(_, value)| apply(value)),
            Self::Bin(_, a, b) | Self::Cmp { a, b, .. } => {
                apply(a);
                apply(b);
            }
            Self::Not(v)
            | Self::Neg(v)
            | Self::Ext { v, .. }
            | Self::Extract { v, .. }
            | Self::Aarch64DitWrite { value: v }
            | Self::FlagBit { flags: v, .. }
            | Self::Cond { flags: v, .. }
            | Self::CallResult { call: v, .. }
            | Self::FloatCmp { compare: v, .. }
            | Self::Result { of: v, .. } => apply(v),
            Self::Insert { into, v, .. } => {
                apply(into);
                apply(v);
            }
            Self::Flags { a, b, prev, .. } => {
                apply(a);
                apply(b);
                if let Some(prev) = prev {
                    apply(prev);
                }
            }
            Self::Select { c, t, f } => {
                apply(c);
                apply(t);
                apply(f);
            }
            Self::Load { mem, addr } => {
                apply(mem);
                apply(addr);
            }
            Self::Store { mem_in, addr, v } => {
                apply(mem_in);
                apply(addr);
                apply(v);
            }
            Self::Call(site) => site.map_operands(apply),
            Self::Intrinsic { args, .. } => args.iter_mut().for_each(apply),
        }
    }

    /// Leaves have no position in a block.
    pub fn is_leaf(&self) -> bool {
        matches!(
            self,
            Self::Const(_) | Self::LiveIn(_) | Self::Unknown { .. } | Self::SlotAddr(_)
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Value {
    pub op: Op,
    /// Width of an integer; operand width of a flag tuple; zero otherwise.
    pub bits: u16,
    pub class: Class,
    pub origin: OriginId,
    pub basis: Basis,
    /// Number of operand and terminator references to this value.
    pub uses: u32,
    /// It is, or is computed from, an unknown value.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub tainted: bool,
    /// The simplification rule that gave the value its present form. The
    /// value's origin then also lists the instructions of every value the
    /// rule consumed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rule: Option<RuleId>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum Terminator {
    Jump(BlockId),
    Branch {
        cond: ValueId,
        then_: BlockId,
        else_: BlockId,
    },
    Switch {
        sel: ValueId,
        cases: Vec<(u64, BlockId)>,
        default: Option<BlockId>,
        evidence: Evidence,
    },
    Return {
        /// State a caller may observe, with the value reaching the return.
        values: Vec<(RetLoc, ValueId)>,
        /// The return address operand of a register return.
        target: Option<ValueId>,
        stack_pop_bytes: u16,
    },
    /// A jump to another function, which returns to this function's caller.
    /// `values` lists the state that caller may observe, as at a return.
    TailCall {
        site: Box<CallSite>,
        values: Vec<(RetLoc, ValueId)>,
    },
    /// An indirect branch. `targets` are destinations inferred from
    /// file-backed evidence; with none the continuation is outside the
    /// recovered function and `values` lists the state it may observe.
    IndirectJump {
        target: ValueId,
        targets: Vec<BlockId>,
        values: Vec<(RetLoc, ValueId)>,
    },
    /// Control leaves the recovered blocks, or continues in a way the
    /// instruction does not determine. `target` is a known destination
    /// address; `targets` are recorded successor blocks whose selection is
    /// not modeled.
    Unrecovered {
        target: Option<u64>,
        targets: Vec<BlockId>,
        values: Vec<(RetLoc, ValueId)>,
    },
    /// An instruction without architectural fallthrough, such as UD2.
    NoReturn,
}

impl Terminator {
    pub fn for_each_operand(&self, mut visit: impl FnMut(ValueId)) {
        match self {
            Self::Jump(_) | Self::NoReturn => {}
            Self::Branch { cond, .. } => visit(*cond),
            Self::Switch { sel, .. } => visit(*sel),
            Self::Return { values, target, .. } => {
                values.iter().for_each(|&(_, value)| visit(value));
                if let Some(target) = target {
                    visit(*target);
                }
            }
            Self::TailCall { site, values } => {
                if let Target::Indirect { value } = site.target {
                    visit(value);
                }
                site.args.iter().for_each(|arg| visit(arg.value));
                visit(site.mem);
                values.iter().for_each(|&(_, value)| visit(value));
            }
            Self::IndirectJump { target, values, .. } => {
                visit(*target);
                values.iter().for_each(|&(_, value)| visit(value));
            }
            Self::Unrecovered { values, .. } => values.iter().for_each(|&(_, value)| visit(value)),
        }
    }
}

impl Terminator {
    /// The blocks control may continue in, in the terminator's own order.
    pub fn successors(&self) -> Vec<BlockId> {
        match self {
            Self::Jump(target) => vec![*target],
            Self::Branch { then_, else_, .. } => vec![*then_, *else_],
            Self::Switch { cases, default, .. } => cases
                .iter()
                .map(|&(_, target)| target)
                .chain(*default)
                .collect(),
            Self::IndirectJump { targets, .. } | Self::Unrecovered { targets, .. } => {
                targets.clone()
            }
            Self::Return { .. } | Self::TailCall { .. } | Self::NoReturn => Vec::new(),
        }
    }

    /// Rename every block this terminator names.
    pub fn map_blocks(&mut self, mut map: impl FnMut(BlockId) -> BlockId) {
        match self {
            Self::Jump(target) => *target = map(*target),
            Self::Branch { then_, else_, .. } => {
                *then_ = map(*then_);
                *else_ = map(*else_);
            }
            Self::Switch { cases, default, .. } => {
                cases
                    .iter_mut()
                    .for_each(|(_, target)| *target = map(*target));
                if let Some(default) = default {
                    *default = map(*default);
                }
            }
            Self::IndirectJump { targets, .. } | Self::Unrecovered { targets, .. } => {
                targets.iter_mut().for_each(|target| *target = map(*target));
            }
            Self::Return { .. } | Self::TailCall { .. } | Self::NoReturn => {}
        }
    }

    /// Replace every value this terminator reads.
    pub fn map_operands(&mut self, mut map: impl FnMut(ValueId) -> ValueId) {
        let mut apply = |value: &mut ValueId| *value = map(*value);
        match self {
            Self::Jump(_) | Self::NoReturn => {}
            Self::Branch { cond, .. } => apply(cond),
            Self::Switch { sel, .. } => apply(sel),
            Self::Return { values, target, .. } => {
                values.iter_mut().for_each(|(_, value)| apply(value));
                if let Some(target) = target {
                    apply(target);
                }
            }
            Self::TailCall { site, values } => {
                site.map_operands(&mut apply);
                values.iter_mut().for_each(|(_, value)| apply(value));
            }
            Self::IndirectJump { target, values, .. } => {
                apply(target);
                values.iter_mut().for_each(|(_, value)| apply(value));
            }
            Self::Unrecovered { values, .. } => {
                values.iter_mut().for_each(|(_, value)| apply(value));
            }
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BlockKind {
    /// Instructions of the source function.
    Code,
    /// An empty block before an entry block that is also a branch target,
    /// so that the entry of the graph has no predecessor.
    EntryStub,
    /// An empty block standing for a destination outside the recovered
    /// blocks, reached by one arm of a conditional branch.
    Leave,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Block {
    pub start: u64,
    pub kind: BlockKind,
    /// The block's instructions: a range of `Function::insns`.
    pub first_insn: InsnIx,
    pub insn_count: u32,
    pub phis: Vec<ValueId>,
    pub body: Vec<ValueId>,
    pub term: Terminator,
    pub preds: Vec<BlockId>,
    pub succs: Vec<BlockId>,
    /// Immediate dominator. The entry block is its own.
    pub idom: BlockId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_header: Option<BlockId>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Function {
    pub entry: u64,
    pub source_schema_version: u32,
    pub status: Status,
    pub boundary_confidence: BoundaryConfidence,
    /// Instructions in the order of the blocks as built. Blocks are in
    /// reverse postorder and the entry is block zero.
    pub insns: Vec<Insn>,
    pub blocks: Vec<Block>,
    pub values: Vec<Value>,
    pub vars: Vec<Var>,
    pub intrinsics: Vec<IntrinsicDef>,
    pub symbols: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub imports: Vec<PeImportTransfer>,
    pub origins: OriginTable,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub assumptions: Vec<Assumption>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub issues: Vec<Issue>,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub omitted_issues: usize,
    /// Jumps (by instruction address) by which this function, a part a
    /// compiler split off another function, continues in that function and
    /// its frame (graph evidence `analysis::FRAGMENT_EXIT_WARNING_PREFIX`).
    /// Each ends a block as an `Unrecovered` exit to its known target.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fragment_exits: Vec<u64>,
    /// Calls (by instruction address) after which the graph does not go on
    /// because the bytes there are another function's, while nothing proves
    /// that the callee does not return (graph evidence
    /// `analysis::FUNCTION_END_WARNING_PREFIX`). Each ends its block
    /// without a successor, and the text says what is not known there.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub function_ends: Vec<u64>,
    /// The explicit-returns layer (`explicit_returns`, semantic profile bit
    /// 99): some return of the function shows the integer return register's
    /// value and another shows none, so the function is declared with a
    /// result and every return states what the register holds there.
    #[serde(default, skip_serializing_if = "is_false")]
    pub explicit_returns: bool,
    /// With `explicit_returns`: the integer return register is also one of
    /// the convention's argument registers (R0 under AAPCS32, X0 under
    /// AAPCS64), so its entry value is one a caller passed and a return
    /// that leaves the register alone hands that value back. Unset where
    /// the register is none (RAX): its entry value is nothing a caller
    /// set, and such a return stays `return;`.
    #[serde(default, skip_serializing_if = "is_false")]
    pub explicit_entry_returns: bool,
    /// PowerPC consoles: the function puts a value into the result register
    /// for its return (`return_uses_results`), so its first argument, which
    /// arrives in that register, is a result where a return leaves it there
    /// (`return this;`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub returns_first_argument: bool,
    /// The call instructions of callees declared without a result whose
    /// leftover in the integer return register was made an unknown
    /// (`readable_declarations::forget_void_results`,
    /// `calls::forget_void_results`). Nothing set a result there: the
    /// explicit-returns layer leaves a return that such an unknown reaches
    /// as `return;`. Kept while the text is printed, never stored.
    #[serde(skip)]
    pub void_leftovers: Vec<InsnIx>,
}

fn is_false(value: &bool) -> bool {
    !*value
}

fn is_zero(value: &usize) -> bool {
    *value == 0
}

impl Function {
    pub fn value(&self, id: ValueId) -> &Value {
        &self.values[id as usize]
    }

    /// The address and byte count of the memory the value itself reads: a
    /// load, or with `lanes` a vector lane load (`ValueOp::LoadLanes`), the
    /// one value intrinsic that reads memory. Without `lanes` the lane load
    /// is taken for a pure value, as every profile before the lane-loads
    /// layer takes it.
    pub fn memory_read(&self, id: ValueId, lanes: bool) -> Option<(ValueId, i64)> {
        let value = self.value(id);
        let bytes = i64::from(value.bits.div_ceil(8));
        match &value.op {
            Op::Load { addr, .. } => Some((*addr, bytes)),
            Op::Intrinsic { name, args } if lanes => match self.intrinsics.get(*name as usize) {
                Some(IntrinsicDef::Value {
                    op: ValueOp::LoadLanes { .. },
                }) => args.get(1).map(|&addr| (addr, bytes)),
                Some(IntrinsicDef::Value {
                    op: ValueOp::PowerVector { op },
                }) if op.reads_memory() => args.last().map(|&addr| (addr, 16)),
                _ => None,
            },
            _ => None,
        }
    }

    /// The integer `id` stands for when its operands are constants: a
    /// constant, an operation on two of them (the address `g_10000 + 0x30`
    /// is one), or a load from such an address of bytes that `stored`
    /// gives (the little-endian integer of this many bytes at an address
    /// the file maps: a literal-pool word, an address in a table).
    fn constant_with(
        &self,
        id: ValueId,
        stored: &dyn Fn(u64, u16) -> Option<u128>,
        depth: u32,
    ) -> Option<u128> {
        let value = self.value(id);
        let mask = super::eval::mask(value.bits);
        let depth = depth.checked_sub(1)?;
        match &value.op {
            Op::Const(constant) => Some(u128::from(*constant) & mask),
            Op::Bin(op, left, right) => {
                let left = self.constant_with(*left, stored, depth)?;
                let right = self.constant_with(*right, stored, depth)?;
                Some(super::eval::binary(*op, left, right, value.bits) & mask)
            }
            Op::Ext { signed: false, v } => self.constant_with(*v, stored, depth),
            Op::Load { addr, .. } if value.bits % 8 == 0 && value.bits <= 64 => {
                let address = u64::try_from(self.constant_with(*addr, stored, depth)?).ok()?;
                stored(address, value.bits / 8)
            }
            _ => None,
        }
    }

    /// The memory the function reads at an address its own values make a
    /// constant, whatever instructions formed it: (address, bytes), in
    /// value order. `stored` is as for a loaded address
    /// ([`Self::constant_with`]). A read that no statement uses is listed
    /// too.
    pub(crate) fn constant_reads(
        &self,
        stored: &dyn Fn(u64, u16) -> Option<u128>,
    ) -> Vec<(u64, u64)> {
        (0..self.values.len())
            .filter_map(|id| {
                let (address, bytes) = self.memory_read(ValueId::try_from(id).ok()?, true)?;
                let address = u64::try_from(self.constant_with(address, stored, 16)?).ok()?;
                Some((address, u64::try_from(bytes).ok()?))
            })
            .collect()
    }

    /// Drop the instructions, blocks, values and tables. The entry, the
    /// schema, the status and the boundary confidence stay; what is left
    /// describes no code and is good only for those.
    pub(crate) fn release_body(&mut self) {
        self.insns = Vec::new();
        self.blocks = Vec::new();
        self.values = Vec::new();
        self.vars = Vec::new();
        self.intrinsics = Vec::new();
        self.symbols = Vec::new();
        self.imports = Vec::new();
        self.origins = OriginTable::default();
        self.assumptions = Vec::new();
        self.issues = Vec::new();
        self.fragment_exits = Vec::new();
        self.function_ends = Vec::new();
    }

    pub fn var_name(&self, var: VarId) -> String {
        self.var_name_ref(var).into_owned()
    }

    /// [`Self::var_name`], borrowed where the name is stored or constant.
    pub fn var_name_ref(&self, var: VarId) -> std::borrow::Cow<'_, str> {
        use std::borrow::Cow;
        match self.vars.get(usize::from(var)).map(|var| &var.variable) {
            Some(Variable::Register { root }) => Cow::Borrowed(root),
            Some(Variable::SegmentBase { segment }) => Cow::Owned(format!("{segment}_base")),
            Some(Variable::Flags) => Cow::Borrowed("flags"),
            Some(Variable::Nzcv) => Cow::Borrowed("nzcv"),
            Some(Variable::Memory) => Cow::Borrowed("memory"),
            Some(Variable::DirectionFlag) => Cow::Borrowed("df"),
            None => Cow::Owned(format!("var{var}")),
        }
    }

    /// Whether [`Self::var_name`] of `var` is `name`, without building the
    /// name of a register.
    pub fn var_is(&self, var: VarId, name: &str) -> bool {
        match self.vars.get(usize::from(var)).map(|var| &var.variable) {
            Some(Variable::Register { root }) => root == name,
            _ => self.var_name(var) == name,
        }
    }

    pub fn has_issue(&self, kind: IssueKind) -> bool {
        self.issues.iter().any(|issue| issue.kind == kind)
    }

    pub fn phi_count(&self) -> usize {
        self.blocks.iter().map(|block| block.phis.len()).sum()
    }

    pub fn unknown_count(&self) -> usize {
        self.values
            .iter()
            .filter(|value| matches!(value.op, Op::Unknown { .. }))
            .count()
    }

    /// Values a later pass must keep even when nothing reads them.
    pub fn is_root(&self, id: ValueId) -> bool {
        match &self.value(id).op {
            Op::Store { .. }
            | Op::Aarch64DitWrite { .. }
            | Op::Call(_)
            | Op::OpaqueEffect { .. } => true,
            Op::Intrinsic { name, .. } => match self.intrinsics.get(*name as usize) {
                // An effect that writes memory is kept like a store: until
                // memory is partitioned nothing proves the write unread.
                Some(IntrinsicDef::Effect {
                    side_effect,
                    writes,
                    ..
                }) => {
                    *side_effect
                        || writes.iter().any(|&var| {
                            self.vars
                                .get(usize::from(var))
                                .is_some_and(|var| var.class == Class::Mem)
                        })
                }
                _ => false,
            },
            _ => false,
        }
    }

    /// Recompute every value's use count and taint from the operations and
    /// terminators as they are now.
    pub fn recount(&mut self) {
        let _ = self.recount_charging(|_| Ok(()));
    }

    /// The construction pass charges for the same operand count and each
    /// tainted value visited. Leave the function unchanged on exhaustion.
    pub(super) fn recount_charging(
        &mut self,
        mut charge: impl FnMut(u64) -> Result<(), super::limits::LimitHit>,
    ) -> Result<(), super::limits::LimitHit> {
        let count = self.values.len();
        let mut uses = vec![0u32; count];
        let mut edges = 0;
        let mut pending = Vec::new();
        for (index, value) in self.values.iter().enumerate() {
            value.op.for_each_operand(|operand| {
                uses[operand as usize] += 1;
                edges += 1;
            });
            if matches!(value.op, Op::Unknown { .. }) {
                pending.push(index as ValueId);
            }
        }
        // As in SSA construction, charge only for value operands here.
        charge(edges + count as u64)?;
        // Terminators are counted as uses but do not propagate taint. Keep
        // the value-only counts available long enough to build their offsets.
        let mut offsets = Vec::new();
        if !pending.is_empty() {
            offsets.reserve_exact(count + 1);
            offsets.push(0u32);
            let mut offset = 0;
            for &reads in &uses {
                offset += reads;
                offsets.push(offset);
            }
        }
        for block in &self.blocks {
            block
                .term
                .for_each_operand(|operand| uses[operand as usize] += 1);
        }
        if pending.is_empty() {
            for (value, uses) in self.values.iter_mut().zip(uses) {
                value.uses = uses;
                value.tainted = false;
            }
            return Ok(());
        }

        let edge_count = offsets[count];
        let mut users = vec![0u32; edge_count as usize];
        // Fill backwards from the end of each range. Lists retain the
        // forward value order, without a separate cursor array.
        for (index, value) in self.values.iter().enumerate().rev() {
            value.op.for_each_operand(|operand| {
                let end = &mut offsets[operand as usize + 1];
                *end -= 1;
                users[*end as usize] = index as ValueId;
            });
        }
        offsets.copy_within(1.., 0);
        offsets[count] = edge_count;
        let mut tainted = vec![false; count];
        for &id in &pending {
            tainted[id as usize] = true;
        }
        while let Some(value) = pending.pop() {
            let range = offsets[value as usize] as usize..offsets[value as usize + 1] as usize;
            charge(range.len() as u64 + 1)?;
            for &user in &users[range] {
                if !std::mem::replace(&mut tainted[user as usize], true) {
                    pending.push(user);
                }
            }
        }
        for (value, (uses, tainted)) in self.values.iter_mut().zip(uses.into_iter().zip(tainted)) {
            value.uses = uses;
            value.tainted = tainted;
        }
        Ok(())
    }

    /// Check the structural invariants every pass must preserve. Used by
    /// tests and debug assertions; a violation is a bug in a pass.
    pub fn validate(&self) -> Result<(), String> {
        let block_count = self.blocks.len() as u32;
        let value_count = self.values.len() as u32;
        let mut placed = vec![false; self.values.len()];
        if self.blocks.is_empty() {
            return Err("function has no blocks".to_owned());
        }
        for (index, block) in self.blocks.iter().enumerate() {
            let id = index as BlockId;
            if block.idom >= block_count {
                return Err(format!("block {id} has an invalid dominator"));
            }
            let mut successors = Vec::new();
            match &block.term {
                Terminator::Jump(target) => successors.push(*target),
                Terminator::Branch { then_, else_, .. } => successors.extend([*then_, *else_]),
                Terminator::Switch { cases, default, .. } => {
                    successors.extend(cases.iter().map(|&(_, target)| target));
                    successors.extend(default);
                }
                Terminator::IndirectJump { targets, .. }
                | Terminator::Unrecovered { targets, .. } => successors.extend(targets),
                Terminator::Return { .. } | Terminator::TailCall { .. } | Terminator::NoReturn => {}
            }
            successors.sort_unstable();
            successors.dedup();
            let mut recorded = block.succs.clone();
            recorded.sort_unstable();
            if recorded != successors {
                return Err(format!(
                    "block {id} successors disagree with its terminator"
                ));
            }
            for &successor in &block.succs {
                if successor >= block_count || !self.blocks[successor as usize].preds.contains(&id)
                {
                    return Err(format!(
                        "edge {id} -> {successor} lacks a predecessor entry"
                    ));
                }
            }
            for &predecessor in &block.preds {
                if predecessor >= block_count
                    || !self.blocks[predecessor as usize].succs.contains(&id)
                {
                    return Err(format!(
                        "edge {predecessor} -> {id} lacks a successor entry"
                    ));
                }
            }
            for &phi in &block.phis {
                let Some(Op::Phi { inputs, .. }) = self.values.get(phi as usize).map(|v| &v.op)
                else {
                    return Err(format!("block {id} lists a non-phi value {phi} as a phi"));
                };
                let sources: Vec<_> = inputs.iter().map(|&(block, _)| block).collect();
                if sources != block.preds {
                    return Err(format!(
                        "phi {phi} inputs do not match block {id} predecessors"
                    ));
                }
            }
            for &value in block.phis.iter().chain(&block.body) {
                if value >= value_count {
                    return Err(format!("block {id} lists an invalid value {value}"));
                }
                if std::mem::replace(&mut placed[value as usize], true) {
                    return Err(format!("value {value} is placed twice"));
                }
            }
            for &value in &block.body {
                let op = &self.values[value as usize].op;
                if op.is_leaf() || matches!(op, Op::Phi { .. }) {
                    return Err(format!("block {id} body lists leaf or phi value {value}"));
                }
            }
            let mut error = None;
            block.term.for_each_operand(|operand| {
                if operand >= value_count {
                    error = Some(format!(
                        "block {id} terminator reads invalid value {operand}"
                    ));
                }
            });
            if let Some(error) = error {
                return Err(error);
            }
        }
        for (index, value) in self.values.iter().enumerate() {
            let mut error = None;
            value.op.for_each_operand(|operand| {
                if operand >= value_count {
                    error = Some(format!("value {index} reads invalid value {operand}"));
                } else {
                    let read = &self.values[operand as usize].op;
                    if !read.is_leaf() && !placed[operand as usize] {
                        error = Some(format!("value {index} reads unplaced value {operand}"));
                    }
                }
            });
            if let Some(error) = error {
                return Err(error);
            }
            if !value.op.is_leaf() && !placed[index] {
                return Err(format!("value {index} has no position"));
            }
            if value.op.is_leaf() && placed[index] {
                return Err(format!("leaf value {index} has a position"));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod layout_tests {
    use super::{Const128, Op, Value};

    /// The value arena is the largest table of a function. Its entries stay
    /// 48 bytes as long as no operation needs more than 24 bytes or an
    /// alignment above 8.
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn a_value_keeps_its_size() {
        assert_eq!(std::mem::size_of::<Const128>(), 16);
        assert_eq!(std::mem::align_of::<Const128>(), 8);
        assert!(std::mem::size_of::<Op>() <= 24);
        assert!(std::mem::size_of::<Value>() <= 48);
    }

    #[test]
    fn a_constant_reads_prints_and_is_stored_as_its_number() {
        for number in [
            0u128,
            1,
            0x1234_5678_9abc_def0,
            u128::from(u64::MAX),
            u128::from(u64::MAX) + 1,
            1 << 127,
            u128::MAX,
        ] {
            let constant = Const128::new(number);
            assert_eq!(constant.get(), number);
            assert_eq!(u128::from(constant), number);
            assert_eq!(Const128::from(number), constant);
            assert!(constant == number);
            assert_eq!(constant & 0xff, number & 0xff);
            assert_eq!(format!("{constant:?}"), format!("{number:?}"));
            assert_eq!(format!("{constant:x}"), format!("{number:x}"));
            assert_eq!(format!("{constant:#x}"), format!("{number:#x}"));
            assert_eq!(
                format!("{:?}", Op::constant(number)),
                format!("Const({number})")
            );
            let stored = serde_json::to_string(&constant).unwrap();
            assert_eq!(stored, serde_json::to_string(&number).unwrap());
            assert_eq!(serde_json::from_str::<Const128>(&stored).unwrap(), constant);
        }
        assert_eq!(Const128::ZERO.get(), 0);
    }
}

#[cfg(test)]
mod recount_tests {
    use crate::decompile::limits::{Budget, Stage};
    use crate::decompile::rules::tests::Sketch;

    use super::*;

    #[test]
    fn counts_duplicate_reads_and_charges_taint_without_partial_updates() {
        for unknown in [false, true] {
            let mut program = Sketch::new();
            let input = if unknown {
                program.unknown(64)
            } else {
                program.int(64)
            };
            let sum = program.bin(BinaryOp::Add, input, input, 64);
            let negated = program.op(Op::Neg(sum), 64);
            program.returns(0, &[sum, negated, input, input]);
            let mut input = program.finish();
            assert_eq!(input.values.len(), 3);
            for value in &mut input.values {
                value.uses = u32::MAX;
                value.tainted = !unknown;
            }

            // Six steps for three values and three value operands. The
            // three tainted lists have lengths two, one, and zero.
            let cost = if unknown { 12 } else { 6 };
            for steps in 0..=cost + 1 {
                let mut actual = input.clone();
                let mut budget = Budget::new(steps);
                budget.enter(Stage::Taint);
                let result = actual.recount_charging(|steps| budget.spend(steps));
                if steps < cost {
                    assert_eq!(result.unwrap_err().stage, Stage::Taint);
                    assert_eq!(actual.values, input.values);
                    assert_eq!(budget.remaining(), 0);
                } else {
                    result.unwrap();
                    assert_eq!(budget.remaining(), steps - cost);
                    assert_eq!(
                        actual
                            .values
                            .iter()
                            .map(|value| (value.uses, value.tainted))
                            .collect::<Vec<_>>(),
                        [(4, unknown), (2, unknown), (1, unknown)]
                    );
                    let persisted = serde_json::to_vec(&actual).unwrap();
                    let mut uncharged = input.clone();
                    uncharged.recount();
                    assert_eq!(serde_json::to_vec(&uncharged).unwrap(), persisted);
                }
            }
        }
    }
}
