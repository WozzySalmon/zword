//! The printing half of the valid-C layer (`PassSet::VALID_C`, profile bit
//! 40): x86 operations that spread one result over two registers print as
//! C operators where C computes exactly the same bits, and every other
//! multi-register intrinsic prints as a call C accepts.
//!
//! - **Division.** `DIV`/`IDIV` divide the double-width value `rdx:rax` by
//!   the operand. When the high half is zero (`xor edx, edx; div`) or the
//!   sign of the low half (`cdq; idiv`, `cqo; idiv`, `sar edx, 31`), the
//!   dividend is the low half alone, unsigned or signed, and the quotient
//!   (`rax`) and remainder (`rdx`) are C's `/` and `%` of it in that type:
//!   both truncate toward zero and give the remainder the dividend's sign
//!   (C11 6.5.5). The instruction faults where C's division is undefined
//!   (a zero divisor, `INT_MIN / -1`), so on every input it completes on
//!   the two agree.
//! - **Multiplication.** The low half of `MUL`/`IMUL`'s double-width
//!   product (`rax`) is the product modulo the width, which unsigned C
//!   multiplication computes for both signednesses. The high half (`rdx`)
//!   is the product computed in the next wider type and shifted down:
//!   `uint64_t` for 32-bit operands, and GNU C's `unsigned __int128` for
//!   64-bit ones.
//!
//! Only the 32- and 64-bit forms are printed so: they write the whole
//! register (a 32-bit write clears the upper half), where the 8- and 16-bit
//! forms keep the register's upper bits, which the operator would not show.
//! - **Other intrinsics.** A result is named in the intrinsic's own name
//!   (`__x86_float_bits32_add__xmm0(...)`) instead of a member access on
//!   the call, and several results are written through pointers listed
//!   after the inputs in the order the name gives them
//!   (`__x86_string_element_bits64_move_count__rsi__rdi(..., &v1, &v2)`)
//!   instead of `&reg=var`, which assigns to an address.

use super::*;

impl Printer<'_> {
    /// The suffix the valid-C layer adds to an effect intrinsic's name:
    /// `__<register>` for each result, in order. Empty under every other
    /// profile, and for an effect without a result.
    pub(super) fn valid_c_suffix(&self, written: &[String]) -> String {
        if !self.valid_c {
            return String::new();
        }
        written.iter().map(|name| format!("__{name}")).collect()
    }

    /// [`Self::valid_c_suffix`] for a PowerPC or R5900 intrinsic. The one
    /// result of an arithmetic operation goes without saying, so its register
    /// is left out (an R5900 comparison's name has its condition); a PowerPC
    /// comparison names the condition it answers (`__ppc_fcmpu__lt(a, b)`),
    /// and several results are all named.
    pub(super) fn console_suffix(&self, written: &[String]) -> String {
        if !self.valid_c {
            return String::new();
        }
        let numbered = |name: &str| {
            ["ppc_f", "ppc_ps1_f"]
                .iter()
                .filter_map(|prefix| name.strip_prefix(prefix))
                .any(|rest| !rest.is_empty() && rest.bytes().all(|byte| byte.is_ascii_digit()))
        };
        if let [only] = written
            && (numbered(only) || only.starts_with("r5900_"))
        {
            return String::new();
        }
        written
            .iter()
            .map(|name| {
                let condition = name
                    .strip_prefix("ppc_cr")
                    .and_then(|rest| rest.split_once('_'))
                    .map_or(name.as_str(), |(_, condition)| condition);
                format!("__{condition}")
            })
            .collect()
    }

    /// The input of `reads` that is register `root`, by its value.
    fn input_of(
        &self,
        reads: &[crate::decompile::hir::VarId],
        args: &[ValueId],
        root: &str,
    ) -> Option<ValueId> {
        reads
            .iter()
            .zip(args.iter())
            .find(|&(&var, _)| self.function.var_is(var, root))
            .map(|(_, &arg)| arg)
    }

    /// The value whose low `bits` bits `id` is: through zero and sign
    /// extensions of a value at least that wide and extractions of bit 0.
    fn low_part(&self, mut id: ValueId, bits: u16) -> ValueId {
        for _ in 0..8 {
            match self.function.value(id).op {
                Op::Ext { v, .. } if self.function.value(v).bits >= bits => id = v,
                Op::Extract { lo: 0, v } if self.function.value(id).bits >= bits => id = v,
                _ => break,
            }
        }
        id
    }

    /// Whether `high` is what the double-width dividend's high half holds
    /// when the dividend is `low`'s low `bits` bits extended: zero for an
    /// unsigned division, `low >> (bits - 1)` (arithmetic) for a signed one.
    fn extends_dividend(&self, low: ValueId, high: ValueId, bits: u16, signed: bool) -> bool {
        let function = self.function;
        let mut high = high;
        // A 32-bit write of EDX clears the upper half of RDX.
        if let Op::Ext { signed: false, v } = function.value(high).op
            && function.value(v).bits == bits
        {
            high = v;
        }
        if !signed {
            return matches!(function.value(high).op, Op::Const(value) if value.get() == 0);
        }
        let Op::Bin(
            BinaryOp::ShiftArithmeticRight | BinaryOp::X86ShiftArithmeticRight,
            shifted,
            count,
        ) = function.value(high).op
        else {
            return false;
        };
        function.value(high).bits == bits
            && matches!(function.value(count).op,
                Op::Const(value) if value.get() == u128::from(bits - 1))
            && self.low_part(shifted, bits) == self.low_part(low, bits)
    }

    /// Print `(intN_t)` or `(uintN_t)` and the low `bits` of `value`.
    fn typed_low(&mut self, line: &mut Line, value: ValueId, bits: u16, signed: bool) {
        let _ = write!(line.text, "({}int{bits}_t)", if signed { "" } else { "u" });
        self.operand(line, value, UNARY);
    }

    /// The operand of a division or multiplication as an expression of
    /// `bits` bits, through `source_operand` without its `src=` label.
    fn typed_source(
        &mut self,
        line: &mut Line,
        source: &IrValue,
        bits: u16,
        signed: bool,
        reads: &[crate::decompile::hir::VarId],
        args: &[ValueId],
    ) -> bool {
        let _ = write!(line.text, "({}int{bits}_t)(", if signed { "" } else { "u" });
        let printed = self.source_operand_as(line, source, bits, reads, args, false, "");
        line.text.push(')');
        printed
    }

    /// Print the quotient of an ARM `UDIV` or `SDIV`, its operands in the
    /// instruction's order. The effect's reads are a set in register order:
    /// only the operands in the IR tell which is the dividend, or whether a
    /// register is both.
    ///
    /// Where no operand the function can have there makes C's `/` undefined
    /// (`divide_facts`), it is that operator in the type of the instruction.
    /// Everywhere else it is the helper of `include/zword.h` that has the
    /// instruction's results for a zero divisor and for the most negative
    /// value over minus one: `zw_arm_udiv32(n, d)`.
    ///
    /// `folded` is the precedence the reader needs when the quotient is
    /// printed in place of its variable, and `None` when it is the value of
    /// a statement.
    pub(super) fn exact_arm_division(
        &mut self,
        line: &mut Line,
        id: ValueId,
        effect: &Effect,
        reads: &[crate::decompile::hir::VarId],
        args: &[ValueId],
        result: ValueId,
        folded: Option<u8>,
    ) -> bool {
        let Effect::Aarch64Divide {
            destination,
            dividend,
            divisor,
            bits: bits @ (32 | 64),
            signed,
        } = effect
        else {
            return false;
        };
        let (bits, signed) = (*bits, *signed);
        let register = |slice: &RegisterSlice| slice.low_bit == 0 && u16::from(slice.bits) == bits;
        let input = |operand: &IrValue| match operand {
            IrValue::Read { location } => match location.as_ref() {
                Location::Register { slice } if register(slice) => {
                    self.input_of(reads, args, &slice.root).map(Some)
                }
                _ => None,
            },
            // The zero register.
            IrValue::Constant {
                value: 0,
                bits: width,
            } if *width == bits => Some(None),
            _ => None,
        };
        let (true, Some(dividend), Some(divisor)) =
            (register(destination), input(dividend), input(divisor))
        else {
            return false;
        };
        // Whether the quotient is all a statement or a `return` gives its
        // destination, or a cast reads: C converts it there by its bits.
        let mut min = folded.unwrap_or(TOP);
        let whole = folded.is_none() || (min == TOP && line.text.ends_with("return "));
        let converted = whole || (min == UNARY && line.text.ends_with("_t)"));
        // The quotient of a W register, read in place as its whole register.
        let wide = self.bits(result) > bits;
        if wide && !converted {
            let _ = write!(line.text, "(uint{}_t)", self.bits(result));
            min = UNARY;
        }
        let value = self.function.value(id);
        let token = |this: &mut Self, line: &mut Line, text: &str, kind| {
            this.token(line, text, kind, value.origin, value.basis);
        };
        if let (Some(operand), true) = (dividend, dividend == divisor) {
            // One register over itself is 1, or 0 for a zero. Printed once,
            // so a load or a call folded into it runs once.
            let _ = write!(line.text, "(uint{bits}_t)(");
            self.typed_low(line, operand, bits, false);
            line.text.push(' ');
            token(self, line, "!=", TokenKind::Operator);
            line.text.push_str(" 0)");
        } else if let (Some(left), Some(right), true) = (
            dividend,
            divisor,
            self.plain_arm_quotient(id, dividend, divisor, bits, signed),
        ) {
            // A signed quotient is converted to the register's bits, except
            // where a destination of the same width does it.
            let bits_of = signed && (wide || !whole);
            if bits_of {
                let _ = write!(line.text, "(uint{bits}_t)");
            }
            let parens = bits_of || MULTIPLY < min;
            if parens {
                line.text.push('(');
            }
            if signed {
                self.signed_side(line, left, bits);
            } else {
                self.unsigned_side(line, left, Some(right), bits);
            }
            line.text.push(' ');
            token(self, line, "/", TokenKind::Operator);
            line.text.push(' ');
            if signed {
                self.signed_side(line, right, bits);
            } else {
                self.unsigned_side(line, right, None, bits);
            }
            if parens {
                line.text.push(')');
            }
        } else {
            let name = format!("zw_arm_{}div{bits}", if signed { 's' } else { 'u' });
            token(self, line, &name, TokenKind::Intrinsic);
            line.text.push('(');
            for (index, operand) in [dividend, divisor].into_iter().enumerate() {
                if index > 0 {
                    line.text.push_str(", ");
                }
                // The parameters are `uintN_t`: C converts each argument to
                // the bits the instruction reads.
                match operand {
                    Some(operand) => {
                        self.give(line, operand, Dest::Unsigned(bits), TERNARY + 1, false)
                    }
                    None => line.text.push('0'),
                }
            }
            line.text.push(')');
        }
        true
    }

    /// Whether the operands of the division `id` can never have the values
    /// for which the instruction's quotient is not C's.
    fn plain_arm_quotient(
        &mut self,
        id: ValueId,
        dividend: Option<ValueId>,
        divisor: Option<ValueId>,
        bits: u16,
        signed: bool,
    ) -> bool {
        let function = self.function;
        let blocks = self.division_blocks.get_or_insert_with(|| {
            let mut blocks = super::super::id_hash::IdMap::default();
            for (index, block) in (0..).zip(&function.blocks) {
                for &value in &block.body {
                    if let Op::Intrinsic { name, .. } = function.value(value).op
                        && let Some(IntrinsicDef::Effect { effect, .. }) =
                            function.intrinsics.get(name as usize)
                        && matches!(effect.as_ref(), Effect::Aarch64Divide { .. })
                    {
                        blocks.insert(value, index);
                    }
                }
            }
            blocks
        });
        blocks.get(&id).is_some_and(|&block| {
            super::super::divide_facts::plain_quotient(
                function, block, dividend, divisor, bits, signed,
            )
        })
    }

    /// An operand of a signed quotient: the signed number its low `bits`
    /// bits stand for, as a signed comparison prints it.
    fn signed_side(&mut self, line: &mut Line, side: ValueId, bits: u16) {
        if !self.inferred() {
            self.typed_low(line, side, bits, true);
            return;
        }
        let value = self.function.value(side);
        if self.tree.var(side).is_none()
            && let Some(constant) = self.constant(side)
        {
            self.token(
                line,
                &signed_literal(constant, bits),
                TokenKind::Literal,
                value.origin,
                value.basis,
            );
            return;
        }
        if !self.signed_already(side, bits) && !self.promoted_nonnegative(side, bits) {
            let _ = write!(line.text, "(int{bits}_t)");
        }
        self.signed_operand(line, side, bits);
    }

    /// An operand of an unsigned quotient at `bits`, with a cast where C
    /// would otherwise compute in another type: the dividend `side` with the
    /// divisor `other`, or the divisor alone beside a dividend of the type.
    fn unsigned_side(&mut self, line: &mut Line, side: ValueId, other: Option<ValueId>, bits: u16) {
        if !self.inferred() || !self.computes_unsigned(side, other, bits) {
            self.typed_low(line, side, bits, false);
            return;
        }
        let min = if other.is_some() { MULTIPLY } else { UNARY };
        self.print_low(line, side, bits, min, false);
    }

    /// An x86 division or multiplication with one result printed as the C
    /// operator that computes it exactly (see the module documentation).
    /// `false`, with nothing printed, when the operation has no such form;
    /// the caller then prints the intrinsic.
    pub(super) fn exact_x86_effect(
        &mut self,
        line: &mut Line,
        effect: &Effect,
        reads: &[crate::decompile::hir::VarId],
        args: &[ValueId],
        result: &str,
    ) -> bool {
        if !self.valid_c {
            return false;
        }
        let Some(low) = self.input_of(reads, args, "rax") else {
            return false;
        };
        let start = line.text.len();
        let tokens = line.tokens.len();
        let printed = match *effect {
            Effect::X86Divide {
                ref divisor,
                bits: bits @ (32 | 64),
                signed,
            } => {
                let Some(high) = self.input_of(reads, args, "rdx") else {
                    return false;
                };
                let operator = match result {
                    "rax" => " / ",
                    "rdx" => " % ",
                    _ => return false,
                };
                if !self.extends_dividend(low, high, bits, signed) {
                    return false;
                }
                let _ = write!(line.text, "(uint{bits}_t)(");
                self.typed_low(line, low, bits, signed);
                line.text.push_str(operator);
                let printed = self.typed_source(line, divisor, bits, signed, reads, args);
                line.text.push(')');
                printed
            }
            Effect::X86WideMultiply {
                ref multiplier,
                bits,
                signed,
            } => match (result, bits) {
                // The low half: the product modulo 2^bits.
                ("rax", 32 | 64) => {
                    let _ = write!(line.text, "(uint{bits}_t)(");
                    self.typed_low(line, low, bits, false);
                    line.text.push_str(" * ");
                    let printed = self.typed_source(line, multiplier, bits, false, reads, args);
                    line.text.push(')');
                    printed
                }
                // The high half: the product in the next wider type,
                // shifted down by the width.
                ("rdx", 32 | 64) => {
                    let (wide, narrow) = match (bits, signed) {
                        (64, false) => ("unsigned __int128", "uint64_t"),
                        (64, true) => ("__int128", "int64_t"),
                        (_, false) => ("uint64_t", "uint32_t"),
                        (_, true) => ("int64_t", "int32_t"),
                    };
                    let _ = write!(line.text, "(uint{bits}_t)((({wide})({narrow})");
                    self.operand(line, low, UNARY);
                    let _ = write!(line.text, " * ({wide})");
                    let printed = self.typed_source(line, multiplier, bits, signed, reads, args);
                    let _ = write!(line.text, ") >> {bits})");
                    printed
                }
                _ => return false,
            },
            _ => return false,
        };
        if !printed {
            // The operand is one `source_operand` does not print: take the
            // partial text back and let the intrinsic print.
            line.text.truncate(start);
            line.tokens.truncate(tokens);
            return false;
        }
        true
    }
}
