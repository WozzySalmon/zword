//! VMX128: the vector instructions of the Xbox 360 processor (Xenon) on
//! opcodes 4, 5 and 6, which name 128 vector registers.
//!
//! The table was made from the instruction patterns of the `powerpc` crate
//! 0.4.1 (<https://github.com/encounter/powerpc-rs>, MIT or Apache-2.0).
//! VMX itself (32 registers, opcode 4) is decoded by the parent module; no
//! word matches both.

use super::{B, Insn, insn, with_rc};

#[derive(Clone, Copy, Debug)]
enum Form {
    /// `vD, rA, rB`: a load or store at `rA|0 + rB`.
    Memory,
    /// `vD, vB`.
    Two,
    /// `vD, vA, vB`.
    Three,
    /// `vD, vA, vB, vC` with a three-bit `vC`.
    Four,
    /// `vD, vA, vB, SHB`.
    Shift,
    /// `vD, vA, vB`, recording `cr6` when bit 25 is set.
    Compare,
    /// `vD, vB, SIMM`.
    Signed,
    /// `vD, vB, UIMM`.
    Unsigned,
    /// `vD, vB, PERM`: the word each result word takes.
    Permute,
    /// `vD, vB, IMM, z`.
    Insert,
    /// `vD, vB, D3DType, VMASK, z`.
    Pack,
}

struct Row {
    mask: u32,
    bits: u32,
    name: &'static str,
    form: Form,
}

const fn row(mask: u32, bits: u32, name: &'static str, form: Form) -> Row {
    Row {
        mask,
        bits,
        name,
        form,
    }
}

/// By opcode, the most specific pattern first.
#[rustfmt::skip]
const ROWS: &[Row] = &[
    row(0xfc0007f3, 0x10000003, "lvsl128", Form::Memory),
    row(0xfc0007f3, 0x10000043, "lvsr128", Form::Memory),
    row(0xfc0007f3, 0x10000083, "lvewx128", Form::Memory),
    row(0xfc0007f3, 0x100000c3, "lvx128", Form::Memory),
    row(0xfc0007f3, 0x10000183, "stvewx128", Form::Memory),
    row(0xfc0007f3, 0x100001c3, "stvx128", Form::Memory),
    row(0xfc0007f3, 0x100002c3, "lvxl128", Form::Memory),
    row(0xfc0007f3, 0x100003c3, "stvxl128", Form::Memory),
    row(0xfc0007f3, 0x10000403, "lvlx128", Form::Memory),
    row(0xfc0007f3, 0x10000443, "lvrx128", Form::Memory),
    row(0xfc0007f3, 0x10000503, "stvlx128", Form::Memory),
    row(0xfc0007f3, 0x10000543, "stvrx128", Form::Memory),
    row(0xfc0007f3, 0x10000603, "lvlxl128", Form::Memory),
    row(0xfc0007f3, 0x10000643, "lvrxl128", Form::Memory),
    row(0xfc0007f3, 0x10000703, "stvlxl128", Form::Memory),
    row(0xfc0007f3, 0x10000743, "stvrxl128", Form::Memory),
    row(0xfc000010, 0x10000010, "vsldoi128", Form::Shift),
    row(0xfc0003d0, 0x14000010, "vaddfp128", Form::Three),
    row(0xfc0003d0, 0x14000050, "vsubfp128", Form::Three),
    row(0xfc0003d0, 0x14000090, "vmulfp128", Form::Three),
    row(0xfc0003d0, 0x140000d0, "vmaddfp128", Form::Three),
    row(0xfc0003d0, 0x14000110, "vmaddcfp128", Form::Three),
    row(0xfc0003d0, 0x14000150, "vnmsubfp128", Form::Three),
    row(0xfc0003d0, 0x14000190, "vmsum3fp128", Form::Three),
    row(0xfc0003d0, 0x140001d0, "vmsum4fp128", Form::Three),
    row(0xfc0003d0, 0x14000200, "vpkshss128", Form::Three),
    row(0xfc0003d0, 0x14000210, "vand128", Form::Three),
    row(0xfc0003d0, 0x14000240, "vpkshus128", Form::Three),
    row(0xfc0003d0, 0x14000250, "vandc128", Form::Three),
    row(0xfc0003d0, 0x14000280, "vpkswss128", Form::Three),
    row(0xfc0003d0, 0x14000290, "vnor128", Form::Three),
    row(0xfc0003d0, 0x140002c0, "vpkswus128", Form::Three),
    row(0xfc0003d0, 0x140002d0, "vor128", Form::Three),
    row(0xfc0003d0, 0x14000300, "vpkuhum128", Form::Three),
    row(0xfc0003d0, 0x14000310, "vxor128", Form::Three),
    row(0xfc0003d0, 0x14000340, "vpkuhus128", Form::Three),
    row(0xfc0003d0, 0x14000350, "vsel128", Form::Three),
    row(0xfc0003d0, 0x14000380, "vpkuwum128", Form::Three),
    row(0xfc0003d0, 0x14000390, "vslo128", Form::Three),
    row(0xfc0003d0, 0x140003c0, "vpkuwus128", Form::Three),
    row(0xfc0003d0, 0x140003d0, "vsro128", Form::Three),
    row(0xfc000210, 0x14000000, "vperm128", Form::Four),
    row(0xfc1f07f0, 0x18000330, "vrfim128", Form::Two),
    row(0xfc1f07f0, 0x18000370, "vrfin128", Form::Two),
    row(0xfc1f07f0, 0x18000380, "vupkhsb128", Form::Two),
    row(0xfc1f07f0, 0x180003b0, "vrfip128", Form::Two),
    row(0xfc1f07f0, 0x180003c0, "vupklsb128", Form::Two),
    row(0xfc1f07f0, 0x180003f0, "vrfiz128", Form::Two),
    row(0xfc1f07f0, 0x18000630, "vrefp128", Form::Two),
    row(0xfc1f07f0, 0x18000670, "vrsqrtefp128", Form::Two),
    row(0xfc1f07f0, 0x180006b0, "vexptefp128", Form::Two),
    row(0xfc1f07f0, 0x180006f0, "vlogefp128", Form::Two),
    row(0xfc1f07f0, 0x180007a0, "vupkhsh128", Form::Two),
    row(0xfc1f07f0, 0x180007e0, "vupklsh128", Form::Two),
    row(0xfc0007f0, 0x18000230, "vctsxs128", Form::Signed),
    row(0xfc0007f0, 0x18000270, "vctuxs128", Form::Unsigned),
    row(0xfc0007f0, 0x180002b0, "vcfsx128", Form::Signed),
    row(0xfc0007f0, 0x180002f0, "vcfux128", Form::Unsigned),
    row(0xfc0007f0, 0x18000730, "vspltw128", Form::Unsigned),
    row(0xfc0007f0, 0x18000770, "vspltisw128", Form::Signed),
    row(0xfc0007f0, 0x180007f0, "vupkd3d128", Form::Unsigned),
    row(0xfc0003d0, 0x18000050, "vrlw128", Form::Three),
    row(0xfc0003d0, 0x180000d0, "vslw128", Form::Three),
    row(0xfc0003d0, 0x18000150, "vsraw128", Form::Three),
    row(0xfc0003d0, 0x180001d0, "vsrw128", Form::Three),
    row(0xfc0003d0, 0x18000280, "vmaxfp128", Form::Three),
    row(0xfc0003d0, 0x180002c0, "vminfp128", Form::Three),
    row(0xfc0003d0, 0x18000300, "vmrghw128", Form::Three),
    row(0xfc0003d0, 0x18000340, "vmrglw128", Form::Three),
    row(0xfc000730, 0x18000610, "vpkd3d128", Form::Pack),
    row(0xfc000730, 0x18000710, "vrlimi128", Form::Insert),
    row(0xfc000390, 0x18000000, "vcmpeqfp128", Form::Compare),
    row(0xfc000390, 0x18000080, "vcmpgefp128", Form::Compare),
    row(0xfc000390, 0x18000100, "vcmpgtfp128", Form::Compare),
    row(0xfc000390, 0x18000180, "vcmpbfp128", Form::Compare),
    row(0xfc000390, 0x18000200, "vcmpequw128", Form::Compare),
    row(0xfc000630, 0x18000210, "vpermwi128", Form::Permute),
];

pub(super) fn decode(word: u32) -> Option<Insn> {
    if !matches!(word >> 26, 4..=6) {
        return None;
    }
    let row = ROWS.iter().find(|row| word & row.mask == row.bits)?;
    let five = |shift: u32| (word >> shift & 31) as u8;
    let d = five(21) | (word << 3 & 0x60) as u8;
    let a = five(16) | (word & 0x20) as u8 | (word >> 4 & 0x40) as u8;
    let b = five(11) | (word << 5 & 0x60) as u8;
    let z = i64::from(word >> 6 & 3);
    let immediate = five(16);
    let ops = match row.form {
        Form::Memory => B::new().v(d).ra0(five(16)).r(five(11)),
        Form::Two => B::new().v(d).v(b),
        Form::Three | Form::Compare => B::new().v(d).v(a).v(b),
        Form::Four => B::new().v(d).v(a).v(b).v((word >> 6 & 7) as u8),
        Form::Shift => B::new().v(d).v(a).v(b).i(i64::from(word >> 6 & 15)),
        Form::Signed => B::new()
            .v(d)
            .v(b)
            .i(i64::from(((immediate << 3) as i8) >> 3)),
        Form::Unsigned => B::new().v(d).v(b).i(i64::from(immediate)),
        Form::Permute => B::new()
            .v(d)
            .v(b)
            .i(i64::from(immediate) | i64::from(word >> 1 & 0xe0)),
        Form::Insert => B::new().v(d).v(b).i(i64::from(immediate)).i(z),
        Form::Pack => B::new()
            .v(d)
            .v(b)
            .i(i64::from(immediate >> 2))
            .i(i64::from(immediate & 3))
            .i(z),
    };
    let record = matches!(row.form, Form::Compare) && word & 0x40 != 0;
    Some(with_rc(insn(word, row.name, ops), record))
}
