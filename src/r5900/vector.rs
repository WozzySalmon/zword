//! Packed integer operations and the VU0 macro instruction space.

use super::{Decoded, Word, effect, gpr, gpr_effect, product};
use crate::mips::register_mask;

pub(super) fn mmi(w: Word) -> Option<Decoded> {
    let rs = w.rs();
    let rt = w.rt();
    let rd = w.rd();
    let sh = w.sa();
    let function = w.function();
    if sh == 0 {
        let name = match function {
            0 => Some("madd"),
            1 => Some("maddu"),
            0x18 => Some("mult1"),
            0x19 => Some("multu1"),
            0x20 => Some("madd1"),
            0x21 => Some("maddu1"),
            _ => None,
        };
        if let Some(name) = name {
            return Some(product(name, w));
        }
    }
    let subopcode = w.0 & 0x7ff;
    let binary = match subopcode {
        // MMI0 and MMI1 are selected by the SPECIAL function; shamt
        // selects the lane width and the operation within each group.
        0x008 => "paddw",
        0x048 => "psubw",
        0x088 => "pcgtw",
        0x0c8 => "pmaxw",
        0x108 => "paddh",
        0x148 => "psubh",
        0x188 => "pcgth",
        0x1c8 => "pmaxh",
        0x208 => "paddb",
        0x248 => "psubb",
        0x288 => "pcgtb",
        0x408 => "paddsw",
        0x448 => "psubsw",
        0x488 => "pextlw",
        0x4c8 => "ppacw",
        0x508 => "paddsh",
        0x548 => "psubsh",
        0x588 => "pextlh",
        0x5c8 => "ppach",
        0x608 => "paddsb",
        0x648 => "psubsb",
        0x688 => "pextlb",
        0x6c8 => "ppacb",
        0x0a8 => "pceqw",
        0x0e8 => "pminw",
        0x128 => "padsbh",
        0x1a8 => "pceqh",
        0x1e8 => "pminh",
        0x2a8 => "pceqb",
        0x428 => "padduw",
        0x468 => "psubuw",
        0x4a8 => "pextuw",
        0x528 => "padduh",
        0x568 => "psubuh",
        0x5a8 => "pextuh",
        0x628 => "paddub",
        0x668 => "psubub",
        0x6a8 => "pextub",
        0x6e8 => "qfsrv",
        // MMI2 and MMI3 include the second multiply-accumulate path.
        0x009 => "pmaddw",
        0x109 => "pmsubw",
        0x289 => "pinth",
        0x309 => "pmultw",
        0x389 => "pcpyld",
        0x409 => "pmaddh",
        0x449 => "phmadh",
        0x489 => "pand",
        0x4c9 => "pxor",
        0x509 => "pmsubh",
        0x549 => "phmsbh",
        0x709 => "pmulth",
        0x029 => "pmadduw",
        0x2a9 => "pinteh",
        0x329 => "pmultuw",
        0x3a9 => "pcpyud",
        0x4a9 => "por",
        0x4e9 => "pnor",
        _ => return mmi_other(w, subopcode),
    };
    Some(gpr_effect(binary, rd, rs, rt))
}

fn mmi_other(w: Word, subopcode: u32) -> Option<Decoded> {
    let rs = w.rs();
    let rt = w.rt();
    let rd = w.rd();
    let sh = w.sa();
    let function = w.function();
    let rd_mask = register_mask(rd);
    let rs_mask = register_mask(rs);
    let rt_mask = register_mask(rt);
    let (name, operands, reads, writes) = match subopcode {
        0x004 if rt == 0 => (
            "plzcw",
            format!("{}, {}", gpr(rd), gpr(rs)),
            rs_mask,
            rd_mask,
        ),
        0x010 | 0x012 | 0x209 | 0x249 | 0x030 | 0x070 | 0x0b0 | 0x0f0 | 0x130
            if rs == 0 && rt == 0 =>
        {
            let name = match subopcode {
                0x010 => "mfhi1",
                0x012 => "mflo1",
                0x209 => "pmfhi",
                0x249 => "pmflo",
                0x030 => "pmfhl.lw",
                0x070 => "pmfhl.uw",
                0x0b0 => "pmfhl.slw",
                0x0f0 => "pmfhl.lh",
                _ => "pmfhl.sh",
            };
            (name, gpr(rd).to_owned(), 0, rd_mask)
        }
        0x011 | 0x013 | 0x229 | 0x269 | 0x031 if rd == 0 && rt == 0 => {
            let name = match subopcode {
                0x011 => "mthi1",
                0x013 => "mtlo1",
                0x229 => "pmthi",
                0x269 => "pmtlo",
                _ => "pmthl.lw",
            };
            (name, gpr(rs).to_owned(), rs_mask, 0)
        }
        0x01a | 0x01b | 0x349 | 0x369 | 0x749 if rd == 0 => {
            let name = match subopcode {
                0x01a => "div1",
                0x01b => "divu1",
                0x349 => "pdivw",
                0x369 => "pdivuw",
                _ => "pdivbw",
            };
            (
                name,
                format!("{}, {}", gpr(rs), gpr(rt)),
                rs_mask | rt_mask,
                0,
            )
        }
        0x068 | 0x168 | 0x689 | 0x6a9 | 0x6c9 | 0x6e9 | 0x788 | 0x789 | 0x7a9 | 0x7c8 | 0x7c9
            if rs == 0 =>
        {
            let name = match subopcode {
                0x068 => "pabsw",
                0x168 => "pabsh",
                0x689 => "pexeh",
                0x6a9 => "pexch",
                0x6c9 => "prevh",
                0x6e9 => "pcpyh",
                0x788 => "pext5",
                0x789 => "pexew",
                0x7a9 => "pexcw",
                0x7c8 => "ppac5",
                _ => "prot3w",
            };
            (name, format!("{}, {}", gpr(rd), gpr(rt)), rt_mask, rd_mask)
        }
        0x089 | 0x0c9 | 0x0e9 => {
            let name = match subopcode {
                0x089 => "psllvw",
                0x0c9 => "psrlvw",
                _ => "psravw",
            };
            return Some(gpr_effect(name, rd, rt, rs));
        }
        _ if rs == 0 => {
            let name = match function {
                0x34 => "psllh",
                0x36 => "psrlh",
                0x37 => "psrah",
                0x3c => "psllw",
                0x3e => "psrlw",
                0x3f => "psraw",
                _ => return None,
            };
            (
                name,
                format!("{}, {}, {sh:#x}", gpr(rd), gpr(rt)),
                rt_mask,
                rd_mask,
            )
        }
        _ => return None,
    };
    Some(effect(format!("{name} {operands}"), reads, writes))
}

const CHANNELS: [&str; 16] = [
    "", "w", "z", "zw", "y", "yw", "yz", "yzw", "x", "xw", "xz", "xzw", "xy", "xyw", "xyz", "xyzw",
];
const COMPONENT: [&str; 4] = ["x", "y", "z", "w"];

pub(super) fn cop2(w: Word) -> Option<Decoded> {
    let mode = w.rs();
    if mode < 16 {
        let tail = w.0 & 0x7ff;
        if !matches!(tail, 0 | 1) {
            return None;
        }
        let (name, vector) = match mode {
            1 => ("qmfc2", true),
            2 => ("cfc2", false),
            5 => ("qmtc2", true),
            6 => ("ctc2", false),
            _ => return None,
        };
        let suffix = if tail == 1 { ".i" } else { "" };
        let cop_register = if vector { "vf" } else { "vi" };
        let rt = w.rt();
        let rd = w.rd();
        let mask = register_mask(rt);
        return Some(effect(
            format!("{name}{suffix} {}, ${cop_register}{rd}", gpr(rt)),
            if mode > 4 { mask } else { 0 },
            if mode < 4 { mask } else { 0 },
        ));
    }
    // The field named 'sa' in scalar encodings is the VU destination (fd).
    let channels = CHANNELS[usize::from(mode & 15)];
    let fs = w.rd();
    let ft = w.rt();
    let fd = w.sa();
    let function = w.function();
    let add_channels = |name: &str| {
        if channels.is_empty() {
            name.to_owned()
        } else {
            format!("{name}.{channels}")
        }
    };
    if (0x30..=0x39).contains(&function) {
        return vector_integer(w, mode);
    }
    if function >= 0x3c {
        return vector_extended(w, channels, add_channels);
    }
    let destination = format!("$vf{fd}{channels}");
    let source = format!("$vf{fs}{channels}");
    let (name, operand) = match function {
        0..=0x1b => {
            let name = ["vadd", "vsub", "vmadd", "vmsub", "vmax", "vmini", "vmul"]
                [usize::from(function / 4)];
            let broadcast = COMPONENT[usize::from(function & 3)];
            (format!("{name}{broadcast}"), format!("$vf{ft}{broadcast}"))
        }
        0x1c | 0x1d | 0x1e | 0x1f | 0x20 | 0x21 | 0x22 | 0x23 | 0x24 | 0x25 | 0x26 | 0x27
            if ft == 0 =>
        {
            let (name, scalar) = match function {
                0x1c => ("vmulq", "$Q"),
                0x1d => ("vmaxi", "$I"),
                0x1e => ("vmuli", "$I"),
                0x1f => ("vminii", "$I"),
                0x20 => ("vaddq", "$Q"),
                0x21 => ("vmaddq", "$Q"),
                0x22 => ("vaddi", "$I"),
                0x23 => ("vmaddi", "$I"),
                0x24 => ("vsubq", "$Q"),
                0x25 => ("vmsubq", "$Q"),
                0x26 => ("vsubi", "$I"),
                _ => ("vmsubi", "$I"),
            };
            (name.to_owned(), scalar.to_owned())
        }
        0x28..=0x2f => {
            let name = match function {
                0x28 => "vadd",
                0x29 => "vmadd",
                0x2a => "vmul",
                0x2b => "vmax",
                0x2c => "vsub",
                0x2d => "vmsub",
                0x2e if channels == "xyz" => "vopmsub",
                0x2f => "vmini",
                _ => return None,
            };
            (name.to_owned(), format!("$vf{ft}{channels}"))
        }
        _ => return None,
    };
    Some(effect(
        format!("{} {destination}, {source}, {operand}", add_channels(&name)),
        0,
        0,
    ))
}

fn vector_integer(w: Word, mode: u8) -> Option<Decoded> {
    if mode != 16 {
        return None;
    }
    let fs = w.rd();
    let ft = w.rt();
    let fd = w.sa();
    let text = match w.function() {
        0x30 | 0x31 | 0x34 | 0x35 if fs < 16 && ft < 16 && fd < 16 => {
            let name = match w.function() {
                0x30 => "viadd",
                0x31 => "visub",
                0x34 => "viand",
                _ => "vior",
            };
            format!("{name} $vi{fd}, $vi{fs}, $vi{ft}")
        }
        0x32 if fs < 16 && ft < 16 => {
            let immediate = (((fd << 3) as i8) >> 3) as i16;
            format!("viaddi $vi{ft}, $vi{fs}, {immediate}")
        }
        0x38 => {
            let address = ((w.0 >> 6) & 0x7fff) << 3;
            format!("vcallms {address:#x}")
        }
        0x39 if w.0 & 0xffff_07ff == 0x4a00_0039 && fs < 16 => {
            format!("vcallmsr $vi{fs}")
        }
        _ => return None,
    };
    Some(effect(text, 0, 0))
}

fn vector_extended(
    w: Word,
    channels: &str,
    add_channels: impl Fn(&str) -> String,
) -> Option<Decoded> {
    let subopcode = w.0 & 0x7ff;
    let fs = w.rd();
    let ft = w.rt();
    let both = format!("$vf{fs}{channels}, $vf{ft}{channels}");
    let conversion = [0, 4, 12, 15][usize::from(w.function() & 3)];
    let mask = w.rs() & 15;
    let fs_component = COMPONENT[usize::from(mask & 3)];
    let ft_component = COMPONENT[usize::from(mask >> 2)];
    let (name, operands) = match subopcode {
        0x03c..=0x03f | 0x07c..=0x07f | 0x0bc..=0x0bf | 0x0fc..=0x0ff | 0x1bc..=0x1bf => {
            let base = match subopcode >> 6 {
                0 => "vadda",
                1 => "vsuba",
                2 => "vmadda",
                3 => "vmsuba",
                _ => "vmula",
            };
            let component = COMPONENT[usize::from(w.function() & 3)];
            (
                add_channels(&format!("{base}{component}")),
                format!("$ACC{channels}, $vf{fs}{channels}, $vf{ft}{component}"),
            )
        }
        0x13c..=0x13f | 0x17c..=0x17f => {
            let base = if subopcode < 0x17c { "vitof" } else { "vftoi" };
            (
                add_channels(&format!("{base}{conversion}")),
                format!("$vf{ft}{channels}, $vf{fs}{channels}"),
            )
        }
        0x1fd => (
            add_channels("vabs"),
            format!("$vf{ft}{channels}, $vf{fs}{channels}"),
        ),
        0x1ff if channels == "xyz" => (
            add_channels("vclipw"),
            format!("$vf{fs}{channels}, $vf{ft}w"),
        ),
        0x1fc | 0x1fe | 0x23c..=0x23f | 0x27c..=0x27f if ft == 0 => {
            let (name, scalar) = match subopcode {
                0x1fc => ("vmulaq", "$Q"),
                0x1fe => ("vmulai", "$I"),
                0x23c => ("vaddaq", "$Q"),
                0x23d => ("vmaddaq", "$Q"),
                0x23e => ("vaddai", "$I"),
                0x23f => ("vmaddai", "$I"),
                0x27c => ("vsubaq", "$Q"),
                0x27d => ("vmsubaq", "$Q"),
                0x27e => ("vsubai", "$I"),
                _ => ("vmsubai", "$I"),
            };
            (
                add_channels(name),
                format!("$ACC{channels}, $vf{fs}{channels}, {scalar}"),
            )
        }
        0x2bc => (add_channels("vadda"), format!("$ACC{channels}, {both}")),
        0x2bd => (add_channels("vmadda"), format!("$ACC{channels}, {both}")),
        0x2be => (add_channels("vmula"), format!("$ACC{channels}, {both}")),
        0x2fc => (add_channels("vsuba"), format!("$ACC{channels}, {both}")),
        0x2fd => (add_channels("vmsuba"), format!("$ACC{channels}, {both}")),
        0x2fe if channels == "xyz" => (add_channels("vopmula"), format!("$ACC{channels}, {both}")),
        0x2ff if w.0 == 0x4a00_02ff => return Some(effect("vnop".to_owned(), 0, 0)),
        0x33c | 0x33d => {
            let name = if subopcode == 0x33c { "vmove" } else { "vmr32" };
            (
                add_channels(name),
                format!("$vf{ft}{channels}, $vf{fs}{channels}"),
            )
        }
        0x37c | 0x37e if fs < 16 => {
            let (name, address) = if subopcode == 0x37c {
                ("vlqi", format!("$vi{fs}++"))
            } else {
                ("vlqd", format!("--$vi{fs}"))
            };
            (
                add_channels(name),
                format!("$vf{ft}{channels}, ({address})"),
            )
        }
        0x37d | 0x37f if ft < 16 => {
            let (name, address) = if subopcode == 0x37d {
                ("vsqi", format!("$vi{ft}++"))
            } else {
                ("vsqd", format!("--$vi{ft}"))
            };
            (
                add_channels(name),
                format!("$vf{fs}{channels}, ({address})"),
            )
        }
        0x3bc | 0x3be => {
            let name = if subopcode == 0x3bc { "vdiv" } else { "vrsqrt" };
            (
                name.to_owned(),
                format!("$Q, $vf{fs}{fs_component}, $vf{ft}{ft_component}"),
            )
        }
        0x3bd if fs == 0 => ("vsqrt".to_owned(), format!("$Q, $vf{ft}{ft_component}")),
        0x3bf if w.0 == 0x4a00_03bf => return Some(effect("vwaitq".to_owned(), 0, 0)),
        0x3fc if ft < 16 && mask < 4 => (
            "vmtir".to_owned(),
            format!("$vi{ft}, $vf{fs}{fs_component}"),
        ),
        0x3fd if fs < 16 => (add_channels("vmfir"), format!("$vf{ft}{channels}, $vi{fs}")),
        0x3fe | 0x3ff if mask.is_power_of_two() && fs < 16 && ft < 16 => {
            let name = if subopcode == 0x3fe { "vilwr" } else { "viswr" };
            (add_channels(name), format!("$vi{ft}, ($vi{fs})"))
        }
        0x43c | 0x43d if fs == 0 => {
            let name = if subopcode == 0x43c {
                "vrnext"
            } else {
                "vrget"
            };
            (add_channels(name), format!("$vf{ft}{channels}, $R"))
        }
        0x43e | 0x43f if ft == 0 && mask < 4 => {
            let name = if subopcode == 0x43e {
                "vrinit"
            } else {
                "vrxor"
            };
            (name.to_owned(), format!("$R, $vf{fs}{fs_component}"))
        }
        _ => return None,
    };
    Some(effect(format!("{name} {operands}"), 0, 0))
}
