//! What the vector instructions of the Xbox 360 processor (VMX and VMX128)
//! compute. `Value::PowerVector` names one operation; its text name is the
//! intrinsic of the Xbox 360 SDK (`vectorintrinsics.h`) with the operands in
//! that intrinsic's order, whatever the order of the instruction.
//!
//! A vector is a 128-bit number whose most significant bits are element 0
//! (`x`), as in the register and, big-endian, in memory. Arithmetic follows
//! the mode bits of VSCR as the processor does; the sticky saturation bit of
//! VSCR is not tracked.

use serde::{Deserialize, Serialize};

macro_rules! kinds {
    ($($(#[$note:meta])* $kind:ident $name:literal $vectors:literal $address:literal $immediates:literal,)*) => {
        #[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
        #[serde(rename_all = "snake_case")]
        pub enum PowerVectorKind {
            $($(#[$note])* $kind,)*
        }

        const KINDS: &[(PowerVectorKind, &str, u8, bool, u8)] =
            &[$((PowerVectorKind::$kind, $name, $vectors, $address, $immediates),)*];
    };
}

// Name, vector operands, whether an address follows them, immediates.
kinds! {
    Vaddfp "vaddfp" 2 false 0,
    Vsubfp "vsubfp" 2 false 0,
    Vmulfp "vmulfp" 2 false 0,
    /// `a * b + c`.
    Vmaddfp "vmaddfp" 3 false 0,
    /// `c - a * b`.
    Vnmsubfp "vnmsubfp" 3 false 0,
    Vmsum3fp "vmsum3fp" 2 false 0,
    Vmsum4fp "vmsum4fp" 2 false 0,
    Vmaxfp "vmaxfp" 2 false 0,
    Vminfp "vminfp" 2 false 0,
    Vrefp "vrefp" 1 false 0,
    Vrsqrtefp "vrsqrtefp" 1 false 0,
    Vexptefp "vexptefp" 1 false 0,
    Vlogefp "vlogefp" 1 false 0,
    Vrfim "vrfim" 1 false 0,
    Vrfin "vrfin" 1 false 0,
    Vrfip "vrfip" 1 false 0,
    Vrfiz "vrfiz" 1 false 0,
    Vcfsx "vcfsx" 1 false 1,
    Vcfux "vcfux" 1 false 1,
    Vctsxs "vctsxs" 1 false 1,
    Vctuxs "vctuxs" 1 false 1,
    Vcmpeqfp "vcmpeqfp" 2 false 0,
    Vcmpgefp "vcmpgefp" 2 false 0,
    Vcmpgtfp "vcmpgtfp" 2 false 0,
    Vcmpbfp "vcmpbfp" 2 false 0,
    Vcmpequb "vcmpequb" 2 false 0,
    Vcmpequh "vcmpequh" 2 false 0,
    Vcmpequw "vcmpequw" 2 false 0,
    Vcmpgtsb "vcmpgtsb" 2 false 0,
    Vcmpgtsh "vcmpgtsh" 2 false 0,
    Vcmpgtsw "vcmpgtsw" 2 false 0,
    Vcmpgtub "vcmpgtub" 2 false 0,
    Vcmpgtuh "vcmpgtuh" 2 false 0,
    Vcmpgtuw "vcmpgtuw" 2 false 0,
    Vand "vand" 2 false 0,
    Vandc "vandc" 2 false 0,
    Vor "vor" 2 false 0,
    Vnor "vnor" 2 false 0,
    Vxor "vxor" 2 false 0,
    /// Bits of the second operand where the third has a one, else the first's.
    Vsel "vsel" 3 false 0,
    Vperm "vperm" 3 false 0,
    Vpermwi "vpermwi" 1 false 1,
    Vsldoi "vsldoi" 2 false 1,
    /// The first operand with the words `mask` names taken from the second,
    /// rotated left by a number of words.
    Vrlimi "vrlimi" 2 false 2,
    Vspltb "vspltb" 1 false 1,
    Vsplth "vsplth" 1 false 1,
    Vspltw "vspltw" 1 false 1,
    Vspltisb "vspltisb" 0 false 1,
    Vspltish "vspltish" 0 false 1,
    Vspltisw "vspltisw" 0 false 1,
    Vmrghb "vmrghb" 2 false 0,
    Vmrghh "vmrghh" 2 false 0,
    Vmrghw "vmrghw" 2 false 0,
    Vmrglb "vmrglb" 2 false 0,
    Vmrglh "vmrglh" 2 false 0,
    Vmrglw "vmrglw" 2 false 0,
    Vaddubm "vaddubm" 2 false 0,
    Vadduhm "vadduhm" 2 false 0,
    Vadduwm "vadduwm" 2 false 0,
    Vaddubs "vaddubs" 2 false 0,
    Vadduhs "vadduhs" 2 false 0,
    Vadduws "vadduws" 2 false 0,
    Vaddsbs "vaddsbs" 2 false 0,
    Vaddshs "vaddshs" 2 false 0,
    Vaddsws "vaddsws" 2 false 0,
    Vaddcuw "vaddcuw" 2 false 0,
    Vsububm "vsububm" 2 false 0,
    Vsubuhm "vsubuhm" 2 false 0,
    Vsubuwm "vsubuwm" 2 false 0,
    Vsububs "vsububs" 2 false 0,
    Vsubuhs "vsubuhs" 2 false 0,
    Vsubuws "vsubuws" 2 false 0,
    Vsubsbs "vsubsbs" 2 false 0,
    Vsubshs "vsubshs" 2 false 0,
    Vsubsws "vsubsws" 2 false 0,
    Vsubcuw "vsubcuw" 2 false 0,
    Vmaxub "vmaxub" 2 false 0,
    Vmaxuh "vmaxuh" 2 false 0,
    Vmaxuw "vmaxuw" 2 false 0,
    Vmaxsb "vmaxsb" 2 false 0,
    Vmaxsh "vmaxsh" 2 false 0,
    Vmaxsw "vmaxsw" 2 false 0,
    Vminub "vminub" 2 false 0,
    Vminuh "vminuh" 2 false 0,
    Vminuw "vminuw" 2 false 0,
    Vminsb "vminsb" 2 false 0,
    Vminsh "vminsh" 2 false 0,
    Vminsw "vminsw" 2 false 0,
    Vavgub "vavgub" 2 false 0,
    Vavguh "vavguh" 2 false 0,
    Vavguw "vavguw" 2 false 0,
    Vavgsb "vavgsb" 2 false 0,
    Vavgsh "vavgsh" 2 false 0,
    Vavgsw "vavgsw" 2 false 0,
    Vrlb "vrlb" 2 false 0,
    Vrlh "vrlh" 2 false 0,
    Vrlw "vrlw" 2 false 0,
    Vslb "vslb" 2 false 0,
    Vslh "vslh" 2 false 0,
    Vslw "vslw" 2 false 0,
    Vsrb "vsrb" 2 false 0,
    Vsrh "vsrh" 2 false 0,
    Vsrw "vsrw" 2 false 0,
    Vsrab "vsrab" 2 false 0,
    Vsrah "vsrah" 2 false 0,
    Vsraw "vsraw" 2 false 0,
    Vsl "vsl" 2 false 0,
    Vsr "vsr" 2 false 0,
    Vslo "vslo" 2 false 0,
    Vsro "vsro" 2 false 0,
    Vpkuhum "vpkuhum" 2 false 0,
    Vpkuwum "vpkuwum" 2 false 0,
    Vpkuhus "vpkuhus" 2 false 0,
    Vpkuwus "vpkuwus" 2 false 0,
    Vpkshus "vpkshus" 2 false 0,
    Vpkswus "vpkswus" 2 false 0,
    Vpkshss "vpkshss" 2 false 0,
    Vpkswss "vpkswss" 2 false 0,
    Vupkhsb "vupkhsb" 1 false 0,
    Vupkhsh "vupkhsh" 1 false 0,
    Vupklsb "vupklsb" 1 false 0,
    Vupklsh "vupklsh" 1 false 0,
    /// The Direct3D vertex formats (`__VECTOR_PACK_TYPES`).
    Vupkd3d "vupkd3d" 1 false 1,
    Vpkd3d "vpkd3d" 2 false 3,
    /// The 16 aligned bytes around an address.
    Lvx "lvx" 0 true 0,
    /// The permute control of an address's place in its 16 bytes.
    Lvsl "lvsl" 0 true 0,
    Lvsr "lvsr" 0 true 0,
    /// From the 16 aligned bytes around an address: those from the address
    /// on, to the left, or those before it, to the right; zeros elsewhere.
    Lvlx "lvlx" 0 true 0,
    Lvrx "lvrx" 0 true 0,
    /// The 16 aligned bytes around an address after the store of a vector's
    /// left bytes from the address on, or of its right bytes before it.
    Stvlx "stvlx" 1 true 0,
    Stvrx "stvrx" 1 true 0,
    /// The element of a vector at an address's place in its 16 bytes.
    Stvebx "stvebx" 1 true 0,
    Stvehx "stvehx" 1 true 0,
    Stvewx "stvewx" 1 true 0,
    /// Whether every bit, or no bit, of a compare's result is one: what a
    /// recording compare leaves in `cr6`.
    AllLanes "all_lanes" 1 false 0,
    NoLanes "no_lanes" 1 false 0,
    /// Three floats at any address, from the two aligned groups of 16 bytes
    /// they are in; the last element is not meant to be used, and holds
    /// memory next to them. `XMLoadFloat3` compiles to this.
    LoadFloat3 "XMLoadFloat3" 0 true 0,
}

/// One operation with its immediates, in the intrinsic's order.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct PowerVectorOp {
    pub kind: PowerVectorKind,
    #[serde(default, skip_serializing_if = "no_immediates")]
    pub immediates: [i8; 3],
}

fn no_immediates(immediates: &[i8; 3]) -> bool {
    *immediates == [0; 3]
}

impl PowerVectorKind {
    /// The operation of an instruction of this name (VMX128 names end in
    /// `128`), where it only computes a vector from vectors and immediates.
    pub(crate) fn computing(mnemonic: &str) -> Option<Self> {
        let name = mnemonic.strip_suffix("128").unwrap_or(mnemonic);
        if !name.starts_with('v') {
            return None;
        }
        KINDS
            .iter()
            .find(|(_, known, _, address, _)| *known == name && !address)
            .map(|&(kind, ..)| kind)
    }

    fn row(self) -> &'static (PowerVectorKind, &'static str, u8, bool, u8) {
        &KINDS[self as usize]
    }

    /// Lane width of the integer operations, from the name.
    fn lane(self) -> u32 {
        let name = self.row().1.trim_end_matches(['m', 's']);
        match name.as_bytes().last() {
            Some(b'b') => 8,
            Some(b'h') => 16,
            _ => 32,
        }
    }
}

impl From<PowerVectorKind> for PowerVectorOp {
    fn from(kind: PowerVectorKind) -> Self {
        Self {
            kind,
            immediates: [0; 3],
        }
    }
}

impl PowerVectorOp {
    pub(crate) fn name(self) -> String {
        match self.kind {
            PowerVectorKind::LoadFloat3 => self.kind.row().1.to_owned(),
            _ => format!("__{}", self.kind.row().1),
        }
    }

    pub(crate) fn immediates(&self) -> &[i8] {
        &self.immediates[..usize::from(self.kind.row().4)]
    }

    pub(crate) fn takes_address(self) -> bool {
        self.kind.row().3
    }

    pub(crate) fn operand_bits(self) -> Vec<u16> {
        let mut bits = vec![128; usize::from(self.kind.row().2)];
        if self.takes_address() {
            bits.push(64);
        }
        bits
    }

    /// How many aligned groups of 16 bytes the operation reads from memory:
    /// the one around its address, and for `LoadFloat3` the one of the third
    /// float.
    pub(crate) fn lines(self) -> usize {
        match self.kind {
            PowerVectorKind::Lvx
            | PowerVectorKind::Lvlx
            | PowerVectorKind::Lvrx
            | PowerVectorKind::Stvlx
            | PowerVectorKind::Stvrx => 1,
            PowerVectorKind::LoadFloat3 => 2,
            _ => 0,
        }
    }

    pub(crate) fn reads_memory(self) -> bool {
        self.lines() != 0
    }

    pub(crate) fn result_bits(self) -> u16 {
        match self.kind {
            PowerVectorKind::AllLanes | PowerVectorKind::NoLanes => 1,
            PowerVectorKind::Stvebx => 8,
            PowerVectorKind::Stvehx => 16,
            PowerVectorKind::Stvewx => 32,
            _ => 128,
        }
    }
}

/// Element `index` of `width` bits, counted from the most significant.
fn get(value: u128, index: u32, width: u32) -> u128 {
    value >> (128 - width * (index + 1)) & ones(width)
}

fn ones(width: u32) -> u128 {
    if width >= 128 {
        u128::MAX
    } else {
        (1 << width) - 1
    }
}

fn signed(value: u128, width: u32) -> i64 {
    let shift = 64 - width;
    ((value as u64) << shift) as i64 >> shift
}

/// A vector of `width`-bit elements from a function of the index.
fn build(width: u32, mut element: impl FnMut(u32) -> u128) -> u128 {
    (0..128 / width).fold(0, |all, index| {
        all | (element(index) & ones(width)) << (128 - width * (index + 1))
    })
}

/// The float in word `index`; `None` for a NaN or a denormal number, whose
/// treatment depends on the mode.
fn float(value: u128, index: u32) -> Option<f32> {
    ordinary(f32::from_bits(get(value, index, 32) as u32))
}

fn ordinary(value: f32) -> Option<f32> {
    (!value.is_nan() && !value.is_subnormal()).then_some(value)
}

/// What `op` computes from the memory groups it reads ([`PowerVectorOp::lines`])
/// followed by its operands; `None` for malformed operands, and for the estimates,
/// sums of products, Direct3D formats and unusual floats this does not
/// define.
pub(crate) fn evaluate(op: PowerVectorOp, operands: &[u128]) -> Option<u128> {
    use PowerVectorKind as K;
    if operands.len() != op.lines() + op.operand_bits().len() {
        return None;
    }
    let kind = op.kind;
    let at = |index: usize| operands.get(index).copied().unwrap_or(0);
    let (a, b, c) = (at(0), at(1), at(2));
    let immediate = op.immediates[0];
    let lane = kind.lane();
    let floats = |f: &dyn Fn(u32) -> Option<f32>| {
        let mut result = 0;
        for index in 0..4 {
            let value = ordinary(f(index)?)?;
            result |= u128::from(value.to_bits()) << (96 - 32 * index);
        }
        Some(result)
    };
    let float_mask = |f: &dyn Fn(f32, f32) -> u128| {
        let mut result = 0;
        for index in 0..4 {
            result |= f(float(a, index)?, float(b, index)?) << (96 - 32 * index);
        }
        Some(result)
    };
    let yes = |condition: bool, width: u32| if condition { ones(width) } else { 0 };
    let unsigned = |f: &dyn Fn(i64, i64) -> i64| {
        build(lane, |i| {
            f(get(a, i, lane) as i64, get(b, i, lane) as i64) as u128
        })
    };
    let signeds = |f: &dyn Fn(i64, i64) -> i64| {
        build(lane, |i| {
            f(signed(get(a, i, lane), lane), signed(get(b, i, lane), lane)) as u128
        })
    };
    let top = ones(lane) as i64;
    let (low, high) = (-(1_i64 << (lane - 1)), (1_i64 << (lane - 1)) - 1);
    let count = |value: i64| (value & i64::from(lane - 1)) as u32;
    // Elements of `width` bits narrowed to half of it.
    let pack = |width: u32, narrow: &dyn Fn(u128) -> u128| {
        let half = 64 / (width / 2);
        build(width / 2, |i| {
            narrow(if i < half {
                get(a, i, width)
            } else {
                get(b, i - half, width)
            })
        })
    };
    let unpack = |width: u32, from: u32| {
        build(2 * width, |i| {
            signed(get(a, from + i, width), width) as u128
        })
    };
    let merge = |width: u32, from: u32| {
        build(width, |i| {
            get(if i % 2 == 0 { a } else { b }, from + i / 2, width)
        })
    };
    let place = |address: u128| (address & 15) as u32;
    let clamp = |value: i64, low: i64, high: i64| value.clamp(low, high) as u128;
    Some(match kind {
        K::Vaddfp => floats(&|i| Some(float(a, i)? + float(b, i)?))?,
        K::Vsubfp => floats(&|i| Some(float(a, i)? - float(b, i)?))?,
        K::Vmulfp => floats(&|i| Some(float(a, i)? * float(b, i)?))?,
        K::Vmaddfp => floats(&|i| Some(float(a, i)?.mul_add(float(b, i)?, float(c, i)?)))?,
        K::Vnmsubfp => floats(&|i| Some(-float(a, i)?.mul_add(float(b, i)?, -float(c, i)?)))?,
        K::Vmaxfp => floats(&|i| Some(float(a, i)?.max(float(b, i)?)))?,
        K::Vminfp => floats(&|i| Some(float(a, i)?.min(float(b, i)?)))?,
        K::Vrfim => floats(&|i| Some(float(a, i)?.floor()))?,
        K::Vrfin => floats(&|i| Some(float(a, i)?.round_ties_even()))?,
        K::Vrfip => floats(&|i| Some(float(a, i)?.ceil()))?,
        K::Vrfiz => floats(&|i| Some(float(a, i)?.trunc()))?,
        K::Vcfsx => floats(&|i| Some(get(a, i, 32) as i32 as f32 / 2f32.powi(immediate.into())))?,
        K::Vcfux => floats(&|i| Some(get(a, i, 32) as u32 as f32 / 2f32.powi(immediate.into())))?,
        K::Vctsxs | K::Vctuxs => {
            let mut result = 0;
            for i in 0..4 {
                let scaled = f64::from(float(a, i)?) * 2f64.powi(immediate.into());
                let word = if kind == K::Vctsxs {
                    scaled as i32 as u32
                } else {
                    scaled as u32
                };
                result |= u128::from(word) << (96 - 32 * i);
            }
            result
        }
        K::Vcmpeqfp => float_mask(&|x, y| yes(x == y, 32))?,
        K::Vcmpgefp => float_mask(&|x, y| yes(x >= y, 32))?,
        K::Vcmpgtfp => float_mask(&|x, y| yes(x > y, 32))?,
        K::Vcmpbfp => float_mask(&|x, y| u128::from(x > y) << 31 | u128::from(x < -y) << 30)?,
        K::Vcmpequb | K::Vcmpequh | K::Vcmpequw => unsigned(&|x, y| -i64::from(x == y)),
        K::Vcmpgtsb | K::Vcmpgtsh | K::Vcmpgtsw => signeds(&|x, y| -i64::from(x > y)),
        K::Vcmpgtub | K::Vcmpgtuh | K::Vcmpgtuw => unsigned(&|x, y| -i64::from(x > y)),
        K::Vand => a & b,
        K::Vandc => a & !b,
        K::Vor => a | b,
        K::Vnor => !(a | b),
        K::Vxor => a ^ b,
        K::Vsel => a & !c | b & c,
        K::Vperm => build(8, |i| {
            let from = get(c, i, 8) as u32 & 31;
            get(if from < 16 { a } else { b }, from & 15, 8)
        }),
        K::Vpermwi => build(32, |i| {
            get(a, u32::from(immediate as u8) >> (6 - 2 * i) & 3, 32)
        }),
        K::Vsldoi => match u32::from(immediate as u8) {
            0 => a,
            bytes @ 1..=15 => a << (8 * bytes) | b >> (128 - 8 * bytes),
            _ => return None,
        },
        K::Vrlimi => {
            let (mask, by) = (immediate as u8, op.immediates[1] as u32 & 3);
            build(32, |i| {
                if mask & 8 >> i != 0 {
                    get(b, (i + by) & 3, 32)
                } else {
                    get(a, i, 32)
                }
            })
        }
        K::Vspltb => build(8, |_| get(a, immediate as u32 & 15, 8)),
        K::Vsplth => build(16, |_| get(a, immediate as u32 & 7, 16)),
        K::Vspltw => build(32, |_| get(a, immediate as u32 & 3, 32)),
        K::Vspltisb => build(8, |_| immediate as u128),
        K::Vspltish => build(16, |_| immediate as u128),
        K::Vspltisw => build(32, |_| immediate as u128),
        K::Vmrghb => merge(8, 0),
        K::Vmrghh => merge(16, 0),
        K::Vmrghw => merge(32, 0),
        K::Vmrglb => merge(8, 8),
        K::Vmrglh => merge(16, 4),
        K::Vmrglw => merge(32, 2),
        K::Vaddubm | K::Vadduhm | K::Vadduwm => unsigned(&|x, y| x + y),
        K::Vsububm | K::Vsubuhm | K::Vsubuwm => unsigned(&|x, y| x - y),
        K::Vaddubs | K::Vadduhs | K::Vadduws => unsigned(&|x, y| (x + y).min(top)),
        K::Vsububs | K::Vsubuhs | K::Vsubuws => unsigned(&|x, y| (x - y).max(0)),
        K::Vaddsbs | K::Vaddshs | K::Vaddsws => signeds(&|x, y| (x + y).clamp(low, high)),
        K::Vsubsbs | K::Vsubshs | K::Vsubsws => signeds(&|x, y| (x - y).clamp(low, high)),
        K::Vaddcuw => unsigned(&|x, y| i64::from(x + y > top)),
        K::Vsubcuw => unsigned(&|x, y| i64::from(x >= y)),
        K::Vmaxub | K::Vmaxuh | K::Vmaxuw => unsigned(&|x, y| x.max(y)),
        K::Vminub | K::Vminuh | K::Vminuw => unsigned(&|x, y| x.min(y)),
        K::Vmaxsb | K::Vmaxsh | K::Vmaxsw => signeds(&|x, y| x.max(y)),
        K::Vminsb | K::Vminsh | K::Vminsw => signeds(&|x, y| x.min(y)),
        K::Vavgub | K::Vavguh | K::Vavguw => unsigned(&|x, y| (x + y + 1) >> 1),
        K::Vavgsb | K::Vavgsh | K::Vavgsw => signeds(&|x, y| (x + y + 1) >> 1),
        K::Vrlb | K::Vrlh | K::Vrlw => unsigned(&|x, y| x << count(y) | x >> (lane - count(y))),
        K::Vslb | K::Vslh | K::Vslw => unsigned(&|x, y| x << count(y)),
        K::Vsrb | K::Vsrh | K::Vsrw => unsigned(&|x, y| x >> count(y)),
        K::Vsrab | K::Vsrah | K::Vsraw => signeds(&|x, y| x >> count(y)),
        K::Vsl => a << (b & 7),
        K::Vsr => a >> (b & 7),
        K::Vslo => a << (b & 0x78),
        K::Vsro => a >> (b & 0x78),
        K::Vpkuhum => pack(16, &|x| x),
        K::Vpkuwum => pack(32, &|x| x),
        K::Vpkuhus => pack(16, &|x| x.min(0xff)),
        K::Vpkuwus => pack(32, &|x| x.min(0xffff)),
        K::Vpkshus => pack(16, &|x| clamp(signed(x, 16), 0, 0xff)),
        K::Vpkswus => pack(32, &|x| clamp(signed(x, 32), 0, 0xffff)),
        K::Vpkshss => pack(16, &|x| clamp(signed(x, 16), -0x80, 0x7f)),
        K::Vpkswss => pack(32, &|x| clamp(signed(x, 32), -0x8000, 0x7fff)),
        K::Vupkhsb => unpack(8, 0),
        K::Vupklsb => unpack(8, 8),
        K::Vupkhsh => unpack(16, 0),
        K::Vupklsh => unpack(16, 4),
        K::Lvx => a,
        K::Lvsl => build(8, |i| u128::from(place(a) + i)),
        K::Lvsr => build(8, |i| u128::from(16 - place(a) + i)),
        K::Lvlx => a << (8 * place(b)),
        K::Lvrx => match place(b) {
            0 => 0,
            bytes => a >> (128 - 8 * bytes),
        },
        K::Stvlx => build(8, |i| match i.checked_sub(place(c)) {
            Some(from) => get(b, from, 8),
            None => get(a, i, 8),
        }),
        K::Stvrx => build(8, |i| {
            if i < place(c) {
                get(b, 16 - place(c) + i, 8)
            } else {
                get(a, i, 8)
            }
        }),
        K::Stvebx => get(a, place(b), 8),
        K::Stvehx => get(a, place(b) / 2, 16),
        K::Stvewx => get(a, place(b) / 4, 32),
        K::AllLanes => u128::from(a == u128::MAX),
        K::NoLanes => u128::from(a == 0),
        K::LoadFloat3 => {
            let right = evaluate(K::Lvrx.into(), &[b, c.wrapping_add(12)])?;
            a << (8 * place(c)) | right.rotate_left(32)
        }
        K::Vmsum3fp
        | K::Vmsum4fp
        | K::Vrefp
        | K::Vrsqrtefp
        | K::Vexptefp
        | K::Vlogefp
        | K::Vupkd3d
        | K::Vpkd3d => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use PowerVectorKind as K;

    const BYTES: u128 = 0x00010203_04050607_08090a0b_0c0d0e0f;
    const NEXT: u128 = 0x10111213_14151617_18191a1b_1c1d1e1f;

    fn run(kind: K, immediates: [i8; 3], operands: &[u128]) -> u128 {
        evaluate(PowerVectorOp { kind, immediates }, operands).unwrap()
    }

    #[test]
    fn table_rows_are_in_enum_order_and_names_resolve() {
        for (index, &(kind, name, _, address, _)) in KINDS.iter().enumerate() {
            assert_eq!(kind as usize, index, "{name}");
            if name.starts_with('v') {
                assert!(!address);
                assert_eq!(K::computing(name), Some(kind));
                assert_eq!(K::computing(&format!("{name}128")), Some(kind));
            }
        }
        assert_eq!(K::computing("lvlx"), None);
    }

    #[test]
    fn moves_of_elements() {
        // As the SDK's compiler annotates 0x1b: [0|1|2|3].
        assert_eq!(run(K::Vpermwi, [0x1b, 0, 0], &[BYTES]), BYTES);
        assert_eq!(
            run(K::Vsldoi, [4, 0, 0], &[BYTES, NEXT]),
            0x04050607_08090a0b_0c0d0e0f_10111213
        );
        assert_eq!(
            run(K::Vpermwi, [0xe4_u8 as i8, 0, 0], &[BYTES]),
            0x0c0d0e0f_08090a0b_04050607_00010203
        );
        // Words y and w of the second, rotated left by one.
        assert_eq!(
            run(K::Vrlimi, [5, 1, 0], &[BYTES, NEXT]),
            0x00010203_18191a1b_08090a0b_10111213
        );
        assert_eq!(
            run(K::Vmrghw, [0; 3], &[BYTES, NEXT]),
            0x00010203_10111213_04050607_14151617
        );
        assert_eq!(
            run(K::Vmrglb, [0; 3], &[BYTES, NEXT]),
            0x08180919_0a1a0b1b_0c1c0d1d_0e1e0f1f
        );
        assert_eq!(run(K::Vspltw, [2, 0, 0], &[BYTES]) as u32, 0x08090a0b);
        assert_eq!(run(K::Vspltish, [-1, 0, 0], &[]), u128::MAX);
        assert_eq!(run(K::Vperm, [0; 3], &[BYTES, NEXT, NEXT]), NEXT);
    }

    #[test]
    fn integer_lanes_wrap_and_saturate() {
        let a = 0x7fff_8000 << 96;
        let b = 0x0001_ffff << 96;
        assert_eq!(run(K::Vadduhm, [0; 3], &[a, b]), 0x8000_7fff << 96);
        assert_eq!(run(K::Vaddshs, [0; 3], &[a, b]), 0x7fff_8000 << 96);
        assert_eq!(run(K::Vadduhs, [0; 3], &[a, b]), 0x8000_ffff << 96);
        assert_eq!(run(K::Vsubuhs, [0; 3], &[a, b]), 0x7ffe_0000 << 96);
        assert_eq!(run(K::Vsrah, [0; 3], &[a, b]) >> 96, 0x3fff_ffff);
        assert_eq!(run(K::Vrlh, [0; 3], &[a, b]) >> 96, 0xfffe_4000);
        assert_eq!(run(K::Vpkshus, [0; 3], &[a, a]) >> 112, 0xff00);
        assert_eq!(run(K::Vupkhsh, [0; 3], &[a]) >> 64, 0x7fff_ffff_8000);
        assert_eq!(run(K::Vcmpgtsh, [0; 3], &[a, b]) >> 96, 0xffff_0000);
    }

    #[test]
    fn floats() {
        let all = |value: f32| build(32, |_| u128::from(value.to_bits()));
        let two = all(2.0);
        assert_eq!(
            run(K::Vmaddfp, [0; 3], &[two, all(3.0), all(1.0)]),
            all(7.0)
        );
        assert_eq!(
            run(K::Vnmsubfp, [0; 3], &[two, all(3.0), all(1.0)]),
            all(-5.0)
        );
        let one = run(K::Vspltisw, [1, 0, 0], &[]);
        assert_eq!(run(K::Vcfsx, [1, 0, 0], &[one]), all(0.5));
        assert_eq!(run(K::Vctsxs, [2, 0, 0], &[all(-1.5)]) as i32, -6);
        assert_eq!(run(K::Vcmpgtfp, [0; 3], &[two, two]), 0);
        // A NaN's treatment is not defined here.
        assert_eq!(evaluate(K::Vaddfp.into(), &[all(f32::NAN), two]), None);
    }

    /// The parts of an unaligned access add up to the access.
    #[test]
    fn halves_of_unaligned_accesses() {
        let bytes = |from: u128| build(8, |i| from + u128::from(i));
        for shift in 0..16_u128 {
            let left = run(K::Lvlx, [0; 3], &[BYTES, shift]);
            let right = run(K::Lvrx, [0; 3], &[NEXT, shift + 16]);
            assert_eq!(left | right, bytes(shift), "{shift}");
            let control = run(K::Lvsl, [0; 3], &[shift]);
            assert_eq!(run(K::Vperm, [0; 3], &[BYTES, NEXT, control]), bytes(shift));
            let value = bytes(0x40);
            let first = run(K::Stvlx, [0; 3], &[BYTES, value, shift]);
            let last = run(K::Stvrx, [0; 3], &[NEXT, value, shift + 16]);
            for i in 0..32_u32 {
                let stored = if i < 16 {
                    get(first, i, 8)
                } else {
                    get(last, i - 16, 8)
                };
                let at = i.wrapping_sub(shift as u32);
                let expected = if at < 16 { 0x40 + at } else { i };
                assert_eq!(stored, u128::from(expected), "{shift} {i}");
            }
        }
        for shift in [0, 4, 8, 12] {
            let last = if shift < 8 { BYTES } else { NEXT };
            let value = run(K::LoadFloat3, [0; 3], &[BYTES, last, shift]);
            assert_eq!(value >> 32, bytes(shift) >> 32, "{shift}");
        }
        assert_eq!(run(K::Stvewx, [0; 3], &[BYTES, 0x1008]), 0x08090a0b);
    }
}
