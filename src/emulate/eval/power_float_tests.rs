//! PowerPC floating point under the default FPSCR (round to nearest, no
//! enabled exceptions): NaN propagation, `fsel`, and single-precision
//! fused multiply-add.

use super::*;
use crate::ir::PowerFloatOp;

fn double(value: f64) -> Value {
    Value::Constant {
        value: value.to_bits(),
        bits: 64,
    }
}

fn bits(value: u64) -> Value {
    Value::Constant { value, bits: 64 }
}

/// The 64 bits `op` writes to `ppc_f1` from `operands`.
fn result(op: PowerFloatOp, single: bool, operands: Vec<Value>) -> u64 {
    let effect = Effect::PowerFloat {
        op,
        single,
        operands,
        destination: Some(Location::Register {
            slice: RegisterSlice {
                root: RegisterName::new("ppc_f1"),
                low_bit: 0,
                bits: 64,
            },
        }),
        cr_field: None,
        duplicate_ps1: false,
    };
    let mut machine = Machine::default();
    let mut memory = Memory::new(super::super::memory::Loader::new(None), u64::MAX, 1 << 30);
    let mut exec = Exec::new(
        &machine,
        &mut memory,
        0x1004,
        false,
        1000,
        Writes::default(),
    );
    exec.run(&[effect]).expect("evaluates");
    let (_, _, _, mut writes) = exec.finish();
    commit(&mut writes, &mut machine, &mut memory, false).expect("commits");
    machine.register("ppc_f1") as u64
}

const SNAN: u64 = 0x7ff0_0000_0000_0001;
const QNAN_PAYLOAD: u64 = 0x7ff8_0000_dead_beef;

#[test]
fn fsel_moves_nan_operands_unchanged() {
    // fsel f1, fa, fc, fb: fa >= 0 picks fc, else fb, bit for bit.
    let picked = result(
        PowerFloatOp::Select,
        false,
        vec![double(1.0), bits(SNAN), double(2.0)],
    );
    assert_eq!(picked, SNAN);
    let picked = result(
        PowerFloatOp::Select,
        false,
        vec![double(-1.0), double(2.0), bits(QNAN_PAYLOAD)],
    );
    assert_eq!(picked, QNAN_PAYLOAD);
    // A NaN in fa compares false: fb.
    let picked = result(
        PowerFloatOp::Select,
        false,
        vec![bits(SNAN), double(2.0), double(3.0)],
    );
    assert_eq!(picked, 3.0_f64.to_bits());
}

#[test]
fn nans_propagate_in_fra_frb_frc_order_quieted() {
    // fadd: fa is the first NaN; it is quieted with its payload.
    let sum = result(
        PowerFloatOp::Add,
        false,
        vec![bits(SNAN), bits(QNAN_PAYLOAD)],
    );
    assert_eq!(sum, SNAN | (1 << 51));
    let sum = result(PowerFloatOp::Add, false, vec![double(1.0), bits(SNAN)]);
    assert_eq!(sum, SNAN | (1 << 51));
    // fmadd lists [fa, fc, fb]: fb comes before fc.
    let fc = 0x7ff8_0000_0000_00c0_u64;
    let fb = 0x7ff8_0000_0000_00b0_u64;
    let fused = result(
        PowerFloatOp::FusedMultiplyAdd,
        false,
        vec![double(1.0), bits(fc), bits(fb)],
    );
    assert_eq!(fused, fb);
    // A single-precision result keeps only a single's fraction bits.
    let single = result(
        PowerFloatOp::Add,
        true,
        vec![bits(QNAN_PAYLOAD), double(1.0)],
    );
    assert_eq!(single, QNAN_PAYLOAD & !((1 << 29) - 1));
}

#[test]
fn invalid_operations_give_the_default_nan() {
    let difference = result(
        PowerFloatOp::Subtract,
        false,
        vec![double(f64::INFINITY), double(f64::INFINITY)],
    );
    assert_eq!(difference, 0x7ff8_0000_0000_0000);
    let root = result(PowerFloatOp::SquareRoot, false, vec![double(-1.0)]);
    assert_eq!(root, 0x7ff8_0000_0000_0000);
}

#[test]
fn single_fused_multiply_add_rounds_once() {
    // a * c + b is exactly 1 + 2^-24 + 2^-54. Rounded to double first it
    // is 1 + 2^-24, a tie between two singles that rounds to even, 1.0;
    // rounded once it is above the tie: 1 + 2^-23.
    let a = 1.0 + 2f64.powi(-24);
    let c = 1.0 + 2f64.powi(-30);
    // a * c = 1 + 2^-24 + 2^-30 + 2^-54.
    let b = -2f64.powi(-30);
    let exact_once = 1.0 + 2f64.powi(-23);
    let fused = result(
        PowerFloatOp::FusedMultiplyAdd,
        true,
        vec![double(a), double(c), double(b)],
    );
    assert_eq!(f64::from_bits(fused), exact_once);
    // The double-precision form rounds to double: the tie.
    let fused = result(
        PowerFloatOp::FusedMultiplyAdd,
        false,
        vec![double(a), double(c), double(b)],
    );
    assert_eq!(f64::from_bits(fused), 1.0 + 2f64.powi(-24));
    // Ordinary values agree with one rounding of the double result.
    let fused = result(
        PowerFloatOp::FusedMultiplyAdd,
        true,
        vec![double(1.5), double(2.0), double(0.25)],
    );
    assert_eq!(f64::from_bits(fused), 3.25);
}
