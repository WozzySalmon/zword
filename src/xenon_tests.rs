//! An Xbox 360 executable made for these tests: discovery, register save
//! helpers, results, argument positions, tail calls and switch tables.

use std::sync::Arc;

use crate::decompile::callee_reads::{analyze, resolve_reads};
use crate::decompile::calls::CalleeSource;
use crate::decompile::return_uses::{CallerIndex, UnreadResult};
use crate::image::Image;
use crate::ir::CallConvention;

const BASE: u32 = 0x8200_0000;
const TEXT: u32 = BASE + 0x1_0000;
/// The rows of [`SWITCH`]'s table at `BASE + 0x2000`: byte offsets from its
/// first case.
const TABLE_ROWS: [u8; 3] = [0, 8, 16];
const BLR: u32 = 0x4e80_0020;

/// `b` or `bl` at `from` to `to`.
fn branch(from: u32, to: u32, link: bool) -> u32 {
    0x4800_0000 | to.wrapping_sub(from) & 0x03ff_fffc | u32::from(link)
}

/// A PE32 image of machine 0x1f2 with the function table `rows` (start and
/// instruction count), the bytes `table` at `BASE + 0x2000` and
/// `code`.
fn image(name: &str, rows: &[(u32, u32)], table: &[u8], code: &[(u32, Vec<u32>)]) -> Image {
    let mut file = vec![0_u8; 0x1200];
    let put16 = |f: &mut [u8], at: usize, v: u16| f[at..at + 2].copy_from_slice(&v.to_le_bytes());
    let put32 = |f: &mut [u8], at: usize, v: u32| f[at..at + 4].copy_from_slice(&v.to_le_bytes());
    file[..2].copy_from_slice(b"MZ");
    put32(&mut file, 0x3c, 0x80);
    file[0x80..0x84].copy_from_slice(b"PE\0\0");
    put16(&mut file, 0x84, crate::power::PE_MACHINE_XENON);
    put16(&mut file, 0x86, 3);
    put16(&mut file, 0x94, 224);
    put16(&mut file, 0x96, 0x102);
    let optional = 0x98;
    put16(&mut file, optional, 0x10b);
    for (at, value) in [
        (16, 0x1_0100),
        (28, BASE),
        (32, 0x1000),
        (36, 0x200),
        (56, 0x2_0000),
        (60, 0x400),
        (92, 16),
        (96 + 8 * 3, 0x1000),
        (96 + 8 * 3 + 4, 8 * rows.len() as u32),
    ] {
        put32(&mut file, optional + at, value);
    }
    put16(&mut file, optional + 68, 14);
    for (index, (label, rva, offset, size, flags)) in [
        (b".pdata\0\0", 0x1000, 0x400, 0x200, 0x4000_0040),
        (b".rdata\0\0", 0x2000, 0x600, 0x200, 0x4000_0040),
        (b".text\0\0\0", 0x1_0000, 0x800, 0xa00, 0x6000_0020),
    ]
    .into_iter()
    .enumerate()
    {
        let at = optional + 224 + 40 * index;
        file[at..at + 8].copy_from_slice(label);
        for (field, value) in [(8, size), (12, rva), (16, size), (20, offset), (36, flags)] {
            put32(&mut file, at + field, value);
        }
    }
    for (index, (start, count)) in rows.iter().enumerate() {
        let at = 0x400 + 8 * index;
        file[at..at + 4].copy_from_slice(&start.to_be_bytes());
        file[at + 4..at + 8].copy_from_slice(&(count << 8 | 3 | 1 << 30).to_be_bytes());
    }
    file[0x600..0x600 + table.len()].copy_from_slice(table);
    for (address, words) in code {
        for (index, word) in words.iter().enumerate() {
            let at = 0x800 + (address - TEXT) as usize + 4 * index;
            file[at..at + 4].copy_from_slice(&word.to_be_bytes());
        }
    }
    let path = std::env::temp_dir().join(format!("zword-xenon-{name}-{}.pe", std::process::id()));
    std::fs::write(&path, &file).unwrap();
    let image = Image::open(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    image
}

const METHOD: u32 = TEXT + 0x100;
const VIRTUAL_TAIL: u32 = TEXT + 0x140;
const SWITCH: u32 = TEXT + 0x160;
const READS_THIS: u32 = TEXT + 0x200;
const READS_FLOAT: u32 = TEXT + 0x210;
const CALLS_FLOAT: u32 = TEXT + 0x220;

fn sample(name: &str) -> Image {
    let (save, restore) = (TEXT, TEXT + 0x50);
    let mut helper_save: Vec<u32> = (14..32)
        .map(|r| 0xf801_0000 | r << 21 | (0xff68 + 8 * (r - 14)))
        .collect();
    helper_save.extend([0x9181_fff8, BLR]); // stw r12, -8(r1)
    let mut helper_restore: Vec<u32> = (14..32)
        .map(|r| 0xe801_0000 | r << 21 | (0xff68 + 8 * (r - 14)))
        .collect();
    helper_restore.extend([0x8181_fff8, 0x7d88_03a6, BLR]);
    let method = vec![
        0x7d88_02a6,                                  // mflr r12
        branch(METHOD + 4, save + 15 * 4, true),      // bl __savegprlr_29
        0x9421_ff90,                                  // stwu r1, -0x70(r1)
        0x7c7f_1b78,                                  // mr r31, r3
        0x7c9e_2378,                                  // mr r30, r4
        branch(METHOD + 20, READS_THIS, true),        // bl
        0x93df_0004,                                  // stw r30, 4(r31)
        0x7fe3_fb78,                                  // mr r3, r31
        0x3821_0070,                                  // addi r1, r1, 0x70
        branch(METHOD + 36, restore + 15 * 4, false), // b __restgprlr_29
    ];
    let virtual_tail = vec![
        0x8163_0000, // lwz r11, 0(r3)
        0x816b_0010, // lwz r11, 0x10(r11)
        0x7d69_03a6, // mtctr r11
        0x4e80_0420, // bctr
        BLR,         // left behind by the compiler
    ];
    let case = SWITCH + 11 * 4;
    let switch = vec![
        0x2b03_0002,                 // cmplwi cr6, r3, 2
        0x4199_0040,                 // bgt cr6, default
        0x3d80_8200,                 // lis r12, table@ha
        0x398c_2000,                 // addi r12, r12, table@l
        0x7c0c_18ae,                 // lbzx r0, r12, r3
        0x3d80_8201,                 // lis r12, case@ha
        0x398c_0000 | case & 0xffff, // addi r12, r12, case@l
        0x7d8c_0214,                 // add r12, r12, r0
        0x7d89_03a6,                 // mtctr r12
        0x6000_0000,                 // nop
        0x4e80_0420,                 // bctr
        0x3860_0005,                 // li r3, 5
        BLR,
        0x3860_0006,
        BLR,
        0x3860_0007,
        BLR,
        0x3860_0000,
        BLR,
    ];
    let calls_float = vec![
        0x7d88_02a6,                                 // mflr r12
        0x9181_fff8,                                 // stw r12, -8(r1)
        0x9421_ffa0,                                 // stwu r1, -0x60(r1)
        0xc024_0000,                                 // lfs f1, 0(r4)
        0x38a0_0007,                                 // li r5, 7
        branch(CALLS_FLOAT + 20, READS_FLOAT, true), // bl
        0x3821_0060,                                 // addi r1, r1, 0x60
        0x8181_fff8,                                 // lwz r12, -8(r1)
        0x7d88_03a6,                                 // mtlr r12
        BLR,
    ];
    let rows = [
        (METHOD, method.len() as u32),
        (CALLS_FLOAT, calls_float.len() as u32),
    ];
    image(
        name,
        &rows,
        &TABLE_ROWS,
        &[
            (save, helper_save),
            (restore, helper_restore),
            (METHOD, method),
            (VIRTUAL_TAIL, virtual_tail),
            (SWITCH, switch),
            (READS_THIS, vec![0x8163_0000, 0x9163_0008, BLR]), // lwz, stw r11, 8(r3)
            // `void f(int *p, float x, int n)`: `x` uses up r4.
            (READS_FLOAT, vec![0x90a3_0000, 0xd023_0004, BLR]),
            (CALLS_FLOAT, calls_float),
        ],
    )
}

struct Callees(Image, CallerIndex);

impl CalleeSource for Callees {
    fn argument_reads(&self, address: u64, convention: CallConvention) -> Option<u32> {
        let mask = resolve_reads(address, |entry| analyze(&self.0, entry, convention))?;
        let unread = self.1.unread_arguments(address, mask as u8);
        Some(mask & !0x00ff_0000 | u32::from(unread))
    }

    fn float_argument_reads(&self, address: u64, convention: CallConvention) -> Option<u8> {
        resolve_reads(address, |entry| analyze(&self.0, entry, convention))
            .map(|mask| (mask >> 16) as u8)
    }

    fn unread_result(&self, address: u64) -> Option<Arc<UnreadResult>> {
        self.1.unread_result(address).map(Arc::new)
    }
}

fn printed(callees: &Callees, entry: u32) -> String {
    let limits = crate::analysis::Limits {
        max_instructions: 256,
        max_blocks: 64,
    };
    let graph = crate::analysis::analyze_function(&callees.0, u64::from(entry), limits).unwrap();
    crate::decompile::pipeline::run_with(
        &graph,
        &crate::decompile::pipeline::Context::current(),
        callees,
    )
    .decompilation
    .text()
}

#[test]
fn an_xbox_360_executable_is_opened_and_its_functions_are_found() {
    let image = sample("discovery");
    assert_eq!(image.info.architecture, crate::power::XENON_ARCHITECTURE);
    let found: Vec<u64> =
        crate::discovery::discover(&image, crate::discovery::DiscoveryLimits::default())
            .candidates
            .iter()
            .map(|candidate| candidate.address)
            .collect();
    // From the function table, from calls, and between them.
    for start in [
        METHOD,
        CALLS_FLOAT,
        READS_THIS,
        READS_FLOAT,
        VIRTUAL_TAIL,
        SWITCH,
    ] {
        assert!(found.contains(&u64::from(start)), "{start:x}: {found:x?}");
    }
    // The dead `blr` behind the tail call and the switch's cases are none.
    for other in [VIRTUAL_TAIL + 16, SWITCH + 11 * 4, SWITCH + 13 * 4] {
        assert!(!found.contains(&u64::from(other)), "{other:x}: {found:x?}");
    }
}

#[test]
fn xbox_360_functions_print_their_arguments_results_and_control_flow() {
    let image = sample("text");
    let index = CallerIndex::build(&image).expect("a caller index");
    let callees = Callees(image, index);
    // The save helper is no call, the restore helper returns, and `this`
    // moved back into r3 is the result.
    let text = printed(&callees, METHOD);
    assert!(
        text.contains("uint64_t sub_82010100(uint64_t ppc_r3, uint32_t ppc_r4) {"),
        "{text}"
    );
    assert!(text.contains("sub_82010200(ppc_r3)"), "{text}");
    assert!(text.contains("return ppc_r3;"), "{text}");
    assert!(!text.contains("sub_8201003c"), "{text}");
    // `return p->method();` through the object's table.
    let text = printed(&callees, VIRTUAL_TAIL);
    assert!(text.contains("/* tail call */"), "{text}");
    assert!(!text.contains("__jump_indirect"), "{text}");
    // A table of bytes added to the first case's address.
    let text = printed(&callees, SWITCH);
    assert!(text.contains("switch ("), "{text}");
    for value in ["return 5;", "return 6;", "return 7;", "return 0;"] {
        assert!(text.contains(value), "{text}");
    }
    // The float takes the second position, whose r4 is no argument.
    let text = printed(&callees, CALLS_FLOAT);
    let call = text
        .lines()
        .find(|line| line.contains("sub_82010210("))
        .unwrap_or_else(|| panic!("{text}"));
    let (first, rest) = call.split_once("/*double*/").expect(call);
    assert!(
        first.ends_with("(ppc_r3, ") && rest.contains(", 7)"),
        "{call}"
    );
}

#[test]
fn xbox_360_vector_instructions_are_named() {
    use crate::power::{Variant, decode};
    for (word, name, registers) in [
        (0x1209_38cf_u32, "lvx128", vec![112_u8]),
        (0x1540_5890, "vmulfp128", vec![10, 0, 11]),
        (0x1b00_073c, "vspltw128", vec![120, 0]),
        (0x1000_69eb, "vperm", vec![0, 0, 13, 7]),
    ] {
        let (decoded, _) = decode(Variant::Xenon, u64::from(TEXT), &word.to_be_bytes());
        let decoded = decoded.unwrap_or_else(|| panic!("{word:08x}"));
        assert_eq!(decoded.mnemonic, name);
        let vectors: Vec<u8> = decoded.ops[..usize::from(decoded.count)]
            .iter()
            .filter_map(|op| match op {
                crate::power::Op::V(register) => Some(*register),
                _ => None,
            })
            .collect();
        assert_eq!(vectors, registers, "{name}");
    }
}

/// Code the Xbox 360 SDK's compiler makes of the source beside it.
#[test]
fn xbox_360_vector_code_prints_as_the_sdks_intrinsics() {
    // XMVECTOR XMLoadFloat3(const XMFLOAT3 *p)
    const LOAD3: u32 = TEXT;
    // void f(XMFLOAT3 *p, XMVECTOR v) { XMStoreFloat3(p, v); }
    const STORE3: u32 = TEXT + 0x40;
    // int f(XMVECTOR a, XMVECTOR b) { return XMVector4EqualR(a, b); }
    const EQUAL: u32 = TEXT + 0x80;
    // XMVECTOR f(XMVECTOR a, int b, XMVECTOR c, float d, int e)
    // { sink(b, e, 0, 0, 0, 0, 0, 0); return __vaddfp(a, a); }
    const KEEPS: u32 = TEXT + 0xa0;
    const SINK: u32 = TEXT + 0x100;
    // int f(XMVECTOR a, XMVECTOR b) { return XMVector4Equal(a, b) ? 5 : 7; }
    const TEST: u32 = TEXT + 0x160;
    // float f(const XMVECTOR *p, const float *q): the unaligned load, a
    // slot of the frame and an element of it.
    const FRAME: u32 = TEXT + 0x120;
    let code = [
        (
            LOAD3,
            vec![
                0x3960_000c, // li r11, 12
                0x7da0_1c0e, // lvlx v13, 0, r3
                0x7c03_5c4e, // lvrx v0, r3, r11
                0x1000_012c, // vsldoi v0, v0, v0, 4
                0x102d_0484, // vor v1, v13, v0
                BLR,
            ],
        ),
        (
            STORE3,
            vec![
                0x1000_0a8c, // vspltw v0, v1, 0
                0x11a1_0a8c, // vspltw v13, v1, 1
                0x3960_0004, // li r11, 4
                0x1182_0a8c, // vspltw v12, v1, 2
                0x3940_0008, // li r10, 8
                0x7c00_198e, // stvewx v0, 0, r3
                0x7da3_598e, // stvewx v13, r3, r11
                0x7d83_518e, // stvewx v12, r3, r10
                BLR,
            ],
        ),
        // vcmpeqfp. v0, v1, v2; mfocrf r3, cr6; blr
        (EQUAL, vec![0x1001_14c6, 0x7c70_2026, BLR]),
        (
            KEEPS,
            vec![
                0x7d88_02a6,                       // mflr r12
                0x9181_fff8,                       // stw r12, -8(r1)
                0x3980_ffe0,                       // li r12, -32
                0x13e1_61cf,                       // stvx128 v127, r1, r12
                0x9421_ff90,                       // stwu r1, -112(r1)
                0x7ca4_2b78,                       // mr r4, r5
                0x17e1_0adc,                       // vor128 v127, v1, v1
                branch(KEEPS + 7 * 4, SINK, true), // bl sink
                0x143f_fc33,                       // vaddfp128 v1, v127, v127
                0x3821_0070,                       // addi r1, r1, 112
                0x8181_fff8,                       // lwz r12, -8(r1)
                0x7d88_03a6,                       // mtlr r12
                0x3800_ffe0,                       // li r0, -32
                0x13e1_00cf,                       // lvx128 v127, r1, r0
                BLR,
            ],
        ),
        (
            TEST,
            vec![
                0x1001_14c6, // vcmpeqfp. v0, v1, v2
                0x7d70_2026, // mfocrf r11, cr6
                0x556b_0631, // rlwinm. r11, r11, 0, 24, 24
                0x3860_0005, // li r3, 5
                0x4c82_0020, // bnelr
                0x3860_0007, // li r3, 7
                BLR,
            ],
        ),
        (SINK, vec![0x3d60_8200, 0x906b_2000, 0x908b_2004, BLR]),
        (
            FRAME,
            vec![
                0x3960_0010, // li r11, 16
                0x7da0_240e, // lvlx v13, 0, r4
                0x7c04_5c4e, // lvrx v0, r4, r11
                0x100d_0484, // vor v0, v13, v0
                0x1180_18c3, // lvx128 v12, 0, r3
                0x1000_600a, // vaddfp v0, v0, v12
                0x3941_fff0, // addi r10, r1, -16
                0x7c00_51ce, // stvx v0, 0, r10
                0xc021_fff4, // lfs f1, -12(r1)
                BLR,
            ],
        ),
    ];
    let rows: Vec<(u32, u32)> = code
        .iter()
        .map(|(start, words)| (*start, words.len() as u32))
        .collect();
    let image = image("vectors", &rows, &[], &code);
    let index = CallerIndex::build(&image).expect("a caller index");
    let callees = Callees(image, index);
    let shows = |entry: u32, wanted: &[&str]| {
        let text = printed(&callees, entry);
        assert!(!text.contains("__opaque"), "{text}");
        for part in wanted {
            assert!(text.contains(part), "{part}\n{text}");
        }
        text
    };
    shows(
        LOAD3,
        &[
            "uint128_t sub_82010000(uint64_t ppc_r3) {",
            "return XMLoadFloat3(ppc_r3);",
        ],
    );
    shows(
        STORE3,
        &[
            "void sub_82010040(uint64_t ppc_r3, uint128_t ppc_v1) {",
            "__stvewx(__vspltw(ppc_v1, 0), ppc_r3);",
            "__stvewx(__vspltw(ppc_v1, 1), ppc_r3 + 4);",
            "__stvewx(__vspltw(ppc_v1, 2), ppc_r3 + 8);",
        ],
    );
    let text = shows(
        EQUAL,
        &[
            "(uint128_t ppc_v1, uint128_t ppc_v2) {",
            "__vcmpeqfp(ppc_v1, ppc_v2)",
            "__all_lanes(",
            "__no_lanes(",
        ],
    );
    assert!(!text.contains("ppc_cr"), "{text}");
    let text = shows(
        TEST,
        &[
            "__all_lanes(__vcmpeqfp(ppc_v1, ppc_v2))",
            "return 5;",
            "return 7;",
        ],
    );
    assert!(!text.contains("<<") && !text.contains("0x80"), "{text}");
    // The save of v127 is not shown, and the vector is the result.
    let text = shows(
        KEEPS,
        &[
            "uint128_t sub_820100a0(",
            "return __vaddfp(ppc_v1, ppc_v1);",
        ],
    );
    assert!(
        !text.contains("ppc_v127 ") && !text.contains("ppc_v127;"),
        "{text}"
    );
    shows(
        FRAME,
        &["__vaddfp(*(uint128_t*)ppc_r4, __lvx(ppc_r3))", "return"],
    );
}

/// `__savevmx_N` and `__restvmx_N` are no calls.
#[test]
fn xbox_360_vector_save_helpers_are_not_shown() {
    let helper = |access: u32| -> Vec<u32> {
        // v126 and v127 at r11 + r12.
        vec![
            0x3960_ffe0,
            access | 30 << 21 | 0xc,
            0x3960_fff0,
            access | 31 << 21 | 0xc,
            BLR,
        ]
    };
    let (save, restore, user) = (TEXT, TEXT + 0x40, TEXT + 0x80);
    let code = [
        (save, helper(0x100b_61c3)),
        (restore, helper(0x100b_60c3)),
        (
            user,
            vec![
                0x7d88_02a6,                      // mflr r12
                0x9181_fff8,                      // stw r12, -8(r1)
                0x3981_fff0,                      // addi r12, r1, -16
                branch(user + 12, save, true),    // bl __savevmx_126
                0x9421_ff90,                      // stwu r1, -0x70(r1)
                0x3860_0005,                      // li r3, 5
                0x3821_0070,                      // addi r1, r1, 0x70
                0x3981_fff0,                      // addi r12, r1, -16
                branch(user + 32, restore, true), // bl __restvmx_126
                0x8181_fff8,                      // lwz r12, -8(r1)
                0x7d88_03a6,                      // mtlr r12
                BLR,
            ],
        ),
    ];
    let image = image("vector-saves", &[(user, 12)], &[], &code);
    let index = CallerIndex::build(&image).expect("a caller index");
    let text = printed(&Callees(image, index), user);
    // The function's own name alone.
    assert_eq!(text.matches("sub_").count(), 1, "{text}");
    assert!(text.contains("return 5;"), "{text}");
}

/// Arguments a function takes without reading them, and values the compiler
/// keeps in registers a callee does not touch.
#[test]
fn xbox_360_arguments_are_known_from_outside_the_function_too() {
    const CONSTANT: u32 = TEXT; // virtual int f() { return 5; }
    const IGNORES: u32 = TEXT + 0x10; // int f(int a, int unused)
    const CALLS: u32 = TEXT + 0x20;
    const LEAF: u32 = TEXT + 0x60; // touches r3 and r11 alone
    const KEEPS: u32 = TEXT + 0x70;
    const STACK_CHECK: u32 = TEXT + 0xb0;
    const LARGE_FRAME: u32 = TEXT + 0xe0;
    let code = [
        (CONSTANT, vec![0x3860_0005, BLR]),
        (IGNORES, vec![0x3863_0001, BLR]), // addi r3, r3, 1
        (
            CALLS,
            vec![
                0x7d88_02a6,                       // mflr r12
                0x9181_fff8,                       // stw r12, -8(r1)
                0x9421_ffa0,                       // stwu r1, -0x60(r1)
                0x3880_0007,                       // li r4, 7
                branch(CALLS + 16, IGNORES, true), // bl
                0x3880_0009,                       // li r4, 9
                branch(CALLS + 24, IGNORES, true), // bl
                0x3821_0060,                       // addi r1, r1, 0x60
                0x8181_fff8,                       // lwz r12, -8(r1)
                0x7d88_03a6,                       // mtlr r12
                BLR,
            ],
        ),
        (LEAF, vec![0x8163_0000, 0x7d63_5b78, BLR]), // lwz r11, 0(r3); mr r3, r11
        (
            KEEPS,
            vec![
                0x7d88_02a6,                    // mflr r12
                0x9181_fff8,                    // stw r12, -8(r1)
                0x9421_ffa0,                    // stwu r1, -0x60(r1)
                branch(KEEPS + 12, LEAF, true), // bl
                0x7c63_2214,                    // add r3, r3, r4
                0x3821_0060,                    // addi r1, r1, 0x60
                0x8181_fff8,                    // lwz r12, -8(r1)
                0x7d88_03a6,                    // mtlr r12
                BLR,
            ],
        ),
        (
            STACK_CHECK,
            vec![
                0x7d6c_00d0, // neg r11, r12
                0x380b_0fff, // addi r0, r11, 0xfff
                0x7c00_6671, // srawi. r0, r0, 12
                0x4c81_0020, // blelr
                0x7c2b_0b78, // mr r11, r1
                0x7c09_03a6, // mtctr r0
                0x840b_f000, // lwzu r0, -0x1000(r11)
                0x4200_fffc, // bdnz
                BLR,
            ],
        ),
        (
            LARGE_FRAME,
            vec![
                0x3d80_fffe,                                // lis r12, -2
                branch(LARGE_FRAME + 4, STACK_CHECK, true), // bl
                0x7c21_616e,                                // stwux r1, r1, r12
                0x8063_0004,                                // lwz r3, 4(r3)
                0x8021_0000,                                // lwz r1, 0(r1)
                BLR,
            ],
        ),
    ];
    let rows: Vec<(u32, u32)> = code
        .iter()
        .map(|(start, words)| (*start, words.len() as u32))
        .collect();
    let image = image("arguments", &rows, &CONSTANT.to_be_bytes(), &code);
    let index = CallerIndex::build(&image).expect("a caller index");
    let callees = Callees(image, index);
    for (entry, header) in [
        (CONSTANT, "sub_82010000(uint64_t ppc_r3) {"),
        (IGNORES, "sub_82010010(uint64_t ppc_r3, uint64_t ppc_r4) {"),
        (KEEPS, "sub_82010070(uint64_t ppc_r3, uint64_t ppc_r4) {"),
        (LARGE_FRAME, "sub_820100e0(uint64_t ppc_r3) {"),
    ] {
        let text = printed(&callees, entry);
        assert!(text.contains(header), "{header}\n{text}");
        // Only what is inferred is said to be.
        assert_eq!(
            text.contains("not read here"),
            matches!(entry, CONSTANT | IGNORES),
            "{text}"
        );
        assert!(
            !text.contains("unknown_") && !text.contains("sub_820100b0"),
            "{text}"
        );
    }
    let text = printed(&callees, CALLS);
    assert!(text.contains(", 7)") && text.contains(", 9)"), "{text}");
}
