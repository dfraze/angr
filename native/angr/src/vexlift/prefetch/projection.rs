//! Compose CFGFast's AMD64 block metadata from this thread's VEX state.
//!
//! The strict scan requests VexRegUpdLdAllregsAtEachInsn. For straight-line
//! operations this makes the per-instruction IMarks, temporaries and statement
//! offsets additive for ordinary guest registers. VEX retains condition-code
//! registers and byte-sized gets across instructions. Measure overwritten
//! flags separately. Keep repeated byte accesses out of blocks that expose
//! statement indices.
//!
//! This is a scan-only projection. Full IRSBs, post-pass lifts, unresolved
//! indirect branches and unrecognized encodings still go through VEX.

use std::sync::LazyLock;

use iced_x86::{Code, Decoder, DecoderOptions, Instruction, OpKind, Register};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::vexlift::{
    ConstVal, DataRef, Exit, IJK_BORING, IJK_CALL, IJK_RET, IJK_SIGTRAP, LiftSummary, NextExpr,
};

/// One full lift and the statement index of the second IMark, if any.
pub(super) struct Probe {
    pub summary: LiftSummary,
    pub second: Option<i32>,
}

type Lift<'a> = dyn FnMut(u64, &[u8]) -> Option<Probe> + 'a;

// Restrict the table size even on an adversarial stream of new instruction forms.
const MAX_LAYOUTS: usize = 8192;
const MAX_SLOTS: usize = 16384;

#[derive(Clone, Copy, Default)]
struct Counts {
    /// Number of statements up to, but excluding, the next IMark.
    regular: i32,
    /// VEX flattens the entire block when specializing a CC helper.
    flat: i32,
    temps: u32,
}

impl Counts {
    fn statements(self, flat: bool) -> i32 {
        if flat { self.flat } else { self.regular }
    }
    fn append(&mut self, other: Self) {
        self.regular += other.regular;
        self.flat += other.flat;
        self.temps += other.temps;
    }
}

#[derive(Copy, Clone)]
struct Access {
    size: i32,
    kind: u32,
    regular: i32,
    flat: i32,
}
#[derive(Copy, Clone)]
struct Layout {
    counts: Counts,
    // Change to earlier statement counts when a later instruction
    // replaces all the flags set by this instruction.
    overwritten: i32,
    rip: Option<Access>,
}
#[derive(Copy, Clone)]
struct Branch {
    stmt: i32,
    flat: bool,
    inverted: bool,
}

type ProjectBlock =
    fn(&mut Projection, u64, &[u8], &[(u64, Vec<u8>)], &mut Lift<'_>) -> Option<LiftSummary>;

pub(super) struct Projection {
    pub(super) patterns: super::outlines::Patterns,
    pub(super) position_independent: bool,
    project_block: ProjectBlock,
    layouts: FxHashMap<u64, Option<Layout>>,
    branches: FxHashMap<(u64, u64), Option<Branch>>,
    slots: FxHashMap<(Code, u64), Option<LiftSummary>>,
    ret: Option<u32>,
    // None until this worker has probed the non-stack register pair.
    compared: Option<Option<Access>>,
}

impl Default for Projection {
    fn default() -> Self {
        Self {
            project_block: Self::select_kernel(),
            patterns: Default::default(),
            position_independent: false,
            layouts: FxHashMap::default(),
            branches: FxHashMap::default(),
            slots: FxHashMap::default(),
            ret: None,
            compared: None,
        }
    }
}

// The opcode determines the instruction family and the register
// transfer rules. Classify it once for all workers. Immediate values,
// aliases, addressing, and flag dependencies still come from the decoder.
#[derive(Clone, Copy)]
struct Effects(u16);

impl Effects {
    const SIMPLE: u16 = 1 << 0;
    const STRAIGHT: u16 = 1 << 1;
    const RIP_STORE: u16 = 1 << 2;
    const RIP_LOAD: u16 = 1 << 3;
    const OVERWRITES: u16 = 1 << 4;
    const COPY32: u16 = 1 << 5;
    const COMPARE: u16 = 1 << 6;
    const ZERO_IF_SAME: u16 = 1 << 7;
    const MAY_SET_CONSTANT: u16 = 1 << 8;
    const CONSTANT_IF_SAME: u16 = 1 << 9;
    const FLAGS: u16 = 1 << 10;
    const SHIFT: u16 = 1 << 11;
    // The high nibble describes accepted prefix bytes.
    const VECTOR: u16 = 1 << 12;
    const VECTOR_66: u16 = 2 << 12;
    const VECTOR_F2: u16 = 3 << 12;
    const VECTOR_F3: u16 = 4 << 12;
    const SCALAR_16: u16 = 5 << 12;
    const PREFIX: u16 = 0xf << 12;

    #[inline(always)]
    fn writes_flags(self, i: &Instruction) -> bool {
        self.has(Self::FLAGS) || self.has(Self::SHIFT) && i.rflags_modified() != 0
    }

    #[inline(always)]
    fn has(self, flag: u16) -> bool {
        self.0 & flag != 0
    }

    fn of(op: Code) -> Self {
        use Code::*;
        let mut bits = 0;
        if simple(op) {
            bits |= Self::SIMPLE;
        }
        if straight_line(op) {
            bits |= Self::STRAIGHT;
        }
        if matches!(op, Mov_rm64_r64 | Mov_rm32_r32 | Mov_rm16_r16 | Mov_rm8_r8) {
            bits |= Self::RIP_STORE;
        }
        if matches!(
            op,
            Mov_r64_rm64
                | Mov_r32_rm32
                | Movzx_r32_rm8
                | Movzx_r32_rm16
                | Movsxd_r64_rm32
                | Mov_r8_rm8
        ) {
            bits |= Self::RIP_LOAD;
        }
        if matches!(
            op,
            Mov_r64_rm64
                | Mov_r32_rm32
                | Lea_r64_m
                | Lea_r32_m
                | Pop_r64
                | Mov_r32_imm32
                | Mov_rm64_imm32
                | Mov_rm32_imm32
                | Mov_rm64_r64
                | Mov_rm32_r32
                | Movsxd_r64_rm32
                | Movzx_r32_rm8
                | Movzx_r32_rm16
        ) {
            bits |= Self::OVERWRITES;
        }
        if matches!(op, Mov_r32_rm32 | Mov_rm32_r32) {
            bits |= Self::COPY32;
        }
        if matches!(
            op,
            Cmp_rm64_r64
                | Cmp_r64_rm64
                | Cmp_rm32_r32
                | Cmp_r32_rm32
                | Cmp_rm8_r8
                | Cmp_r8_rm8
                | Cmp_rm16_r16
        ) {
            bits |= Self::COMPARE;
        }
        if matches!(
            op,
            Xor_r32_rm32
                | Xor_r64_rm64
                | Xor_rm32_r32
                | Xor_rm64_r64
                | Sub_rm32_r32
                | Sub_rm64_r64
                | Sub_r64_rm64
                | Sub_r32_rm32
        ) {
            bits |= Self::ZERO_IF_SAME;
        }
        if matches!(
            op,
            Mov_r64_imm64
                | And_r64_rm64
                | And_r32_rm32
                | And_rm64_r64
                | And_rm32_r32
                | Or_r64_rm64
                | Or_r32_rm32
                | Or_rm64_r64
                | Or_rm32_r32
                | And_rm32_imm32
                | Or_rm32_imm32
                | And_rm64_imm32
                | Or_rm64_imm32
                | Sub_rm32_r32
                | Sub_rm64_r64
                | And_rm32_imm8
                | Or_rm32_imm8
                | And_rm64_imm8
                | Or_rm64_imm8
                | Mov_r32_imm32
                | Mov_rm64_imm32
                | Mov_rm32_imm32
                | Mov_r8_imm8
                | Mov_rm8_imm8
                | Mov_rm16_imm16
        ) {
            bits |= Self::MAY_SET_CONSTANT;
        }
        if matches!(
            op,
            Xor_r32_rm32
                | Xor_r64_rm64
                | Xor_rm32_r32
                | Xor_rm64_r64
                | Xor_r8_rm8
                | Sub_r64_rm64
                | Sub_r32_rm32
        ) {
            bits |= Self::CONSTANT_IF_SAME;
        }
        // For these instruction families only variable shift counts
        // can change *whether* flags are written. Register aliases can
        // change which flags are written, which is immaterial here.
        if bits & (Self::SIMPLE | Self::STRAIGHT) != 0 {
            if matches!(
                op,
                Shl_rm32_imm8
                    | Shl_rm64_imm8
                    | Shr_rm32_imm8
                    | Shr_rm64_imm8
                    | Sar_rm32_imm8
                    | Sar_rm64_imm8
            ) {
                bits |= Self::SHIFT;
            } else {
                let mut example = Instruction::default();
                example.set_code(op);
                if example.rflags_modified() != 0 {
                    bits |= Self::FLAGS;
                }
            }
        }
        bits |= match op {
            Xorps_xmm_xmmm128 | Movups_xmm_xmmm128 | Movups_xmmm128_xmm | Movaps_xmm_xmmm128
            | Movaps_xmmm128_xmm => Self::VECTOR,
            Pxor_xmm_xmmm128 | Movdqa_xmm_xmmm128 | Movdqa_xmmm128_xmm | Movapd_xmm_xmmm128
            | Movapd_xmmm128_xmm | Movupd_xmm_xmmm128 | Movupd_xmmm128_xmm | Xorpd_xmm_xmmm128 => {
                Self::VECTOR_66
            }
            Movsd_xmm_xmmm64 | Movsd_xmmm64_xmm => Self::VECTOR_F2,
            Movdqu_xmm_xmmm128 | Movdqu_xmmm128_xmm | Movss_xmm_xmmm32 | Movss_xmmm32_xmm => {
                Self::VECTOR_F3
            }
            Mov_rm16_r16 | Mov_rm16_imm16 | Cmp_rm16_imm8 | Cmp_rm16_r16 | Cmp_r16_rm16 => {
                Self::SCALAR_16
            }
            _ => 0,
        };
        Self(bits)
    }
}

static EFFECTS: LazyLock<Box<[Effects]>> =
    LazyLock::new(|| Code::values().map(Effects::of).collect());

fn reg(r: Register) -> u32 {
    if r.is_gpr() {
        1u32 << r.full_register().number()
    } else {
        0
    }
}

// Each test of a partial register needs the corresponding full GPR.
// Derive this small read-only table from iced rather than duplicating
// its alias rules. An entry for a non-GPR is always zero.
static GPR_MASKS: LazyLock<[u32; 256]> = LazyLock::new(|| {
    let mut masks = [0; 256];
    for r in Register::values() {
        masks[r as usize] = reg(r);
    }
    masks
});

#[derive(Clone, Copy)]
struct Operands {
    a: u32,
    b: u32,
    base: u32,
    index: u32,
}

impl Operands {
    fn of(i: &Instruction) -> Self {
        let masks = &*GPR_MASKS;
        Self {
            a: masks[i.op0_register() as usize],
            b: masks[i.op1_register() as usize],
            base: masks[i.memory_base() as usize],
            index: masks[i.memory_index() as usize],
        }
    }
}

// VEX emits different temporaries for zero and nonzero displacements,
// scaled addressing, full-width and partial aliases, and zeroing idioms.
// The exact displacement, target and register numbers come from the live
// instruction, never from the layout.
#[inline(always)]
fn shape(i: &Instruction, operands: Operands) -> u64 {
    let mut key = i.code() as u64;
    let Operands { a, b, base, index } = operands;
    for bit in [
        i.op0_kind() == OpKind::Memory,
        i.op1_kind() == OpKind::Memory,
        i.memory_base() == Register::RIP,
        index != 0,
        base & index != 0,
        i.memory_base() == Register::None,
    ] {
        key = (key << 1) | u64::from(bit);
    }
    // List the low 16 flags least-significant first so the byte mask
    // packs them directly into the layout key in one operation.
    let flags = [
        b & index != 0,
        a & index != 0,
        b & base != 0,
        a & base != 0,
        i.immediate32() == 1,
        i.immediate32() == u32::MAX,
        i.immediate32() == 0,
        i.immediate8() == u8::MAX,
        i.op1_register() == Register::RSP,
        i.op0_register() == Register::RSP,
        i.op0_register() == i.op1_register(),
        i.memory_index_scale() == 4,
        i.memory_index_scale() == 2,
        i.memory_index_scale() == 1,
        i.memory_displ_size() == 0,
        i.memory_displacement64() == 0,
    ];
    (key << 16) | u64::from(crate::cfg::simd::equal_mask(&flags.map(u8::from), 1))
}

fn next_tmp(s: &LiftSummary) -> Option<u32> {
    match s.next {
        NextExpr::Tmp(t) => Some(t),
        _ => None,
    }
}

/// A RIP-relative LEA into RCX can feed the synthetic TEST RCX,RCX.
/// VEX then records the same address on both instructions. Count only
/// the original instruction, independent of which register was probed first.
fn probe_reference(refs: &[DataRef], ip: u64, slot: u64) -> Option<(i32, u32, i32)> {
    let mut matches = refs
        .iter()
        .filter(|r| r.ins_addr == ip && r.data_addr == slot);
    let r = matches.next()?;
    matches
        .next()
        .is_none()
        .then_some((r.data_size, r.data_type, r.stmt_idx))
}

/// Probe with a return to count the unoptimized temporary numbers, then
/// with TEST/JZ to determine offsets in a flattened IRSB. The latter only
/// contributes before the final flags producer.
fn measure(lift: &mut Lift<'_>, i: &Instruction, bytes: &[u8], ret: u32) -> Option<Layout> {
    let mut window = [0u8; 20];
    let n = bytes.len();
    window[..n].copy_from_slice(bytes);
    window[n] = 0xc3;
    let one = lift(i.ip(), &window[..n + 1])?;
    if one.summary.instructions != 2 || one.summary.jumpkind != IJK_RET {
        return None;
    }
    let regular = one.second?;
    let temps = next_tmp(&one.summary)?.checked_sub(ret)?;
    let flat = {
        window[n..n + 5].copy_from_slice(&[0x48, 0x85, 0xc9, 0x74, 0x12]);
        let expanded = lift(i.ip(), &window[..n + 5])?;
        if expanded.summary.instructions != 3 || expanded.summary.exits.len() != 1 {
            return None;
        }
        expanded
    };
    let overwritten = if i.rflags_modified() != 0 {
        if i.memory_base() == Register::RIP {
            return None;
        }
        window[n..n + 4].copy_from_slice(&[0x48, 0x85, 0xc9, 0xc3]);
        let pair = lift(i.ip(), &window[..n + 4])?;
        if pair.summary.instructions != 3 {
            return None;
        }
        pair.second? - regular
    } else {
        0
    };
    let access = if i.memory_base() == Register::RIP {
        let slot = i.ip_rel_memory_address();
        let (size, kind, normal) = probe_reference(&one.summary.data_refs, i.ip(), slot)?;
        let (x, y, expanded) = probe_reference(&flat.summary.data_refs, i.ip(), slot)?;
        if (x, y) != (size, kind) {
            return None;
        }
        Some(Access {
            size,
            kind,
            regular: normal,
            flat: expanded,
        })
    } else {
        None
    };
    let counts = Counts {
        regular,
        flat: flat.second?,
        temps,
    };
    Some(Layout {
        counts,
        overwritten,
        rip: access,
    })
}

/// A nontrivial MOV before the branch distinguishes the two VEX layouts.
/// It has no flag effects. Take exit polarity from the actual VEX exit.
fn measure_branch(
    lift: &mut Lift<'_>,
    bytes: &[u8],
    i: &Instruction,
    marker: Counts,
) -> Option<Branch> {
    if marker.regular == marker.flat {
        return None;
    }
    let mut window = [0u8; 32];
    window[..2].copy_from_slice(&[0x8b, 0xf0]);
    window[2..bytes.len() + 2].copy_from_slice(bytes);
    let pc = i.next_ip().checked_sub(bytes.len() as u64 + 2)?;
    let probe = lift(pc, &window[..bytes.len() + 2])?;
    let offset = probe.second?;
    if offset != marker.regular && offset != marker.flat {
        return None;
    }
    let [exit] = probe.summary.exits.as_slice() else {
        return None;
    };
    if exit.jumpkind != IJK_BORING || exit.ins_addr != i.ip() {
        return None;
    }
    let inverted = exit.dst == i.next_ip();
    let (taken, other) = if inverted {
        (i.next_ip(), i.near_branch_target())
    } else {
        (i.near_branch_target(), i.next_ip())
    };
    if exit.dst != taken || probe.summary.next != NextExpr::Const(other) {
        return None;
    }
    Some(Branch {
        stmt: exit.stmt_idx - offset,
        flat: offset == marker.flat,
        inverted,
    })
}

/// The whitelist has no implicit memory accesses other than stack
/// operations, no user-defined exits and no x87 instructions. Keep flag
/// consumers and shifts out, including instructions with implicit counts.
fn simple(code: Code) -> bool {
    use Code::*;
    matches!(
        code,
        Mov_r64_rm64
            | Mov_rm64_r64
            | Mov_r32_rm32
            | Mov_rm32_r32
            | Mov_rm64_imm32
            | Mov_r32_imm32
            | Mov_rm32_imm32
            | Mov_rm16_r16
            | Mov_rm8_r8
            | Mov_rm8_imm8
            | Mov_rm16_imm16
            | Mov_r8_rm8
            | Mov_r8_imm8
            | Movzx_r32_rm8
            | Movzx_r32_rm16
            | Movsxd_r64_rm32
            | Lea_r64_m
            | Lea_r32_m
            | Nopd
            | Pop_r64
            | Push_r64
            | Test_rm64_r64
            | Test_rm32_r32
            | Test_rm8_r8
            | Xor_r32_rm32
            | Xor_r64_rm64
            | Xor_rm32_r32
            | Xor_rm64_r64
            | Add_rm64_imm8
            | Add_rm64_imm32
            | Add_rm32_imm8
            | Sub_rm64_imm8
            | Sub_rm64_imm32
            | Cmp_r64_rm64
            | Cmp_r32_rm32
            | Cmp_rm64_r64
            | Cmp_rm32_r32
            | Cmp_rm64_imm8
            | Cmp_rm32_imm8
            | Cmp_rm32_imm32
            | Cmp_rm8_imm8
            | Test_rm8_imm8
            | Sub_r64_rm64
            | Sub_rm32_imm8
            | Inc_rm32
            | Cmp_rm8_r8
            | Sub_r32_rm32
            | Xor_r8_rm8
            | Neg_rm64
            | Add_r64_rm64
            | Add_r32_rm32
            | Inc_rm64
            | Cmp_rm16_imm8
            | Dec_rm32
            | Cmp_rm16_r16
            | Cmp_r16_rm16
            | Cmp_AL_imm8
            | Cmp_EAX_imm32
            | Cmp_RAX_imm32
            | Test_AL_imm8
            | Test_EAX_imm32
            | Test_RAX_imm32
            | Xorps_xmm_xmmm128
            | Movups_xmm_xmmm128
            | Movups_xmmm128_xmm
            | Or_rm32_imm8
            | And_rm32_imm8
            | And_rm64_imm8
            | Or_rm64_imm8
            | Mov_r64_imm64
            | Test_rm32_imm32
            | Test_rm64_imm32
            | Cmp_r8_rm8
            | Cmp_rm64_imm32
            | And_rm32_imm32
            | And_rm64_imm32
            | Or_rm64_imm32
            | Or_rm32_imm32
            | Add_rm32_imm32
            | Sub_rm32_imm32
            | Add_rm32_r32
            | Add_rm64_r64
            | Sub_rm64_r64
            | Sub_rm32_r32
            | Movdqa_xmm_xmmm128
            | Movdqu_xmm_xmmm128
            | Movdqa_xmmm128_xmm
            | Movdqu_xmmm128_xmm
            | Movaps_xmm_xmmm128
            | Movaps_xmmm128_xmm
            | Pxor_xmm_xmmm128
            | Neg_rm32
            | Movsd_xmm_xmmm64
            | Movsd_xmmm64_xmm
            | Movss_xmm_xmmm32
            | Movss_xmmm32_xmm
            | Movapd_xmm_xmmm128
            | Movapd_xmmm128_xmm
            | Movupd_xmm_xmmm128
            | Movupd_xmmm128_xmm
            | Xorpd_xmm_xmmm128
            | And_r64_rm64
            | And_r32_rm32
            | And_rm64_r64
            | And_rm32_r32
            | Or_r64_rm64
            | Or_r32_rm32
            | Or_rm64_r64
            | Or_rm32_r32
    )
}

/// These instructions can read flags or preserve a subset of them.
/// Their VEX temporary counts are additive for registers and dynamic
/// loads, but statement offsets can depend on earlier instructions. Use these forms
/// only in blocks without side exits or data-reference statements.
fn straight_line(code: Code) -> bool {
    use Code::*;
    matches!(
        code,
        Cmovo_r32_rm32
            | Cmovo_r64_rm64
            | Cmovno_r32_rm32
            | Cmovno_r64_rm64
            | Cmovb_r32_rm32
            | Cmovb_r64_rm64
            | Cmovae_r32_rm32
            | Cmovae_r64_rm64
            | Cmove_r32_rm32
            | Cmove_r64_rm64
            | Cmovne_r32_rm32
            | Cmovne_r64_rm64
            | Cmovbe_r32_rm32
            | Cmovbe_r64_rm64
            | Cmova_r32_rm32
            | Cmova_r64_rm64
            | Cmovs_r32_rm32
            | Cmovs_r64_rm64
            | Cmovns_r32_rm32
            | Cmovns_r64_rm64
            | Cmovp_r32_rm32
            | Cmovp_r64_rm64
            | Cmovnp_r32_rm32
            | Cmovnp_r64_rm64
            | Cmovl_r32_rm32
            | Cmovl_r64_rm64
            | Cmovge_r32_rm32
            | Cmovge_r64_rm64
            | Cmovle_r32_rm32
            | Cmovle_r64_rm64
            | Cmovg_r32_rm32
            | Cmovg_r64_rm64
            | Seto_rm8
            | Setno_rm8
            | Setb_rm8
            | Setae_rm8
            | Sete_rm8
            | Setne_rm8
            | Setbe_rm8
            | Seta_rm8
            | Sets_rm8
            | Setns_rm8
            | Setp_rm8
            | Setnp_rm8
            | Setl_rm8
            | Setge_rm8
            | Setle_rm8
            | Setg_rm8
            | Adc_r64_rm64
            | Adc_rm64_r64
            | Adc_r32_rm32
            | Adc_rm32_r32
            | Adc_rm32_imm8
            | Adc_rm64_imm8
            | Sbb_r64_rm64
            | Sbb_rm64_r64
            | Sbb_r32_rm32
            | Sbb_rm32_r32
            | Sbb_rm32_imm8
            | Sbb_rm64_imm8
            | Shl_rm32_imm8
            | Shl_rm32_1
            | Shl_rm64_imm8
            | Shl_rm64_1
            | Shr_rm32_imm8
            | Shr_rm32_1
            | Shr_rm64_imm8
            | Shr_rm64_1
            | Sar_rm32_imm8
            | Sar_rm32_1
            | Sar_rm64_imm8
            | Sar_rm64_1
    )
}

#[inline(always)]
fn canonical(i: &Instruction, bytes: &[u8], rules: Effects) -> bool {
    // These vector encodings have no flag or integer register side
    // effects. Leave unrecognized prefixes and RIP-relative memory to VEX.
    use Code::*;
    let prefix = rules.0 & Effects::PREFIX;
    let vector = match prefix {
        Effects::VECTOR => Some(bytes),
        Effects::VECTOR_66 => bytes.strip_prefix(&[0x66]),
        Effects::VECTOR_F2 => bytes.strip_prefix(&[0xf2]),
        Effects::VECTOR_F3 => bytes.strip_prefix(&[0xf3]),
        _ => None,
    };
    if let Some(raw) = vector {
        let raw = match raw {
            [0x40 | 0x41 | 0x44 | 0x45, rest @ ..] => rest,
            _ => raw,
        };
        return raw.first() == Some(&0x0f) && i.memory_base() != Register::RIP;
    }
    if matches!(i.code(), Mov_r64_imm64)
        && (1u64 << 32..=i64::MAX as u64).contains(&i.immediate64())
    {
        return false;
    }
    let mut p = bytes;
    if let Some(tail) = p.strip_prefix(&[0x66]) {
        if prefix != Effects::SCALAR_16 {
            return false;
        }
        p = tail;
    }
    if let Some(&rex @ 0x40..=0x4f) = p.first() {
        // iced ignores REX.X on register operands, whereas VEX can reject
        // that encoding. Never reuse the layout of a regular instruction
        // for an unused index extension, even after an operand-size prefix.
        if rex & 2 != 0 && i.memory_index() == Register::None {
            return false;
        }
        p = &p[1..];
    }
    !matches!(p.first(),None|Some(0x40..=0x4f|0x64..=0x67|0x2e|0x36|0x3e|0x26|0xf0|0xf2|0xf3))
}

#[derive(Default)]
struct Registers {
    partial: u32,
    // Prior byte-sized GETs can be reused, changing later statement offsets.
    straight_only: bool,
    constants: u32,
    zero: u32,
}

impl Registers {
    // No computed addresses: let VEX propagate any constant that might
    // feed a second operation, including the result of a RIP-relative load.
    #[inline(always)]
    fn accept(
        &mut self,
        i: &Instruction,
        operands: Operands,
        effects: &Effects,
        readonly: &[(u64, Vec<u8>)],
    ) -> bool {
        use Code::*;
        let op = i.code();
        let a = i.op0_register();
        let b = i.op1_register();
        if [a, b]
            .iter()
            .any(|r| matches!(r, Register::AH | Register::BH | Register::CH | Register::DH))
        {
            return false;
        }
        let output = operands.a;
        let byte = if a.is_gpr8() { output } else { 0 } | if b.is_gpr8() { operands.b } else { 0 };
        self.straight_only |= byte & self.partial != 0;
        self.partial |= byte;
        let mem = i.op0_kind() == OpKind::Memory || i.op1_kind() == OpKind::Memory;
        let rip = i.memory_base() == Register::RIP;
        if mem && !i.memory_base().is_gpr64() && !rip {
            // A scaled index without a base is still a dynamic LEA.
            // Its displacement is a sign-extended i32, outside the
            // eligible image. Never accept absolute or truncated forms.
            if op != Lea_r64_m
                || i.memory_base() != Register::None
                || !i.memory_index().is_gpr64()
                || operands.index & self.constants != 0
            {
                return false;
            }
        }
        let address_constants = (operands.index | operands.base) & self.constants;
        let const_base = address_constants != 0;
        if const_base && (op != Lea_r32_m || address_constants & !self.zero != 0) {
            return false;
        }
        let store = mem && effects.has(Effects::RIP_STORE);
        if rip {
            let slot = i.ip_rel_memory_address();
            if slot == i.next_ip() {
                return false;
            }
            if op != Lea_r64_m && !store {
                if !effects.has(Effects::RIP_LOAD) {
                    return false;
                }
                if readonly
                    .iter()
                    .any(|(base, b)| slot.wrapping_sub(*base) < b.len() as u64)
                {
                    return false;
                }
            }
        }
        let writes = effects.has(Effects::OVERWRITES);
        let a_known = self.constants & output != 0;
        let b_known = self.constants & operands.b != 0;
        let copy = effects.has(Effects::COPY32) && !mem && b_known;
        if !writes && a_known || !store && !copy && b_known {
            // CMP only writes flags. A single operand zeroed by a full
            // XOR/SUB cannot supply a mapped address in this high image.
            // Two known operands could fold the branch. Other constants
            // (including a RIP-relative LEA) can add data references.
            if a_known == b_known
                || self.zero & (output | operands.b) == 0
                || !effects.has(Effects::COMPARE)
            {
                return false;
            }
        }
        // Only a full-register zeroing idiom can safely contribute a
        // constant to a 32-bit LEA: even a truncated sum may expose the
        // earlier, full-width value to the data reference collector.
        self.zero &= !output;
        if a == b && effects.has(Effects::ZERO_IF_SAME) {
            self.zero |= output;
        }
        if writes {
            self.constants &= !output;
        }
        // RIP-relative LEA produces a constant. Loads that VEX can fold
        // were excluded in the read-only-region check above.
        if const_base
            || copy
            || (rip && op == Lea_r64_m)
            || effects.has(Effects::MAY_SET_CONSTANT)
            || a == b && effects.has(Effects::CONSTANT_IF_SAME)
        {
            self.constants |= output;
        }
        self.constants & reg(Register::RSP) == 0
    }
}

impl Projection {
    /// A RIP-relative LEA followed by CMP r64, reg can reference the
    /// same constant twice. Prove the operand by decoding only the short
    /// intervening span on a failed constant check. Accept plain moves
    /// that do not touch the register and leave all other cases to VEX.
    #[cold]
    fn compared_lea(
        &mut self,
        lift: &mut Lift<'_>,
        addr: u64,
        bytes: &[u8],
        i: &Instruction,
        reference: &DataRef,
        constants: u32,
    ) -> Option<Access> {
        let source = i.op1_register();
        let mask = reg(source);
        if i.code() != Code::Cmp_r64_rm64
            || !source.is_gpr64()
            || source == Register::RSP
            || i.op0_register() == Register::RSP
            || constants & mask == 0
            || constants & reg(i.op0_register()) != 0
            || reference.data_addr <= u32::MAX as u64
            || reference.data_addr == i.next_ip()
        {
            return None;
        }
        let start = usize::try_from(reference.ins_addr.checked_sub(addr)?).ok()?;
        let end = bytes.len().checked_sub(i.len())?;
        let data = bytes.get(start..end)?;
        if data.len() > 32 {
            return None;
        }
        let mut decoder = Decoder::with_ip(64, data, reference.ins_addr, DecoderOptions::NONE);
        let lea = decoder.decode();
        if lea.code() != Code::Lea_r64_m
            || lea.op0_register() != source
            || lea.memory_base() != Register::RIP
            || lea.ip_rel_memory_address() != reference.data_addr
        {
            return None;
        }
        while decoder.can_decode() {
            let mov = decoder.decode();
            let operands = Operands::of(&mov);
            if !matches!(
                mov.code(),
                Code::Mov_r64_rm64 | Code::Mov_rm64_r64 | Code::Mov_r32_rm32 | Code::Mov_rm32_r32
            ) || (operands.a | operands.b | operands.base | operands.index) & mask != 0
            {
                return None;
            }
        }
        // Read both layouts from the worker's lifter. Each statement
        // offset is relative to the comparison's IMark.
        *self.compared.get_or_insert_with(|| {
            let pc = lea.ip();
            let mut window = [0u8; 32];
            let n = lea.len() + i.len();
            window[..lea.len()].copy_from_slice(&data[..lea.len()]);
            window[lea.len()..n].copy_from_slice(&bytes[end..]);
            let mut probe = |suffix: &[u8]| {
                window[n..n + suffix.len()].copy_from_slice(suffix);
                let result = lift(pc, &window[..n + suffix.len()])?;
                if result.summary.instructions != 3 {
                    return None;
                }
                let (size, kind, stmt) = probe_reference(
                    &result.summary.data_refs,
                    lea.next_ip(),
                    reference.data_addr,
                )?;
                Some((size, kind, stmt - result.second?))
            };
            let (size, kind, regular) = probe(&[0xc3])?;
            let (other, ty, flat) = probe(&[0x75, 0x12])?;
            (size == other && kind == ty).then_some(Access {
                size,
                kind,
                regular,
                flat,
            })
        })
    }

    fn ret(&mut self, lift: &mut Lift<'_>, addr: u64) -> Option<u32> {
        if let Some(ret) = self.ret {
            return Some(ret);
        }
        let ret = next_tmp(&lift(addr, &[0xc3])?.summary)?;
        self.ret = Some(ret);
        Some(ret)
    }

    fn layout(
        &mut self,
        lift: &mut Lift<'_>,
        i: &Instruction,
        bytes: &[u8],
        key: u64,
    ) -> Option<Layout> {
        if let Some(&l) = self.layouts.get(&key) {
            return l;
        }
        if self.layouts.len() >= MAX_LAYOUTS {
            return None;
        }
        let ret = self.ret(lift, i.ip())?;
        let l = measure(lift, i, bytes, ret);
        self.layouts.insert(key, l);
        l
    }

    fn branch(
        &mut self,
        lift: &mut Lift<'_>,
        i: &Instruction,
        bytes: &[u8],
        cc: u64,
    ) -> Option<Branch> {
        let key = (cc, shape(i, Operands::of(i)));
        if let Some(&b) = self.branches.get(&key) {
            return b;
        }
        if self.branches.len() >= MAX_LAYOUTS {
            return None;
        }
        let marker = [0x8b, 0xf0];
        let mov = Decoder::with_ip(64, &marker, i.ip(), DecoderOptions::NONE).decode();
        let width = self
            .layout(lift, &mov, &marker, shape(&mov, Operands::of(&mov)))?
            .counts;
        let b = measure_branch(lift, bytes, i, width);
        self.branches.insert(key, b);
        b
    }

    /// Share the result of folding the same slot on this worker. Always
    /// probe the actual image, so this also honors read-only region limits,
    /// relocated imports and all of VEX's checks on constant loads.
    fn slot(&mut self, lift: &mut Lift<'_>, i: &Instruction, bytes: &[u8]) -> Option<&LiftSummary> {
        let slot = i.ip_rel_memory_address();
        if slot == i.next_ip() {
            return None;
        }
        let key = (i.code(), slot);
        if self.slots.len() >= MAX_SLOTS && !self.slots.contains_key(&key) {
            return None;
        }
        self.slots
            .entry(key)
            .or_insert_with(|| {
                let s = lift(i.ip(), bytes)?.summary;
                let tmp = next_tmp(&s)?;
                if s.instructions != 1
                    || !s.exits.is_empty()
                    || s.data_refs.iter().filter(|r| r.data_addr == slot).count() != 1
                    || !s.const_vals.iter().any(|v| v.tmp == tmp as i32)
                {
                    return None;
                }
                Some(s)
            })
            .as_ref()
    }

    // Select once per worker. The three entry points compile the same
    // instruction loop with different CPU features. Keep shape, canonical
    // and register checks inline so they share those features.
    fn select_kernel() -> ProjectBlock {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl") {
                // SAFETY: both extensions and the necessary OS state are available.
                return |p, addr, bytes, ro, lift| unsafe {
                    p.project_avx512(addr, bytes, ro, lift)
                };
            }
            if is_x86_feature_detected!("avx2") {
                // SAFETY: the runtime check includes OS support for YMM state.
                return |p, addr, bytes, ro, lift| unsafe { p.project_avx2(addr, bytes, ro, lift) };
            }
        }
        Self::project
    }

    pub(super) fn lift(
        &mut self,
        addr: u64,
        bytes: &[u8],
        readonly: &[(u64, Vec<u8>)],
        lift: &mut Lift<'_>,
    ) -> Option<LiftSummary> {
        (self.project_block)(self, addr, bytes, readonly, lift)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512bw,avx512vl")]
    fn project_avx512(
        &mut self,
        addr: u64,
        bytes: &[u8],
        readonly: &[(u64, Vec<u8>)],
        lift: &mut Lift<'_>,
    ) -> Option<LiftSummary> {
        self.project(addr, bytes, readonly, lift)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn project_avx2(
        &mut self,
        addr: u64,
        bytes: &[u8],
        readonly: &[(u64, Vec<u8>)],
        lift: &mut Lift<'_>,
    ) -> Option<LiftSummary> {
        self.project(addr, bytes, readonly, lift)
    }

    #[inline(always)]
    fn project(
        &mut self,
        addr: u64,
        bytes: &[u8],
        readonly: &[(u64, Vec<u8>)],
        lift: &mut Lift<'_>,
    ) -> Option<LiftSummary> {
        use Code::*;
        let effects = &*EFFECTS;
        self.position_independent = true;
        let mut decoder = Decoder::with_ip(64, bytes, addr, DecoderOptions::NONE);
        let mut registers = Registers::default();
        let mut starts = SmallVec::new();
        let mut refs = SmallVec::<[DataRef; 2]>::new();
        let mut expanded = SmallVec::<[i32; 2]>::new();
        let mut counts = Counts::default();
        let mut pending_flags = None::<(i32, usize)>;
        let mut condition = None;
        let mut compared = false;
        // Long basic blocks and instruction-limit stops stay with the lifter.
        for _ in 0..48 {
            let start = decoder.position();
            let i = decoder.decode();
            let end = decoder.position();
            let raw = &bytes[start..end];
            let op = i.code();
            self.position_independent &= !i.is_ip_rel_memory_operand();
            let rules = &effects[op as usize];
            if !canonical(&i, raw, *rules) {
                return None;
            }
            starts.push(i.ip());
            let simple = rules.has(Effects::SIMPLE);
            let straight = !simple && rules.has(Effects::STRAIGHT);
            if simple || straight {
                if straight && i.op0_kind() == OpKind::Memory {
                    return None;
                }
                registers.straight_only |= straight;
                let operands = Operands::of(&i);
                let forwarded = if registers.accept(&i, operands, rules, readonly) {
                    None
                } else {
                    if compared || op != Code::Cmp_r64_rm64 {
                        return None;
                    }
                    let r = refs.last()?;
                    let access =
                        self.compared_lea(lift, addr, &bytes[..end], &i, r, registers.constants)?;
                    compared = true;
                    Some((r.data_addr, access))
                };
                if registers.straight_only && (!refs.is_empty() || i.memory_base() == Register::RIP)
                {
                    return None;
                }
                let key = shape(&i, operands);
                let layout = self.layout(lift, &i, raw, key)?;
                if rules.writes_flags(&i) {
                    // The second address reference was measured with the
                    // comparison as the final flag writer.
                    if compared && forwarded.is_none() {
                        return None;
                    }
                    // Replacing an earlier set of flags discards its dead PUTs.
                    // Rebase references that followed that instruction. INC/DEC
                    // retain carry and need a full lift in that case.
                    if let Some((delta, at)) = pending_flags {
                        if matches!(op, Inc_rm32 | Inc_rm64 | Dec_rm32) {
                            return None;
                        }
                        counts.regular += delta;
                        for r in &mut refs[at..] {
                            r.stmt_idx += delta;
                        }
                    }
                    condition = Some((start, key, layout.counts, end));
                    pending_flags = Some((layout.overwritten, refs.len()));
                }
                if let Some((data_addr, access)) =
                    forwarded.or_else(|| layout.rip.map(|v| (i.ip_rel_memory_address(), v)))
                {
                    refs.push(DataRef {
                        data_addr,
                        data_size: access.size,
                        data_type: access.kind,
                        stmt_idx: counts.regular + access.regular,
                        ins_addr: i.ip(),
                    });
                    expanded.push(counts.flat + access.flat);
                }
                counts.append(layout.counts);
                continue;
            }
            let mut exits = SmallVec::new();
            let mut vals = Vec::new();
            let next;
            let mut jk = IJK_BORING;

            if registers.straight_only
                && !matches!(
                    op,
                    Retnq | Call_rel32_64 | Jmp_rel32_64 | Jmp_rel8_64 | Int3
                )
            {
                return None;
            }
            match op {
                // VEX advances RIP for the one-byte breakpoint but
                // does not expose a constant *default exit* for a trap.
                Int3 if raw == [0xcc] => {
                    jk = IJK_SIGTRAP;
                    next = NextExpr::Const(i.next_ip());
                }
                Retnq if raw == [0xc3] => {
                    jk = IJK_RET;
                    next = NextExpr::Tmp(counts.temps + self.ret(lift, i.ip())?);
                }
                Call_rel32_64 | Jmp_rel32_64 | Jmp_rel8_64 => {
                    if i.near_branch_target() == i.next_ip()
                        || !matches!(raw.first(), Some(0xe8 | 0xe9 | 0xeb))
                    {
                        return None;
                    }
                    if op == Call_rel32_64 {
                        jk = IJK_CALL;
                    }
                    next = NextExpr::Const(i.near_branch_target());
                }
                Call_rm64 | Jmp_rm64
                    if i.memory_base() == Register::RIP
                        && (raw.len() == 6 || (raw.len() == 7 && raw[0] == 0x48)) =>
                {
                    let s = self.slot(lift, &i, raw)?;
                    let tmp = next_tmp(s)?;
                    jk = s.jumpkind;
                    next = NextExpr::Tmp(tmp + counts.temps);
                    let r = s
                        .data_refs
                        .iter()
                        .find(|r| r.data_addr == i.ip_rel_memory_address())?;
                    refs.push(DataRef {
                        ins_addr: i.ip(),
                        stmt_idx: counts.regular + r.stmt_idx,
                        ..*r
                    });
                    let cv = s.const_vals.iter().find(|cv| cv.tmp == tmp as i32)?;
                    vals.push(ConstVal {
                        tmp: cv.tmp + counts.temps as i32,
                        stmt_idx: cv.stmt_idx + counts.regular,
                        value: cv.value,
                    });
                }
                _ if i.is_jcc_short_or_near() => {
                    if i.near_branch_target() == i.next_ip() {
                        return None;
                    }
                    let (begin, key, producer, after) =
                        condition.unwrap_or((start, 0, Counts::default(), start));
                    let branch = if after == start {
                        self.branch(lift, &i, &bytes[begin..end], key)?
                    } else {
                        // Only the last writer contributes flags. Probe the
                        // writer and Jcc as a pair and account separately
                        // for intervening instructions. A reference in the
                        // moved span can have a different statement number.
                        // The CMP reference itself has a measured offset.
                        if refs.last().is_some_and(|r| {
                            r.ins_addr.wrapping_sub(addr) >= begin as u64 + u64::from(compared)
                        }) {
                            return None;
                        }
                        // Both instructions are at most 15 bytes.
                        let mut pair = [0u8; 30];
                        let n = after - begin;
                        pair[..n].copy_from_slice(&bytes[begin..after]);
                        pair[n..n + raw.len()].copy_from_slice(raw);
                        self.branch(lift, &i, &pair[..n + raw.len()], key)?
                    };
                    if branch.flat {
                        for (r, s) in refs.iter_mut().zip(expanded) {
                            r.stmt_idx = s;
                        }
                    }
                    let (taken, fall) = if branch.inverted {
                        (i.next_ip(), i.near_branch_target())
                    } else {
                        (i.near_branch_target(), i.next_ip())
                    };
                    exits.push(Exit {
                        stmt_idx: counts.statements(branch.flat) - producer.statements(branch.flat)
                            + branch.stmt,
                        ins_addr: i.ip(),
                        dst: taken,
                        jumpkind: IJK_BORING,
                    });
                    next = NextExpr::Const(fall);
                }
                _ => return None,
            }
            return Some(LiftSummary {
                addr,
                size: end as u32,
                jumpkind: jk,
                next,
                is_noop_block: false,
                only_imarks: false,
                uses_x87_stack: false,
                instructions: starts.len() as u32,
                instruction_addresses: starts,
                exits,
                default_exit_target: match next {
                    NextExpr::Const(a) if jk != IJK_SIGTRAP => Some(a),
                    _ => None,
                },
                data_refs: refs,
                const_vals: vals,
                mips_gp: None,
                projected: true,
            });
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instruction_rules_follow_decoder_discriminants() {
        for op in Code::values() {
            let rules = EFFECTS[op as usize];
            assert_eq!(rules.0, Effects::of(op).0);
            if rules.has(Effects::SIMPLE | Effects::STRAIGHT) {
                let mut i = Instruction::default();
                i.set_code(op);
                i.set_op0_register(Register::RAX);
                for reg in [Register::RAX, Register::RBX] {
                    i.set_op1_register(reg);
                    for n in 0..=u8::MAX {
                        i.set_immediate8(n);
                        assert_eq!(
                            rules.writes_flags(&i),
                            i.rflags_modified() != 0,
                            "{op:?} {reg:?} {n}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn comparison_requires_an_untouched_lea_source() {
        let addr = 0x140001000;
        let accepts = |middle: &[u8], known: u32| {
            let mut block = vec![0x48, 0x8d, 0x15, 0x20, 0, 0, 0];
            block.extend_from_slice(middle);
            let start = block.len();
            block.extend_from_slice(&[0x48, 0x3b, 0xc2]);
            let cmp = Decoder::with_ip(
                64,
                &block[start..],
                addr + start as u64,
                DecoderOptions::NONE,
            )
            .decode();
            let r = DataRef {
                ins_addr: addr,
                data_addr: addr + 7 + 0x20,
                data_size: 0,
                data_type: 0x9001,
                stmt_idx: 1,
            };
            let mut p = Projection {
                compared: Some(Some(Access {
                    regular: 3,
                    flat: 4,
                    size: 0,
                    kind: 0x9001,
                })),
                ..Default::default()
            };
            p.compared_lea(
                &mut |_, _| panic!("already measured"),
                addr,
                &block,
                &cmp,
                &r,
                known,
            )
            .is_some()
        };
        let dst = reg(Register::RDX);
        assert!(accepts(&[], dst));
        assert!(accepts(&[0x48, 0x8b, 0x41, 0x28], dst));
        // A 32-bit write also overwrites the 64-bit value. Reject
        // address uses and two known inputs even if the source is intact.
        assert!(!accepts(&[0x8b, 0xd3], dst));
        assert!(!accepts(&[0x48, 0x8b, 0x02], dst));
        assert!(!accepts(&[], dst | reg(Register::RAX)));
        assert!(!accepts(&[], 0));
    }

    #[test]
    fn scaled_lea_without_a_base_requires_a_dynamic_index() {
        let decode = |code: &[u8]| Decoder::new(64, code, DecoderOptions::NONE).decode();
        let accepts = |i: &Instruction, constants| {
            let mut regs = Registers {
                constants,
                ..Default::default()
            };
            regs.accept(i, Operands::of(i), &EFFECTS[i.code() as usize], &[])
        };
        for scale in 0..4 {
            for disp in [0i32, 1, i32::MIN, i32::MAX, -1] {
                let [a, b, c, d] = disp.to_le_bytes();
                let i = decode(&[0x48, 0x8d, 4, 0x0d | (scale << 6), a, b, c, d]);
                assert_eq!(i.memory_base(), Register::None);
                assert!(accepts(&i, 0));
                assert!(!accepts(&i, reg(Register::RCX)));
                // A real base requires a different statement layout.
                let with_base = decode(&[0x48, 0x8d, 0x84, 0x0a | (scale << 6), a, b, c, d]);
                assert_ne!(
                    shape(&i, Operands::of(&i)),
                    shape(&with_base, Operands::of(&with_base))
                );
            }
        }
        // Absolute LEA, a load through the same index and a 32-bit LEA.
        for bytes in [
            &[0x48, 0x8d, 4, 0x25, 0, 0, 0, 0][..],
            &[0x48, 0x8b, 4, 0x0d, 0, 0, 0, 0],
            &[0x8d, 4, 0x0d, 0, 0, 0, 0],
        ] {
            assert!(!accepts(&decode(bytes), 0));
        }
    }

    #[test]
    fn immediate_tests_keep_alias_and_constant_guards() {
        let cases: &[&[u8]] = &[
            &[0x3c, 7],
            &[0x3d, 1, 0, 0, 0],
            &[0x48, 0x3d, 1, 0, 0, 0],
            &[0xa8, 8],
            &[0xa9, 2, 0, 0, 0],
            &[0x48, 0xa9, 2, 0, 0, 0],
            &[0x66, 0x3b, 0x01],
        ];
        for raw in cases {
            let i = Decoder::new(64, raw, DecoderOptions::NONE).decode();
            let ops = Operands::of(&i);
            assert!(simple(i.code()) && canonical(&i, raw, Effects::of(i.code())));
            let mut regs = Registers::default();
            assert!(regs.accept(&i, ops, &EFFECTS[i.code() as usize], &[]));
            if i.op0_register().is_gpr8() {
                assert!(!regs.straight_only);
                assert!(regs.accept(&i, ops, &EFFECTS[i.code() as usize], &[]));
                assert!(regs.straight_only);
            }
            let mut known = Registers {
                constants: ops.a,
                ..Default::default()
            };
            assert!(!known.accept(&i, ops, &EFFECTS[i.code() as usize], &[]));
        }
    }

    #[test]
    fn compare_accepts_only_one_proven_zero_constant() {
        let accepts = |bytes: &[u8]| {
            let mut regs = Registers::default();
            let mut decoder = Decoder::with_ip(64, bytes, 0x140001000, DecoderOptions::NONE);
            while decoder.can_decode() {
                let i = decoder.decode();
                assert!(simple(i.code()));
                if !regs.accept(&i, Operands::of(&i), &EFFECTS[i.code() as usize], &[]) {
                    return false;
                }
            }
            true
        };
        // XOR ECX,ECX zero-extends to RCX. Check either operand order,
        // SUB and a comparison against independent memory.
        assert!(accepts(&[0x31, 0xc9, 0x48, 0x39, 0xc1]));
        assert!(accepts(&[0x31, 0xc9, 0x48, 0x3b, 0xc1]));
        assert!(accepts(&[0x48, 0x29, 0xc9, 0x39, 0x0a]));
        // Both operands are constant, or the zero feeds an address.
        assert!(!accepts(&[0x31, 0xc9, 0x31, 0xc0, 0x39, 0xc1]));
        assert!(!accepts(&[0x31, 0xc9, 0x39, 0x01]));
        // Replacing RCX with a RIP-relative address or a nonzero
        // immediate must invalidate the zero before the comparison.
        assert!(!accepts(&[
            0x31, 0xc9, 0x48, 0x8d, 0x0d, 0x20, 0, 0, 0, 0x48, 0x39, 0xc1,
        ]));
        assert!(!accepts(&[0x31, 0xc9, 0xb9, 1, 0, 0, 0, 0x39, 0xc1]));
    }

    #[test]
    fn breakpoint_advances_rip_without_constant_default_exit() {
        let mut p = Projection::default();
        let trap = p.lift(0x1000, &[0xcc], &[], &mut |_, _| None).unwrap();
        assert_eq!(trap.jumpkind, IJK_SIGTRAP);
        assert_eq!(trap.next, NextExpr::Const(0x1001));
        assert_eq!(trap.default_exit_target, None);
        assert!(trap.exits.is_empty());
        assert!(
            p.lift(0x1000, &[0x48, 0xcc], &[], &mut |_, _| None)
                .is_none()
        );
    }

    #[test]
    fn variable_statement_offsets_allow_only_straight_line_blocks() {
        let mut p = Projection::default();
        // cmovne rax, [rbx] and two stores of AL through RCX.
        for code in [&[0x48, 0x0f, 0x45, 0x03][..], &[0x88, 0x01, 0x88, 0x01]] {
            let i = Decoder::new(64, code, DecoderOptions::NONE).decode();
            p.layouts.insert(
                shape(&i, Operands::of(&i)),
                Some(Layout {
                    counts: Counts::default(),
                    overwritten: 0,
                    rip: None,
                }),
            );
            let run = |p: &mut Projection, tail: &[u8]| {
                p.lift(0x1000, &[code, tail].concat(), &[], &mut |_, _| {
                    panic!("must decide before measuring a branch")
                })
            };
            assert!(run(&mut p, &[0xeb, 0x02]).is_some());
            // Even a known branch layout cannot establish the exit index.
            assert!(run(&mut p, &[0x75, 0x02]).is_none());
        }
    }

    #[test]
    fn kernels_agree_on_layout_hits_and_misses() {
        let check = |run: ProjectBlock| {
            let mut p = Projection {
                ret: Some(3),
                ..Projection::default()
            };
            // mov rax, [rcx + rax*4] followed by ret. Seed just this layout.
            let mut code = [0x48, 0x8b, 0x04, 0x81, 0xc3];
            let i = Decoder::new(64, &code, DecoderOptions::NONE).decode();
            let key = shape(&i, Operands::of(&i));
            p.layouts.insert(
                key,
                Some(Layout {
                    counts: Counts {
                        temps: 5,
                        ..Counts::default()
                    },
                    overwritten: 0,
                    rip: None,
                }),
            );
            let summary = run(&mut p, 0x1000, &code, &[], &mut |_, _| None).unwrap();
            assert_eq!(summary.instruction_addresses.as_slice(), &[0x1000, 0x1004]);
            assert_eq!(summary.next, NextExpr::Tmp(8));
            // Index RDX no longer aliases RAX. The probe fails, so use VEX.
            code[3] = 0x91;
            assert!(run(&mut p, 0x1000, &code, &[], &mut |_, _| None).is_none());
        };
        check(Projection::lift);
        check(Projection::project);
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 is available.
                check(|p, a, b, ro, l| unsafe { p.project_avx2(a, b, ro, l) });
            }
            if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl") {
                // SAFETY: AVX-512BW and AVX-512VL are available.
                check(|p, a, b, ro, l| unsafe { p.project_avx512(a, b, ro, l) });
            }
        }
    }

    #[test]
    fn layout_keys_track_register_aliases_and_immediate_classes() {
        let key = |bytes: &[u8]| {
            let i = Decoder::new(64, bytes, DecoderOptions::NONE).decode();
            assert!(!i.is_invalid());
            shape(&i, Operands::of(&i))
        };
        // Renaming the destination and base together preserves the alias.
        // Changing just one of them must select a different layout.
        let aliased = key(&[0x48, 0x8b, 0x00]); // mov rax,[rax]
        assert_eq!(aliased, key(&[0x48, 0x8b, 0x09])); // mov rcx,[rcx]
        assert_ne!(aliased, key(&[0x48, 0x8b, 0x01]));
        assert_ne!(
            key(&[0x48, 0x8b, 0x04, 0x81]),
            key(&[0x48, 0x8b, 0x04, 0x91])
        );
        let imm = |x: u32| {
            let [a, b, c, d] = x.to_le_bytes();
            key(&[0xb8, a, b, c, d])
        };
        assert_eq!(imm(2), imm(3));
        let keys = [0, 1, 2, 255, u32::MAX].map(imm);
        for (i, key) in keys.iter().enumerate() {
            assert!(!keys[..i].contains(key));
        }
    }

    #[test]
    fn synthetic_test_does_not_hide_a_rip_reference() {
        let lea = DataRef {
            ins_addr: 0x1000,
            data_addr: 0x2000,
            data_size: 0,
            data_type: 0x9000,
            stmt_idx: 1,
        };
        let marker = DataRef {
            ins_addr: 0x1007,
            data_type: 0x9001,
            stmt_idx: 6,
            ..lea
        };
        let refs = [lea.clone(), lea, marker];
        assert_eq!(
            probe_reference(&refs[1..], 0x1000, 0x2000),
            Some((0, 0x9000, 1))
        );
        assert_eq!(probe_reference(&refs[2..], 0x1000, 0x2000), None);
        assert_eq!(probe_reference(&refs[..2], 0x1000, 0x2000), None);
    }

    #[test]
    fn unused_rex_x_cannot_reuse_a_valid_layout() {
        let accepts = |bytes: &[u8]| {
            let instruction = Decoder::new(64, bytes, DecoderOptions::NONE).decode();
            assert!(!instruction.is_invalid());
            canonical(&instruction, bytes, Effects::of(instruction.code()))
        };
        assert!(accepts(&[0x45, 0x3b, 0xd9]));
        assert!(!accepts(&[0x47, 0x3b, 0xd9]));
        assert!(!accepts(&[0x66, 0x47, 0x39, 0xd9]));
        // The same REX prefix legitimately extends a SIB index.
        assert!(accepts(&[0x47, 0x3b, 0x04, 0x08]));
    }
}
