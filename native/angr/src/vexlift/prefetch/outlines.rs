//! Repeated short blocks can share a description of their output. The
//! index at an address is published only after that block has been
//! lifted and checked against the description, including both targets.
//! This is a storage format, not an instruction recognizer.
use super::{INDEX_SHIFT, Instructions, TAG_SHIFT, TILE};
use crate::vexlift::{DataRef, Exit, IJK_BORING, IJK_CALL, IJK_RET, LiftSummary, NextExpr};
use rustc_hash::FxBuildHasher;
use std::hash::BuildHasher;
use std::sync::OnceLock;

const COUNT: usize = 8192;
// The upper half holds layouts with one data reference. Reserve the
// last index because the slot stores index + 1.
const CAPACITY: usize = COUNT * 2 - 1;
const _: () = assert!(TILE + CAPACITY < 1 << (TAG_SHIFT - INDEX_SHIFT));

#[derive(Copy, Clone, Eq, PartialEq, Hash)]
enum Tail {
    Return,
    Call,
    Jump,
    Branch,
    Inverted,
}

/// Store a reference only if the signed displacement ending at
/// the next instruction reproduces the observed address exactly.
/// This describes the checked result at one address. Never use it
/// to predict a different block or to skip a readonly-region check.
#[derive(Copy, Clone, Eq, PartialEq, Hash)]
struct Access {
    start: u8,
    end: u8,
    kind: u16,
    size: i8,
    stmt: i16,
}

impl Access {
    fn encode(s: &LiftSummary, r: &DataRef, bytes: &[u8]) -> Option<Self> {
        let end = s
            .instruction_addresses
            .windows(2)
            .find(|pair| pair[0] == r.ins_addr)?[1];
        let access = Self {
            start: r.ins_addr.wrapping_sub(s.addr).try_into().ok()?,
            end: end.wrapping_sub(s.addr).try_into().ok()?,
            kind: r.data_type.try_into().ok()?,
            size: r.data_size.try_into().ok()?,
            stmt: r.stmt_idx.try_into().ok()?,
        };
        (access.target(s.addr, bytes)? == r.data_addr).then_some(access)
    }

    fn target(self, addr: u64, bytes: &[u8]) -> Option<u64> {
        relative(
            bytes.get(self.start as usize..self.end as usize)?,
            4,
            addr.wrapping_add(self.end.into()),
        )
    }
}

#[derive(Copy, Clone, Eq, PartialEq, Hash)]
struct Outline {
    lengths: [u8; 8],
    n: u8,
    last: u8,
    width: u8,
    tail: Tail,
    arg: i32,
    access: Option<Access>,
}

fn relative(bytes: &[u8], width: u8, end: u64) -> Option<u64> {
    let disp = match width {
        1 => i32::from(*bytes.last()? as i8),
        4 => i32::from_le_bytes(*bytes.last_chunk()?),
        _ => return None,
    };
    Some(end.wrapping_add_signed(i64::from(disp)))
}

impl Outline {
    fn encode(s: &LiftSummary, bytes: &[u8]) -> Option<Self> {
        let ins = &s.instruction_addresses;
        if !s.projected
            || s.only_imarks
            || s.is_noop_block
            || s.uses_x87_stack
            || !s.const_vals.is_empty()
            || s.data_refs.len() > 1
            || s.mips_gp.is_some()
            || ins.first() != Some(&s.addr)
            || ins.len() > 8
            || ins.len() != s.instructions as usize
        {
            return None;
        }
        let mut lengths = [0; 8];
        for (n, pair) in lengths.iter_mut().zip(ins.windows(2)) {
            *n = u8::try_from(pair[1].wrapping_sub(pair[0])).ok()?;
        }
        let n = ins.len() as u8;
        let last_ip = *ins.last()?;
        let last = u8::try_from(last_ip.wrapping_sub(s.addr)).ok()?;
        let end = s.addr.wrapping_add(s.size.into());
        let (tail, arg, width) = match (s.jumpkind, s.next, s.exits.as_slice()) {
            (IJK_RET, NextExpr::Tmp(t), []) if s.default_exit_target.is_none() => {
                (Tail::Return, t as i32, 0)
            }
            (jk, NextExpr::Const(next), exits) if s.default_exit_target == Some(next) => {
                let bytes = bytes.get(..s.size as usize)?;
                let width = match bytes.len().checked_sub(last as usize)? {
                    2 => 1,
                    5 | 6 => 4,
                    _ => return None,
                };
                let dst = relative(bytes, width, end)?;
                match (jk, exits) {
                    (IJK_CALL, []) if next == dst => (Tail::Call, 0, width),
                    (IJK_BORING, []) if next == dst => (Tail::Jump, 0, width),
                    (IJK_BORING, [e]) if e.ins_addr == last_ip && e.jumpkind == IJK_BORING => {
                        let tail = if e.dst == dst && next == end {
                            Tail::Branch
                        } else if e.dst == end && next == dst {
                            Tail::Inverted
                        } else {
                            return None;
                        };
                        (tail, e.stmt_idx, width)
                    }
                    _ => return None,
                }
            }
            _ => return None,
        };
        Some(Self {
            lengths,
            n,
            last,
            width,
            tail,
            arg,
            access: match s.data_refs.first() {
                Some(r) => Some(Access::encode(s, r, bytes)?),
                None => None,
            },
        })
    }

    // Both the producer's frontier and the scanner use the same branch
    // orientation. Only the final displacement varies across these sites.
    fn targets(&self, bytes: &[u8], end: u64) -> Option<(Option<u64>, u64)> {
        let dst = relative(bytes, self.width, end)?;
        Some(match self.tail {
            Tail::Branch => (Some(dst), end),
            Tail::Inverted => (Some(end), dst),
            Tail::Call | Tail::Jump => (None, dst),
            Tail::Return => return None,
        })
    }

    fn unpack(
        self,
        addr: u64,
        bytes: &[u8],
        s: &mut LiftSummary,
        lengths: Option<&mut Vec<u8>>,
    ) -> Option<Instructions> {
        let last = addr.wrapping_add(self.last.into());
        let end = addr.wrapping_add(bytes.len() as u64);
        s.addr = addr;
        s.size = bytes.len() as u32;
        s.projected = true;
        s.uses_x87_stack = false;
        s.is_noop_block = false;
        s.only_imarks = false;
        s.mips_gp = None;
        s.data_refs.clear();
        if let Some(a) = self.access {
            s.data_refs.push(DataRef {
                data_addr: a.target(addr, bytes)?,
                data_size: i32::from(a.size),
                data_type: u32::from(a.kind),
                stmt_idx: i32::from(a.stmt),
                ins_addr: addr.wrapping_add(a.start.into()),
            });
        }
        s.const_vals.clear();
        s.exits.clear();
        s.instructions = self.n.into();
        s.instruction_addresses.clear();
        if self.tail == Tail::Return {
            s.next = NextExpr::Tmp(self.arg as u32);
            s.jumpkind = IJK_RET;
            s.default_exit_target = None;
        } else {
            let (taken, next) = self.targets(bytes, end)?;
            s.jumpkind = if self.tail == Tail::Call {
                IJK_CALL
            } else {
                IJK_BORING
            };
            if let Some(taken) = taken {
                s.exits.push(Exit {
                    ins_addr: last,
                    stmt_idx: self.arg,
                    dst: taken,
                    jumpkind: IJK_BORING,
                });
            }
            s.next = NextExpr::Const(next);
            s.default_exit_target = Some(next);
        }
        let sizes = &self.lengths[..self.n as usize];
        if let Some(sink) = lengths {
            sink.extend_from_slice(sizes);
            Some(Instructions::Packed { last })
        } else {
            s.instruction_addresses
                .extend(Instructions::addresses(addr, sizes));
            Some(Instructions::Full)
        }
    }
}

/// The maximum ordinary index is TILE - 1. Use the remaining indices
/// for immutable layouts. A collision leaves the ordinary page path
/// available, and a reader never waits for a writer.
#[derive(Default)]
pub(super) struct Outlines(Box<[OnceLock<Outline>]>);

impl Outlines {
    pub(super) fn new(enabled: bool) -> Self {
        Self(
            (0..if enabled { CAPACITY } else { 0 })
                .map(|_| OnceLock::new())
                .collect(),
        )
    }
    pub(super) fn bytes(&self) -> usize {
        size_of_val(&*self.0)
    }
    pub(super) fn insert(&self, s: &LiftSummary, bytes: &[u8]) -> Option<usize> {
        let outline = Outline::encode(s, bytes)?;
        let i = FxBuildHasher.hash_one(outline) as usize & (COUNT - 1);
        let i = i + usize::from(outline.access.is_some()) * COUNT;
        let slot = self.0.get(i)?;
        if slot.get().is_none() {
            let _ = slot.set(outline);
        }
        (*slot.get()? == outline).then_some(TILE + i)
    }
    pub(super) fn read(
        &self,
        index: usize,
        addr: u64,
        bytes: &[u8],
        s: &mut LiftSummary,
        lengths: Option<&mut Vec<u8>>,
    ) -> Option<Instructions> {
        self.0
            .get(index.checked_sub(TILE)?)?
            .get()?
            .unpack(addr, bytes, s, lengths)
    }
}

/// Per-producer samples from this projection, with an exact byte
/// comparison before use. Only the final relative displacement may
/// vary. The address-independent prefix was checked by the decoder;
/// all data-dependent and RIP-relative effects stay on the normal path.
#[derive(Default)]
pub(super) struct Patterns {
    samples: Vec<Sample>,
}

#[derive(Default, Clone, Copy)]
struct Sample {
    bytes: [u8; 24],
    index: u16,
    prefix: u8,
    len: u8,
}

/// A producer only needs the index and speculative successors. The
/// consumer verifies the live bytes and reads the full layout as usual.
pub(super) struct Hit {
    pub(super) key: u32,
    pub(super) size: usize,
    end: u64,
    targets: Option<(Option<u64>, u64)>,
    call: bool,
}

impl Hit {
    pub(super) fn enqueue(&self, extra: &mut Vec<u64>, follow: bool) {
        if let Some((side, next)) = self.targets {
            // A saved conditional has exactly one ordinary, final exit.
            if let Some(dst) = side {
                extra.push(dst);
            }
            if follow || next != self.end {
                extra.push(next);
            }
            if follow && self.call {
                extra.push(self.end);
            }
        }
    }
}

impl Patterns {
    const CAP: usize = 4096;

    fn bucket(bytes: &[u8]) -> usize {
        // Include enough of the operands to distinguish common register
        // operations, without hashing the offset of a leading jump.
        let lead = match bytes[0] {
            0x70..=0x7f | 0xc3 | 0xe8 | 0xe9 | 0xeb => u32::from(bytes[0]),
            // A single-byte PUSH or POP followed by a short branch has
            // just two invariant bytes. Always compare the full prefix.
            0x50..=0x5f if matches!(bytes[1], 0x70..=0x7f | 0xeb) => {
                u32::from_le_bytes([bytes[0], bytes[1], 0, 0])
            }
            _ => u32::from_le_bytes([bytes[0], bytes[1], bytes[2], 0]),
        };
        (lead.wrapping_mul(0x9e3779b9) >> (32 - Self::CAP.ilog2())) as usize
    }

    pub(super) fn remember(
        &mut self,
        outlines: &Outlines,
        index: usize,
        size: usize,
        bytes: &[u8],
    ) {
        let layout = outlines.0[index - TILE].get().unwrap();
        let prefix = size - layout.width as usize;
        if layout.access.is_some() || prefix > 24 || bytes.len() < 3 || bytes.len() < size {
            return;
        }
        if self.samples.is_empty() {
            self.samples.resize(Self::CAP, Sample::default());
        }
        let slot = &mut self.samples[Self::bucket(bytes)];
        slot.bytes[..prefix].copy_from_slice(&bytes[..prefix]);
        slot.index = index as u16;
        slot.prefix = prefix as u8;
        slot.len = size as u8;
    }

    pub(super) fn get(&self, outlines: &Outlines, addr: u64, bytes: &[u8]) -> Option<Hit> {
        // A high address guarantees every relative destination stays
        // nonzero. A displacement of zero needs a normal VEX lift.
        if self.samples.is_empty()
            || bytes.len() < 3
            || !(1..u32::MAX as u64).contains(&(addr >> 32))
        {
            return None;
        }
        let sample = &self.samples[Self::bucket(bytes)];
        let prefix = sample.prefix as usize;
        let code = bytes.get(..sample.len as usize)?;
        if prefix == 0
            || code[..prefix] != sample.bytes[..prefix]
            || (prefix < code.len() && code[prefix..].iter().all(|b| *b == 0))
        {
            return None;
        }
        let index = sample.index as usize;
        let layout = outlines.0.get(index.checked_sub(TILE)?)?.get()?;
        debug_assert!(layout.access.is_none());
        let end = addr.wrapping_add(code.len() as u64);
        let mut key = ((index as u32 + 1) << INDEX_SHIFT) | code.len() as u32;
        // Outline::encode already checked the instruction count, first
        // address and placement of any side exit.
        if super::factory_terminator(code) {
            key |= super::FACTORY_END;
            if layout.n == 1 && matches!(layout.tail, Tail::Call | Tail::Return) {
                key |= super::SINGLE_CALL_OR_RET;
            }
        }
        Some(Hit {
            key,
            size: code.len(),
            end,
            targets: if layout.tail == Tail::Return {
                None
            } else {
                Some(layout.targets(code, end)?)
            },
            call: layout.tail == Tail::Call,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::example;
    use super::*;
    use crate::vexlift::ConstVal;

    #[test]
    fn shares_lengths_but_reconstructs_each_signed_target() {
        let mut s = example();
        s.projected = true;
        let mut scratch = LiftSummary::scratch();
        scratch.const_vals.push(ConstVal {
            tmp: 1,
            stmt_idx: 1,
            value: 1,
        });
        let table = Outlines::new(true);
        let mut bytes = [0x50, 0x75, 13];
        let key = table.insert(&s, &bytes).unwrap();
        assert!(key >= TILE);
        for delta in [13, 1, 127, -128i8, -1] {
            bytes[2] = delta as u8;
            let end = s.addr + 3;
            let target = end.wrapping_add_signed(delta.into());
            s.exits[0].dst = target;
            assert_eq!(table.insert(&s, &bytes), Some(key));
            let mut lengths = Vec::new();
            let mut instr = table
                .read(key, s.addr, &bytes, &mut scratch, Some(&mut lengths))
                .unwrap();
            assert_eq!(lengths, [1, 0]);
            instr.materialize(&mut scratch, &lengths);
            assert_eq!(scratch.instruction_addresses, s.instruction_addresses);
            assert_eq!(scratch.exits[0].dst, target);
            assert_eq!(scratch.next, NextExpr::Const(end));
            assert!(scratch.const_vals.is_empty());
            assert!(scratch.projected);

            s.exits[0].dst = end;
            s.default_exit_target = Some(target);
            s.next = NextExpr::Const(target);
            let inverse = table.insert(&s, &bytes).unwrap();
            assert_ne!(key, inverse);
            table
                .read(inverse, s.addr, &bytes, &mut scratch, None)
                .unwrap();
            assert_eq!(scratch.instruction_addresses, s.instruction_addresses);
            assert_eq!(scratch.exits[0].dst, end);
            assert_eq!(scratch.default_exit_target, Some(target));
            assert_eq!(scratch.next, s.next);
            s.addr += 16;
            s.instruction_addresses = smallvec::smallvec![s.addr, s.addr + 1];
            s.exits[0].ins_addr = s.addr + 1;
            s.next = NextExpr::Const(s.addr + 3);
            s.default_exit_target = Some(s.addr + 3);
        }
    }

    #[test]
    fn repeated_frontier_matches_consumed_conditional() {
        let mut summary = example();
        summary.addr = 0x1_4000_0000;
        summary.projected = true;
        summary.instruction_addresses = smallvec::smallvec![summary.addr, summary.addr + 1];
        summary.exits[0].ins_addr = summary.addr + 1;
        let end = summary.addr + 3;
        let table = Outlines::new(true);
        let mut samples = Patterns::default();
        for inverted in [false, true] {
            let mut bytes = [0x50, 0x75, 13];
            summary.exits[0].dst = if inverted { end } else { end + 13 };
            let next = if inverted { end + 13 } else { end };
            summary.next = NextExpr::Const(next);
            summary.default_exit_target = Some(next);
            let index = table.insert(&summary, &bytes).unwrap();
            samples.remember(&table, index, bytes.len(), &bytes);
            let base = summary.addr + 0x1234;
            for delta in [1, 127, -128i8, -1] {
                bytes[2] = delta as u8;
                let hit = samples.get(&table, base, &bytes).unwrap();
                let mut decoded = LiftSummary::scratch();
                table.read(index, base, &bytes, &mut decoded, None).unwrap();
                assert_eq!(hit.size, decoded.size as usize);
                assert_eq!(
                    hit.key & super::super::FACTORY_END != 0,
                    super::super::factory_end(&decoded, &bytes)
                );
                for follow in [false, true] {
                    let mut expected: Vec<_> = super::super::branches(&decoded).collect();
                    if let NextExpr::Const(t) = decoded.next
                        && (follow || t != base + 3)
                    {
                        expected.push(t);
                    }
                    let mut queued = Vec::new();
                    hit.enqueue(&mut queued, follow);
                    assert_eq!(queued, expected);
                }
            }
        }
    }

    #[test]
    fn reference_uses_the_current_displacement_and_never_trains_a_prefix() {
        let mut s = example();
        let table = Outlines::new(true);
        let mut samples = Patterns::default();
        let mut code = [0x48, 0x8d, 0x05, 0, 0, 0, 0, 0xc3];
        s.projected = true;
        s.size = code.len() as u32;
        s.jumpkind = IJK_RET;
        s.next = NextExpr::Tmp(4);
        s.default_exit_target = None;
        s.exits.clear();
        let mut scratch = LiftSummary::scratch();
        let mut key = None;
        for delta in [42i32, -125, i32::MAX, i32::MIN] {
            s.addr = 0x140000000 + u64::from(delta as u32);
            s.instruction_addresses = smallvec::smallvec![s.addr, s.addr + 7];
            code[3..7].copy_from_slice(&delta.to_le_bytes());
            s.data_refs.clear();
            s.data_refs.push(DataRef {
                data_addr: (s.addr + 7).wrapping_add_signed(i64::from(delta)),
                ins_addr: s.addr,
                data_type: 0x9001,
                data_size: 0,
                stmt_idx: 8,
            });
            let i = table.insert(&s, &code).unwrap();
            assert_eq!(*key.get_or_insert(i), i);
            table.read(i, s.addr, &code, &mut scratch, None).unwrap();
            let r = &scratch.data_refs[0];
            assert_eq!(r.ins_addr, s.addr);
            assert_eq!(r.data_addr, s.data_refs[0].data_addr);
            assert_eq!((r.stmt_idx, r.data_type, r.data_size), (8, 0x9001, 0));
            samples.remember(&table, i, code.len(), &code);
            assert!(samples.get(&table, s.addr, &code).is_none());
            s.data_refs[0].data_addr += 1;
            assert!(table.insert(&s, &code).is_none());
        }
    }

    #[test]
    fn requires_exact_prefix_and_relocates_only_final_branch() {
        let mut s = example();
        s.addr = 0x140000000;
        s.instruction_addresses = smallvec::smallvec![s.addr, s.addr + 1];
        s.exits.clear();
        s.jumpkind = IJK_CALL;
        s.size = 6;
        s.next = NextExpr::Const(s.addr + 7);
        s.default_exit_target = Some(s.addr + 7);
        s.projected = true;
        let table = Outlines::new(true);
        let mut samples = Patterns::default();
        let mut bytes = [0x50, 0xe8, 1, 0, 0, 0];
        let i = table.insert(&s, &bytes).unwrap();
        samples.remember(&table, i, 6, &bytes);
        bytes[3] = 1;
        let dst = s.addr + 0x1300;
        let hit = samples.get(&table, dst, &bytes).unwrap();
        let index = (hit.key >> INDEX_SHIFT) as usize - 1;
        assert_eq!(index, i);
        let mut frontier = Vec::new();
        hit.enqueue(&mut frontier, true);
        assert_eq!(frontier, [dst + 0x107, dst + 6]);
        let mut relocated = LiftSummary::scratch();
        table
            .read(index, dst, &bytes, &mut relocated, None)
            .unwrap();
        assert_eq!(relocated.next, NextExpr::Const(dst + 0x107));
        assert_eq!(relocated.instruction_addresses.as_slice(), [dst, dst + 1]);
        bytes[0] = 0x58;
        assert!(samples.get(&table, dst, &bytes).is_none());
        bytes[0] = 0x50;
        bytes[2..].fill(0);
        assert!(samples.get(&table, dst, &bytes).is_none());
        assert!(samples.get(&table, 1, &bytes).is_none());
    }

    #[test]
    fn handles_calls_returns_and_unrepresentable_results() {
        let mut s = example();
        let mut dst = example();
        assert!(Outline::encode(&s, &[0x50, 0x75, 13]).is_none());
        s.projected = true;
        assert!(Outline::encode(&s, &[0x50, 0x75, 12]).is_none());
        s.exits.clear();
        s.jumpkind = IJK_CALL;
        s.size = 6;
        s.default_exit_target = Some(s.addr - 1);
        s.next = NextExpr::Const(s.addr - 1);
        let bytes = [0x50, 0xe8, 0xf9, 0xff, 0xff, 0xff];
        let fmt = Outline::encode(&s, &bytes).unwrap();
        fmt.unpack(0, &bytes, &mut dst, None).unwrap();
        assert_eq!(dst.next, NextExpr::Const(u64::MAX));
        assert_eq!(dst.jumpkind, IJK_CALL);
        assert!(dst.exits.is_empty());
        s.jumpkind = IJK_RET;
        s.size = 2;
        s.default_exit_target = None;
        s.next = NextExpr::Tmp(456);
        let bytes = [0x58, 0xc3];
        Outline::encode(&s, &bytes)
            .unwrap()
            .unpack(s.addr, &bytes, &mut dst, None)
            .unwrap();
        assert_eq!(dst.next, s.next);
        assert_eq!(dst.default_exit_target, None);
        assert_eq!(dst.jumpkind, IJK_RET);
        assert_eq!(dst.instruction_addresses, s.instruction_addresses);
        s.uses_x87_stack = true;
        assert!(Outline::encode(&s, &bytes).is_none());
        s.uses_x87_stack = false;
        s.const_vals.push(ConstVal {
            tmp: 1,
            stmt_idx: 1,
            value: 1,
        });
        assert!(Outline::encode(&s, &bytes).is_none());
    }
}
