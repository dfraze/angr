//! Bounded storage for speculative AMD64 lifts. A tile owns all results
//! starting in its address range. Readers hold the tile mutex only long
//! enough to copy out a summary. Indices stay stable when a page is freed.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::vexlift::{
    ConstVal, DataRef, Exit, IJK_BORING, LiftSummary, MAX_CONST_VALS, MAX_DATA_REFS, MAX_EXITS,
    MAX_INST_ADDRS, NextExpr, VEX_IRSB_MAX_SIZE,
};

// Each result has one header and one consecutive span in the private
// page. The byte offset needs at most 24 bits. Lengths fit alongside
// it without consulting the previous header, even for the largest lift.
const PAGE: usize = u32::BITS as usize;
// The scanner accepts up to 200 instructions. A count above that
// range can instead tag an inline span of up to seven length bytes.
const INLINE: u8 = 248;
const _: () = assert!(VEX_IRSB_MAX_SIZE < Fields::INVERTED as u32);
const _: () = assert!(MAX_INST_ADDRS < INLINE as usize);
const _: () = assert!(MAX_EXITS < 1 << 10);
const _: () = assert!(MAX_DATA_REFS < 1 << 11);
const _: () = assert!(MAX_CONST_VALS < 1 << 11);
const _: () = assert!(
    PAGE * (MAX_INST_ADDRS
        + MAX_EXITS * size_of::<SideExit>()
        + MAX_DATA_REFS * size_of::<Reference>()
        + MAX_CONST_VALS * size_of::<Constant>())
        < 1 << 24
);

// Keep writers to the shared byte budget off the cache lines read
// on every lift (notably Work::stop and the region table).
#[derive(Default)]
#[repr(align(64))]
pub(super) struct Storage {
    pub(super) bytes: AtomicUsize,
    pub(super) peak: AtomicUsize,
}

impl Storage {
    pub(super) fn resize(&self, old: usize, new: usize) {
        if old > new {
            self.bytes.fetch_sub(old - new, Ordering::Relaxed);
        } else if new > old {
            let bytes = new - old;
            let n = self.bytes.fetch_add(bytes, Ordering::Relaxed) + bytes;
            if n > self.peak.load(Ordering::Relaxed) {
                self.peak.fetch_max(n, Ordering::Relaxed);
            }
        }
    }
}

/// For ordinary blocks the scanner needs the lengths for the graph,
/// the instruction count and the address of the branch. Keep full
/// addresses for factory reads and callers that did not request lengths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Instructions {
    Full,
    Packed { last: u64 },
}

impl Instructions {
    pub(crate) fn addresses(mut next: u64, sizes: &[u8]) -> impl Iterator<Item = u64> {
        sizes.iter().map(move |&size| {
            let here = next;
            next = next.wrapping_add(u64::from(size));
            here
        })
    }

    fn expand(out: &mut LiftSummary, sizes: &[u8]) {
        debug_assert!(out.instruction_addresses.is_empty());
        out.instruction_addresses
            .extend(Self::addresses(out.addr, sizes));
    }

    pub(crate) fn materialize(&mut self, out: &mut LiftSummary, sizes: &[u8]) {
        if let Self::Packed { last } = *self {
            Self::expand(out, sizes);
            debug_assert_eq!(out.instruction_addresses.last(), Some(&last));
            *self = Self::Full;
        }
    }
}

// The uncommon case includes distinct default targets, long-range
// transfers and lifts for which VEX did not return one mark per instruction.
#[derive(Clone, Copy)]
struct Fields {
    next: u64,
    distinct: u64,
    jumpkind: u32,
    size: u16,
    instructions: u8,
    flags: u8,
}

// Store the discriminants alongside the other booleans. VEX's default
// exit can be independent of the expression. Keep both values exactly.
impl Fields {
    const NOOP: u8 = 1;
    const IMARKS: u8 = 2;
    const X87: u8 = 4;
    const PROJECTED: u8 = 8;
    const DEFAULT: u8 = 16;
    const CONST: u8 = 32;
    const TMP: u8 = 64;
    const DISTINCT_DEFAULT: u8 = 128;

    // Const and Tmp cannot both describe one expression. Use that
    // tag for a direct conditional. Its non-fallthrough destination
    // and statement occupy the next and jumpkind words. The size
    // field has room to record which exit was the fallthrough.
    const CONDITIONAL: u8 = Self::CONST | Self::TMP;
    const INVERTED: u16 = 1 << 9;

    fn next(self) -> NextExpr {
        if self.flags & Self::CONST != 0 {
            NextExpr::Const(self.next)
        } else if self.flags & Self::TMP != 0 {
            NextExpr::Tmp(self.next as u32)
        } else {
            NextExpr::Other
        }
    }
}

// Four headers per cache line. A normal record has a 32-bit relative
// target (or temporary), nine size bits, the branch orientation, fourteen
// jumpkind/statement bits and the flags. Only explicit long records have
// the high bit set, so they can use the target to index a side array.
#[derive(Clone, Copy, Default)]
#[repr(align(16))]
struct Header {
    // The low byte encodes the number of instruction addresses. The rest
    // holds stream counts and offset or up to seven inline lengths.
    span: u64,
    target: u32,
    layout: u32,
}

impl Header {
    const WIDE: u32 = 1 << 31;

    fn pack(addr: u64, span: u64, fields: Fields, wide: &mut Vec<Fields>) -> Self {
        let origin = if fields.flags & Fields::CONST != 0 {
            addr
        } else {
            0
        };
        let delta = fields.next.wrapping_sub(origin) as i64;
        if fields.flags & Fields::DISTINCT_DEFAULT == 0
            && fields.jumpkind < 1 << 14
            && fields.instructions == Self::count(span)
            && i32::try_from(delta).is_ok()
        {
            Self {
                span,
                target: delta as u32,
                layout: u32::from(fields.size)
                    | (fields.jumpkind << 10)
                    | (u32::from(fields.flags) << 24),
            }
        } else {
            let target = wide.len() as u32;
            wide.push(fields);
            Self {
                span,
                target,
                layout: Self::WIDE,
            }
        }
    }

    fn count(span: u64) -> u8 {
        let n = span as u8;
        if n >= INLINE { n - INLINE } else { n }
    }

    fn fields(&self, addr: u64, wide: &[Fields]) -> Fields {
        if self.layout & Self::WIDE != 0 {
            return wide[self.target as usize];
        }
        let flags = (self.layout >> 24) as u8;
        let origin = if flags & Fields::CONST != 0 { addr } else { 0 };
        Fields {
            next: origin.wrapping_add_signed(i64::from(self.target as i32)),
            distinct: 0,
            jumpkind: (self.layout >> 10) & 0x3fff,
            size: (self.layout & 0x3ff) as u16,
            instructions: Self::count(self.span),
            flags,
        }
    }
}

// The common case has a statement index and instruction offset local to
// the block. Rare out-of-range values stay with the ordinary lifter.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Reference {
    address: u64,
    offset: u16,
    size: i16,
    kind: u16,
    statement: i16,
}

impl Reference {
    fn fits(addr: u64, r: &DataRef) -> bool {
        u16::try_from(r.ins_addr.wrapping_sub(addr)).is_ok()
            && i16::try_from(r.data_size).is_ok()
            && i16::try_from(r.stmt_idx).is_ok()
            && u16::try_from(r.data_type).is_ok()
    }

    fn pack(addr: u64, r: &DataRef) -> Self {
        debug_assert!(Self::fits(addr, r));
        Self {
            address: r.data_addr,
            offset: r.ins_addr.wrapping_sub(addr) as u16,
            size: r.data_size as i16,
            kind: r.data_type as u16,
            statement: r.stmt_idx as i16,
        }
    }

    fn expand(&self, addr: u64) -> DataRef {
        DataRef {
            ins_addr: addr.wrapping_add(u64::from(self.offset)),
            data_addr: self.address,
            data_size: self.size.into(),
            data_type: self.kind.into(),
            stmt_idx: self.statement.into(),
        }
    }
}

// The side exit belongs to an instruction inside this block. Retain
// its full destination and signed statement index. Results outside
// these bounds still go through the ordinary lifter.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SideExit {
    destination: u64,
    statement: i32,
    offset: u16,
    kind: u16,
}

impl SideExit {
    fn fits(addr: u64, exit: &Exit) -> bool {
        u16::try_from(exit.ins_addr.wrapping_sub(addr)).is_ok()
            && u16::try_from(exit.jumpkind).is_ok()
    }

    fn pack(addr: u64, exit: &Exit) -> Self {
        debug_assert!(Self::fits(addr, exit));
        Self {
            destination: exit.dst,
            statement: exit.stmt_idx,
            offset: exit.ins_addr.wrapping_sub(addr) as u16,
            kind: exit.jumpkind as u16,
        }
    }

    fn expand(&self, addr: u64) -> Exit {
        Exit {
            dst: self.destination,
            stmt_idx: self.statement,
            ins_addr: addr.wrapping_add(u64::from(self.offset)),
            jumpkind: self.kind.into(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Constant {
    tmp: i32,
    stmt_idx: i32,
    value: u64,
}

// The instruction-length stream can end on any byte boundary. These
// values are only exchanged between threads in this process.
#[inline]
fn items<'a, T: bytemuck::Pod>(rest: &mut &'a [u8], count: usize) -> impl Iterator<Item = T> + 'a {
    let (bytes, tail) = rest.split_at(count * size_of::<T>());
    *rest = tail;
    bytes
        .chunks_exact(size_of::<T>())
        .map(bytemuck::pod_read_unaligned)
}

#[derive(Default)]
struct Page {
    // One allocation holds the headers and their consumed bits. A
    // tile can release the entire page without moving other entries.
    entries: [Header; PAGE],
    len: usize,
    data: Vec<u8>,
    wide: Vec<Fields>,
    taken: u32,
}

impl Page {
    fn bytes(&self) -> usize {
        size_of::<Self>() + self.data.capacity() + self.wide.capacity() * size_of::<Fields>()
    }

    fn push(&mut self, s: &LiftSummary) {
        debug_assert!(Tile::accepts(s));
        let starts = &s.instruction_addresses;
        // The last byte is the final instruction offset until
        // the graph consumes it. Larger offsets require expansion.
        let lengths = starts
            .windows(2)
            .map(|w| w[1].wrapping_sub(w[0]) as u8)
            .chain(
                starts
                    .last()
                    .map(|last| u8::try_from(last.wrapping_sub(s.addr)).unwrap_or(u8::MAX)),
            );
        // A conditional whose only side exit occurs at the last
        // instruction needs no separate exit record. Reference and
        // constant streams can still use the entire payload.
        let end = s.addr.wrapping_add(u64::from(s.size));
        let conditional = s.exits.len() == 1
            && s.jumpkind == IJK_BORING
            && matches!(s.next, NextExpr::Const(target) if target == end || s.exits[0].dst == end)
            && s.exits[0].jumpkind == IJK_BORING
            && starts.last() == Some(&s.exits[0].ins_addr)
            && s.exits[0].ins_addr.wrapping_sub(s.addr) < u64::from(u8::MAX);
        let exits = if conditional { &[][..] } else { &s.exits[..] };
        let counts = exits.len() as u32
            | ((s.data_refs.len() as u32) << 10)
            | ((s.const_vals.len() as u32) << 21);
        let span = if counts == 0 && starts.len() <= 7 {
            let mut bytes = [0u8; 8];
            bytes[0] = INLINE + starts.len() as u8;
            for (dst, value) in bytes[1..].iter_mut().zip(lengths) {
                *dst = value;
            }
            u64::from_le_bytes(bytes)
        } else {
            let start = self.data.len();
            if self.data.capacity() == 0 {
                self.data.reserve(PAGE * 12);
            }
            self.data.reserve(
                starts.len()
                    + size_of_val(exits)
                    + s.data_refs.len() * size_of::<Reference>()
                    + s.const_vals.len() * size_of::<Constant>(),
            );
            self.data.extend(lengths);
            for e in exits {
                self.data
                    .extend_from_slice(bytemuck::bytes_of(&SideExit::pack(s.addr, e)));
            }
            for r in &s.data_refs {
                self.data
                    .extend_from_slice(bytemuck::bytes_of(&Reference::pack(s.addr, r)));
            }
            for v in &s.const_vals {
                self.data.extend_from_slice(bytemuck::bytes_of(&Constant {
                    tmp: v.tmp,
                    stmt_idx: v.stmt_idx,
                    value: v.value,
                }));
            }
            (u64::from(counts) << 32) | ((start as u64) << 8) | starts.len() as u64
        };
        let (next, kind) = match s.next {
            NextExpr::Const(c) => (c, Fields::CONST),
            NextExpr::Tmp(t) => (u64::from(t), Fields::TMP),
            NextExpr::Other => (0, 0),
        };
        let default = match s.default_exit_target {
            None => 0,
            Some(target) if target == next => Fields::DEFAULT,
            Some(_) => Fields::DISTINCT_DEFAULT,
        };
        let mut size = s.size as u16;
        let (next, jumpkind, kind) = if conditional {
            let target = if next == end {
                s.exits[0].dst
            } else {
                size |= Fields::INVERTED;
                next
            };
            (target, s.exits[0].stmt_idx as u32, Fields::CONDITIONAL)
        } else {
            (next, s.jumpkind, kind)
        };
        let fields = Fields {
            next,
            distinct: s.default_exit_target.unwrap_or(0),
            jumpkind,
            size,
            instructions: s.instructions as u8,
            flags: kind
                | default
                | (u8::from(s.is_noop_block) * Fields::NOOP)
                | (u8::from(s.only_imarks) * Fields::IMARKS)
                | (u8::from(s.uses_x87_stack) * Fields::X87)
                | (u8::from(s.projected) * Fields::PROJECTED),
        };
        self.entries[self.len] = Header::pack(s.addr, span, fields, &mut self.wide);
        self.len += 1;
    }

    fn get(&self, i: usize, addr: u64) -> Option<LiftSummary> {
        let mut out = LiftSummary::scratch();
        self.read(i, addr, &mut out, None)?;
        Some(out)
    }

    fn read(
        &self,
        i: usize,
        addr: u64,
        out: &mut LiftSummary,
        lengths: Option<&mut Vec<u8>>,
    ) -> Option<Instructions> {
        if i >= self.len || self.taken & (1 << i) != 0 {
            return None;
        }
        let row = self.entries.get(i)?;
        let n = row.span as u8;
        let inline;
        let (sizes, mut rest, counts) = if n >= INLINE {
            inline = row.span.to_le_bytes();
            (&inline[1..1 + (n - INLINE) as usize], &[][..], 0)
        } else {
            let start = (row.span as u32 >> 8) as usize;
            let (sizes, rest) = self.data[start..].split_at(n as usize);
            (sizes, rest, (row.span >> 32) as u32)
        };
        let row = row.fields(addr, &self.wide);
        out.addr = addr;
        out.size = (row.size & !Fields::INVERTED).into();
        out.exits.clear();
        let default = if row.flags & Fields::CONDITIONAL == Fields::CONDITIONAL {
            let end = addr.wrapping_add(u64::from(out.size));
            let (dst, next) = if row.size & Fields::INVERTED == 0 {
                (row.next, end)
            } else {
                (end, row.next)
            };
            out.jumpkind = IJK_BORING;
            out.next = NextExpr::Const(next);
            out.exits.push(Exit {
                dst,
                ins_addr: addr.wrapping_add(u64::from(*sizes.last()?)),
                stmt_idx: row.jumpkind as i32,
                jumpkind: IJK_BORING,
            });
            next
        } else {
            out.jumpkind = row.jumpkind;
            out.next = row.next();
            row.next
        };
        out.is_noop_block = row.flags & Fields::NOOP != 0;
        out.only_imarks = row.flags & Fields::IMARKS != 0;
        out.uses_x87_stack = row.flags & Fields::X87 != 0;
        out.projected = row.flags & Fields::PROJECTED != 0;
        out.instructions = row.instructions.into();
        out.instruction_addresses.clear();
        let mut instructions = Instructions::Full;
        if let Some(sink) = lengths {
            debug_assert!(sink.is_empty());
            sink.extend_from_slice(sizes);
            if let Some(offset) = sink.last_mut() {
                if *offset != u8::MAX {
                    instructions = Instructions::Packed {
                        last: addr.wrapping_add(u64::from(*offset)),
                    };
                }
                *offset = 0;
            }
        }
        if instructions == Instructions::Full {
            // The last byte contributes to no instruction address.
            Instructions::expand(out, sizes);
        }
        out.default_exit_target = if row.flags & Fields::DISTINCT_DEFAULT != 0 {
            Some(row.distinct)
        } else {
            (row.flags & Fields::DEFAULT != 0).then_some(default)
        };
        // Always clear the previous block, even when the lengths are
        // inline and there is no payload to read. Empty lists consume
        // no bytes and need no iterator or capacity check.
        out.data_refs.clear();
        out.const_vals.clear();
        if counts & 1023 != 0 {
            out.exits.extend(
                items::<SideExit>(&mut rest, (counts & 1023) as usize).map(|e| e.expand(addr)),
            );
        }
        if (counts >> 10) & 2047 != 0 {
            out.data_refs.extend(
                items::<Reference>(&mut rest, ((counts >> 10) & 2047) as usize)
                    .map(|r| r.expand(addr)),
            );
        }
        if counts >> 21 != 0 {
            out.const_vals.extend(
                items::<Constant>(&mut rest, (counts >> 21) as usize).map(|v| ConstVal {
                    tmp: v.tmp,
                    stmt_idx: v.stmt_idx,
                    value: v.value,
                }),
            );
        }
        out.mips_gp = None;
        Some(instructions)
    }
}

#[derive(Default)]
pub(super) struct Tile {
    pages: Vec<Option<Box<Page>>>,
    pub(super) len: usize,
}

impl Tile {
    pub(super) fn accepts(s: &LiftSummary) -> bool {
        s.mips_gp.is_none()
            && s.size <= VEX_IRSB_MAX_SIZE
            && s.instructions <= u8::MAX as u32
            && s.instruction_addresses.len() <= MAX_INST_ADDRS
            && s.exits.len() <= MAX_EXITS
            && s.exits.iter().all(|e| SideExit::fits(s.addr, e))
            && s.data_refs.len() <= MAX_DATA_REFS
            && s.data_refs.iter().all(|r| Reference::fits(s.addr, r))
            && s.const_vals.len() <= MAX_CONST_VALS
            && s.instruction_addresses.first().is_none_or(|&a| a == s.addr)
            && s.instruction_addresses
                .windows(2)
                .all(|w| w[1].wrapping_sub(w[0]) <= u8::MAX as u64)
    }

    pub(super) fn push(&mut self, summary: &LiftSummary, storage: &Storage) {
        let directory = self.pages.capacity();
        if self.len.is_multiple_of(PAGE) {
            self.pages.push(Some(Box::default()));
        }
        let extra = (self.pages.capacity() - directory) * size_of::<Option<Box<Page>>>();
        let page = self.pages.last_mut().unwrap().as_mut().unwrap();
        let old = if page.len == 0 { 0 } else { page.bytes() };
        page.push(summary);
        storage.resize(old, page.bytes() + extra);
        self.len += 1;
    }

    pub(super) fn get(&self, index: usize, addr: u64) -> Option<LiftSummary> {
        self.pages
            .get(index / PAGE)?
            .as_ref()?
            .get(index % PAGE, addr)
    }

    #[cfg(test)]
    fn take(&mut self, index: usize, addr: u64, storage: &Storage) -> Option<LiftSummary> {
        let mut s = LiftSummary::scratch();
        self.take_into(index, addr, storage, &mut s, None)?;
        Some(s)
    }

    pub(super) fn take_into(
        &mut self,
        index: usize,
        addr: u64,
        storage: &Storage,
        out: &mut LiftSummary,
        lengths: Option<&mut Vec<u8>>,
    ) -> Option<Instructions> {
        let slot = self.pages.get_mut(index / PAGE)?;
        let page = slot.as_mut()?;
        let row = index % PAGE;
        let instructions = page.read(row, addr, out, lengths)?;
        page.taken |= 1 << row;
        // Reclaim fully consumed pages without changing other published indices.
        if page.taken == u32::MAX {
            let bytes = page.bytes();
            *slot = None;
            storage.resize(bytes, 0);
        }
        Some(instructions)
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::example;
    use super::*;
    #[test]
    fn ordinary_headers_only_spill_outside_their_exact_ranges() {
        let mut wide = Vec::new();
        let addr = u64::MAX - 4;
        for (offset, kind, count, spill) in [
            (i32::MIN as i64, 0x3fff, 7, false),
            (i32::MAX as i64, 0, 7, false),
            (-1, 0x4000, 7, true),
            (1, 0x3fff, 6, true),
            (i32::MAX as i64 + 1, 0x3fff, 7, true),
            (i32::MIN as i64 - 1, 1, 7, true),
        ] {
            let fields = Fields {
                flags: Fields::CONDITIONAL | Fields::DEFAULT | Fields::PROJECTED,
                jumpkind: kind,
                size: VEX_IRSB_MAX_SIZE as u16 | Fields::INVERTED,
                instructions: count,
                next: addr.wrapping_add_signed(offset),
                distinct: 0,
            };
            let header = Header::pack(addr, u64::from(INLINE + 7), fields, &mut wide);
            assert_eq!(header.layout & Header::WIDE != 0, spill);
            let out = header.fields(addr, &wide);
            assert_eq!(out.flags, fields.flags);
            assert_eq!(out.jumpkind, fields.jumpkind);
            assert_eq!(out.size, fields.size);
            assert_eq!(out.instructions, count);
            assert_eq!(out.next, fields.next);
        }
    }

    #[test]
    fn stored_headers_preserve_the_exit_and_expression_independently() {
        assert_eq!(size_of::<Fields>(), 24);
        assert_eq!(size_of::<Header>(), 16);
        assert_eq!(size_of::<SideExit>(), 16);
        let mut page = Page::default();
        for next in [
            NextExpr::Const(u64::MAX),
            NextExpr::Tmp(u32::MAX),
            NextExpr::Other,
        ] {
            for default in [None, Some(0), Some(0x1_2345_6789)] {
                let mut s = example();
                s.next = next;
                s.default_exit_target = default;
                s.projected = default.is_some();
                s.only_imarks = next == NextExpr::Other;
                s.is_noop_block = default.is_none();
                s.uses_x87_stack = matches!(next, NextExpr::Tmp(_));
                page.push(&s);
                let decoded = page.get(page.len - 1, s.addr).unwrap();
                assert_eq!(decoded.next, next);
                assert_eq!(decoded.default_exit_target, default);
                assert_eq!(decoded.only_imarks, s.only_imarks);
                assert_eq!(decoded.projected, s.projected);
                assert_eq!(decoded.is_noop_block, s.is_noop_block);
                assert_eq!(decoded.uses_x87_stack, s.uses_x87_stack);
            }
        }
    }

    #[test]
    fn short_conditional_keeps_fallthrough_and_side_exit_inline() {
        let mut page = Page::default();
        let mut s = example();
        s.exits[0].stmt_idx = i32::MIN;
        for (dst, next) in [(u64::MAX, 0x4003), (0x4003, u64::MAX), (0x4003, 0x4003)] {
            s.exits[0].dst = dst;
            s.next = NextExpr::Const(next);
            for default in [None, Some(0x4003), Some(u64::MAX)] {
                s.default_exit_target = default;
                page.push(&s);
                assert!(page.data.is_empty());
                let mut out = LiftSummary::scratch();
                let mut lengths = Vec::new();
                let mut packed = page
                    .read(page.len - 1, s.addr, &mut out, Some(&mut lengths))
                    .unwrap();
                assert_eq!(packed, Instructions::Packed { last: 0x4001 });
                assert_eq!(lengths, [1, 0]);
                packed.materialize(&mut out, &lengths);
                assert_eq!(out.instruction_addresses, s.instruction_addresses);
                assert_eq!(out.next, s.next);
                assert_eq!(out.jumpkind, IJK_BORING);
                assert_eq!(out.default_exit_target, default);
                assert_eq!(out.exits.len(), 1);
                assert_eq!(out.exits[0].ins_addr, 0x4001);
                assert_eq!(out.size, s.size);
                assert_eq!(out.exits[0].dst, dst);
                assert_eq!(out.exits[0].stmt_idx, i32::MIN);
            }
        }
        s.exits[0].ins_addr = s.addr;
        page.push(&s);
        assert!(!page.data.is_empty());
        assert_eq!(
            page.get(page.len - 1, s.addr).unwrap().exits[0].ins_addr,
            s.addr
        );
    }

    #[test]
    fn long_conditional_shares_the_payload_with_references() {
        let mut page = Page::default();
        let mut s = example();
        s.instruction_addresses = (s.addr..s.addr + 16).collect();
        s.instructions = 16;
        s.size = 16;
        s.exits[0].ins_addr = s.addr + 15;
        s.exits[0].stmt_idx = -3;
        s.exits[0].dst = s.addr + 16;
        s.next = NextExpr::Const(0x5000);
        s.default_exit_target = Some(0x5001);
        s.data_refs.push(DataRef {
            ins_addr: s.addr + 1,
            data_addr: u64::MAX,
            data_size: 4,
            data_type: 1,
            stmt_idx: -1,
        });
        s.const_vals.push(ConstVal {
            tmp: -1,
            stmt_idx: 12,
            value: 7,
        });
        page.push(&s);
        assert_eq!(
            page.data.len(),
            16 + size_of::<Reference>() + size_of::<Constant>()
        );
        let out = page.get(0, s.addr).unwrap();
        assert_eq!(out.instruction_addresses, s.instruction_addresses);
        assert_eq!(out.next, s.next);
        assert_eq!(out.default_exit_target, s.default_exit_target);
        assert_eq!(out.exits.len(), 1);
        assert_eq!(out.exits[0].dst, s.addr + 16);
        assert_eq!(out.exits[0].ins_addr, s.addr + 15);
        assert_eq!(out.exits[0].stmt_idx, -3);
        assert_eq!(out.data_refs[0].data_addr, u64::MAX);
        assert_eq!(out.const_vals[0].value, 7);
    }

    #[test]
    fn extra_defaults_and_side_exits_survive_out_of_order_reads() {
        let mut s = example();
        let mut page = Page::default();
        s.exits[0].stmt_idx = i32::MIN;
        s.exits[0].ins_addr = s.addr + u64::from(u16::MAX);
        s.exits[0].dst = u64::MAX;
        s.exits[0].jumpkind = u32::from(u16::MAX);
        page.push(&s);
        assert!(page.wide.is_empty());
        for i in 1..PAGE {
            s.default_exit_target = Some(i as u64);
            page.push(&s);
        }
        for i in (0..PAGE).rev() {
            let decoded = page.get(i, s.addr).unwrap();
            assert_eq!(
                decoded.default_exit_target,
                Some(if i == 0 { s.addr + 3 } else { i as u64 })
            );
            let exit = &decoded.exits[0];
            assert_eq!(exit.ins_addr, s.exits[0].ins_addr);
            assert_eq!(exit.dst, u64::MAX);
            assert_eq!(exit.stmt_idx, i32::MIN);
            assert_eq!(exit.jumpkind, s.exits[0].jumpkind);
        }
        s.exits[0].jumpkind += 1;
        assert!(!Tile::accepts(&s));
        s.exits[0].jumpkind -= 1;
        s.exits[0].ins_addr += 1;
        assert!(!Tile::accepts(&s));
    }

    #[test]
    fn page_offsets_cover_full_results_in_reverse_order() {
        let mut page = Page::default();
        let mut s = example();
        s.instruction_addresses = (0..MAX_INST_ADDRS).map(|n| s.addr + n as u64).collect();
        s.instructions = MAX_INST_ADDRS as u32;
        s.size = s.instructions;
        let e = s.exits[0].clone();
        s.exits.resize(MAX_EXITS, e);
        s.data_refs.resize(
            MAX_DATA_REFS,
            DataRef {
                ins_addr: s.addr + 1,
                data_addr: u64::MAX,
                data_size: -1,
                data_type: 0xffff,
                stmt_idx: -1,
            },
        );
        s.const_vals.resize(
            MAX_CONST_VALS,
            ConstVal {
                tmp: -1,
                stmt_idx: i32::MIN,
                value: 0,
            },
        );
        for j in 0..PAGE {
            s.const_vals[MAX_CONST_VALS - 1].value = j as u64;
            s.data_refs[MAX_DATA_REFS - 1].data_addr = !j as u64;
            s.exits[MAX_EXITS - 1].dst = j as u64;
            page.push(&s);
        }
        for j in (0..PAGE).rev() {
            let r = page.get(j, s.addr).unwrap();
            assert_eq!(r.instruction_addresses, s.instruction_addresses);
            assert_eq!(r.exits.len(), MAX_EXITS);
            assert_eq!(r.exits.last().unwrap().dst, j as u64);
            assert_eq!(r.data_refs.len(), MAX_DATA_REFS);
            assert_eq!(r.data_refs.last().unwrap().data_addr, !j as u64);
            assert_eq!(r.const_vals.len(), MAX_CONST_VALS);
            let last = r.const_vals.last().unwrap();
            assert_eq!(
                (last.tmp, last.stmt_idx, last.value),
                (-1, i32::MIN, j as u64)
            );
        }
    }

    #[test]
    fn oversized_reference_fields_require_a_normal_lift() {
        let mut s = example();
        let mut r = DataRef {
            data_addr: u64::MAX,
            data_size: -1,
            data_type: 0xffff,
            stmt_idx: -1,
            ins_addr: s.addr + 1,
        };
        assert!(Reference::fits(s.addr, &r));
        let saved = Reference::pack(s.addr, &r).expand(s.addr);
        assert_eq!((saved.data_size, saved.stmt_idx), (-1, -1));
        assert_eq!(saved.data_type, 0xffff);
        assert_eq!(saved.ins_addr, s.addr + 1);
        r.ins_addr = s.addr - 1;
        assert!(!Reference::fits(s.addr, &r));
        r.ins_addr = s.addr;
        r.data_type += 1;
        s.data_refs.push(r);
        assert!(!Tile::accepts(&s));
    }

    #[test]
    fn inline_lengths_do_not_consume_page_bytes_or_shift_other_spans() {
        let mut page = Page::default();
        for n in [8, 0, 1, 2, 3, 4, 5, 6, 7, 8] {
            let mut s = example();
            s.exits.clear();
            s.const_vals.clear();
            s.data_refs.clear();
            s.instruction_addresses = (0..n).map(|i| s.addr + 3 * i).collect();
            let before = page.data.len();
            page.push(&s);
            assert_eq!(
                page.data.len() - before,
                if n <= 7 { 0 } else { n as usize }
            );
            let out = page.get(page.len - 1, s.addr).unwrap();
            assert_eq!(out.instruction_addresses, s.instruction_addresses);
        }
    }

    #[test]
    fn graph_lengths_and_reused_summary_round_trip() {
        let mut page = Page::default();
        let mut first = example();
        first.const_vals.push(ConstVal {
            tmp: 2,
            stmt_idx: -3,
            value: 4,
        });
        first.data_refs.push(DataRef {
            data_addr: 1,
            data_size: 2,
            data_type: 3,
            stmt_idx: 4,
            ins_addr: first.addr,
        });
        page.push(&first);
        let mut next = example();
        next.exits.clear();
        next.size = 258;
        next.instruction_addresses =
            smallvec::smallvec![next.addr, next.addr + 255, next.addr + 257];
        next.instructions = 3;
        page.push(&next);
        let mut result = LiftSummary::scratch();
        let mut lengths = Vec::new();
        let mut form = page
            .read(0, first.addr, &mut result, Some(&mut lengths))
            .unwrap();
        assert_eq!(
            form,
            Instructions::Packed {
                last: first.addr + 1
            }
        );
        assert!(result.instruction_addresses.is_empty());
        form.materialize(&mut result, &lengths);
        form.materialize(&mut result, &lengths);
        assert_eq!(result.instruction_addresses, first.instruction_addresses);
        assert_eq!(lengths, [1, 0]);
        assert_eq!(result.exits.len(), 1);
        assert_eq!(result.const_vals.len(), 1);
        assert_eq!(result.data_refs.len(), 1);
        lengths.clear();
        let form = page
            .read(1, next.addr, &mut result, Some(&mut lengths))
            .unwrap();
        assert_eq!(form, Instructions::Full);
        assert_eq!(result.instruction_addresses, next.instruction_addresses);
        assert_eq!(lengths, [255, 2, 0]);
        assert!(
            result.exits.is_empty() && result.const_vals.is_empty() && result.data_refs.is_empty()
        );
        next.instruction_addresses[1] += 1;
        assert!(!Tile::accepts(&next));
        next.instruction_addresses[1] -= 1;
        next.instruction_addresses[0] += 1;
        assert!(!Tile::accepts(&next));
    }

    #[test]
    fn packed_last_instruction_boundaries() {
        let mut output = LiftSummary::scratch();
        let mut sink = vec![];
        for addr in [0x1000, u64::MAX - 10] {
            for last in [0, 14, 254, 255, 256, 382] {
                let mut s = example();
                s.exits.clear();
                s.addr = addr;
                s.size = last + 1;
                s.instruction_addresses = (0..last)
                    .step_by(13)
                    .chain([last])
                    .map(|off| addr.wrapping_add(u64::from(off)))
                    .collect();
                s.instructions = s.instruction_addresses.len() as u32;
                let mut page = Page::default();
                page.push(&s);
                sink.clear();
                let mut format = page.read(0, addr, &mut output, Some(&mut sink)).unwrap();
                assert_eq!(format == Instructions::Full, last >= 255);
                assert_eq!(sink.last(), Some(&0));
                assert_eq!(sink.len(), s.instructions as usize);
                format.materialize(&mut output, &sink);
                assert_eq!(s.instruction_addresses, output.instruction_addresses);
                assert_eq!(
                    page.get(0, addr).unwrap().instruction_addresses,
                    output.instruction_addresses
                );
            }
        }
    }

    #[test]
    fn tile_allows_one_consumer_at_every_offset() {
        let mut tile = Tile::default();
        let storage = Storage::default();
        for i in 0..(PAGE * 3 + 2) {
            let mut s = example();
            s.jumpkind = i as u32;
            if i % 3 == 1 {
                s.const_vals.push(ConstVal {
                    tmp: 21,
                    stmt_idx: 20,
                    value: i as u64,
                });
                s.data_refs.push(DataRef {
                    data_addr: 44,
                    data_size: 8,
                    data_type: 3,
                    stmt_idx: 13,
                    ins_addr: s.addr,
                });
            }
            tile.push(&s, &storage);
        }
        assert!(tile.get(tile.len, 0x4000).is_none());
        let peak = storage.peak.load(Ordering::Relaxed);
        assert!(storage.bytes.load(Ordering::Relaxed) <= peak);
        for i in (0..tile.len).rev() {
            let s = tile.take(i, 0x4000, &storage).unwrap();
            assert_eq!(s.jumpkind, i as u32);
            assert_eq!(s.instruction_addresses.as_slice(), [0x4000, 0x4001]);
            assert_eq!(s.exits[0].dst, 0x4010);
            assert_eq!(s.data_refs.len(), usize::from(i % 3 == 1));
            assert_eq!(
                s.const_vals.first().map(|v| v.value),
                (i % 3 == 1).then_some(i as u64)
            );
            assert!(tile.take(i, 0x4000, &storage).is_none());
        }
        assert!(storage.bytes.load(Ordering::Relaxed) < peak / 2);
        assert!(tile.get(tile.len, 0x4000).is_none());
    }
}
