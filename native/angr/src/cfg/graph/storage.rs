//! The RuntimeDb owns opaque, temporary pages. Encode nearby IDs and
//! addresses as small signed differences to cut the number of bytes
//! copied to LMDB. The row order and public blobs stay intact.
use serde::{Deserialize, Serialize};

use super::{EdgeRec, NodeRec, Present, SResult, SegPayload, StoreError};

// Ten continuation bytes cannot begin a postcard vector length.
pub(super) const PREFIX: [u8; 10] = [0x80; 10];

// Wrapping subtraction and zigzag preserve all bit patterns, including
// sentinel values, addresses in other objects, and decreasing IDs.
fn relative<const DECODE: bool>(n: u32, origin: u32) -> u32 {
    if DECODE {
        origin.wrapping_add((n >> 1) ^ (0u32.wrapping_sub(n & 1)))
    } else {
        let d = n.wrapping_sub(origin);
        (d << 1) ^ ((d as i32 >> 31) as u32)
    }
}

fn relative64<const DECODE: bool>(n: u64, origin: u64) -> u64 {
    if DECODE {
        origin.wrapping_add((n >> 1) ^ (0u64.wrapping_sub(n & 1)))
    } else {
        let d = n.wrapping_sub(origin);
        (d << 1) ^ ((d as i64 >> 63) as u64)
    }
}

#[derive(Default)]
pub(super) struct Nodes {
    addr: u32,
    seq: u32,
    end: u32,
    flags: u16,
}

impl Nodes {
    pub(super) fn apply<const DECODE: bool>(&mut self, base: u64, row: &mut Option<NodeRec>) {
        if let Some(NodeRec::Live {
            addr_lo,
            next_at_addr,
            seq,
            ins_off,
            ins_len,
            func,
            ins_base,
            flags,
            ..
        }) = row
        {
            let addr = relative::<DECODE>(*addr_lo, self.addr);
            let order = relative::<DECODE>(*seq, self.seq);
            let offset = *ins_off ^ self.end;
            self.addr = if DECODE { addr } else { *addr_lo };
            self.seq = if DECODE { order } else { *seq };
            self.end = (if DECODE { offset } else { *ins_off }).wrapping_add(*ins_len);
            let ip = base | u64::from(self.addr);
            *ins_base ^= ip;
            *func = relative64::<DECODE>(*func, ip);
            *next_at_addr = !*next_at_addr;
            *addr_lo = addr;
            *seq = order;
            *ins_off = offset;
            let bits = *flags ^ self.flags;
            self.flags = if DECODE { bits } else { *flags };
            *flags = bits;
        }
    }
}

// An ordinary block starts at its instruction base, continues the instruction
// pool and has no address alias. After differencing those three fields are
// zero. A single bit usually distinguishes consecutive flag sets (call target).
#[derive(Serialize, Deserialize)]
pub(super) enum Node {
    Block {
        addr: u32,
        size: u8,
        len_flags: u8,
        func: u64,
    },
    Proxy(u32, u32),
    Empty,
    Full(NodeRec),
}

impl From<Option<NodeRec>> for Node {
    fn from(row: Option<NodeRec>) -> Self {
        match row {
            None => Self::Empty,
            Some(NodeRec::Proxy { slot, local }) => Self::Proxy(slot, local),
            Some(NodeRec::Live {
                addr_lo,
                size,
                next_at_addr: 0,
                seq: 2,
                ins_off: 0,
                ins_len,
                func,
                ins_base: 0,
                flags,
            }) if (0..=255).contains(&size) && ins_len < 128 && flags <= 1 => Self::Block {
                addr: addr_lo,
                size: size as u8,
                len_flags: ((ins_len << 1) as u8) | flags as u8,
                func,
            },
            Some(rec) => Self::Full(rec),
        }
    }
}

impl Node {
    fn expand(self) -> Option<NodeRec> {
        match self {
            Self::Empty => None,
            Self::Proxy(slot, local) => Some(NodeRec::Proxy { slot, local }),
            Self::Block {
                addr,
                size,
                len_flags,
                func,
            } => Some(NodeRec::Live {
                addr_lo: addr,
                size: i32::from(size),
                next_at_addr: 0,
                // Zigzag-encoded difference of +1.
                seq: 2,
                ins_off: 0,
                ins_len: u32::from(len_flags >> 1),
                func,
                ins_base: 0,
                flags: u16::from(len_flags & 1),
            }),
            Self::Full(rec) => Some(rec),
        }
    }
}

#[derive(Default)]
pub(super) struct Edges {
    src: u32,
    ins_addr: u64,
}

impl Edges {
    pub(super) fn apply<const DECODE: bool>(&mut self, (a, b, rec): &mut (u32, u32, EdgeRec)) {
        let src = relative::<DECODE>(*a, self.src);
        let ip = relative64::<DECODE>(rec.ins_addr, self.ins_addr);
        self.src = if DECODE { src } else { *a };
        self.ins_addr = if DECODE { ip } else { rec.ins_addr };
        *a = src;
        *b = relative::<DECODE>(*b, self.src);
        rec.ins_addr = ip;
    }
}

// Store presence, the two low jumpkind bits, the zigzag statement index
// and the remaining 14 jumpkind bits in one varint. The default statement
// (-2) and the first four interned jumpkinds fit together in a single byte.
#[derive(Serialize, Deserialize)]
pub(super) struct Edge(u32, u32, u64, u64);

impl From<(u32, u32, EdgeRec)> for Edge {
    fn from((src, dst, r): (u32, u32, EdgeRec)) -> Self {
        let kind = u64::from(r.jk);
        let stmt = u64::from(relative::<false>(r.stmt_idx as u32, 0));
        let meta =
            u64::from(r.present.bits()) | ((kind & 3) << 3) | (stmt << 5) | ((kind >> 2) << 37);
        Self(src, dst, r.ins_addr, meta)
    }
}

impl Edge {
    fn expand(self) -> SResult<(u32, u32, EdgeRec)> {
        let Self(src, dst, ins_addr, meta) = self;
        if meta >> 51 != 0 {
            return Err(StoreError::Corrupt("invalid edge metadata".into()));
        }
        let present = Present::from_bits(meta as u8);
        let jk = (((meta >> 3) & 3) | ((meta >> 37) << 2)) as u16;
        let stmt_idx = relative::<true>((meta >> 5) as u32, 0) as i32;
        Ok((
            src,
            dst,
            EdgeRec {
                ins_addr,
                stmt_idx,
                jk,
                present,
            },
        ))
    }
}

pub(super) fn unpack(base: u64, bytes: &[u8]) -> SResult<SegPayload> {
    let p: SegPayload<Node, Edge> =
        postcard::from_bytes(bytes).map_err(|e| StoreError::Corrupt(e.to_string()))?;
    let mut previous = Nodes::default();
    let nodes = p
        .nodes
        .into_iter()
        .map(|n| {
            let mut row = n.expand();
            previous.apply::<true>(base, &mut row);
            row
        })
        .collect();
    let mut previous = Edges::default();
    let edges = p
        .edges
        .into_iter()
        .map(|e| {
            let mut row = e.expand()?;
            previous.apply::<true>(&mut row);
            Ok(row)
        })
        .collect::<SResult<_>>()?;
    Ok(SegPayload {
        nodes,
        edges,
        ins_pool: p.ins_pool,
        names: p.names,
        spnames: p.spnames,
        manual: p.manual,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn private_nodes_restart_after_aliases_gaps_and_wrapping_offsets() {
        let base = 0x2000_0000_0000_0000u64;
        let mut encode = Nodes::default();
        let mut decode = Nodes::default();
        let mut compact = 0;
        let live = |addr_lo: u32, seq, ins_off, ins_len, flags, size, next_at_addr, ins_base| {
            Some(NodeRec::Live {
                addr_lo,
                seq,
                ins_off,
                ins_len,
                flags,
                size,
                next_at_addr,
                ins_base,
                func: u64::MAX - u64::from(addr_lo),
            })
        };
        for original in [
            live(1, 1, 0, 127, 1, 255, u32::MAX, base + 1),
            None,
            Some(NodeRec::Proxy {
                slot: u32::MAX,
                local: 0,
            }),
            live(1, 3, 127, 128, 0, -1, 0, base + 1),
            live(4, u32::MAX, u32::MAX, 4, u16::MAX, i32::MAX, u32::MAX, 0),
            live(2, 0, 3, 1, u16::MAX - 1, 0, u32::MAX, base + 2),
        ] {
            let mut row = original;
            encode.apply::<false>(base, &mut row);
            let node = Node::from(row);
            compact += usize::from(matches!(&node, Node::Block { .. }));
            let bytes = postcard::to_stdvec(&node).unwrap();
            let mut restored = postcard::from_bytes::<Node>(&bytes).unwrap().expand();
            decode.apply::<true>(base, &mut restored);
            assert_eq!(restored, original);
        }
        assert_eq!(compact, 2);
    }

    #[test]
    fn private_edges_preserve_every_field_and_reject_reserved_bits() {
        let mut encode = Edges::default();
        let mut decode = Edges::default();
        for present in Present::ALL {
            for stmt_idx in [i32::MIN, -2, -1, 0, 1, 2, i32::MAX] {
                for jk in [0, 1, 2, 3, 4, 7, u16::MAX] {
                    let original = (
                        u32::MAX - u32::from(jk),
                        stmt_idx as u32,
                        EdgeRec {
                            ins_addr: stmt_idx as u64,
                            stmt_idx,
                            jk,
                            present,
                        },
                    );
                    let mut row = original;
                    encode.apply::<false>(&mut row);
                    let bytes = postcard::to_stdvec(&Edge::from(row)).unwrap();
                    let mut restored = postcard::from_bytes::<Edge>(&bytes)
                        .unwrap()
                        .expand()
                        .unwrap();
                    decode.apply::<true>(&mut restored);
                    assert_eq!(restored, original);
                }
            }
        }
        assert!(Edge(0, 0, 0, 1 << 51).expand().is_err());
    }
}
