//! Compact temporary function graphs. Exports always use the canonical graph format.
use super::*;

// Private spill records can encode recurring combinations of attributes
// with one discriminant. Keep the exact presence bits and both Option
// tags for all other edges, including attributes explicitly set to None.
#[derive(Serialize, Deserialize)]
enum SpillEdge {
    Transition(u64, i64),
    Outside(u64, i64),
    Call(u64, i64),
    ConfirmedReturn,
    Return,
    Other(Edge),
}

impl SpillEdge {
    const JUMP: u8 = PRESENT_TYPE | PRESENT_OUTSIDE | PRESENT_INS_ADDR | PRESENT_STMT_IDX;
    const CALL: u8 = PRESENT_TYPE | PRESENT_INS_ADDR | PRESENT_STMT_IDX;
    const RETURN: u8 = PRESENT_TYPE | PRESENT_OUTSIDE;
    const CONFIRMED: u8 = Self::RETURN | PRESENT_CONFIRMED;

    fn pack(e: Edge) -> Self {
        match (
            e.kind,
            e.present,
            e.outside,
            e.confirmed,
            e.ins_addr,
            e.stmt_idx,
        ) {
            (EdgeKind::Transition, Self::JUMP, false, false, Some(i), Some(s)) => {
                Self::Transition(i, s)
            }
            (EdgeKind::Transition, Self::JUMP, true, false, Some(i), Some(s)) => {
                Self::Outside(i, s)
            }
            (EdgeKind::Call, Self::CALL, false, false, Some(i), Some(s)) => Self::Call(i, s),
            (EdgeKind::FakeReturn, Self::CONFIRMED, false, true, None, None) => {
                Self::ConfirmedReturn
            }
            (EdgeKind::Return, Self::RETURN, false, false, None, None) => Self::Return,
            _ => Self::Other(e),
        }
    }

    fn restore(self) -> Edge {
        let (kind, present, outside, confirmed, ins_addr, stmt_idx) = match self {
            Self::Transition(i, s) => (
                EdgeKind::Transition,
                Self::JUMP,
                false,
                false,
                Some(i),
                Some(s),
            ),
            Self::Outside(i, s) => (
                EdgeKind::Transition,
                Self::JUMP,
                true,
                false,
                Some(i),
                Some(s),
            ),
            Self::Call(i, s) => (EdgeKind::Call, Self::CALL, false, false, Some(i), Some(s)),
            Self::ConfirmedReturn => (
                EdgeKind::FakeReturn,
                Self::CONFIRMED,
                false,
                true,
                None,
                None,
            ),
            Self::Return => (EdgeKind::Return, Self::RETURN, false, false, None, None),
            Self::Other(e) => return e,
        };
        Edge {
            kind,
            present,
            outside,
            confirmed,
            ins_addr,
            stmt_idx,
        }
    }
}

/// Freshly built graphs already use their wire node IDs. Read adjacency
/// in public edge order without building a second vector of edge records.
struct WireEdges<'a, const RELATIVE: bool>(&'a FunctionGraph);
impl<const RELATIVE: bool> Serialize for WireEdges<'_, RELATIVE> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(self.0.n_edges as usize))?;
        for e in self.0.all_edges() {
            let mut row = (e.src, e.dst, e.edge(self.0));
            if RELATIVE {
                row.2.ins_addr = row.2.ins_addr.map(|a| relative(a, self.0.func_addr));
                seq.serialize_element(&(row.0, row.1, SpillEdge::pack(row.2)))?;
            } else {
                seq.serialize_element(&row)?;
            }
        }
        seq.end()
    }
}

// The runtime DB can avoid generating three redundant address indexes
// for a graph with one record per address and implicit local order.
// The same graph can be exported as its ordinary v2 Payload on demand.
#[derive(Serialize, Deserialize)]
enum SpillNode {
    Block(i64, u32),
    FlaggedBlock(i64, u32, u8),
    Callee(i64),
    Other {
        offset: i64,
        size: u32,
        kind: NodeKind,
        flags: u8,
        delta: i32,
        properties: u8,
    },
}

impl SpillNode {
    fn pack(node: &Node, base: u64, delta: i32, registered: bool, local: bool) -> Self {
        let offset = node.addr.wrapping_sub(base) as i64;
        if delta == 0 && !node.thumb() {
            if node.kind == NodeKind::Block && local && registered {
                return if node.flags == 0 {
                    Self::Block(offset, node.size)
                } else {
                    Self::FlaggedBlock(offset, node.size, node.flags)
                };
            }
            if node.kind == NodeKind::Func
                && !local
                && !registered
                && node.size == 0
                && node.flags == 0
            {
                return Self::Callee(offset);
            }
        }
        Self::Other {
            offset,
            size: node.size,
            kind: node.kind,
            flags: node.flags,
            delta,
            properties: u8::from(node.thumb())
                | (u8::from(registered) << 1)
                | (u8::from(local) << 2),
        }
    }

    fn restore(self, base: u64) -> (NodeRec, bool, bool) {
        let (offset, size, kind, flags, delta, properties) = match self {
            Self::Block(off, size) => (off, size, NodeKind::Block, 0, 0, 6),
            Self::FlaggedBlock(off, size, flags) => (off, size, NodeKind::Block, flags, 0, 6),
            Self::Callee(off) => (off, 0, NodeKind::Func, 0, 0, 0),
            Self::Other {
                offset,
                size,
                kind,
                flags,
                delta,
                properties,
            } => (offset, size, kind, flags, delta, properties),
        };
        (
            NodeRec {
                addr: base.wrapping_add_signed(offset),
                size,
                kind,
                flags,
                delta,
                thumb: properties & 1 != 0,
                in_graph: true,
            },
            properties & 2 != 0,
            properties & 4 != 0,
        )
    }
}

// Zigzag offsets keep both sides of a function small when the wire
// field is unsigned. Wrapping arithmetic retains all 64 address bits.
fn relative(addr: u64, base: u64) -> u64 {
    let delta = addr.wrapping_sub(base);
    (delta << 1) ^ ((delta as i64 >> 63) as u64)
}
fn absolute(off: u64, base: u64) -> u64 {
    base.wrapping_add((off >> 1) ^ (off & 1).wrapping_neg())
}

/// Store call sites using the relative offsets of the temporary
/// wire format. Ordinary addresses and both optional targets fit in
/// three words. Keep full-width offsets (including the None sentinel)
/// lossless for distant functions and user edits.
#[derive(Clone)]
pub(super) enum CallSite {
    Near(u32, u32, u32),
    Far(Box<(u64, Option<u64>, Option<u64>)>),
}

const _: () = assert!(size_of::<CallSite>() <= 16);

impl Serialize for CallSite {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.offsets().serialize(serializer)
    }
}

impl CallSite {
    const NONE: u32 = u32::MAX;

    pub(super) fn new(base: u64, addr: u64, target: Option<u64>, ret: Option<u64>) -> Self {
        let encode = |v| relative(v, base);
        let (a, t, r) = (encode(addr), target.map(encode), ret.map(encode));
        if a <= u64::from(u32::MAX)
            && t.is_none_or(|v| v < u64::from(Self::NONE))
            && r.is_none_or(|v| v < u64::from(Self::NONE))
        {
            Self::Near(
                a as u32,
                t.map_or(Self::NONE, |v| v as u32),
                r.map_or(Self::NONE, |v| v as u32),
            )
        } else {
            Self::Far(Box::new((a, t, r)))
        }
    }

    fn offsets(&self) -> (u64, Option<u64>, Option<u64>) {
        let decode = |v| (v != Self::NONE).then_some(u64::from(v));
        match *self {
            Self::Near(a, t, r) => (u64::from(a), decode(t), decode(r)),
            Self::Far(ref v) => **v,
        }
    }

    pub(super) fn address(&self, base: u64) -> u64 {
        absolute(self.offsets().0, base)
    }

    pub(super) fn values(&self, base: u64) -> (u64, Option<u64>, Option<u64>) {
        let (addr, target, ret) = self.offsets();
        let decode = |v| absolute(v, base);
        (decode(addr), target.map(decode), ret.map(decode))
    }
}

struct SpillNodes<'a>(&'a FunctionGraph, bool);
impl Serialize for SpillNodes<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let nodes = &self.0.nodes;
        let mut seq = serializer.serialize_seq(Some(nodes.len()))?;
        for (i, node) in nodes.iter().enumerate() {
            let (registered, local) = if self.1 {
                let r = self.0.record(i);
                (r.has_size(self.0), r.local != NIL)
            } else {
                // Explicit maps override both bits. Keep the common block tag.
                let block = node.kind == NodeKind::Block;
                (block, block)
            };
            seq.serialize_element(&SpillNode::pack(
                node,
                self.0.func_addr,
                node.delta(self.0, i as u32),
                registered,
                local,
            ))?;
        }
        seq.end()
    }
}

#[derive(Deserialize)]
struct SpillPayload {
    func_addr: u64,
    nodes: Vec<SpillNode>,
    edges: Vec<(u32, u32, SpillEdge)>,
    startpoint: Option<u32>,
    call_sites: Vec<(u64, Option<u64>, Option<u64>)>,
    indexes: SpillIndexes,
}

// A late registration changes local order but need not create aliases.
// Keep the existing tags for derivable (0) and independent (1) indexes.
#[derive(Serialize, Deserialize)]
enum SpillIndexes<T = Vec<(u64, u32)>, I = Vec<u32>> {
    Derived,
    Explicit { local_at: T, blocks: T, sizes: T },
    Ordered(I),
}

impl GraphEncoder {
    pub(crate) fn spill(
        &mut self,
        g: &FunctionGraph,
        out: &mut Vec<u8>,
    ) -> Result<bool, postcard::Error> {
        if g.side
            .as_ref()
            .is_some_and(|s| !s.node_bytes.is_empty() || !s.discs.is_empty())
            || g.nodes.iter().any(|n| !n.in_graph())
        {
            self.encode(g, out)?;
            return Ok(false);
        }
        out.clear();
        let p = &mut self.payload;
        // Derive the two sorted address maps only when they exactly
        // match the serialized block metadata. Preserve late registrations.
        let simple = g.addrs.is_empty()
            || g.addrs.len() == g.nodes.len()
                && g.addrs.iter().zip(&g.nodes).enumerate().all(|(i, (r, n))| {
                    let idx = i as u32;
                    r.head == idx
                        && r.addr == n.addr
                        && n.bits & N_ALIAS == 0
                        && (r.local == NIL || r.local == idx)
                        && (!r.has_size(g) || r.size == n.size)
                        && r.block
                            == if r.has_size(g) && n.kind == NodeKind::Block {
                                idx
                            } else {
                                NIL
                            }
                });
        let indexes = if simple {
            if g.locals.is_sorted() {
                SpillIndexes::Derived
            } else {
                SpillIndexes::Ordered(g.locals.as_slice())
            }
        } else {
            p.local_at.clear();
            p.local_at
                .extend(g.local_iter().map(|(a, i)| (relative(a, g.func_addr), i)));
            p.addr_to_block.clear();
            p.block_sizes.clear();
            for r in &g.addrs {
                let key = relative(r.addr, g.func_addr);
                if r.block != NIL {
                    p.addr_to_block.push((key, r.block));
                }
                if r.has_size(g) {
                    p.block_sizes.push((key, r.size));
                }
            }
            SpillIndexes::Explicit {
                local_at: &p.local_at,
                blocks: &p.addr_to_block,
                sizes: &p.block_sizes,
            }
        };
        let data = (
            g.func_addr,
            SpillNodes(g, simple),
            WireEdges::<true>(g),
            g.startpoint,
            g.call_sites.as_slice(),
            indexes,
        );
        *out = postcard::to_extend(&data, std::mem::take(out))?;
        Ok(true)
    }

    pub(crate) fn expand_spill(data: &mut Vec<u8>) -> Result<(), postcard::Error> {
        let (packed, rest) = postcard::take_from_bytes::<SpillPayload>(data)?;
        if !rest.is_empty() {
            return Err(postcard::Error::DeserializeBadEncoding);
        }
        let mut p = Payload {
            func_addr: packed.func_addr,
            edges: packed
                .edges
                .into_iter()
                .map(|(u, v, edge)| {
                    let mut edge = edge.restore();
                    edge.ins_addr = edge.ins_addr.map(|a| absolute(a, packed.func_addr));
                    (u, v, edge)
                })
                .collect(),
            startpoint: packed.startpoint,
            call_sites: packed.call_sites,
            nodes: Vec::with_capacity(packed.nodes.len()),
            ..Default::default()
        };
        for (addr, target, ret) in &mut p.call_sites {
            *addr = absolute(*addr, p.func_addr);
            *target = target.map(|a| absolute(a, p.func_addr));
            *ret = ret.map(|a| absolute(a, p.func_addr));
        }
        for (i, row) in packed.nodes.into_iter().enumerate() {
            let (node, registered, local) = row.restore(p.func_addr);
            if matches!(packed.indexes, SpillIndexes::Derived) && local {
                p.local_at.push((node.addr, i as u32));
            }
            if !matches!(packed.indexes, SpillIndexes::Explicit { .. }) && registered {
                p.block_sizes.push((node.addr, node.size));
                if node.kind == NodeKind::Block {
                    p.addr_to_block.push((node.addr, i as u32));
                }
            }
            p.nodes.push(node);
        }
        let restore = |mut rows: Vec<(u64, u32)>| {
            for (key, _) in &mut rows {
                *key = absolute(*key, p.func_addr);
            }
            rows
        };
        match packed.indexes {
            SpillIndexes::Derived => (),
            SpillIndexes::Ordered(ids) => {
                p.local_at.reserve(ids.len());
                for id in ids {
                    let node = p
                        .nodes
                        .get(id as usize)
                        .ok_or(postcard::Error::DeserializeBadEncoding)?;
                    p.local_at.push((node.addr, id));
                }
            }
            SpillIndexes::Explicit {
                local_at,
                blocks,
                sizes,
            } => {
                p.local_at = restore(local_at);
                p.addr_to_block = restore(blocks);
                p.block_sizes = restore(sizes);
            }
        }
        p.addr_to_block.sort_unstable_by_key(|r| r.0);
        p.block_sizes.sort_unstable_by_key(|r| r.0);
        data.clear();
        data.push(FORMAT_VERSION);
        *data = postcard::to_extend(&p, std::mem::take(data))?;
        Ok(())
    }
}
