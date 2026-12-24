//! Packed storage for the transition graph of a `Function`.
//!
//! Exposed as `angr.rustylib.function_graph.FunctionGraph`.
//! Node ids are indices into the node table. Node IDs are stable for the lifetime of the graph.
//! `remove_node` only clears graph membership (and edges), so the ID maps (`local_at`, `addr_to_block`, ...)
//! keep pointing at the same records.

use std::sync::OnceLock;

use indexmap::IndexMap;
use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyType};
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

use crate::cfg::scan::signed_distance;
use crate::shared_borrow::SharedBorrow;

mod packed;
use packed::CallSite;

const FORMAT_VERSION: u8 = 2;
/// Version 2 followed by a sparse list of (remapped node id, discriminator) pairs.
const FORMAT_VERSION_DISC: u8 = 0x80 | FORMAT_VERSION;

/// Function graph edge attributes.
pub const PRESENT_TYPE: u8 = 1;
pub const PRESENT_OUTSIDE: u8 = 2;
pub const PRESENT_INS_ADDR: u8 = 4;
pub const PRESENT_STMT_IDX: u8 = 8;
pub const PRESENT_CONFIRMED: u8 = 16;

const SITE_RET: u8 = 1;
const SITE_JUMPOUT: u8 = 2;
const SITE_CALLOUT: u8 = 4;
const SITE_RETOUT: u8 = 8;
const EP_CALL: u8 = 16;
const EP_RETURN: u8 = 32;
const EP_TRANSITION: u8 = 64;
const EP_EXCEPTION: u8 = 128;

#[pyclass(eq, eq_int, module = "angr.rustylib.function_graph", name = "NodeKind")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NodeKind {
    #[pyo3(name = "BLOCK")]
    Block = 0,
    #[pyo3(name = "FUNC")]
    Func = 1,
    #[pyo3(name = "HOOK")]
    Hook = 2,
    #[pyo3(name = "SYSCALL")]
    Syscall = 3,
}

#[pyclass(eq, eq_int, module = "angr.rustylib.function_graph", name = "EdgeKind")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EdgeKind {
    #[pyo3(name = "TRANSITION")]
    Transition = 0,
    #[pyo3(name = "CALL")]
    Call = 1,
    #[pyo3(name = "FAKE_RETURN")]
    FakeReturn = 2,
    #[pyo3(name = "RETURN")]
    Return = 3,
    #[pyo3(name = "EXCEPTION")]
    Exception = 4,
    #[pyo3(name = "SYSCALL")]
    Syscall = 5,
}

impl EdgeKind {
    fn as_str(self) -> &'static str {
        match self {
            EdgeKind::Transition => "transition",
            EdgeKind::Call => "call",
            EdgeKind::FakeReturn => "fake_return",
            EdgeKind::Return => "return",
            EdgeKind::Exception => "exception",
            EdgeKind::Syscall => "syscall",
        }
    }
}

#[pyclass(eq, eq_int, module = "angr.rustylib.function_graph", name = "SiteKind")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SiteKind {
    #[pyo3(name = "RET")]
    Ret = 0,
    #[pyo3(name = "JUMPOUT")]
    Jumpout = 1,
    #[pyo3(name = "CALLOUT")]
    Callout = 2,
    #[pyo3(name = "RETOUT")]
    Retout = 3,
}

#[pyclass(
    eq,
    eq_int,
    module = "angr.rustylib.function_graph",
    name = "EndpointKind"
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EndpointKind {
    #[pyo3(name = "CALL")]
    Call = 0,
    #[pyo3(name = "RETURN")]
    Return = 1,
    #[pyo3(name = "TRANSITION")]
    Transition = 2,
    #[pyo3(name = "EXCEPTION")]
    Exception = 3,
}

macro_rules! enum_hash {
    ($ty:ident) => {
        #[pymethods]
        impl $ty {
            fn __hash__(&self) -> u64 {
                *self as u64
            }

            fn __int__(&self) -> u64 {
                *self as u64
            }
        }
    };
}

enum_hash!(NodeKind);
enum_hash!(EdgeKind);
enum_hash!(SiteKind);
enum_hash!(EndpointKind);

macro_rules! enum_from_py {
    ($ty:ident, $($v:literal => $variant:ident),+) => {
        impl<'py> FromPyObject<'_, 'py> for $ty {
            type Error = PyErr;

            fn extract(obj: pyo3::Borrowed<'_, 'py, PyAny>) -> Result<Self, Self::Error> {
                if let Ok(cell) = obj.cast::<$ty>() {
                    return Ok(*cell.borrow());
                }
                if let Ok(v) = obj.extract::<i64>() {
                    return match v {
                        $($v => Ok($ty::$variant),)+
                        _ => Err(PyValueError::new_err(format!(
                            "Unknown {} value: {}",
                            stringify!($ty),
                            v
                        ))),
                    };
                }
                Err(PyTypeError::new_err(format!(
                    "expected a {} or int",
                    stringify!($ty)
                )))
            }
        }
    };
}

enum_from_py!(NodeKind, 0 => Block, 1 => Func, 2 => Hook, 3 => Syscall);
enum_from_py!(EdgeKind, 0 => Transition, 1 => Call, 2 => FakeReturn, 3 => Return, 4 => Exception, 5 => Syscall);
enum_from_py!(SiteKind, 0 => Ret, 1 => Jumpout, 2 => Callout, 3 => Retout);
enum_from_py!(EndpointKind, 0 => Call, 1 => Return, 2 => Transition, 3 => Exception);

impl SiteKind {
    fn bit(self) -> u8 {
        match self {
            SiteKind::Ret => SITE_RET,
            SiteKind::Jumpout => SITE_JUMPOUT,
            SiteKind::Callout => SITE_CALLOUT,
            SiteKind::Retout => SITE_RETOUT,
        }
    }
}

impl EndpointKind {
    fn bit(self) -> u8 {
        match self {
            EndpointKind::Call => EP_CALL,
            EndpointKind::Return => EP_RETURN,
            EndpointKind::Transition => EP_TRANSITION,
            EndpointKind::Exception => EP_EXCEPTION,
        }
    }
}

type NodeKey = (NodeKind, u64, u32, bool);

const NIL: u32 = u32::MAX;

/// A node with more out-edges than this also has its out-edges in `Side::hub_edges`, so that looking up one of
/// its edges does not walk the whole list. Smaller nodes are walked. A tuning value.
const HUB_MIN_DEGREE: usize = 8;
/// A graph with at least this many addresses (or call sites) also indexes them in a hash map. Smaller tables are
/// scanned. A tuning value.
const INDEX_MIN_LEN: usize = 16;

const N_THUMB: u8 = 1;
const N_IN_GRAPH: u8 = 2;
const N_HUB: u8 = 4;
const N_ALIAS: u8 = 8;
const N_DELTA: u8 = 16;
// When a private walk has unique addresses, a node is either a
// registered local block or a graph-only vertex such as a callee.
const N_LOCAL: u8 = 32;
const N_DISC: u8 = 64;

/// Adjacencies are circular, in insertion order. A tail is enough to
/// append in constant time and its next link gives the oldest edge.
#[derive(Clone, Copy, Debug)]
struct Node {
    addr: u64,
    size: u32,
    last_out: u32,
    last_in: u32,
    kind: NodeKind,
    /// `N_*`
    bits: u8,
    /// Site and endpoint bits.
    flags: u8,
}

const _: () = assert!(size_of::<Node>() <= 24);

/// A node normally has a unique address and points at its own bytes
/// (one byte earlier for Thumb). Only aliases and unusual byte offsets
/// need the extension, indexed by the node's stable ID.
#[derive(Clone, Copy)]
struct NodeExtra {
    next: u32,
    delta: i32,
}

impl Node {
    fn delta(&self, g: &FunctionGraph, id: u32) -> i32 {
        if self.bits & N_DELTA != 0 {
            g.side.as_ref().unwrap().node_extra[&id].delta
        } else {
            -i32::from(self.thumb())
        }
    }

    fn key(&self) -> NodeKey {
        (self.kind, self.addr, self.size, self.thumb())
    }

    fn thumb(&self) -> bool {
        self.bits & N_THUMB != 0
    }

    fn in_graph(&self) -> bool {
        self.bits & N_IN_GRAPH != 0
    }

    fn set_in_graph(&mut self, v: bool) {
        if v {
            self.bits |= N_IN_GRAPH;
        } else {
            self.bits &= !N_IN_GRAPH;
        }
    }

    fn is_hub(&self) -> bool {
        self.bits & N_HUB != 0
    }
}

/// The serialized form of a node.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct NodeRec {
    addr: u64,
    size: u32,
    kind: NodeKind,
    thumb: bool,
    in_graph: bool,
    flags: u8,
    delta: i32,
}

/// The attributes of an edge: what the edge-data dict of the networkx graph holds.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct Edge {
    kind: EdgeKind,
    present: u8,
    outside: bool,
    ins_addr: Option<u64>,
    stmt_idx: Option<i64>,
    confirmed: bool,
}

impl Edge {
    /// Prefer the keys that the other edge containers.
    fn merge(&mut self, other: &Edge) {
        if other.present & PRESENT_TYPE != 0 {
            self.kind = other.kind;
        }
        if other.present & PRESENT_OUTSIDE != 0 {
            self.outside = other.outside;
        }
        if other.present & PRESENT_INS_ADDR != 0 {
            self.ins_addr = other.ins_addr;
        }
        if other.present & PRESENT_STMT_IDX != 0 {
            self.stmt_idx = other.stmt_idx;
        }
        if other.present & PRESENT_CONFIRMED != 0 {
            self.confirmed = other.confirmed;
        }
        self.present |= other.present;
    }

    fn to_dict<'py>(self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        if self.present & PRESENT_TYPE != 0 {
            d.set_item(intern!(py, "type"), self.kind.as_str())?;
        }
        if self.present & PRESENT_OUTSIDE != 0 {
            d.set_item(intern!(py, "outside"), self.outside)?;
        }
        if self.present & PRESENT_INS_ADDR != 0 {
            d.set_item(intern!(py, "ins_addr"), self.ins_addr)?;
        }
        if self.present & PRESENT_STMT_IDX != 0 {
            d.set_item(intern!(py, "stmt_idx"), self.stmt_idx)?;
        }
        if self.present & PRESENT_CONFIRMED != 0 {
            d.set_item(intern!(py, "confirmed"), self.confirmed)?;
        }
        Ok(d)
    }
}

const E_OUTSIDE: u8 = 1;
const E_CONFIRMED: u8 = 2;
const E_HAS_INS_ADDR: u8 = 4;
const E_HAS_STMT_IDX: u8 = 8;
const E_WIDE_SITE: u8 = 16;

/// An edge in the edge table. It is a member of the out-list of `src` and of the in-list of `dst`. A free slot is
/// linked through `next_out`.
#[derive(Clone, Copy, Debug)]
struct EdgeSlot {
    src: u32,
    dst: u32,
    next_out: u32,
    next_in: u32,
    ins_offset: u16,
    stmt_idx: i16,
    kind: EdgeKind,
    present: u8,
    /// `E_*`
    bits: u8,
}

// A branch instruction normally falls within its source block. Store
// its offset and the VEX statement inline, retaining full-width values
// for a site elsewhere or a large custom statement index.
const _: () = assert!(size_of::<EdgeSlot>() <= 24);

impl EdgeSlot {
    fn new(src: u32, dst: u32, e: &Edge, base: u64) -> Self {
        let mut slot = EdgeSlot {
            src,
            dst,
            next_out: NIL,
            next_in: NIL,
            ins_offset: 0,
            stmt_idx: 0,
            kind: e.kind,
            present: 0,
            bits: 0,
        };
        slot.set(e, base);
        slot
    }

    fn set(&mut self, e: &Edge, base: u64) {
        self.kind = e.kind;
        self.present = e.present;
        let offset = u16::try_from(e.ins_addr.unwrap_or(base).wrapping_sub(base));
        self.ins_offset = offset.unwrap_or_default();
        let stmt = i16::try_from(e.stmt_idx.unwrap_or(0));
        self.stmt_idx = stmt.unwrap_or_default();
        self.bits = (if e.outside { E_OUTSIDE } else { 0 })
            | (if e.confirmed { E_CONFIRMED } else { 0 })
            | (if e.ins_addr.is_some() {
                E_HAS_INS_ADDR
            } else {
                0
            })
            | (if stmt.is_err() || offset.is_err() {
                E_WIDE_SITE
            } else {
                0
            })
            | (if e.stmt_idx.is_some() {
                E_HAS_STMT_IDX
            } else {
                0
            });
    }

    fn edge(&self, graph: &FunctionGraph) -> Edge {
        let (ins, stmt) = if self.bits & E_WIDE_SITE != 0 {
            graph.side.as_ref().unwrap().wide_sites[&(self.src, self.dst)]
        } else {
            (
                graph.nodes[self.src as usize]
                    .addr
                    .wrapping_add(u64::from(self.ins_offset)),
                i64::from(self.stmt_idx),
            )
        };
        Edge {
            kind: self.kind,
            present: self.present,
            outside: self.outside(),
            ins_addr: (self.bits & E_HAS_INS_ADDR != 0).then_some(ins),
            stmt_idx: (self.bits & E_HAS_STMT_IDX != 0).then_some(stmt),
            confirmed: self.bits & E_CONFIRMED != 0,
        }
    }

    fn outside(&self) -> bool {
        self.bits & E_OUTSIDE != 0
    }

    fn has_kind(&self, kind: EdgeKind) -> bool {
        self.present & PRESENT_TYPE != 0 && self.kind == kind
    }

    /// Whether the edge is in the local (intra-function) view.
    fn is_local(&self) -> bool {
        self.present & PRESENT_TYPE != 0
            && matches!(
                self.kind,
                EdgeKind::Transition | EdgeKind::Exception | EdgeKind::FakeReturn
            )
            && !(self.present & PRESENT_OUTSIDE != 0 && self.outside())
    }
}

/// What the graph knows about one address: its nodes, and its entries in the `local_at`, `addr_to_block` and
/// `block_sizes` maps of `Function`.
#[derive(Clone, Copy, Debug)]
struct AddrRec {
    addr: u64,
    /// The first node at this address. Later aliases link to the previous head.
    head: u32,
    /// `addr_to_block[addr]`
    block: u32,
    /// `local_at[addr]`
    local: u32,
    /// A missing size uses the sole value which needs a side lookup.
    size: u32,
}

const _: () = assert!(size_of::<AddrRec>() <= 24);

impl AddrRec {
    fn has_size(&self, graph: &FunctionGraph) -> bool {
        self.size != u32::MAX
            || graph
                .side
                .as_ref()
                .is_some_and(|s| s.max_sizes.contains(&self.addr))
    }
}

/// What few graphs have: the hash indexes of large tables, and user-supplied bytes.
#[derive(Clone, Default)]
struct Side {
    /// Large tables build their address indexes only on the first lookup.
    /// Closed walks already know the IDs of their own local blocks.
    addr_index: OnceLock<FxHashMap<u64, u32>>,
    /// The call-site table is often only streamed through the encoder.
    call_index: OnceLock<FxHashMap<u64, u32>>,
    /// `(src, dst)` -> edge slot, for the out-edges of hub nodes
    hub_edges: FxHashMap<(u32, u32), u32>,
    wide_sites: FxHashMap<(u32, u32), (u64, i64)>,
    /// Addresses explicitly registered with a u32::MAX size.
    max_sizes: FxHashSet<u64>,
    node_extra: FxHashMap<u32, NodeExtra>,
    /// User-supplied bytes for blocks, by node id.
    node_bytes: FxHashMap<u32, Vec<u8>>,
    /// Nonzero node discriminators. Keep ordinary nodes the same size.
    discs: FxHashMap<u32, u32>,
}

#[derive(Default, Serialize, Deserialize)]
struct Payload {
    func_addr: u64,
    nodes: Vec<NodeRec>,
    edges: Vec<(u32, u32, Edge)>,
    startpoint: Option<u32>,
    local_at: Vec<(u64, u32)>,
    addr_to_block: Vec<(u64, u32)>,
    block_sizes: Vec<(u64, u32)>,
    call_sites: Vec<(u64, Option<u64>, Option<u64>)>,
    /// User-supplied bytes for blocks; indexed by node ID.
    node_bytes: Vec<(u32, Vec<u8>)>,
}

/// Reuse allocation capacity while serializing a batch of functions.
/// Each Rayon task owns one encoder, including the node ID remapping.
#[derive(Default)]
pub(crate) struct GraphEncoder {
    payload: Payload,
    remap: Vec<u32>,
    discs: Vec<(u32, u32)>,
}

impl GraphEncoder {
    pub(crate) fn encode(
        &mut self,
        graph: &FunctionGraph,
        buf: &mut Vec<u8>,
    ) -> Result<(), postcard::Error> {
        graph.fill_payload(&mut self.payload, &mut self.remap);
        // Only live nodes receive wire IDs. Keep the ordinary v2 encoding
        // byte-for-byte identical and reuse this task's scratch allocation.
        self.discs.clear();
        if let Some(side) = &graph.side {
            for (&id, &disc) in &side.discs {
                let wire = self.remap[id as usize];
                if wire != NIL {
                    self.discs.push((wire, disc));
                }
            }
            self.discs.sort_unstable();
        }
        buf.clear();
        buf.push(if self.discs.is_empty() {
            FORMAT_VERSION
        } else {
            FORMAT_VERSION_DISC
        });
        *buf = postcard::to_extend(&self.payload, std::mem::take(buf))?;
        if !self.discs.is_empty() {
            *buf = postcard::to_extend(&self.discs, std::mem::take(buf))?;
        }
        Ok(())
    }
}

#[pyclass(module = "angr.rustylib.function_graph")]
#[derive(Clone)]
pub struct FunctionGraph {
    func_addr: u64,
    // Union of node flags. Sites and endpoints are only added, or moved
    // from one node to another when a block is split.
    flags: u8,
    nodes: Vec<Node>,
    edges: Vec<EdgeSlot>,
    /// Empty while the address records can be derived from the nodes.
    /// Aliases and independent map edits materialize these records once.
    addrs: Vec<AddrRec>,
    /// Indices into `addrs` of the local blocks, in the insertion order of `local_at`.
    locals: smallvec::SmallVec<[u32; 4]>,
    /// `(call site, target, return address)` in insertion order.
    call_sites: Vec<CallSite>,
    startpoint: Option<u32>,
    /// The first free slot of `edges`.
    free_edge: u32,
    n_edges: u32,
    side: Option<Box<Side>>,
}

/// Walks an edge list.
struct EdgeIter<'a> {
    edges: &'a [EdgeSlot],
    cur: u32,
    last: u32,
    out: bool,
}

impl<'a> Iterator for EdgeIter<'a> {
    type Item = &'a EdgeSlot;

    fn next(&mut self) -> Option<&'a EdgeSlot> {
        if self.cur == NIL {
            return None;
        }
        let e = &self.edges[self.cur as usize];
        self.cur = if self.cur == self.last {
            NIL
        } else if self.out {
            e.next_out
        } else {
            e.next_in
        };
        Some(e)
    }
}

pub(crate) enum GraphRef<G, P> {
    Private(G),
    Shared(P),
}

impl<G: std::ops::Deref<Target = FunctionGraph>, P: std::ops::Deref<Target = FunctionGraph>>
    std::ops::Deref for GraphRef<G, P>
{
    type Target = FunctionGraph;
    fn deref(&self) -> &FunctionGraph {
        match self {
            Self::Private(g) => g,
            Self::Shared(g) => g,
        }
    }
}

impl<G: std::ops::DerefMut<Target = FunctionGraph>, P: std::ops::DerefMut<Target = FunctionGraph>>
    std::ops::DerefMut for GraphRef<G, P>
{
    fn deref_mut(&mut self) -> &mut FunctionGraph {
        match self {
            Self::Private(g) => g,
            Self::Shared(g) => g,
        }
    }
}

/// Nodes use compact local IDs. Keep the two visitation states together,
/// and allocate the common small function's worklists on the stack.
#[derive(Clone, Copy, Eq, PartialEq, Debug)]
pub(crate) enum Reach {
    Unseen,
    Reached,
    Undecided,
}

pub(crate) struct Reachability(smallvec::SmallVec<[Reach; 64]>);

impl Reachability {
    pub(crate) fn status(&self, id: u32) -> Reach {
        self.0[id as usize]
    }
}

pub(crate) type ReadGraph<'a> = GraphRef<&'a FunctionGraph, PyRef<'a, FunctionGraph>>;
pub(crate) type WriteGraph<'a> = GraphRef<&'a mut FunctionGraph, PyRefMut<'a, FunctionGraph>>;

// A finished graph belongs to the builder, then to its Function. Keep it
// native through publication, indexing and eviction. The first Python
// observer gets a single, stable object, including on repeated reads or
// when another owner already exposed this graph.
pub(crate) type StoredGraph = GraphRef<Box<FunctionGraph>, Py<FunctionGraph>>;

impl StoredGraph {
    pub(crate) fn read<'a>(&'a self, py: Python<'a>) -> PyResult<ReadGraph<'a>> {
        Ok(match self {
            Self::Private(g) => GraphRef::Private(g),
            Self::Shared(g) => GraphRef::Shared(g.bind(py).try_borrow()?),
        })
    }

    pub(crate) fn write<'a>(&'a mut self, py: Python<'a>) -> PyResult<WriteGraph<'a>> {
        Ok(match self {
            Self::Private(g) => GraphRef::Private(g),
            Self::Shared(g) => GraphRef::Shared(g.bind(py).try_borrow_mut()?),
        })
    }

    pub(crate) fn publish(&mut self, py: Python<'_>) -> PyResult<Py<FunctionGraph>> {
        match self {
            Self::Private(g) => {
                // Only move the contents out after allocation succeeds.
                let obj = FunctionGraph::untracked(py, FunctionGraph::new(0))?;
                std::mem::swap(&mut *obj.borrow_mut(py), g);
                *self = Self::Shared(obj.clone_ref(py));
                Ok(obj)
            }
            Self::Shared(g) => Ok(g.clone_ref(py)),
        }
    }
}

impl FunctionGraph {
    pub(crate) fn finalize_batch<'a>(
        graphs: impl ExactSizeIterator<Item = &'a mut Self>,
        index: &crate::function_core::FunctionIndex,
    ) -> PyResult<Vec<(usize, bool)>> {
        use rayon::prelude::*;
        let work = |(i, graph): (usize, &mut Self)| -> PyResult<Option<(usize, bool)>> {
            let count = graph.local_count();
            Ok(graph
                .finalize_calls(index)?
                .then_some((i, count != graph.local_count())))
        };
        let n = graphs.len();
        let inputs = graphs.enumerate();
        if n >= 128
            && let Some(pool) = crate::cfg::parallel::pool()
        {
            let inputs: Vec<_> = inputs.collect();
            pool.install(|| {
                inputs
                    .into_par_iter()
                    .with_min_len(32)
                    .filter_map(|arg| work(arg).transpose())
                    .collect()
            })
        } else {
            inputs.filter_map(|arg| work(arg).transpose()).collect()
        }
    }
}

impl FunctionGraph {
    /// Give back the unused capacity of the tables.
    pub fn shrink(&mut self) {
        self.nodes.shrink_to_fit();
        self.edges.shrink_to_fit();
        self.addrs.shrink_to_fit();
        self.locals.shrink_to_fit();
        self.call_sites.shrink_to_fit();
    }

    pub(crate) fn has_call_to(&self, target: u64) -> bool {
        self.all_edges()
            .any(|e| e.has_kind(EdgeKind::Call) && self.nodes[e.dst as usize].addr == target)
    }

    pub(crate) fn single_local(&self) -> Option<(u64, u32)> {
        if self.locals.len() != 1 {
            return None;
        }
        self.local_iter().next()
    }

    pub fn new(func_addr: u64) -> Self {
        FunctionGraph {
            func_addr,
            flags: 0,
            nodes: Vec::new(),
            edges: Vec::new(),
            addrs: Vec::new(),
            locals: smallvec::SmallVec::new(),
            call_sites: Vec::new(),
            startpoint: None,
            free_edge: NIL,
            n_edges: 0,
            side: None,
        }
    }

    pub(crate) fn reserve_blocks(&mut self, count: usize) {
        self.nodes.reserve(count);
        self.locals.reserve(count);
        self.edges.reserve(count);
    }

    pub(crate) fn reserve_edits(&mut self, edges: usize, calls: usize) {
        self.reserve_walk(edges.saturating_sub(calls) + 1, edges, calls, 0);
    }

    pub(crate) fn reserve_walk(
        &mut self,
        locals: usize,
        edges: usize,
        calls: usize,
        outside: usize,
    ) {
        // A completed walk gives us the number of discoveries and an
        // upper bound for each output. Most short functions only need
        // one or two slots, below Vec's usual first growth step.
        let count = locals + calls + outside;
        self.nodes.reserve_exact(count);
        self.locals.reserve_exact(locals);
        self.edges.reserve_exact(edges);
        self.call_sites.reserve_exact(calls);
    }

    /// A fresh walk numbers each address once. Its callees belong to
    /// the known head set, which excludes every interior local. The entry
    /// is the first registration, including in recursive functions.
    /// Existing graph-only nodes must use register_node instead.
    pub(crate) fn register_new_local(&mut self, addr: u64, size: u32) -> u32 {
        debug_assert!(!self.records().any(|r| r.addr == addr));
        if self.addrs.is_empty() && size != u32::MAX {
            let id = self.push_unique(NodeKind::Block, addr, size, N_IN_GRAPH | N_LOCAL);
            self.locals.push(id);
            if addr == self.func_addr {
                self.startpoint = Some(id);
            }
            return id;
        }
        self.materialize_addrs();
        let r = self.push_addr_rec(addr);
        let id = self.push_entry(r, NodeKind::Block, addr, size, false, 0);
        self.nodes[id as usize].set_in_graph(true);
        let rec = &mut self.addrs[r];
        rec.local = id;
        rec.block = id;
        self.record_size(r, size);
        self.locals.push(r as u32);
        if addr == self.func_addr {
            self.startpoint = Some(id);
        }
        id
    }

    pub(crate) fn register_new_call(&mut self, addr: u64, target: u64, ret: Option<u64>) {
        self.push_call_site(addr, Some(target), ret);
    }

    pub(crate) fn has_aliases(&self) -> bool {
        (!self.addrs.is_empty() && self.nodes.len() != self.addrs.len())
            || self
                .side
                .as_ref()
                .is_some_and(|s| s.node_extra.values().any(|e| e.next != NIL))
    }

    /// Wrap a graph in a Python object that the cycle collector does not track. A FunctionGraph holds no Python
    /// references, so it can never be part of a cycle; untracking it keeps it out of every collection.
    pub fn untracked(py: Python<'_>, graph: FunctionGraph) -> PyResult<Py<FunctionGraph>> {
        let obj = Py::new(py, graph)?;
        // SAFETY: obj is a live, GC-tracked object that we own a reference to
        unsafe { pyo3::ffi::PyObject_GC_UnTrack(obj.as_ptr().cast()) };
        Ok(obj)
    }

    /// Whether a node has user-supplied bytes.
    pub fn has_node_bytes(&self, idx: u32) -> bool {
        self.side
            .as_ref()
            .is_some_and(|s| s.node_bytes.contains_key(&idx))
    }

    fn bytes_of(&self, idx: u32) -> Option<&Vec<u8>> {
        self.side.as_ref()?.node_bytes.get(&idx)
    }

    fn side_mut(&mut self) -> &mut Side {
        self.side.get_or_insert_default()
    }

    fn node_ref(&self, idx: u32) -> PyResult<&Node> {
        self.nodes
            .get(idx as usize)
            .ok_or_else(|| PyKeyError::new_err(format!("no node with id {idx}")))
    }

    // --- addresses -----------------------------------------------------------------------------

    // Until an address has multiple nodes or independently edited
    // metadata, address IDs are node IDs. Keep that numbering on expansion
    // so the local order and the lazy hash index stay valid.
    fn implicit_record(i: usize, n: &Node) -> AddrRec {
        let local = n.bits & N_LOCAL != 0;
        let id = if local { i as u32 } else { NIL };
        AddrRec {
            addr: n.addr,
            head: i as u32,
            block: id,
            local: id,
            size: if local { n.size } else { u32::MAX },
        }
    }

    fn record(&self, i: usize) -> AddrRec {
        if self.addrs.is_empty() {
            Self::implicit_record(i, &self.nodes[i])
        } else {
            self.addrs[i]
        }
    }

    fn records(&self) -> impl Iterator<Item = AddrRec> + '_ {
        let count = if self.addrs.is_empty() {
            self.nodes.len()
        } else {
            self.addrs.len()
        };
        (0..count).map(|i| self.record(i))
    }

    fn materialize_addrs(&mut self) {
        if self.addrs.is_empty() && !self.nodes.is_empty() {
            self.addrs.reserve_exact(self.nodes.capacity());
            self.addrs.extend(
                self.nodes
                    .iter()
                    .enumerate()
                    .map(|(i, n)| Self::implicit_record(i, n)),
            );
        }
    }

    fn push_unique(&mut self, kind: NodeKind, addr: u64, size: u32, bits: u8) -> u32 {
        let i = self.nodes.len();
        self.push_node(kind, addr, size, bits);
        self.index_address(addr, i);
        i as u32
    }

    fn push_node(&mut self, kind: NodeKind, addr: u64, size: u32, bits: u8) {
        self.nodes.push(Node {
            addr,
            size,
            last_out: NIL,
            last_in: NIL,
            kind,
            bits,
            flags: 0,
        });
    }

    /// The index of the record of an address.
    fn addr_rec(&self, addr: u64) -> Option<usize> {
        if self.addrs.len() >= INDEX_MIN_LEN
            || (self.addrs.is_empty() && self.nodes.len() >= INDEX_MIN_LEN)
        {
            return self
                .side
                .as_ref()?
                .addr_index
                .get_or_init(|| {
                    self.records()
                        .enumerate()
                        .map(|(i, r)| (r.addr, i as u32))
                        .collect()
                })
                .get(&addr)
                .map(|&i| i as usize);
        }
        self.records().position(|r| r.addr == addr)
    }

    fn rec(&self, addr: u64) -> Option<AddrRec> {
        self.addr_rec(addr).map(|i| self.record(i))
    }

    /// The index of the record of an address, which is created if missing.
    fn addr_rec_or_new(&mut self, addr: u64) -> usize {
        self.materialize_addrs();
        if let Some(i) = self.addr_rec(addr) {
            return i;
        }
        self.push_addr_rec(addr)
    }

    fn push_addr_rec(&mut self, addr: u64) -> usize {
        let i = self.addrs.len();
        self.addrs.push(AddrRec {
            addr,
            head: NIL,
            block: NIL,
            local: NIL,
            size: u32::MAX,
        });
        self.index_address(addr, i);
        i
    }

    fn index_address(&mut self, addr: u64, i: usize) {
        if i + 1 == INDEX_MIN_LEN {
            // Allocate the lazy cell at the threshold. Later lookups
            // only have shared access.
            self.side_mut();
        } else if i + 1 > INDEX_MIN_LEN
            && let Some(index) = self.side_mut().addr_index.get_mut()
        {
            index.insert(addr, i as u32);
        }
    }

    fn local_get(&self, addr: u64) -> Option<u32> {
        self.rec(addr).map(|r| r.local).filter(|&i| i != NIL)
    }

    /// `local_at[addr] = idx`: a new key goes to the end, an existing key keeps its position.
    fn local_insert(&mut self, addr: u64, idx: u32) {
        let r = self.addr_rec_or_new(addr);
        if self.addrs[r].local == NIL {
            self.locals.push(r as u32);
        }
        self.addrs[r].local = idx;
    }

    fn local_remove(&mut self, addr: u64) {
        self.materialize_addrs();
        if let Some(r) = self.addr_rec(addr)
            && self.addrs[r].local != NIL
        {
            self.addrs[r].local = NIL;
            self.locals.retain(|x| *x as usize != r);
        }
    }

    fn local_iter(&self) -> impl Iterator<Item = (u64, u32)> + '_ {
        self.locals.iter().map(|&r| {
            let rec = self.record(r as usize);
            (rec.addr, rec.local)
        })
    }

    fn block_get(&self, addr: u64) -> Option<u32> {
        self.rec(addr).map(|r| r.block).filter(|&i| i != NIL)
    }

    fn block_insert(&mut self, addr: u64, idx: u32) {
        let r = self.addr_rec_or_new(addr);
        self.addrs[r].block = idx;
    }

    fn size_get(&self, addr: u64) -> Option<u32> {
        self.rec(addr).filter(|r| r.has_size(self)).map(|r| r.size)
    }

    fn size_insert(&mut self, addr: u64, size: u32) {
        let r = self.addr_rec_or_new(addr);
        self.record_size(r, size);
    }

    fn record_size(&mut self, r: usize, size: u32) {
        let rec = &mut self.addrs[r];
        let addr = rec.addr;
        let prev = std::mem::replace(&mut rec.size, size);
        if size == u32::MAX {
            self.side_mut().max_sizes.insert(addr);
        } else if prev == u32::MAX
            && let Some(side) = &mut self.side
            && !side.max_sizes.is_empty()
        {
            side.max_sizes.remove(&addr);
        }
    }

    // --- nodes ---------------------------------------------------------------------------------

    fn disc(&self, idx: u32) -> u32 {
        if self.nodes[idx as usize].bits & N_DISC == 0 {
            return 0;
        }
        self.side.as_ref().expect("node with discriminator").discs[&idx]
    }

    fn set_disc(&mut self, idx: u32, disc: u32) {
        self.nodes[idx as usize].bits |= N_DISC;
        self.side_mut().discs.insert(idx, disc);
    }

    fn find_key(&self, key: NodeKey, disc: u32) -> Option<u32> {
        self.find_at(self.addr_rec(key.1)?, key, disc)
    }

    /// All node keys for one address share the same row. Follow its
    /// alias chain without repeating the address lookup.
    fn find_at(&self, r: usize, key: NodeKey, disc: u32) -> Option<u32> {
        let mut cur = self.record(r).head;
        while cur != NIL {
            let n = &self.nodes[cur as usize];
            if n.key() == key && self.disc(cur) == disc {
                return Some(cur);
            }
            if n.bits & N_ALIAS == 0 {
                return None;
            }
            cur = self.side.as_ref().unwrap().node_extra[&cur].next;
        }
        None
    }

    fn new_entry(&mut self, kind: NodeKind, addr: u64, size: u32, thumb: bool, delta: i32) -> u32 {
        let r = self.addr_rec_or_new(addr);
        self.push_entry(r, kind, addr, size, thumb, delta)
    }

    fn push_entry(
        &mut self,
        r: usize,
        kind: NodeKind,
        addr: u64,
        size: u32,
        thumb: bool,
        delta: i32,
    ) -> u32 {
        let idx = self.nodes.len() as u32;
        let next = self.addrs[r].head;
        let mut bits = if thumb { N_THUMB } else { 0 };
        if next != NIL || delta != -i32::from(thumb) {
            self.side_mut()
                .node_extra
                .insert(idx, NodeExtra { next, delta });
            bits |= N_DELTA;
            if next != NIL {
                bits |= N_ALIAS;
            }
        }
        self.push_node(kind, addr, size, bits);
        self.addrs[r].head = idx;
        idx
    }

    /// Node identity includes the discriminator. The byte offset is recorded only.
    fn find_or_create(
        &mut self,
        kind: NodeKind,
        addr: u64,
        size: u32,
        thumb: bool,
        delta: i32,
        disc: u32,
    ) -> (u32, bool) {
        if self.addrs.is_empty() && disc == 0 && !thumb && delta == 0 {
            match self.addr_rec(addr) {
                None => return (self.push_unique(kind, addr, size, 0), true),
                Some(i) if self.nodes[i].key() == (kind, addr, size, thumb) => {
                    return (i as u32, false);
                }
                Some(_) => {} // recursive call or another alias
            }
        }
        let r = self.addr_rec_or_new(addr);
        self.find_or_create_at(r, (kind, addr, size, thumb), delta, disc)
    }

    fn find_or_create_at(&mut self, r: usize, key: NodeKey, delta: i32, disc: u32) -> (u32, bool) {
        match self.find_at(r, key, disc) {
            Some(idx) => (idx, false),
            None => {
                let idx = self.push_entry(r, key.0, key.1, key.2, key.3, delta);
                if disc != 0 {
                    self.set_disc(idx, disc);
                }
                (idx, true)
            }
        }
    }

    // --- edges ---------------------------------------------------------------------------------

    fn outs(&self, idx: u32) -> EdgeIter<'_> {
        let last = self.nodes[idx as usize].last_out;
        EdgeIter {
            edges: &self.edges,
            cur: if last == NIL {
                NIL
            } else {
                self.edges[last as usize].next_out
            },
            last,
            out: true,
        }
    }

    /// `CFGBase._nodes_reached_by_startpoint`. `callee_returning` gives the returning status of a callee address.
    pub(crate) fn reachability(
        &self,
        callee_returning: impl Fn(u64) -> Option<bool>,
    ) -> Option<Reachability> {
        let start = self.startpoint?;
        let mut marks: smallvec::SmallVec<[Reach; 64]> =
            smallvec::smallvec![Reach::Unseen; self.nodes.len()];
        let mut undecided_return_sites = smallvec::SmallVec::<[u32; 4]>::new();
        let mut queue = smallvec::SmallVec::<[u32; 16]>::new();
        queue.push(start);
        for phase in [Reach::Reached, Reach::Undecided] {
            while let Some(node) = queue.pop() {
                let mark = &mut marks[node as usize];
                if *mark != Reach::Unseen {
                    continue;
                }
                *mark = phase;
                if self.nodes[node as usize].kind == NodeKind::Func {
                    continue;
                }

                let mut has_callee = false;
                let mut any_returning = false;
                let mut any_unknown = false;
                for e in self.outs(node).filter(|e| e.has_kind(EdgeKind::Call)) {
                    has_callee = true;
                    match callee_returning(self.nodes[e.dst as usize].addr) {
                        Some(true) => any_returning = true,
                        Some(false) => {}
                        None => any_unknown = true,
                    }
                }
                let returns = any_returning || !has_callee;
                for e in self.outs(node).filter(|e| !e.has_kind(EdgeKind::Call)) {
                    if !e.has_kind(EdgeKind::FakeReturn)
                        || returns
                        || (any_unknown && phase == Reach::Undecided)
                    {
                        queue.push(e.dst);
                    } else if any_unknown {
                        undecided_return_sites.push(e.dst);
                    }
                }
            }
            queue.extend(undecided_return_sites.drain(..));
        }
        Some(Reachability(marks))
    }

    // Only the Python API needs the two sets. The native fixpoint queries
    // individual site IDs directly from the visitation table.
    fn reached_nodes(
        &self,
        callee_returning: impl Fn(u64) -> Option<bool>,
    ) -> Option<(FxHashSet<u32>, FxHashSet<u32>)> {
        let marks = self.reachability(callee_returning)?;
        let mut reached = FxHashSet::default();
        let mut undecided = FxHashSet::default();
        for (id, mark) in marks.0.into_iter().enumerate() {
            match mark {
                Reach::Reached => reached.insert(id as u32),
                Reach::Undecided => undecided.insert(id as u32),
                Reach::Unseen => continue,
            };
        }
        Some((reached, undecided))
    }

    fn ins(&self, idx: u32) -> EdgeIter<'_> {
        let last = self.nodes[idx as usize].last_in;
        EdgeIter {
            edges: &self.edges,
            cur: if last == NIL {
                NIL
            } else {
                self.edges[last as usize].next_in
            },
            last,
            out: false,
        }
    }

    /// The slot of an edge.
    fn find_edge(&self, src: u32, dst: u32) -> Option<u32> {
        let n = self.nodes.get(src as usize)?;
        if n.is_hub() {
            return self.side.as_ref()?.hub_edges.get(&(src, dst)).copied();
        }
        if n.last_out == NIL {
            return None;
        }
        let mut cur = self.edges[n.last_out as usize].next_out;
        loop {
            let e = &self.edges[cur as usize];
            if e.dst == dst {
                return Some(cur);
            }
            if cur == n.last_out {
                return None;
            }
            cur = e.next_out;
        }
    }

    fn slot(&self, src: u32, dst: u32) -> Option<&EdgeSlot> {
        self.find_edge(src, dst).map(|s| &self.edges[s as usize])
    }

    #[cold]
    fn save_wide_site(&mut self, src: u32, dst: u32, edge: &Edge) {
        self.side_mut().wide_sites.insert(
            (src, dst),
            (edge.ins_addr.unwrap_or(0), edge.stmt_idx.unwrap_or(0)),
        );
    }

    /// Appends a new edge to the edge lists of its ends. The edge must not exist.
    fn link_edge(&mut self, src: u32, dst: u32, edge: &Edge) {
        let slot = EdgeSlot::new(src, dst, edge, self.nodes[src as usize].addr);
        if slot.bits & E_WIDE_SITE != 0 {
            self.save_wide_site(src, dst, edge);
        }
        let s = if self.free_edge != NIL {
            let s = self.free_edge;
            self.free_edge = self.edges[s as usize].next_out;
            self.edges[s as usize] = slot;
            s
        } else {
            self.edges.push(slot);
            (self.edges.len() - 1) as u32
        };
        let last_out = std::mem::replace(&mut self.nodes[src as usize].last_out, s);
        let first_out = if last_out == NIL {
            s
        } else {
            std::mem::replace(&mut self.edges[last_out as usize].next_out, s)
        };
        self.edges[s as usize].next_out = first_out;
        let last_in = std::mem::replace(&mut self.nodes[dst as usize].last_in, s);
        let first_in = if last_in == NIL {
            s
        } else {
            std::mem::replace(&mut self.edges[last_in as usize].next_in, s)
        };
        self.edges[s as usize].next_in = first_in;
        self.n_edges += 1;

        if self.nodes[src as usize].is_hub() {
            self.side_mut().hub_edges.insert((src, dst), s);
        } else if last_out != NIL
            && first_out != last_out
            && self.outs(src).nth(HUB_MIN_DEGREE).is_some()
        {
            // The previous tail is either absent or the head when
            // appending the first two edges. Neither case needs a walk.
            const { assert!(HUB_MIN_DEGREE >= 2) }
            self.nodes[src as usize].bits |= N_HUB;
            let all: Vec<(u32, u32)> = {
                let mut out = Vec::new();
                let mut cur = first_out;
                loop {
                    out.push((self.edges[cur as usize].dst, cur));
                    if cur == s {
                        break;
                    }
                    cur = self.edges[cur as usize].next_out;
                }
                out
            };
            let hub = &mut self.side_mut().hub_edges;
            for (d, slot) in all {
                hub.insert((src, d), slot);
            }
        }
    }

    fn replace_edge(&mut self, s: u32, edge: &Edge) {
        let slot = &mut self.edges[s as usize];
        let (src, dst) = (slot.src, slot.dst);
        let was_wide = slot.bits & E_WIDE_SITE != 0;
        slot.set(edge, self.nodes[src as usize].addr);
        if slot.bits & E_WIDE_SITE != 0 {
            self.save_wide_site(src, dst, edge);
        } else if was_wide {
            self.side_mut().wide_sites.remove(&(src, dst));
        }
    }

    fn insert_edge(&mut self, src: u32, dst: u32, edge: Edge) -> bool {
        if let Some(s) = self.find_edge(src, dst) {
            let mut merged = self.edges[s as usize].edge(self);
            merged.merge(&edge);
            self.replace_edge(s, &merged);
            return false;
        }
        self.nodes[src as usize].set_in_graph(true);
        self.nodes[dst as usize].set_in_graph(true);
        self.link_edge(src, dst, &edge);
        true
    }

    /// Takes a slot out of the out-list of its source.
    fn unlink_out(&mut self, s: u32) {
        let (src, next) = {
            let e = &self.edges[s as usize];
            (e.src as usize, e.next_out)
        };
        let tail = &mut self.nodes[src].last_out;
        if next == s {
            *tail = NIL;
            return;
        }
        let mut prev = *tail;
        while self.edges[prev as usize].next_out != s {
            prev = self.edges[prev as usize].next_out;
        }
        self.edges[prev as usize].next_out = next;
        if *tail == s {
            *tail = prev;
        }
    }

    /// Takes a slot out of the in-list of its destination.
    fn unlink_in(&mut self, s: u32) {
        let (dst, next) = {
            let e = &self.edges[s as usize];
            (e.dst as usize, e.next_in)
        };
        let tail = &mut self.nodes[dst].last_in;
        if next == s {
            *tail = NIL;
            return;
        }
        let mut prev = *tail;
        while self.edges[prev as usize].next_in != s {
            prev = self.edges[prev as usize].next_in;
        }
        self.edges[prev as usize].next_in = next;
        if *tail == s {
            *tail = prev;
        }
    }

    /// Frees a slot that is in no list anymore.
    fn free_slot(&mut self, s: u32) {
        let (src, dst) = (self.edges[s as usize].src, self.edges[s as usize].dst);
        if self.nodes[src as usize].is_hub()
            && let Some(side) = self.side.as_mut()
        {
            side.hub_edges.remove(&(src, dst));
        }
        if self.edges[s as usize].bits & E_WIDE_SITE != 0 {
            self.side_mut().wide_sites.remove(&(src, dst));
        }
        self.edges[s as usize].next_out = self.free_edge;
        self.free_edge = s;
        self.n_edges -= 1;
    }

    fn delete_edge(&mut self, src: u32, dst: u32) -> bool {
        let Some(s) = self.find_edge(src, dst) else {
            return false;
        };
        self.unlink_out(s);
        self.unlink_in(s);
        self.free_slot(s);
        true
    }

    fn detach_node(&mut self, idx: u32) -> bool {
        if !self.nodes[idx as usize].in_graph() {
            return false;
        }
        self.nodes[idx as usize].set_in_graph(false);
        let last = std::mem::replace(&mut self.nodes[idx as usize].last_out, NIL);
        let mut cur = if last == NIL {
            NIL
        } else {
            std::mem::replace(&mut self.edges[last as usize].next_out, NIL)
        };
        while cur != NIL {
            let next = self.edges[cur as usize].next_out;
            self.unlink_in(cur);
            self.free_slot(cur);
            cur = next;
        }
        let last = std::mem::replace(&mut self.nodes[idx as usize].last_in, NIL);
        let mut cur = if last == NIL {
            NIL
        } else {
            std::mem::replace(&mut self.edges[last as usize].next_in, NIL)
        };
        while cur != NIL {
            let next = self.edges[cur as usize].next_in;
            self.unlink_out(cur);
            self.free_slot(cur);
            cur = next;
        }
        true
    }

    fn local_succs(&self, idx: u32) -> impl Iterator<Item = u32> + '_ {
        self.outs(idx).filter(|e| e.is_local()).map(|e| e.dst)
    }

    fn graph_nodes(&self) -> impl Iterator<Item = u32> + '_ {
        self.nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.in_graph())
            .map(|(i, _)| i as u32)
    }

    /// Every edge, in networkx iteration order.
    fn edge_dicts<'py>(
        py: Python<'py>,
        edges: Vec<(u32, u32, Edge)>,
    ) -> PyResult<Vec<(u32, u32, Bound<'py, PyDict>)>> {
        edges
            .into_iter()
            .map(|(u, v, e)| Ok((u, v, e.to_dict(py)?)))
            .collect()
    }

    fn all_edges(&self) -> impl Iterator<Item = &EdgeSlot> + '_ {
        self.graph_nodes().flat_map(move |u| self.outs(u))
    }

    pub(crate) fn has_sites(&self, kind: SiteKind) -> bool {
        self.flags & kind.bit() != 0
    }

    fn nodes_with_flag(&self, bit: u8) -> impl Iterator<Item = u32> + '_ {
        let nodes = if self.flags & bit == 0 {
            &[][..]
        } else {
            self.nodes.as_slice()
        };
        nodes
            .iter()
            .enumerate()
            .filter(move |(_, n)| n.flags & bit != 0)
            .map(|(i, _)| i as u32)
    }

    pub(crate) fn iter_sites(&self, kind: SiteKind) -> impl Iterator<Item = u32> + '_ {
        self.nodes_with_flag(kind.bit())
    }

    pub(crate) fn iter_successors(&self, site: u32) -> PyResult<impl Iterator<Item = u32> + '_> {
        self.node_ref(site)?;
        Ok(self.outs(site).map(|e| e.dst))
    }

    fn call_site_pos(&self, addr: u64) -> Option<usize> {
        if self.call_sites.len() >= INDEX_MIN_LEN {
            return self
                .side
                .as_ref()?
                .call_index
                .get_or_init(|| {
                    self.call_sites
                        .iter()
                        .enumerate()
                        .map(|(i, c)| (c.address(self.func_addr), i as u32))
                        .collect()
                })
                .get(&addr)
                .map(|&i| i as usize);
        }
        self.call_sites
            .iter()
            .position(|c| c.address(self.func_addr) == addr)
    }

    /// Necessary conditions for merging a function into its immediate predecessor
    /// in CFGBase._process_irrational_function_starts.
    pub(crate) fn jumps_to_next_function(&self, next: u64) -> bool {
        if !self.has_sites(SiteKind::Jumpout) {
            return false;
        }
        let mut sites = self
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.flags & SITE_JUMPOUT != 0);
        let Some((src, node)) = sites.next() else {
            return false;
        };
        if sites.next().is_some() || self.local_count() == 0 {
            return false;
        }
        if !node.in_graph() {
            return true;
        }
        self.outs(src as u32).any(|e| {
            let dst = e.dst;
            self.nodes[dst as usize].addr == next
                && self.edge_kind(src as u32, dst) == Some(EdgeKind::Transition)
                && self.edge_is_outside(src as u32, dst) == Some(true)
        })
    }

    /// Scan-time endpoints use the first block registered at the source
    /// address, even if the edge itself belongs to a different-sized alias.
    pub(crate) fn nonreturning_calls(&self, callees: &FxHashSet<u64>) -> Vec<u32> {
        self.all_edges()
            .filter(|e| {
                e.has_kind(EdgeKind::Call) && callees.contains(&self.nodes[e.dst as usize].addr)
            })
            .filter_map(|e| self.block_node_at(self.nodes[e.src as usize].addr))
            .collect()
    }

    /// The jumpout block for an adjacent-function merge. The flag says that
    /// the only edge is the default transition of a single-local function.
    pub(crate) fn merge_jumpout(&self, next: u64) -> Option<(u64, u32, bool)> {
        if self.locals.is_empty() {
            return None;
        }
        let sites = self.sites(SiteKind::Jumpout);
        let &[src] = sites.as_slice() else {
            return None;
        };
        let node = &self.nodes[src as usize];
        if node.kind != NodeKind::Block
            || node.size == 0
            || !node.in_graph()
            || self.has_node_bytes(src)
        {
            return None;
        }
        let record = self.rec(node.addr)?;
        if record.head != src || node.bits & N_ALIAS != 0 {
            return None;
        }
        let edge = self.outs(src).find(|e| {
            self.nodes[e.dst as usize].addr == next
                && e.has_kind(EdgeKind::Transition)
                && e.present & PRESENT_OUTSIDE != 0
                && e.outside()
        })?;
        let join = self.locals.len() == 1
            && self.outs(src).nth(1).is_none()
            && edge.present & PRESENT_STMT_IDX != 0
            && edge.bits & E_HAS_STMT_IDX != 0
            && edge.stmt_idx == -2;
        Some((node.addr, node.size, join))
    }

    /// Exit targets in the same order as `successors`, borrowing the adjacency list.
    pub(crate) fn exit_targets(
        &self,
        site: u32,
    ) -> PyResult<impl Iterator<Item = (NodeKind, u64)> + '_> {
        self.node_ref(site)?;
        Ok(self.outs(site).map(|e| {
            let node = &self.nodes[e.dst as usize];
            (node.kind, node.addr)
        }))
    }

    #[cfg(test)]
    fn to_payload(&self) -> Payload {
        let mut out = Payload::default();
        self.fill_payload(&mut out, &mut Vec::new());
        out
    }

    fn fill_payload(&self, out: &mut Payload, remap: &mut Vec<u32>) {
        out.func_addr = self.func_addr;
        out.nodes.clear();
        out.node_bytes.clear();
        remap.clear();
        remap.resize(self.nodes.len(), NIL);
        for r in self.records() {
            if r.local != NIL {
                remap[r.local as usize] = 0;
            }
            if r.block != NIL {
                remap[r.block as usize] = 0;
            }
        }
        if let Some(sp) = self.startpoint {
            remap[sp as usize] = 0;
        }
        for (i, n) in self.nodes.iter().enumerate() {
            if n.in_graph() || n.flags != 0 || remap[i] != NIL {
                remap[i] = out.nodes.len() as u32;
                out.nodes.push(NodeRec {
                    addr: n.addr,
                    size: n.size,
                    kind: n.kind,
                    thumb: n.thumb(),
                    in_graph: n.in_graph(),
                    flags: n.flags,
                    delta: n.delta(self, i as u32),
                });
                if let Some(b) = self.bytes_of(i as u32) {
                    out.node_bytes.push((remap[i], b.clone()));
                }
            }
        }
        let wire = |i: u32| remap[i as usize];
        out.edges.clear();
        out.edges.extend(
            self.all_edges()
                .map(|e| (wire(e.src), wire(e.dst), e.edge(self))),
        );
        out.block_sizes.clear();
        out.addr_to_block.clear();
        for r in self.records() {
            if r.has_size(self) {
                out.block_sizes.push((r.addr, r.size));
            }
            if r.block != NIL {
                out.addr_to_block.push((r.addr, wire(r.block)));
            }
        }
        out.block_sizes.sort_unstable();
        out.addr_to_block.sort_unstable();
        out.startpoint = self.startpoint.map(wire);
        out.local_at.clear();
        out.local_at
            .extend(self.local_iter().map(|(a, i)| (a, wire(i))));
        out.call_sites.clear();
        out.call_sites
            .extend(self.call_sites.iter().map(|c| c.values(self.func_addr)));
    }

    fn from_payload(p: Payload) -> PyResult<Self> {
        let n = p.nodes.len();
        let check = |idx: u32| -> PyResult<u32> {
            if (idx as usize) < n {
                Ok(idx)
            } else {
                Err(PyValueError::new_err(
                    "corrupt FunctionGraph payload: node id out of range",
                ))
            }
        };
        let mut g = FunctionGraph::new(p.func_addr);
        g.nodes.reserve_exact(n);
        g.edges.reserve_exact(p.edges.len());
        for node in &p.nodes {
            let idx = g.new_entry(node.kind, node.addr, node.size, node.thumb, node.delta);
            let entry = &mut g.nodes[idx as usize];
            entry.set_in_graph(node.in_graph);
            entry.flags = node.flags;
            g.flags |= node.flags;
        }
        g.startpoint = p.startpoint.map(check).transpose()?;
        for (a, s) in p.block_sizes {
            g.size_insert(a, s);
        }
        for (a, t, r) in p.call_sites {
            g.put_call_site(a, t, r);
        }
        for (i, b) in p.node_bytes {
            let i = check(i)?;
            g.side_mut().node_bytes.insert(i, b);
        }
        for (src, dst, edge) in p.edges {
            check(src)?;
            check(dst)?;
            match g.find_edge(src, dst) {
                Some(s) => g.replace_edge(s, &edge),
                None => g.link_edge(src, dst, &edge),
            }
        }
        for (a, i) in p.local_at {
            g.local_insert(a, check(i)?);
        }
        for (a, i) in p.addr_to_block {
            g.block_insert(a, check(i)?);
        }
        g.addrs.shrink_to_fit();
        g.locals.shrink_to_fit();
        g.call_sites.shrink_to_fit();
        Ok(g)
    }

    /// `call_sites[addr] = (target, ret)`: a new key goes to the end, an existing key keeps its position.
    fn put_call_site(&mut self, addr: u64, target: Option<u64>, ret: Option<u64>) {
        if let Some(i) = self.call_site_pos(addr) {
            self.call_sites[i] = CallSite::new(self.func_addr, addr, target, ret);
            return;
        }
        self.push_call_site(addr, target, ret);
    }

    fn push_call_site(&mut self, addr: u64, target: Option<u64>, ret: Option<u64>) {
        let i = self.call_sites.len();
        self.call_sites
            .push(CallSite::new(self.func_addr, addr, target, ret));
        if self.call_sites.len() == INDEX_MIN_LEN {
            // Allocate the lazy cell at the threshold. Later lookups
            // only have shared access.
            self.side_mut();
        } else if self.call_sites.len() > INDEX_MIN_LEN
            && let Some(index) = self.side_mut().call_index.get_mut()
        {
            index.insert(addr, i as u32);
        }
    }

    /// The bytes of `to_bytes`.
    pub(crate) fn encode(&self) -> PyResult<Vec<u8>> {
        self.encode_raw()
            .map_err(|e| PyValueError::new_err(format!("FunctionGraph.to_bytes: {e}")))
    }

    pub(crate) fn encode_raw(&self) -> Result<Vec<u8>, postcard::Error> {
        let mut out = Vec::new();
        GraphEncoder::default().encode(self, &mut out)?;
        Ok(out)
    }

    pub(crate) fn decode(data: &[u8]) -> PyResult<Self> {
        match data.split_first() {
            Some((&version, rest)) if matches!(version, FORMAT_VERSION | FORMAT_VERSION_DISC) => {
                let err = |e: postcard::Error| {
                    PyValueError::new_err(format!("FunctionGraph.from_bytes: {e}"))
                };
                let (payload, rest) = postcard::take_from_bytes(rest).map_err(err)?;
                let mut graph = Self::from_payload(payload)?;
                if version == FORMAT_VERSION_DISC {
                    let discs: Vec<(u32, u32)> = postcard::from_bytes(rest).map_err(err)?;
                    for (idx, disc) in discs {
                        if idx as usize >= graph.nodes.len() || disc == 0 || graph.disc(idx) != 0 {
                            return Err(PyValueError::new_err(
                                "invalid FunctionGraph discriminator",
                            ));
                        }
                        graph.set_disc(idx, disc);
                    }
                }
                Ok(graph)
            }
            Some((v, _)) => Err(PyValueError::new_err(format!(
                "unsupported FunctionGraph blob format version {v}; only versions {FORMAT_VERSION} and {FORMAT_VERSION_DISC} are readable"
            ))),
            None => Err(PyValueError::new_err("empty FunctionGraph payload")),
        }
    }
}

#[pymethods]
impl FunctionGraph {
    #[new]
    fn py_new(py: Python<'_>, func_addr: u64) -> PyResult<Py<Self>> {
        Self::untracked(py, Self::new(func_addr))
    }

    #[getter]
    pub fn func_addr(&self) -> u64 {
        self.func_addr
    }

    pub fn copy(&self, py: Python<'_>) -> PyResult<Py<Self>> {
        Self::untracked(py, self.clone())
    }

    fn __repr__(&self) -> String {
        format!(
            "<FunctionGraph {:#x}: {} nodes, {} edges>",
            self.func_addr,
            self.number_of_nodes(),
            self.n_edges
        )
    }

    // --- nodes ---------------------------------------------------------------------------------

    pub fn number_of_nodes(&self) -> usize {
        self.graph_nodes().count()
    }

    pub fn number_of_edges(&self) -> usize {
        self.n_edges as usize
    }

    /// E - N + 2.
    pub fn cyclomatic_complexity(&self) -> i64 {
        self.number_of_edges() as i64 - self.number_of_nodes() as i64 + 2
    }

    /// Insert a node into the graph (networkx `add_node`). Returns `(id, created)`.
    #[pyo3(signature = (kind, addr, size, thumb, delta=0, disc=0))]
    pub fn add_node(
        &mut self,
        kind: NodeKind,
        addr: u64,
        size: u32,
        thumb: bool,
        delta: i32,
        disc: u32,
    ) -> (u32, bool) {
        let (idx, created) = self.find_or_create(kind, addr, size, thumb, delta, disc);
        self.nodes[idx as usize].set_in_graph(true);
        (idx, created)
    }

    /// `delta` of a node id: its bytes live at `addr + delta`.
    pub fn node_delta(&self, idx: u32) -> PyResult<i32> {
        Ok(self.node_ref(idx)?.delta(self, idx))
    }

    /// The user-supplied bytes of a node, or None if its bytes come from the loader.
    pub fn node_bytes<'py>(
        &self,
        py: Python<'py>,
        idx: u32,
    ) -> PyResult<Option<Bound<'py, PyBytes>>> {
        self.node_ref(idx)?;
        Ok(self.bytes_of(idx).map(|b| PyBytes::new(py, b)))
    }

    /// Store user-supplied bytes for a node.
    pub fn set_node_bytes(&mut self, idx: u32, data: &[u8]) -> PyResult<()> {
        self.node_ref(idx)?;
        self.side_mut().node_bytes.insert(idx, data.to_vec());
        Ok(())
    }

    /// Port of `Function._register_node`. Returns `(id, created, new_local, changed)`: `created` tells the
    /// caller that the id is fresh and it should keep the incoming CodeNode object as the canonical object for
    /// it; `changed` is False only on the early-return path (an equal local node was already registered).
    #[pyo3(signature = (is_local, kind, addr, size, thumb, delta=0, disc=0))]
    #[expect(clippy::too_many_arguments)]
    pub fn register_node(
        &mut self,
        is_local: bool,
        kind: NodeKind,
        addr: u64,
        size: u32,
        thumb: bool,
        delta: i32,
        disc: u32,
    ) -> (u32, bool, bool, bool) {
        let key = (kind, addr, size, thumb);
        if self.addrs.is_empty()
            && disc == 0
            && is_local
            && kind == NodeKind::Block
            && !thumb
            && delta == 0
            && size != u32::MAX
            && (addr != self.func_addr
                || self
                    .startpoint
                    .is_none_or(|i| self.nodes[i as usize].kind != NodeKind::Hook))
        {
            match self.addr_rec(addr) {
                None => return (self.register_new_local(addr, size), true, true, true),
                Some(i) if self.nodes[i].key() == key => {
                    if self.nodes[i].bits & N_LOCAL != 0 {
                        return (i as u32, false, false, false);
                    }
                    // A previously unconfirmed fake return can become a
                    // local block later, without changing its vertex ID.
                    self.nodes[i].bits |= N_LOCAL | N_IN_GRAPH;
                    self.locals.push(i as u32);
                    if addr == self.func_addr {
                        self.startpoint = Some(i as u32);
                    }
                    return (i as u32, false, true, true);
                }
                Some(_) => {} // alias
            }
        }
        let r = self.addr_rec_or_new(addr);
        let local = self.addrs[r].local;
        if is_local
            && local != NIL
            && self.nodes[local as usize].key() == key
            && self.disc(local) == disc
        {
            return (local, false, false, false);
        }
        let (idx, created) = self.find_or_create_at(r, key, delta, disc);
        let fresh = !self.addrs[r].has_size(self);
        if fresh {
            self.nodes[idx as usize].set_in_graph(true);
        }
        if fresh || self.addrs[r].size == 0 {
            self.record_size(r, size);
        }
        if addr == self.func_addr {
            let startpoint_is_hook = self
                .startpoint
                .map(|s| self.nodes[s as usize].kind == NodeKind::Hook)
                .unwrap_or(false);
            if !startpoint_is_hook {
                self.startpoint = Some(idx);
            }
        }
        let mut new_local = false;
        if is_local && self.addrs[r].local == NIL {
            self.addrs[r].local = idx;
            self.locals.push(r as u32);
            new_local = true;
        }
        if kind == NodeKind::Block && self.addrs[r].block == NIL {
            self.addrs[r].block = idx;
        }
        (idx, created, new_local, true)
    }

    pub fn node_disc(&self, idx: u32) -> PyResult<u32> {
        self.node_ref(idx)?;
        Ok(self.disc(idx))
    }

    pub fn has_discs(&self) -> bool {
        self.side
            .as_ref()
            .is_some_and(|side| !side.discs.is_empty())
    }

    #[pyo3(signature = (kind, addr, size, thumb, disc=0))]
    pub fn find_node(
        &self,
        kind: NodeKind,
        addr: u64,
        size: u32,
        thumb: bool,
        disc: u32,
    ) -> Option<u32> {
        self.find_key((kind, addr, size, thumb), disc)
    }

    pub fn contains_node(&self, idx: u32) -> bool {
        self.nodes
            .get(idx as usize)
            .map(|n| n.in_graph())
            .unwrap_or(false)
    }

    /// `(kind, addr, size, thumb)` of a node id.
    pub fn node(&self, idx: u32) -> PyResult<(NodeKind, u64, u32, bool)> {
        let n = self.node_ref(idx)?;
        Ok((n.kind, n.addr, n.size, n.thumb()))
    }

    pub fn node_addr(&self, idx: u32) -> PyResult<u64> {
        Ok(self.node_ref(idx)?.addr)
    }

    pub fn node_size(&self, idx: u32) -> PyResult<u32> {
        Ok(self.node_ref(idx)?.size)
    }

    pub fn node_kind(&self, idx: u32) -> PyResult<NodeKind> {
        Ok(self.node_ref(idx)?.kind)
    }

    /// IDs of all graph members, in insertion order.
    pub fn nodes(&self) -> Vec<u32> {
        self.graph_nodes().collect()
    }

    /// Remove a node and its edges from the graph. Maps and flags that refer to it are left untouched.
    pub fn remove_node(&mut self, idx: u32) -> PyResult<bool> {
        self.node_ref(idx)?;
        Ok(self.detach_node(idx))
    }

    // --- edges ---------------------------------------------------------------------------------

    /// Missing nodes are added to the graph. Returns True if the edge is new.
    #[pyo3(signature = (src, dst, kind, present, outside=false, ins_addr=None, stmt_idx=None, confirmed=false))]
    #[expect(clippy::too_many_arguments)]
    pub fn add_edge(
        &mut self,
        src: u32,
        dst: u32,
        kind: EdgeKind,
        present: u8,
        outside: bool,
        ins_addr: Option<u64>,
        stmt_idx: Option<i64>,
        confirmed: bool,
    ) -> PyResult<bool> {
        self.node_ref(src)?;
        self.node_ref(dst)?;
        Ok(self.insert_edge(
            src,
            dst,
            Edge {
                kind,
                present,
                outside,
                ins_addr,
                stmt_idx,
                confirmed,
            },
        ))
    }

    pub fn remove_edge(&mut self, src: u32, dst: u32) -> bool {
        self.delete_edge(src, dst)
    }

    pub fn has_edge(&self, src: u32, dst: u32) -> bool {
        self.find_edge(src, dst).is_some()
    }

    /// The edge-data dict of an edge, or None.
    pub fn edge_data<'py>(
        slf: &Bound<'py, Self>,
        src: u32,
        dst: u32,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        // Building a dict may run Python code, so we release the borrow before we build the dicts
        let edge = {
            let g = slf.shared()?;
            g.slot(src, dst).map(|e| e.edge(&g))
        };
        edge.map(|e| e.to_dict(slf.py())).transpose()
    }

    pub fn set_edge_confirmed(&mut self, src: u32, dst: u32, confirmed: bool) -> PyResult<()> {
        let s = self
            .find_edge(src, dst)
            .ok_or_else(|| PyKeyError::new_err(format!("no edge ({src}, {dst})")))?;
        let edge = &mut self.edges[s as usize];
        if confirmed {
            edge.bits |= E_CONFIRMED;
        } else {
            edge.bits &= !E_CONFIRMED;
        }
        edge.present |= PRESENT_CONFIRMED;
        Ok(())
    }

    pub fn edge_kind(&self, src: u32, dst: u32) -> Option<EdgeKind> {
        self.slot(src, dst)
            .filter(|e| e.present & PRESENT_TYPE != 0)
            .map(|e| e.kind)
    }

    pub fn edge_is_outside(&self, src: u32, dst: u32) -> Option<bool> {
        self.slot(src, dst)
            .map(|e| e.present & PRESENT_OUTSIDE != 0 && e.outside())
    }

    pub fn edge_confirmed(&self, src: u32, dst: u32) -> Option<Option<bool>> {
        self.slot(src, dst)
            .map(|e| (e.present & PRESENT_CONFIRMED != 0).then_some(e.bits & E_CONFIRMED != 0))
    }

    /// `(src, dst)` pairs in networkx iteration order.
    pub fn edges(&self) -> Vec<(u32, u32)> {
        self.all_edges().map(|e| (e.src, e.dst)).collect()
    }

    /// `(src, dst, data)` triples in networkx iteration order.
    pub fn edges_with_data<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<Vec<(u32, u32, Bound<'py, PyDict>)>> {
        let edges: Vec<(u32, u32, Edge)> = {
            let g = slf.shared()?;
            g.all_edges().map(|e| (e.src, e.dst, e.edge(&g))).collect()
        };
        Self::edge_dicts(slf.py(), edges)
    }

    /// Edges of the local (intra-function) view, with data.
    pub fn local_edges_with_data<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<Vec<(u32, u32, Bound<'py, PyDict>)>> {
        let edges: Vec<(u32, u32, Edge)> = {
            let g = slf.shared()?;
            g.all_edges()
                .filter(|e| e.is_local())
                .map(|e| (e.src, e.dst, e.edge(&g)))
                .collect()
        };
        Self::edge_dicts(slf.py(), edges)
    }

    /// `(src, dst)` pairs of the edges of the local (intra-function) view.
    pub fn local_edges(&self) -> Vec<(u32, u32)> {
        self.all_edges()
            .filter(|e| e.is_local())
            .map(|e| (e.src, e.dst))
            .collect()
    }

    /// First function, hook or syscall successor in transition graph order. A jump table may
    /// have thousands of block successors, none of which need a Python object for this query.
    pub fn first_non_block_successor(&self, idx: u32) -> PyResult<Option<u32>> {
        self.node_ref(idx)?;
        Ok(self
            .outs(idx)
            .map(|e| e.dst)
            .find(|&dst| self.nodes[dst as usize].kind != NodeKind::Block))
    }

    /// Successors of a node in the local view, in edge insertion order.
    pub fn local_successors(&self, idx: u32) -> PyResult<Vec<(u32, EdgeKind)>> {
        self.node_ref(idx)?;
        Ok(self
            .outs(idx)
            .filter(|e| e.is_local())
            .map(|e| (e.dst, e.kind))
            .collect())
    }

    /// The local view is populated in source node order, including for edges inserted later.
    pub fn local_predecessors(&self, idx: u32) -> PyResult<Vec<u32>> {
        self.node_ref(idx)?;
        let mut preds: Vec<_> = self
            .ins(idx)
            .filter(|e| e.is_local())
            .map(|e| e.src)
            .collect();
        preds.sort_unstable();
        Ok(preds)
    }

    /// Reverse DFS postorder from the entry point, restricted to the nodes contributing to
    /// `targets` in a single forward pass. Predecessors visited later cannot supply state yet.
    pub fn local_rpo_dependencies(&self, targets: Vec<u64>) -> PyResult<Vec<(u32, Vec<u32>)>> {
        let Some(start) = self.startpoint else {
            return Ok(Vec::new());
        };
        // Compute the order on the entire reachable local graph first. Pruning a branch before
        // the DFS could change which incoming edges of a loop are available during the pass.
        let mut visited = vec![false; self.nodes.len()];
        let mut postorder = Vec::new();
        let mut stack = vec![(start, self.outs(start))];
        visited[start as usize] = true;
        while let Some((src, children)) = stack.last_mut() {
            if let Some(e) = children.next() {
                let dst = e.dst;
                if !visited[dst as usize] && e.is_local() {
                    visited[dst as usize] = true;
                    stack.push((dst, self.outs(dst)));
                }
            } else {
                postorder.push(*src);
                stack.pop();
            }
        }

        // Walk backwards through the pass. The still-visited nodes are precisely the reachable
        // ones earlier in reverse postorder. Retain every contributing join, even at skipped blocks.
        let targets: FxHashSet<_> = targets.into_iter().collect();
        let mut needed = vec![false; self.nodes.len()];
        let mut result = Vec::new();
        for idx in postorder {
            let i = idx as usize;
            visited[i] = false;
            if !needed[i] && !targets.contains(&self.nodes[i].addr) {
                continue;
            }
            let mut preds = self.local_predecessors(idx)?;
            preds.retain(|&p| visited[p as usize]);
            for &p in &preds {
                needed[p as usize] = true;
            }
            result.push((idx, preds));
        }
        result.reverse();
        Ok(result)
    }

    pub fn edges_of_kind(&self, kind: EdgeKind) -> Vec<(u32, u32)> {
        self.all_edges()
            .filter(|e| e.has_kind(kind))
            .map(|e| (e.src, e.dst))
            .collect()
    }

    /// Process callers in parallel once callee return facts have settled.
    /// PyO3 keeps all exclusive borrows on the caller thread. Only mutable
    /// Rust references are sent to workers, one graph per caller.
    #[staticmethod]
    fn finalize_call_batch(
        mut graphs: Vec<PyRefMut<'_, Self>>,
        index: &crate::function_core::FunctionIndex,
    ) -> PyResult<Vec<(usize, bool)>> {
        Self::finalize_batch(graphs.iter_mut().map(|g| &mut **g), index)
    }

    /// Resolve unconfirmed fake returns and mark nonreturning calls on
    /// the freshly built graph before Python has made any graph views.
    /// Multiple targets at a call site must *all* be known not to return.
    pub fn finalize_calls(
        &mut self,
        index: &crate::function_core::FunctionIndex,
    ) -> PyResult<bool> {
        let calls = self.edges_of_kind(EdgeKind::Call);
        let mut nonreturning = FxHashMap::default();
        let mut endpoints = Vec::new();
        for (src, dst) in calls {
            let site = self.nodes[src as usize].addr;
            let callee = self.nodes[dst as usize].addr;
            let no_ret = index.is_nonreturning(callee) && index.contains_addr(callee);
            *nonreturning.entry(site).or_insert(true) &= no_ret;
            if no_ret {
                endpoints.push(site);
            }
        }
        let mut changed = false;
        let mut removals = Vec::new();
        for (src, dst) in self.edges_of_kind(EdgeKind::FakeReturn) {
            if self.edge_confirmed(src, dst) == Some(Some(true)) {
                continue;
            }
            changed = true;
            if nonreturning.get(&self.nodes[src as usize].addr) == Some(&true) {
                removals.push((src, dst));
                continue;
            }
            if self.edge_is_outside(src, dst) != Some(true) {
                let n = &self.nodes[dst as usize];
                self.register_node(
                    true,
                    n.kind,
                    n.addr,
                    n.size,
                    n.thumb(),
                    n.delta(self, dst),
                    self.disc(dst),
                );
            }
            self.set_edge_confirmed(src, dst, true)?;
        }
        for (src, dst) in removals {
            self.remove_edge(src, dst);
        }
        for addr in endpoints {
            if let Some(id) = self.block_node_at(addr) {
                self.add_site(id, SiteKind::Callout)?;
                self.add_endpoint(id, EndpointKind::Call)?;
                changed = true;
            }
        }
        Ok(changed)
    }

    pub fn out_edges(&self, idx: u32) -> PyResult<Vec<(u32, u32)>> {
        self.node_ref(idx)?;
        Ok(self.outs(idx).map(|e| (idx, e.dst)).collect())
    }

    pub fn in_edges(&self, idx: u32) -> PyResult<Vec<(u32, u32)>> {
        self.node_ref(idx)?;
        Ok(self.ins(idx).map(|e| (e.src, idx)).collect())
    }

    pub fn successors(&self, idx: u32) -> PyResult<Vec<u32>> {
        self.node_ref(idx)?;
        Ok(self.outs(idx).map(|e| e.dst).collect())
    }

    pub fn predecessors(&self, idx: u32) -> PyResult<Vec<u32>> {
        self.node_ref(idx)?;
        Ok(self.ins(idx).map(|e| e.src).collect())
    }

    pub fn out_degree(&self, idx: u32) -> PyResult<usize> {
        self.node_ref(idx)?;
        Ok(self.outs(idx).count())
    }

    pub fn in_degree(&self, idx: u32) -> PyResult<usize> {
        self.node_ref(idx)?;
        Ok(self.ins(idx).count())
    }

    // --- local view: reads in the order of the `Function.graph` networkx view, without building it ----------

    /// Whether a node is in the local view (startpoint, a local block, or an end of a local edge).
    pub fn in_local_view(&self, idx: u32) -> bool {
        let Some(n) = self.nodes.get(idx as usize) else {
            return false;
        };
        if self.startpoint == Some(idx) || self.local_get(n.addr) == Some(idx) {
            return true;
        }
        n.in_graph()
            && (self.outs(idx).any(|e| e.is_local()) || self.ins(idx).any(|e| e.is_local()))
    }

    /// Local successors in `Function.graph.successors()` order.
    pub fn local_view_successors(&self, idx: u32) -> PyResult<Vec<u32>> {
        self.node_ref(idx)?;
        Ok(self.local_succs(idx).collect())
    }

    /// Local predecessors in `Function.graph.predecessors()` order (the view adds edges by source id).
    pub fn local_view_predecessors(&self, idx: u32) -> PyResult<Vec<u32>> {
        self.node_ref(idx)?;
        let mut preds: Vec<u32> = self
            .ins(idx)
            .filter(|e| e.is_local())
            .map(|e| e.src)
            .collect();
        preds.sort_unstable();
        Ok(preds)
    }

    /// `(dst, data)` of the local out-edges, in `Function.graph.out_edges(node, data=True)` order.
    pub fn local_out_edges_with_data<'py>(
        slf: &Bound<'py, Self>,
        idx: u32,
    ) -> PyResult<Vec<(u32, Bound<'py, PyDict>)>> {
        let edges: Vec<(u32, Edge)> = {
            let g = slf.shared()?;
            g.node_ref(idx)?;
            g.outs(idx)
                .filter(|e| e.is_local())
                .map(|e| (e.dst, e.edge(&g)))
                .collect()
        };
        edges
            .into_iter()
            .map(|(dst, e)| Ok((dst, e.to_dict(slf.py())?)))
            .collect()
    }

    /// `networkx.dfs_postorder_nodes(Function.graph, source)`.
    pub fn local_dfs_postorder(&self, source: u32) -> PyResult<Vec<u32>> {
        self.node_ref(source)?;
        let mut visited = vec![false; self.nodes.len()];
        let mut out = Vec::new();
        visited[source as usize] = true;
        let mut stack: Vec<(u32, EdgeIter<'_>)> = vec![(source, self.outs(source))];
        while let Some(&mut (parent, ref mut children)) = stack.last_mut() {
            let next = children.find(|e| e.is_local()).map(|e| e.dst);
            match next {
                Some(child) => {
                    if !visited[child as usize] {
                        visited[child as usize] = true;
                        stack.push((child, self.outs(child)));
                    }
                }
                None => {
                    out.push(parent);
                    stack.pop();
                }
            }
        }
        Ok(out)
    }

    /// The first FuncNode/HookNode/SyscallNode successor in `transition_graph.successors()` order, or None
    /// when the node is not in the graph or has none.
    pub fn first_callee_successor(&self, idx: u32) -> Option<u32> {
        let n = self.nodes.get(idx as usize)?;
        if !n.in_graph() {
            return None;
        }
        self.outs(idx).map(|e| e.dst).find(|&v| {
            matches!(
                self.nodes[v as usize].kind,
                NodeKind::Func | NodeKind::Hook | NodeKind::Syscall
            )
        })
    }

    pub fn outgoing_function_targets(&self) -> Vec<(u64, bool)> {
        let mut out = Vec::new();
        for idx in self.graph_nodes() {
            let n = &self.nodes[idx as usize];
            if matches!(n.kind, NodeKind::Hook | NodeKind::Syscall) && n.addr == self.func_addr {
                continue;
            }
            if matches!(n.kind, NodeKind::Func | NodeKind::Hook | NodeKind::Syscall) {
                out.push((n.addr, true));
            } else if self.ins(idx).any(|e| {
                e.has_kind(EdgeKind::Transition) && e.present & PRESENT_OUTSIDE != 0 && e.outside()
            }) {
                out.push((n.addr, false));
            }
        }
        out
    }

    // --- startpoint, local blocks, block sizes ----------------------------------------------------

    #[getter]
    pub fn get_startpoint(&self) -> Option<u32> {
        self.startpoint
    }

    #[setter]
    pub fn set_startpoint(&mut self, idx: Option<u32>) -> PyResult<()> {
        if let Some(i) = idx {
            self.node_ref(i)?;
        }
        self.startpoint = idx;
        Ok(())
    }

    pub fn local_at(&self, addr: u64) -> Option<u32> {
        self.local_get(addr)
    }

    pub fn set_local_at(&mut self, addr: u64, idx: u32) -> PyResult<()> {
        self.node_ref(idx)?;
        self.local_insert(addr, idx);
        Ok(())
    }

    pub fn is_local(&self, addr: u64) -> bool {
        self.local_get(addr).is_some()
    }

    pub fn local_addrs(&self) -> Vec<u64> {
        self.local_iter().map(|(a, _)| a).collect()
    }

    pub fn local_items(&self) -> Vec<(u64, u32)> {
        self.local_iter().collect()
    }

    pub fn local_count(&self) -> usize {
        self.locals.len()
    }

    /// Sum of the recorded block sizes of all local blocks (`Function.size`).
    pub fn local_size(&self) -> u64 {
        if self.addrs.is_empty() {
            return self
                .locals
                .iter()
                .map(|&i| u64::from(self.nodes[i as usize].size))
                .sum();
        }
        self.locals
            .iter()
            .map(|&r| self.record(r as usize))
            .filter(|r| r.has_size(self))
            .map(|r| r.size as u64)
            .sum()
    }

    pub fn block_node_at(&self, addr: u64) -> Option<u32> {
        self.block_get(addr)
    }

    pub fn set_block_node_at(&mut self, addr: u64, idx: u32) -> PyResult<()> {
        self.node_ref(idx)?;
        self.block_insert(addr, idx);
        Ok(())
    }

    pub fn block_size(&self, addr: u64) -> Option<u32> {
        self.size_get(addr)
    }

    pub fn set_block_size(&mut self, addr: u64, size: u32) {
        self.size_insert(addr, size);
    }

    pub fn has_block_size(&self, addr: u64) -> bool {
        self.size_get(addr).is_some()
    }

    // --- sites and endpoints -------------------------------------------------------------------

    pub fn add_site(&mut self, idx: u32, kind: SiteKind) -> PyResult<()> {
        self.node_ref(idx)?;
        self.nodes[idx as usize].flags |= kind.bit();
        self.flags |= kind.bit();
        Ok(())
    }

    pub fn has_site(&self, idx: u32, kind: SiteKind) -> PyResult<bool> {
        Ok(self.node_ref(idx)?.flags & kind.bit() != 0)
    }

    pub fn sites(&self, kind: SiteKind) -> Vec<u32> {
        self.iter_sites(kind).collect()
    }

    /// `CFGBase._nodes_reached_by_startpoint` for callees that are given as two sets of addresses.
    pub fn nodes_reached_by_startpoint(
        &self,
        nonreturning: FxHashSet<u64>,
        unknown: FxHashSet<u64>,
    ) -> Option<(FxHashSet<u32>, FxHashSet<u32>)> {
        self.reached_nodes(|callee| {
            if unknown.contains(&callee) {
                None
            } else {
                Some(!nonreturning.contains(&callee))
            }
        })
    }

    pub fn add_endpoint(&mut self, idx: u32, kind: EndpointKind) -> PyResult<()> {
        self.node_ref(idx)?;
        self.nodes[idx as usize].flags |= kind.bit();
        self.flags |= kind.bit();
        Ok(())
    }

    pub fn endpoints(&self, kind: EndpointKind) -> Vec<u32> {
        self.nodes_with_flag(kind.bit()).collect()
    }

    pub fn has_endpoint(&self, idx: u32, kind: EndpointKind) -> PyResult<bool> {
        Ok(self.node_ref(idx)?.flags & kind.bit() != 0)
    }

    /// Ordinary block endpoints without building Python CodeNodes.
    /// Preserve repeats across endpoint kinds. For aliases, the Python
    /// sets apply CodeNode equality and remain the source of truth.
    pub fn _block_endpoints(&self) -> Option<Vec<(u64, u32)>> {
        if self.has_aliases() {
            return None;
        }
        let mask = EP_CALL | EP_RETURN | EP_TRANSITION | EP_EXCEPTION;
        let mut endpoints = Vec::new();
        for id in self.nodes_with_flag(mask) {
            let node = &self.nodes[id as usize];
            if node.kind != NodeKind::Block {
                return None;
            }
            let count = (node.flags & mask).count_ones() as usize;
            endpoints.extend(std::iter::repeat_n((node.addr, node.size), count));
        }
        Some(endpoints)
    }

    pub fn has_any_endpoint(&self) -> bool {
        self.flags & (EP_CALL | EP_RETURN | EP_TRANSITION | EP_EXCEPTION) != 0
    }

    // --- call sites ----------------------------------------------------------------------------

    pub fn add_call_site(&mut self, addr: u64, target: Option<u64>, ret: Option<u64>) {
        self.put_call_site(addr, target, ret);
    }

    pub fn call_site(&self, addr: u64) -> Option<(Option<u64>, Option<u64>)> {
        self.call_site_pos(addr).map(|i| {
            let (_, target, ret) = self.call_sites[i].values(self.func_addr);
            (target, ret)
        })
    }

    pub fn call_sites(&self) -> Vec<(u64, Option<u64>, Option<u64>)> {
        self.call_sites
            .iter()
            .map(|c| c.values(self.func_addr))
            .collect()
    }

    pub fn call_site_addrs(&self) -> Vec<u64> {
        self.call_sites
            .iter()
            .map(|c| c.address(self.func_addr))
            .collect()
    }

    // --- normalization -------------------------------------------------------------------------

    /// Whether `normalize` would split a block: two blocks of the graph end at the same address.
    pub fn has_same_end_blocks(&self) -> bool {
        let mut ends = FxHashSet::default();
        for idx in self.graph_nodes() {
            let n = &self.nodes[idx as usize];
            if n.kind == NodeKind::Block
                && n.size != 0
                && !ends.insert(n.addr.wrapping_add(n.size as u64))
            {
                return true;
            }
        }
        false
    }

    /// Port of `Function.normalize`: split overlapping blocks that share an end address.
    /// `branch_ins_addr(addr, size)` lifts a block and returns the address of its branch instruction.
    /// `is_delay_slot(addr, size, ins_addr)` tests if the instruction at `ins_addr` is the delay slot of the branch
    /// that ends a block. It is None when the architecture does not have delay slots.
    #[pyo3(signature = (is_arm, branch_ins_addr, is_delay_slot=None))]
    pub fn normalize(
        slf: &Bound<'_, Self>,
        is_arm: bool,
        branch_ins_addr: &Bound<'_, PyAny>,
        is_delay_slot: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let mut g = slf.try_borrow_mut()?;
        let real = |a: u64| if is_arm { a & !1 } else { a };
        let mut end_addresses: IndexMap<u64, Vec<u32>> = IndexMap::new();
        for idx in g.graph_nodes() {
            let n = &g.nodes[idx as usize];
            if n.kind == NodeKind::Block && n.size != 0 {
                end_addresses
                    .entry(n.addr.wrapping_add(n.size as u64))
                    .or_default()
                    .push(idx);
            }
        }

        while let Some((&end_addr, group)) = end_addresses.iter().find(|(_, v)| v.len() > 1) {
            let mut all_nodes = group.clone();
            all_nodes.sort_by_key(|&i| g.nodes[i as usize].size);
            let smallest = all_nodes[0];
            let mut others: Vec<u32> = all_nodes[1..].to_vec();
            // We do not split a block between a branch and its delay slot
            let mut kept = Vec::new();
            if let Some(is_delay_slot) = is_delay_slot {
                let split_addr = g.nodes[smallest as usize].addr;
                let blocks: Vec<(u32, u64, u32)> = others
                    .iter()
                    .map(|&n| (n, g.nodes[n as usize].addr, g.nodes[n as usize].size))
                    .collect();
                // We must release the borrow before the callback runs Python code
                drop(g);
                others.clear();
                for (n, addr, size) in blocks {
                    if is_delay_slot.call1((addr, size, split_addr))?.extract()? {
                        kept.push(n);
                    } else {
                        others.push(n);
                    }
                }
                g = slf.try_borrow_mut()?;
            }
            let is_outside_node = !g.nodes[smallest as usize].in_graph();

            for &n in &others {
                let n_addr = g.nodes[n as usize].addr;
                let n_thumb = g.nodes[n as usize].thumb();
                let n_delta = g.nodes[n as usize].delta(&g, n);
                let n_disc = g.disc(n);
                let new_size = signed_distance(real(g.nodes[smallest as usize].addr), real(n_addr));
                if new_size <= 0 {
                    continue;
                }
                let new_size = new_size as u32;
                let new_end = n_addr.wrapping_add(new_size as u64);

                let existing = end_addresses.get(&new_end).and_then(|v| {
                    v.iter()
                        .copied()
                        .find(|&i| g.nodes[i as usize].addr == n_addr && g.disc(i) == n_disc)
                });
                let new_node = match existing {
                    Some(i) => i,
                    None => {
                        let (i, _) = g.find_or_create(
                            NodeKind::Block,
                            n_addr,
                            new_size,
                            n_thumb,
                            n_delta,
                            n_disc,
                        );
                        if let Some(b) = g.bytes_of(n) {
                            let cut = b[..b.len().min(new_size as usize)].to_vec();
                            g.side_mut().node_bytes.insert(i, cut);
                        }
                        g.size_insert(n_addr, new_size);
                        g.block_insert(n_addr, i);
                        end_addresses.entry(new_end).or_default().push(i);
                        i
                    }
                };

                let preds: Vec<(u32, Edge)> = g.ins(n).map(|e| (e.src, e.edge(&g))).collect();
                let succs: Vec<(u32, Edge)> = g.outs(n).map(|e| (e.dst, e.edge(&g))).collect();

                for &(d, data) in &succs {
                    if data.present & PRESENT_INS_ADDR != 0
                        && let Some(ins_addr) = data.ins_addr
                        && ins_addr < g.nodes[d as usize].addr
                    {
                        continue;
                    }
                    if g.find_edge(smallest, d).is_none() {
                        let target = if d == n { new_node } else { d };
                        g.insert_edge(smallest, target, data);
                    }
                }
                g.detach_node(n);

                if let Some(local) = g.local_get(n_addr)
                    && g.nodes[local as usize].size != new_size
                {
                    g.local_remove(n_addr);
                    g.local_insert(n_addr, new_node);
                }
                if let Some(size) = g.size_get(n_addr)
                    && size != new_size
                {
                    g.size_insert(n_addr, new_size);
                }
                for &(p, data) in &preds {
                    if !others.contains(&p) {
                        g.insert_edge(p, new_node, data);
                    }
                }

                let smallest_addr = g.nodes[smallest as usize].addr;
                if let Some(&new_successor) = all_nodes
                    .iter()
                    .find(|&&i| g.nodes[i as usize].addr == smallest_addr)
                {
                    // We must release the borrow before the callback runs Python code
                    drop(g);
                    let computed = branch_ins_addr.call1((n_addr, new_size));
                    g = slf.try_borrow_mut()?;
                    let computed: Option<u64> = computed?.extract()?;
                    let new_ins_addr =
                        computed.unwrap_or(n_addr.wrapping_add(new_size as u64).wrapping_sub(1));
                    g.insert_edge(
                        new_node,
                        new_successor,
                        Edge {
                            kind: EdgeKind::Transition,
                            present: PRESENT_TYPE | PRESENT_OUTSIDE | PRESENT_INS_ADDR,
                            outside: is_outside_node,
                            ins_addr: Some(new_ins_addr),
                            stmt_idx: None,
                            confirmed: false,
                        },
                    );
                }

                let flags = std::mem::take(&mut g.nodes[n as usize].flags);
                g.nodes[smallest as usize].flags |= flags;
            }
            // The blocks that we keep can overlap each other
            end_addresses.insert(
                end_addr,
                if kept.is_empty() {
                    vec![smallest]
                } else {
                    kept
                },
            );
        }

        if let Some(sp) = g.startpoint {
            let sp_node = g.nodes[sp as usize];
            if g.size_get(sp_node.addr) != Some(sp_node.size) {
                g.startpoint = g.block_get(sp_node.addr);
            }
        }
        Ok(())
    }

    // --- serialization -------------------------------------------------------------------------

    pub fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, &self.encode()?))
    }

    #[classmethod]
    pub fn from_bytes(cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Py<Self>> {
        Self::untracked(cls.py(), Self::decode(data)?)
    }

    /// Local block addresses of a serialized graph, without keeping the graph.
    #[staticmethod]
    pub fn local_block_addrs_from_bytes(data: &[u8]) -> PyResult<Vec<u64>> {
        Ok(Self::decode(data)?.local_addrs())
    }

    /// (local size, cyclomatic complexity) of a serialized graph, without keeping the graph.
    #[staticmethod]
    pub fn size_info_from_bytes(data: &[u8]) -> PyResult<(u64, i64)> {
        let g = Self::decode(data)?;
        Ok((g.local_size(), g.cyclomatic_complexity()))
    }

    fn __reduce__<'py>(
        slf: Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyBytes>,))> {
        let py = slf.py();
        let bytes = slf.shared()?.to_bytes(py)?;
        let from_bytes = slf.get_type().getattr("from_bytes")?;
        Ok((from_bytes, (bytes,)))
    }
}

pub fn function_graph(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NodeKind>()?;
    m.add_class::<EdgeKind>()?;
    m.add_class::<SiteKind>()?;
    m.add_class::<EndpointKind>()?;
    m.add_class::<FunctionGraph>()?;
    // We create the keys of the edge dicts at import, so that no method creates the keys later
    Edge {
        kind: EdgeKind::Transition,
        present: PRESENT_TYPE
            | PRESENT_OUTSIDE
            | PRESENT_INS_ADDR
            | PRESENT_STMT_IDX
            | PRESENT_CONFIRMED,
        outside: false,
        ins_addr: None,
        stmt_idx: None,
        confirmed: false,
    }
    .to_dict(m.py())?;
    m.add("PRESENT_TYPE", PRESENT_TYPE)?;
    m.add("PRESENT_OUTSIDE", PRESENT_OUTSIDE)?;
    m.add("PRESENT_INS_ADDR", PRESENT_INS_ADDR)?;
    m.add("PRESENT_STMT_IDX", PRESENT_STMT_IDX)?;
    m.add("PRESENT_CONFIRMED", PRESENT_CONFIRMED)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_adjacency_survives_detaching_a_self_loop() {
        let mut g = FunctionGraph::new(0);
        for addr in 0..6 {
            g.register_new_local(addr, 1);
        }
        let add = |g: &mut FunctionGraph, a, b| {
            assert!(
                g.add_edge(
                    a,
                    b,
                    EdgeKind::Transition,
                    PRESENT_TYPE,
                    false,
                    None,
                    None,
                    false
                )
                .unwrap()
            );
        };
        for i in [3, 0, 5, 2, 4, 1] {
            add(&mut g, 2, i);
            if i != 2 {
                add(&mut g, i, 2);
                add(&mut g, i, i);
            }
        }
        for i in [3, 1, 4] {
            assert!(g.remove_edge(i, 2));
            assert!(g.remove_edge(2, i));
        }
        assert_eq!(g.successors(2).unwrap(), vec![0, 5, 2]);
        assert_eq!(g.predecessors(2).unwrap(), vec![0, 5, 2]);
        assert!(g.remove_node(2).unwrap());
        for i in [0, 1, 3, 4, 5] {
            assert_eq!(g.predecessors(i).unwrap(), vec![i]);
            assert_eq!(g.successors(i).unwrap(), vec![i]);
        }
        add(&mut g, 2, 2);
        add(&mut g, 2, 5);
        add(&mut g, 5, 2);
        assert_eq!(g.successors(2).unwrap(), vec![2, 5]);
        assert_eq!(g.predecessors(2).unwrap(), vec![2, 5]);
        assert!(g.remove_node(2).unwrap());
        assert_eq!(g.successors(5).unwrap(), vec![5]);
        assert_eq!(g.predecessors(5).unwrap(), vec![5]);
    }

    #[test]
    fn wide_branches_preserve_order_and_reuse_slots() {
        let mut graph = FunctionGraph::new(0);
        let ids: Vec<_> = (0..40)
            .map(|addr| graph.add_node(NodeKind::Block, addr, 1, false, 0, 0).0)
            .collect();
        let link = |g: &mut FunctionGraph, from: u32, to: u32| {
            g.add_edge(
                from,
                to,
                EdgeKind::Transition,
                PRESENT_TYPE | PRESENT_INS_ADDR,
                false,
                Some(to as u64 + 10),
                None,
                false,
            )
            .unwrap()
        };
        for &dst in &ids {
            assert!(link(&mut graph, 0, dst));
            assert!(!link(&mut graph, 0, dst));
        }
        for &dst in &ids[1..35] {
            assert!(graph.remove_edge(0, dst));
            assert!(!graph.has_edge(0, dst));
        }
        for &dst in ids[1..35].iter().rev() {
            assert!(link(&mut graph, 0, dst));
        }
        let order = graph.successors(0).unwrap();
        assert_eq!(order[..7], [0, 35, 36, 37, 38, 39, 34]);
        let mut back = FunctionGraph::decode(&graph.encode().unwrap()).unwrap();
        assert_eq!(back.successors(0).unwrap(), order);
        for dst in ids {
            assert_eq!(
                back.edges[back.find_edge(0, dst).unwrap() as usize]
                    .edge(&back)
                    .ins_addr,
                Some(dst as u64 + 10)
            );
        }
        assert!(link(&mut back, 1, 0));
        assert!(back.remove_node(0).unwrap());
        assert_eq!(back.number_of_edges(), 0);
        assert!(!back.has_edge(0, 35));
        assert!(link(&mut back, 1, 2));
        assert_eq!(back.predecessors(2).unwrap(), [1]);
    }

    #[test]
    fn predecessor_order_survives_interleaved_removal_and_reinsertion() {
        let mut g = FunctionGraph::new(0);
        for a in 0..12 {
            g.add_node(NodeKind::Block, a, 1, false, 0, 0);
        }
        let link = |g: &mut FunctionGraph, src: u32, dst: u32| {
            g.add_edge(
                src,
                dst,
                EdgeKind::Transition,
                PRESENT_TYPE | PRESENT_STMT_IDX,
                false,
                None,
                Some(i64::MIN),
                false,
            )
            .unwrap()
        };
        for src in (0..12).rev() {
            for dst in 0..12 {
                assert!(link(&mut g, src, dst));
            }
        }
        for src in [0, 11, 6, 1] {
            assert!(g.remove_edge(src, 6));
            assert!(!g.remove_edge(src, 6));
        }
        assert_eq!(g.predecessors(6).unwrap(), [10, 9, 8, 7, 5, 4, 3, 2]);
        for src in [11, 6, 1, 0] {
            assert!(link(&mut g, src, 6));
            assert!(!link(&mut g, src, 6));
        }
        assert_eq!(
            g.predecessors(6).unwrap(),
            [10, 9, 8, 7, 5, 4, 3, 2, 11, 6, 1, 0]
        );
        assert_eq!(g.slot(6, 6).unwrap().edge(&g).stmt_idx, Some(i64::MIN));
        assert!(g.remove_node(6).unwrap());
        assert_eq!(g.number_of_edges(), 121);
        assert_eq!(
            g.successors(1).unwrap(),
            [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11]
        );
        assert_eq!(
            g.predecessors(1).unwrap(),
            [11, 10, 9, 8, 7, 5, 4, 3, 2, 1, 0]
        );
    }

    #[test]
    fn alias_chains_keep_thumb_and_custom_byte_offsets() {
        let mut g = FunctionGraph::new(7);
        let specs = [
            (NodeKind::Block, 4, false, 0),
            (NodeKind::Block, 4, true, -1),
            (NodeKind::Hook, 4, true, 0),
            (NodeKind::Block, 0, false, i32::MIN),
            (NodeKind::Func, 8, false, i32::MAX),
        ];
        for (kind, size, thumb, delta) in specs {
            assert!(g.add_node(kind, 7, size, thumb, delta, 0).1);
        }
        let back = FunctionGraph::decode(&g.encode().unwrap()).unwrap();
        for graph in [&g, &back] {
            assert!(graph.has_aliases());
            for (kind, size, thumb, delta) in specs {
                let id = graph.find_node(kind, 7, size, thumb, 0).unwrap();
                assert_eq!(graph.node_delta(id).unwrap(), delta);
            }
            assert_eq!(graph.find_node(NodeKind::Block, 7, 2, false, 0), None);
        }
    }

    #[test]
    fn distinguish_maximum_block_size_from_absence() {
        let mut g = FunctionGraph::new(7);
        g.add_node(NodeKind::Block, 7, 1, false, 0, 0);
        assert_eq!(g.block_size(7), None);
        for size in [u32::MAX, 0, 1, u32::MAX] {
            g.size_insert(7, size);
            assert_eq!(g.block_size(7), Some(size));
            let back = FunctionGraph::decode(&g.encode().unwrap()).unwrap();
            assert_eq!(back.block_size(7), Some(size));
        }
        g.register_new_local(8, u32::MAX);
        assert_eq!(g.local_size(), u64::from(u32::MAX));
    }

    #[test]
    fn edge_sites_use_the_source_even_after_partial_updates() {
        let mut g = FunctionGraph::new(0);
        let start = u64::MAX - 32;
        let src = g.register_new_local(start, 4);
        let dst = g.register_new_local(32, 1);
        for (addr, wide) in [
            (start, false),
            (3, false),
            (start - 1, true),
            (70000, true),
            (start + 3, false),
        ] {
            g.add_edge(
                src,
                dst,
                EdgeKind::Call,
                PRESENT_TYPE | PRESENT_INS_ADDR,
                false,
                Some(addr),
                None,
                false,
            )
            .unwrap();
            g.add_edge(
                src,
                dst,
                EdgeKind::Call,
                PRESENT_STMT_IDX,
                false,
                None,
                Some(-2),
                false,
            )
            .unwrap();
            let slot = g.slot(src, dst).unwrap();
            assert_eq!(slot.bits & E_WIDE_SITE != 0, wide);
            let restored = FunctionGraph::decode(&g.encode().unwrap()).unwrap();
            let edge = restored.slot(src, dst).unwrap().edge(&restored);
            assert_eq!((edge.ins_addr, edge.stmt_idx), (Some(addr), Some(-2)));
        }
    }

    #[test]
    fn full_width_statements_survive_merges_and_slot_reuse() {
        let mut g = FunctionGraph::new(1);
        for a in 1..=3 {
            g.add_node(NodeKind::Block, a, 1, false, 0, 0);
        }
        let put = |g: &mut FunctionGraph, dst, stmt| {
            g.add_edge(
                0,
                dst,
                EdgeKind::Transition,
                PRESENT_TYPE | PRESENT_STMT_IDX,
                false,
                None,
                stmt,
                false,
            )
            .unwrap()
        };
        assert!(put(&mut g, 1, Some(i64::MAX)));
        for value in [
            Some(i64::MIN),
            Some(-2),
            None,
            Some(i32::MIN.into()),
            Some(i64::MAX),
        ] {
            assert!(!put(&mut g, 1, value));
            let back = FunctionGraph::decode(&g.encode().unwrap()).unwrap();
            assert_eq!(back.slot(0, 1).unwrap().edge(&back).stmt_idx, value);
            assert_eq!(
                g.side.as_ref().unwrap().wide_sites.len(),
                usize::from(value.is_some_and(|v| i16::try_from(v).is_err()))
            );
        }
        assert!(g.remove_edge(0, 1));
        assert!(g.side.as_ref().unwrap().wide_sites.is_empty());
        assert!(put(&mut g, 2, Some(4)));
        assert_eq!(g.slot(0, 2).unwrap().edge(&g).stmt_idx, Some(4));
    }

    #[test]
    fn changing_a_local_invalidates_recent_registrations() {
        let mut g = FunctionGraph::new(7);
        let (a, ..) = g.register_node(true, NodeKind::Block, 7, 5, false, 0, 0);
        let (b, ..) = g.register_node(true, NodeKind::Block, 7, 3, false, 0, 0);
        assert_eq!(
            g.register_node(true, NodeKind::Block, 7, 5, false, 0, 0),
            (a, false, false, false)
        );
        g.set_local_at(7, b).unwrap();
        assert_eq!(
            g.register_node(true, NodeKind::Block, 7, 5, false, 0, 0),
            (a, false, false, true)
        );
        assert_eq!(g.local_at(7), Some(b));
        assert_eq!(g.local_addrs(), [7]);
    }

    #[test]
    fn normalize_keeps_a_branch_and_its_delay_slot_together() {
        // The block at 0 ends with a branch at 4 to 0x20 and its delay slot at 8. The block at 8 is a jump target.
        let mut g = FunctionGraph::new(0);
        let mut nodes = Vec::new();
        for (addr, size) in [(0, 0xc), (4, 8), (8, 4), (0xc, 4), (0x20, 4)] {
            nodes.push(
                g.register_node(true, NodeKind::Block, addr, size, false, 0, 0)
                    .0,
            );
        }
        let [whole, branch, slot, next, target] = nodes[..] else {
            unreachable!()
        };
        for (src, dst, ins_addr) in [
            (whole, next, 4),
            (whole, target, 4),
            (branch, next, 4),
            (branch, target, 4),
            (slot, next, 8),
        ] {
            g.add_edge(
                src,
                dst,
                EdgeKind::Transition,
                PRESENT_TYPE | PRESENT_INS_ADDR,
                false,
                Some(ins_addr),
                None,
                false,
            )
            .unwrap();
        }
        Python::initialize();
        let g = Python::attach(|py| {
            let branch_ins_addr = py.eval(c"lambda addr, size: addr", None, None).unwrap();
            let is_delay_slot = py
                .eval(
                    c"lambda addr, size, ins_addr: addr <= 4 < addr + size and ins_addr == 8",
                    None,
                    None,
                )
                .unwrap();
            let obj = Bound::new(py, g).unwrap();
            FunctionGraph::normalize(&obj, false, &branch_ins_addr, Some(&is_delay_slot)).unwrap();
            obj.borrow().clone()
        });
        assert_eq!(g.block_size(0), Some(4));
        assert_eq!(g.block_size(4), Some(8));
        assert_eq!(g.block_size(8), Some(4));
        for (src, dst) in [(0, 4), (4, 0xc), (4, 0x20), (8, 0xc)] {
            let (src, dst) = (g.block_node_at(src).unwrap(), g.block_node_at(dst).unwrap());
            assert!(g.find_edge(src, dst).is_some());
        }
        assert!(g.find_edge(branch, slot).is_none());
    }

    #[test]
    fn encoder_reuses_storage_across_removed_and_live_nodes() {
        let mut encoder = GraphEncoder::default();
        let mut buf = Vec::new();
        let mut graph = FunctionGraph::new(0x1000);
        let (a, _) = graph.add_node(NodeKind::Block, 0x900, 2, false, 0, 0);
        let (b, _, _, _) = graph.register_node(true, NodeKind::Block, 0x1000, 1, false, 0, 0);
        graph.set_node_bytes(a, &[1, 2]).unwrap();
        graph.set_node_bytes(b, &[3]).unwrap();
        graph.add_call_site(0x1000, Some(0x8000), None);
        encoder.encode(&graph, &mut buf).unwrap();
        let dense = buf.clone();
        let mut sparse = graph.clone();
        sparse.remove_node(a).unwrap();
        encoder.encode(&sparse, &mut buf).unwrap();
        let back = FunctionGraph::decode(&buf).unwrap();
        assert_eq!(back.nodes(), vec![0]);
        assert_eq!(back.bytes_of(0).unwrap(), &[3]);
        assert_eq!(back.local_at(0x1000), Some(0));
        let empty = FunctionGraph::new(0x2000);
        encoder.encode(&empty, &mut buf).unwrap();
        assert_eq!(buf, empty.encode().unwrap());
        encoder.encode(&graph, &mut buf).unwrap();
        assert_eq!(buf, dense);
    }

    #[test]
    fn round_trip_keeps_nodes_edges_and_maps() {
        let mut g = FunctionGraph::new(0x1000);
        let (a, _, _, _) = g.register_node(true, NodeKind::Block, 0x1000, 8, false, 0, 0);
        let (b, _, _, _) = g.register_node(true, NodeKind::Block, 0x1008, 4, false, 0, 0);
        let (f, _) = g.add_node(NodeKind::Func, 0x2000, 0, false, 0, 0);
        g.add_edge(
            a,
            b,
            EdgeKind::Transition,
            PRESENT_TYPE | PRESENT_OUTSIDE | PRESENT_INS_ADDR,
            false,
            Some(0x1004),
            None,
            false,
        )
        .unwrap();
        g.add_edge(
            b,
            f,
            EdgeKind::Call,
            PRESENT_TYPE | PRESENT_STMT_IDX,
            false,
            None,
            Some(-2),
            false,
        )
        .unwrap();
        assert!(!g.has_sites(SiteKind::Ret));
        assert!(!g.has_any_endpoint());
        g.add_site(b, SiteKind::Ret).unwrap();
        g.add_endpoint(b, EndpointKind::Return).unwrap();
        assert!(g.has_sites(SiteKind::Ret));
        assert!(g.has_any_endpoint());
        g.add_call_site(0x1008, Some(0x2000), None);

        let payload = g.to_payload();
        let bytes = postcard::to_stdvec(&payload).unwrap();
        let back = FunctionGraph::from_payload(postcard::from_bytes(&bytes).unwrap()).unwrap();

        assert_eq!(back.nodes(), vec![0, 1, 2]);
        assert_eq!(back.edges(), vec![(0, 1), (1, 2)]);
        assert_eq!(back.get_startpoint(), Some(0));
        assert_eq!(back.local_addrs(), vec![0x1000, 0x1008]);
        assert_eq!(back.block_size(0x1008), Some(4));
        assert!(back.has_sites(SiteKind::Ret));
        assert!(!back.has_sites(SiteKind::Jumpout));
        assert!(back.has_any_endpoint());
        assert_eq!(back.sites(SiteKind::Ret), vec![1]);
        assert_eq!(back.endpoints(EndpointKind::Return), vec![1]);
        assert_eq!(back.call_sites(), vec![(0x1008, Some(0x2000), None)]);
        let e = back.slot(1, 2).unwrap().edge(&back);
        assert_eq!(e.stmt_idx, Some(-2));
        assert_eq!(e.present, PRESENT_TYPE | PRESENT_STMT_IDX);
    }

    #[test]
    fn address_index_preserves_registration_and_detached_nodes() {
        let mut g = FunctionGraph::new(0);
        g.register_node(false, NodeKind::Block, 1, 4, false, 0, 0);
        g.register_node(true, NodeKind::Block, 0, 8, false, 0, 0);
        g.add_node(NodeKind::Block, 2, 4, false, 0, 0);
        g.remove_node(0).unwrap();
        assert_eq!(
            g.register_node(true, NodeKind::Block, 1, 4, false, 0, 0),
            (0, false, true, true)
        );
        assert!(!g.contains_node(0));
        assert_eq!(g.local_items(), vec![(0, 1), (1, 0)]);
        assert_eq!(g.block_size(2), None);
        assert!(g.side.is_none());
        let mut indexed = FunctionGraph::decode(&g.encode().unwrap()).unwrap();
        assert_eq!(indexed.encode().unwrap(), g.encode().unwrap());
        for addr in 3..32 {
            g.register_node(true, NodeKind::Block, addr, 4, false, 0, 0);
            indexed.register_node(true, NodeKind::Block, addr, 4, false, 0, 0);
        }
        assert_eq!(indexed.encode().unwrap(), g.encode().unwrap());
        assert!(
            g.side
                .as_ref()
                .is_some_and(|s| s.addr_index.get().is_some_and(|a| a.len() == 32))
        );
        assert_eq!(g.block_node_at(1), Some(0));
        assert_eq!(g.local_at(0), Some(1));
        assert_eq!(g.block_size(2), None);
    }

    #[test]
    fn normalize_splits_a_block_across_2_63() {
        const BASE: u64 = (1 << 63) - 8;
        let mut g = FunctionGraph::new(BASE);
        let (big, _, _, _) = g.register_node(true, NodeKind::Block, BASE, 0x10, false, 0, 0);
        let (small, _, _, _) = g.register_node(true, NodeKind::Block, BASE + 8, 8, false, 0, 0);
        let (tail, _, _, _) = g.register_node(true, NodeKind::Block, BASE + 0x10, 4, false, 0, 0);
        for src in [big, small] {
            g.add_edge(
                src,
                tail,
                EdgeKind::Transition,
                PRESENT_TYPE | PRESENT_INS_ADDR,
                false,
                Some(BASE + 0xe),
                None,
                false,
            )
            .unwrap();
        }
        Python::initialize();
        let g = Python::attach(|py| {
            let branch_ins_addr = py
                .eval(c"lambda addr, size: addr + size - 2", None, None)
                .unwrap();
            let obj = Bound::new(py, g).unwrap();
            FunctionGraph::normalize(&obj, false, &branch_ins_addr, None).unwrap();
            obj.borrow().clone()
        });
        assert_eq!(g.block_size(BASE), Some(8));
        assert_eq!(g.block_size(BASE + 8), Some(8));
        let head = g.block_node_at(BASE).unwrap();
        assert_ne!(head, big);
        assert!(g.find_edge(head, small).is_some());
    }

    #[test]
    fn reached_nodes_stop_at_return_sites_of_nonreturning_callees() {
        let mut g = FunctionGraph::new(0);
        for addr in 0..4 {
            g.register_node(true, NodeKind::Block, addr, 1, false, 0, 0);
        }
        g.register_node(false, NodeKind::Func, 10, 0, false, 0, 0);
        g.register_node(false, NodeKind::Func, 11, 0, false, 0, 0);
        // Block 0 calls function 10, block 1 calls function 11, and block 2 jumps out of the function
        for (u, v, kind, outside) in [
            (0, 4, EdgeKind::Call, false),
            (0, 1, EdgeKind::FakeReturn, false),
            (1, 5, EdgeKind::Call, false),
            (1, 2, EdgeKind::FakeReturn, false),
            (2, 3, EdgeKind::Transition, true),
        ] {
            g.add_edge(
                u,
                v,
                kind,
                PRESENT_TYPE | PRESENT_OUTSIDE,
                outside,
                None,
                None,
                false,
            )
            .unwrap();
        }
        let reached = |g: &FunctionGraph, second_callee: Option<bool>| {
            let (reached, undecided) = g
                .reached_nodes(|callee| {
                    if callee == 10 {
                        Some(true)
                    } else {
                        second_callee
                    }
                })
                .unwrap();
            let mut reached: Vec<u32> = reached.into_iter().collect();
            let mut undecided: Vec<u32> = undecided.into_iter().collect();
            reached.sort_unstable();
            undecided.sort_unstable();
            (reached, undecided)
        };
        assert!(
            FunctionGraph::new(0)
                .reached_nodes(|_| Some(true))
                .is_none()
        );
        assert_eq!(reached(&g, Some(true)), (vec![0, 1, 2, 3], vec![]));
        assert_eq!(reached(&g, None), (vec![0, 1], vec![2, 3]));
        assert_eq!(reached(&g, Some(false)), (vec![0, 1], vec![]));
    }

    #[test]
    fn local_dependencies_follow_one_reverse_postorder_pass() {
        let mut g = FunctionGraph::new(0);
        for addr in 0..7 {
            g.register_node(true, NodeKind::Block, addr, 1, false, 0, 0);
        }
        g.register_node(false, NodeKind::Func, 7, 0, false, 0, 0);
        // Diamond with a back edge, a side exit, an unreachable predecessor, and an outside edge.
        for (u, v, kind, outside) in [
            (0, 1, EdgeKind::Transition, false),
            (0, 2, EdgeKind::FakeReturn, false),
            (2, 3, EdgeKind::Exception, false),
            (1, 3, EdgeKind::Transition, false),
            (1, 4, EdgeKind::Transition, false),
            (3, 1, EdgeKind::Transition, false),
            (5, 3, EdgeKind::Transition, false),
            (3, 6, EdgeKind::Transition, true),
            (3, 7, EdgeKind::Call, false),
        ] {
            g.add_edge(
                u,
                v,
                kind,
                PRESENT_TYPE | PRESENT_OUTSIDE,
                outside,
                None,
                None,
                false,
            )
            .unwrap();
        }
        assert_eq!(g.first_non_block_successor(0).unwrap(), None);
        assert_eq!(g.first_non_block_successor(3).unwrap(), Some(7));
        assert_eq!(g.local_predecessors(3).unwrap(), vec![1, 2, 5]);
        assert_eq!(
            g.local_successors(3).unwrap(),
            vec![(1, EdgeKind::Transition)]
        );
        assert_eq!(
            g.local_rpo_dependencies(vec![3, 5, 6, 7]).unwrap(),
            vec![(0, vec![]), (2, vec![0]), (1, vec![0]), (3, vec![1, 2])]
        );
        assert_eq!(
            g.local_rpo_dependencies(vec![1]).unwrap(),
            vec![(0, vec![]), (1, vec![0])]
        );
        assert!(g.local_rpo_dependencies(vec![5]).unwrap().is_empty());
    }

    #[test]
    fn hub_promotion_survives_shrink_and_reinsertion() {
        let mut g = FunctionGraph::new(1);
        let src = g.add_node(NodeKind::Block, 1, 4, false, 0, 0).0;
        let mut dst = Vec::new();
        for i in 0..=HUB_MIN_DEGREE {
            let n = g.add_node(NodeKind::Block, 10 + i as u64, 4, false, 0, 0).0;
            dst.push(n);
            assert!(
                g.add_edge(
                    src,
                    n,
                    EdgeKind::Transition,
                    PRESENT_TYPE,
                    false,
                    None,
                    None,
                    false
                )
                .unwrap()
            );
            assert_eq!(g.nodes[src as usize].is_hub(), i == HUB_MIN_DEGREE);
        }
        for &n in &dst {
            assert!(g.remove_edge(src, n));
            assert!(!g.has_edge(src, n));
        }
        for &n in dst.iter().rev() {
            assert!(
                g.add_edge(
                    src,
                    n,
                    EdgeKind::Transition,
                    PRESENT_TYPE,
                    false,
                    None,
                    None,
                    false
                )
                .unwrap()
            );
            assert!(g.has_edge(src, n));
        }
        assert_eq!(
            g.successors(src).unwrap(),
            dst.into_iter().rev().collect::<Vec<_>>()
        );
    }

    #[test]
    fn add_edge_merges_like_networkx() {
        let mut g = FunctionGraph::new(0);
        let (a, _) = g.add_node(NodeKind::Block, 0, 1, false, 0, 0);
        let (b, _) = g.add_node(NodeKind::Block, 1, 1, false, 0, 0);
        g.add_edge(
            a,
            b,
            EdgeKind::FakeReturn,
            PRESENT_TYPE | PRESENT_OUTSIDE,
            false,
            None,
            None,
            false,
        )
        .unwrap();
        g.add_edge(
            a,
            b,
            EdgeKind::Transition,
            PRESENT_TYPE | PRESENT_INS_ADDR,
            true,
            Some(7),
            None,
            false,
        )
        .unwrap();
        let e = g.slot(a, b).unwrap().edge(&g);
        assert_eq!(e.kind, EdgeKind::Transition);
        assert!(!e.outside);
        assert_eq!(e.ins_addr, Some(7));
        assert_eq!(e.present, PRESENT_TYPE | PRESENT_OUTSIDE | PRESENT_INS_ADDR);
        assert_eq!(g.number_of_edges(), 1);
    }

    #[test]
    fn shrink_keeps_the_graph() {
        let mut g = FunctionGraph::new(0x10);
        let mut prev = None;
        for i in 0..20u64 {
            let (n, _, _, _) = g.register_node(true, NodeKind::Block, 0x10 + i, 1, false, 0, 0);
            if let Some(p) = prev {
                g.add_edge(
                    p,
                    n,
                    EdgeKind::Transition,
                    PRESENT_TYPE,
                    false,
                    None,
                    None,
                    false,
                )
                .unwrap();
            }
            g.add_call_site(0x10 + i, Some(0x1000), None);
            prev = Some(n);
        }
        let before = postcard::to_stdvec(&g.to_payload()).unwrap();
        g.shrink();
        assert_eq!(g.nodes.capacity(), g.nodes.len());
        assert_eq!(g.edges.capacity(), g.edges.len());
        assert_eq!(postcard::to_stdvec(&g.to_payload()).unwrap(), before);
        // the graph grows again after a shrink
        let (n, _, _, _) = g.register_node(true, NodeKind::Block, 0x100, 1, false, 0, 0);
        g.add_edge(
            prev.unwrap(),
            n,
            EdgeKind::Transition,
            PRESENT_TYPE,
            false,
            None,
            None,
            false,
        )
        .unwrap();
        assert_eq!(g.number_of_edges(), 20);
        assert_eq!(g.local_at(0x100), Some(n));
    }

    #[test]
    fn reused_encoder_keeps_graph_discriminators_local() {
        let mut graph = FunctionGraph::new(7);
        graph.add_node(NodeKind::Block, 8, 2, false, 0, 11);
        let (id, ..) = graph.register_node(true, NodeKind::Block, 7, 4, false, 0, 33);
        let mut encoder = GraphEncoder::default();
        let mut buf = Vec::new();
        assert!(!encoder.spill(&graph, &mut buf).unwrap());
        assert_eq!(buf[0], FORMAT_VERSION_DISC);
        let decoded = FunctionGraph::decode(&buf).unwrap();
        let live = decoded.find_node(NodeKind::Block, 7, 4, false, 33).unwrap();
        assert_eq!(decoded.disc(live), graph.disc(id));

        let mut ordinary = FunctionGraph::new(7);
        ordinary.register_node(true, NodeKind::Block, 7, 4, false, 0, 0);
        encoder.encode(&ordinary, &mut buf).unwrap();
        assert_eq!(buf, ordinary.encode().unwrap());
        assert_eq!(buf[0], FORMAT_VERSION);
        assert!(!FunctionGraph::decode(&buf).unwrap().has_discs());
    }

    #[test]
    fn disc_separates_nodes_and_round_trips() {
        let mut g = FunctionGraph::new(0x10);
        let (a, _, _, _) = g.register_node(true, NodeKind::Block, 0x10, 4, false, 0, 1);
        let (b, created, new_local, _) =
            g.register_node(true, NodeKind::Block, 0x10, 4, false, 0, 2);
        assert_ne!(a, b);
        assert!(created);
        assert!(!new_local);
        g.add_edge(
            a,
            b,
            EdgeKind::Transition,
            PRESENT_TYPE,
            false,
            None,
            None,
            false,
        )
        .unwrap();
        assert_eq!(g.find_node(NodeKind::Block, 0x10, 4, false, 0), None);
        assert_eq!(g.find_node(NodeKind::Block, 0x10, 4, false, 2), Some(b));

        let bytes = g.encode().unwrap();
        assert_eq!(bytes[0], FORMAT_VERSION_DISC);
        let back = FunctionGraph::decode(&bytes).unwrap();
        assert_eq!(back.node_disc(a).unwrap(), 1);
        assert_eq!(back.node_disc(b).unwrap(), 2);
        assert_eq!(back.find_node(NodeKind::Block, 0x10, 4, false, 2), Some(b));
        assert_eq!(back.edges(), vec![(a, b)]);

        let mut plain = FunctionGraph::new(0x10);
        plain.register_node(true, NodeKind::Block, 0x10, 4, false, 0, 0);
        assert_eq!(plain.encode().unwrap()[0], FORMAT_VERSION);
    }

    #[test]
    fn remove_node_keeps_maps() {
        let mut g = FunctionGraph::new(0x10);
        let (a, _, _, _) = g.register_node(true, NodeKind::Block, 0x10, 2, false, 0, 0);
        let (b, _, _, _) = g.register_node(true, NodeKind::Block, 0x12, 2, false, 0, 0);
        g.add_edge(
            a,
            b,
            EdgeKind::Transition,
            PRESENT_TYPE,
            false,
            None,
            None,
            false,
        )
        .unwrap();
        assert!(g.remove_node(b).unwrap());
        assert_eq!(g.number_of_edges(), 0);
        assert_eq!(g.nodes(), vec![a]);
        assert_eq!(g.local_at(0x12), Some(b));
        assert_eq!(g.out_degree(a).unwrap(), 0);
    }
    #[test]
    fn streamed_records_need_no_index_until_queried() {
        let mut g = FunctionGraph::new(0);
        for i in 0..32 {
            g.register_new_local(i, 1);
            g.register_new_call(i, 0, None);
        }
        let side = g.side.as_ref().unwrap();
        assert!(side.call_index.get().is_none());
        assert!(side.addr_index.get().is_none());
        assert_eq!(g.call_site_pos(13), Some(13));
        assert_eq!(g.addr_rec(24), Some(24));
        for i in 32..65 {
            g.register_new_local(i, 1);
            g.register_new_call(i, 0, None);
            assert_eq!(g.call_site_pos(i), Some(i as usize));
            assert_eq!(g.addr_rec(i), Some(i as usize));
        }
        let copy = g.clone();
        assert_eq!(copy.local_at(64), Some(64));
        assert_eq!(copy.call_site_pos(64), Some(64));
    }

    #[test]
    fn derived_addresses_expand_without_changing_order_or_size() {
        let base = 0x1234;
        let mut g = FunctionGraph::new(base);
        g.register_new_local(base, 7);
        let callee = g.add_node(NodeKind::Func, 0x9000, 0, false, 0, 0);
        let delayed = g.add_node(NodeKind::Block, base + 7, 4, false, 0, 0);
        assert_eq!(g.block_size(base + 7), None);
        for i in 1..32 {
            g.register_new_local(base + 16 * i, 2);
        }
        assert_eq!(g.addr_rec(0x9000), Some(callee.0 as usize));
        assert_eq!(
            g.register_node(true, NodeKind::Block, base + 7, 4, false, 0, 0),
            (delayed.0, false, true, true)
        );
        assert_eq!(g.local_items().last(), Some(&(base + 7, delayed.0)));
        assert_eq!(g.local_size(), 73);
        assert_eq!(g.block_node_at(0x9000), None);
        assert!(g.addrs.is_empty());
        let expected = g.encode().unwrap();
        let mut buf = Vec::new();
        assert!(GraphEncoder::default().spill(&g, &mut buf).unwrap());
        GraphEncoder::expand_spill(&mut buf).unwrap();
        assert_eq!(expected, buf);
        let mut expanded = g.clone();
        expanded.materialize_addrs();
        assert_eq!(expanded.encode().unwrap(), expected);
        for graph in [&mut expanded, &mut g] {
            graph.set_block_size(base + 7, u32::MAX);
            graph.set_block_node_at(base, delayed.0).unwrap();
            graph.set_local_at(0xbeef, callee.0).unwrap();
            assert_eq!(graph.local_size(), u64::from(u32::MAX) + 69);
            assert_eq!(graph.local_at(0xbeef), Some(callee.0));
            assert_eq!(graph.block_node_at(base), Some(delayed.0));
            assert_eq!(
                graph.find_node(NodeKind::Func, 0x9000, 0, false, 0),
                Some(callee.0)
            );
        }
        assert_eq!(expanded.encode().unwrap(), g.encode().unwrap());
    }

    #[test]
    fn discovered_blocks_use_the_same_ids_and_wire_records() {
        let mut fresh = FunctionGraph::new(0x1000);
        let mut normal = fresh.clone();
        for i in 0..40 {
            let addr = 0x1000 + i * 256;
            let size = (i % 17) as u32;
            let id = fresh.register_new_local(addr, size);
            assert_eq!(
                id,
                normal
                    .register_node(true, NodeKind::Block, addr, size, false, 0, 0)
                    .0
            );
            if i == 20 {
                for g in [&mut fresh, &mut normal] {
                    g.add_node(NodeKind::Func, 0x1000, 0, false, 0, 0);
                }
            }
            assert_eq!(fresh.local_items(), normal.local_items());
            assert_eq!(fresh.encode().unwrap(), normal.encode().unwrap());
        }
    }

    #[test]
    fn call_site_offsets_preserve_full_width_values_and_order() {
        let base = 0x1_0000_0000;
        let mut g = FunctionGraph::new(base);
        let boundary = base - (1_u64 << 31);
        let mut expected = vec![
            (0, None, Some(u64::MAX)),
            (base + 4, Some(boundary), Some(base + 6)),
            (boundary, Some(base), None),
            (base - 1, Some(base + (1_u64 << 31)), Some(boundary)),
            (u64::MAX, Some(0), None),
        ];
        expected.extend((1..=24).map(|n| (base + n * 16, Some(base - n), None)));
        for &(a, t, r) in &expected {
            g.add_call_site(a, t, r);
        }
        // Replace a far record with a near one while the index exists,
        // then promote a different entry without changing its order.
        assert_eq!(
            g.call_site(base + 4),
            Some((Some(boundary), Some(base + 6)))
        );
        g.add_call_site(base + 4, Some(base), None);
        expected[1] = (base + 4, Some(base), None);
        g.add_call_site(boundary, None, Some(boundary));
        expected[2] = (boundary, None, Some(boundary));
        let restored = FunctionGraph::decode(&g.encode().unwrap()).unwrap();
        for graph in [&g, &restored] {
            assert_eq!(graph.call_sites(), expected);
            for &(addr, target, ret) in &expected {
                assert_eq!(graph.call_site(addr), Some((target, ret)));
            }
            assert_eq!(
                graph.call_site_addrs(),
                expected.iter().map(|r| r.0).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn private_spill_preserves_wire_order_and_full_width_values() {
        let mut encoder = GraphEncoder::default();
        let mut buf = Vec::new();
        let mut check = |g: &FunctionGraph, packed: bool| {
            assert_eq!(encoder.spill(g, &mut buf).unwrap(), packed);
            if packed {
                GraphEncoder::expand_spill(&mut buf).unwrap();
            }
            assert_eq!(buf, g.encode().unwrap());
        };
        for base in [0, 1 << 63, u64::MAX - 5] {
            let mut g = FunctionGraph::new(base);
            let a = g.register_new_local(base, 4);
            let f = g
                .add_node(NodeKind::Func, base.wrapping_sub(8), 0, false, 0, 0)
                .0;
            let b = g
                .register_node(true, NodeKind::Block, base.wrapping_add(6), 8, false, 0, 0)
                .0;
            for (u, v, ins) in [(a, f, Some(u64::MAX)), (a, b, Some(0)), (f, b, None)] {
                g.add_edge(
                    u,
                    v,
                    EdgeKind::Call,
                    PRESENT_TYPE | PRESENT_INS_ADDR | PRESENT_STMT_IDX,
                    true,
                    ins,
                    Some(i64::MIN),
                    false,
                )
                .unwrap();
            }
            g.add_call_site(base, Some(0), Some(u64::MAX));
            g.add_call_site(base.wrapping_sub(5), None, Some(base));
            check(&g, true);
            g.set_local_at(base.wrapping_sub(8), f).unwrap();
            g.set_block_node_at(base, b).unwrap();
            check(&g, true);
            let alias = g.add_node(NodeKind::Hook, base, 1, true, -1, 0).0;
            check(&g, true);
            g.remove_node(alias).unwrap();
            check(&g, false);
            g.set_node_bytes(a, &[1, 2, 3, 4]).unwrap();
            check(&g, false);
        }
    }
}
