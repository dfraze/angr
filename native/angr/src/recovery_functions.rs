//! Scan-time function store for CFGFast.
//!
//! Exposed as `angr.rustylib.recovery_functions.RecoveryFunctions`. It holds the per-function records of the
//! functions that CFGFast's scan creates (flags, returning status, info keys, the shared `FunctionGraph`), the
//! non-returning sets, and the callgraph. Everything `make_functions` later reads from the scan-time
//! `kb.functions` is here; the Python `RecoveryFunction` objects are views over these records.
//!
//! Every mutating call replicates one of the `Function` mutators (`register`, `transit_to`, `call_to`, ...) on
//! the graph and records a log entry so the Python view can update its networkx mirrors incrementally.

mod calls;
mod recipe;
use crate::shared_borrow::SharedBorrow;
use calls::ScanCalls;
use recipe::Recipe;
pub(crate) use recipe::Step;
use std::borrow::Cow;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use indexmap::IndexMap;
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt, PyString};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::cfg::jobs::ScanAddresses;
use crate::function_core::{ChangeCursor, ChangeLog, FunctionIndex, NetChanges};
use crate::function_graph::{
    EdgeKind, EndpointKind, FunctionGraph, NodeKind, PRESENT_CONFIRMED, PRESENT_INS_ADDR,
    PRESENT_OUTSIDE, PRESENT_STMT_IDX, PRESENT_TYPE, SiteKind,
};
use crate::ordered_map::OrderedMap;

/// Log entry ops; the view replays them onto its networkx mirrors.
pub const LOG_REGISTER: u8 = 0;
pub const LOG_GRAPH_NODE: u8 = 1;
pub const LOG_ADD_EDGE: u8 = 2;
pub const LOG_SET_CONFIRMED: u8 = 3;
pub const LOG_REMOVE_EDGE: u8 = 4;

/// Bits of the second operand of a LOG_REGISTER entry.
pub const REG_NEW_LOCAL: u32 = 1;
pub const REG_IN_GRAPH: u32 = 2;

/// Callgraph edge types, in the order `FunctionManager` names them.
pub const CG_CALL: u8 = 0;
pub const CG_FAKERET: u8 = 1;
pub const CG_TRANSITION: u8 = 2;
pub const CG_EXCEPTION: u8 = 3;
pub const CG_NONE: u8 = 4;

/// `(kind, addr, size, thumb)`: the identity of a CodeNode without the object.
pub type NodeSpec = (NodeKind, u64, u32, bool);

/// The `Function.info` key that tells whether a function uses the x87 register stack.
pub const X87_INFO_KEY: &str = "uses_x87_stack";
pub(crate) const BP_INFO_KEY: &str = "bp_as_gpr";

/// A JSON-able `Function.info` value; the typed variants are what the scan reads from Rust.
#[derive(Clone)]
pub enum InfoValue {
    Bool(bool),
    Int(i64),
    Str(String),
    Other(Py<PyAny>),
}

impl InfoValue {
    pub(crate) fn from_py(obj: &Bound<'_, PyAny>) -> Self {
        if let Ok(b) = obj.cast::<PyBool>() {
            return InfoValue::Bool(b.is_true());
        }
        if let Ok(i) = obj.cast::<PyInt>()
            && let Ok(v) = i.extract::<i64>()
        {
            return InfoValue::Int(v);
        }
        if let Ok(s) = obj.cast::<PyString>()
            && let Ok(v) = s.to_str()
        {
            return InfoValue::Str(v.to_owned());
        }
        InfoValue::Other(obj.clone().unbind())
    }

    pub(crate) fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(match self {
            InfoValue::Bool(b) => PyBool::new(py, *b).to_owned().into_any(),
            InfoValue::Int(i) => i.into_pyobject(py)?.into_any(),
            InfoValue::Str(s) => PyString::new(py, s).into_any(),
            InfoValue::Other(o) => o.bind(py).clone(),
        })
    }
}

type Metadata = IndexMap<String, InfoValue>;

/// Most functions have only the x87 and base pointer flags. Use shared
/// immutable defaults until a caller asks for mutable metadata or a
/// view. Both cases use the same allocation for all uncommon fields.
#[derive(Default)]
enum RecordInfo {
    #[default]
    Empty,
    X86 {
        x87: bool,
        bp: Option<bool>,
    },
    Owned(Box<ViewFields>),
}

impl RecordInfo {
    fn read(&self) -> &Metadata {
        use std::sync::LazyLock;
        static EMPTY: LazyLock<Metadata> = LazyLock::new(IndexMap::new);
        // The scanner records x87 first, followed by the frame check.
        static X86: LazyLock<[[Metadata; 3]; 2]> = LazyLock::new(|| {
            [false, true].map(|x87| {
                [None, Some(false), Some(true)].map(|bp| {
                    let mut m = Metadata::from([(X87_INFO_KEY.to_owned(), InfoValue::Bool(x87))]);
                    if let Some(b) = bp {
                        m.insert(BP_INFO_KEY.to_owned(), InfoValue::Bool(b));
                    }
                    m
                })
            })
        });
        match self {
            Self::Empty => &EMPTY,
            Self::X86 { x87, bp } => &X86[*x87 as usize][bp.map_or(0, |b| 1 + b as usize)],
            Self::Owned(view) => &view.info,
        }
    }

    fn write(&mut self) -> &mut Metadata {
        &mut self.view_mut().info
    }

    fn view(&self) -> Option<&ViewFields> {
        match self {
            Self::Owned(view) => Some(view),
            _ => None,
        }
    }

    fn view_mut(&mut self) -> &mut ViewFields {
        if !matches!(self, Self::Owned(_)) {
            *self = Self::Owned(Box::new(ViewFields {
                info: self.read().clone(),
                ..ViewFields::default()
            }));
        }
        let Self::Owned(view) = self else {
            unreachable!()
        };
        view
    }
}

/// Views need names and mutation history. The scanner normally only reads
/// status, graph and metadata, so avoid storing three empty vectors per head.
#[derive(Default)]
struct ViewFields {
    info: Metadata,
    /// Bumped on every graph mutation made through the store. A pending
    /// private graph counts its own generations during replay.
    generation: u64,
    name: String,
    previous_names: Vec<String>,
    log: Option<Vec<(u8, u32, u32)>>,
}

// A plain scan-time graph has no Python aliases until graph() publishes
// the first view. Work on it as a Rust value in the meantime. Imported
// graphs and previously observed graphs always retain their object identity.
pub(crate) enum ScanGraph {
    // Ordinary functions keep the register/return summary next to
    // their fields. Only the variable-length edits need an allocation.
    Private(Recipe),
    Shared(Py<FunctionGraph>),
}

use crate::function_graph::{GraphRef, ReadGraph, WriteGraph};

impl ScanGraph {
    pub(crate) fn try_borrow<'a>(&'a self, py: Python<'a>) -> PyResult<ReadGraph<'a>> {
        Ok(match self {
            Self::Private(g) => GraphRef::Private(&g.read().0),
            Self::Shared(g) => GraphRef::Shared(g.bind(py).try_borrow()?),
        })
    }

    pub(crate) fn borrow<'a>(&'a self, py: Python<'a>) -> ReadGraph<'a> {
        self.try_borrow(py).expect("graph already borrowed mutably")
    }

    pub(crate) fn try_borrow_mut<'a>(&'a mut self, py: Python<'a>) -> PyResult<WriteGraph<'a>> {
        Ok(match self {
            Self::Private(g) => GraphRef::Private(g.write()),
            Self::Shared(g) => GraphRef::Shared(g.bind(py).try_borrow_mut()?),
        })
    }

    pub(crate) fn publish(&mut self, py: Python<'_>, addr: u64) -> PyResult<Py<FunctionGraph>> {
        match self {
            Self::Shared(g) => Ok(g.clone_ref(py)),
            Self::Private(g) => {
                let obj = FunctionGraph::untracked(py, FunctionGraph::new(addr))?;
                std::mem::swap(&mut *obj.borrow_mut(py), g.write());
                *self = Self::Shared(obj.clone_ref(py));
                Ok(obj)
            }
        }
    }
}

pub struct FuncRecord {
    fields: FuncFields,
    pub(crate) graph: ScanGraph,
}

impl std::ops::Deref for FuncRecord {
    type Target = FuncFields;
    fn deref(&self) -> &FuncFields {
        &self.fields
    }
}

impl std::ops::DerefMut for FuncRecord {
    fn deref_mut(&mut self) -> &mut FuncFields {
        &mut self.fields
    }
}

pub struct FuncFields {
    /// Independent of is_default_name, which views can change on its own.
    implicit_name: bool,
    pub is_default_name: bool,
    pub binary_name: Option<Arc<str>>,
    pub is_syscall: bool,
    pub is_simprocedure: bool,
    pub is_plt: bool,
    pub is_alignment: bool,
    pub returning: Option<bool>,
    // Only a hint for repeated calls. The entry node is independently
    // owned by the paged CFG and its local ID can be reused.
    pub(crate) entry_local: u32,
    info: RecordInfo,
}

impl FuncRecord {
    fn new(graph: ScanGraph) -> Self {
        Self {
            graph,
            fields: FuncFields {
                implicit_name: false,
                is_default_name: false,
                binary_name: None,
                is_syscall: false,
                is_simprocedure: false,
                is_plt: false,
                is_alignment: false,
                returning: None,
                entry_local: u32::MAX,
                info: RecordInfo::default(),
            },
        }
    }

    pub(crate) fn ops<'a>(&'a mut self, py: Python<'a>) -> PyResult<FuncOps<'a>> {
        Ok(FuncOps {
            rec: &mut self.fields,
            g: self.graph.try_borrow_mut(py)?,
        })
    }
}

impl FuncFields {
    fn view_mut(&mut self) -> &mut ViewFields {
        self.info.view_mut()
    }

    pub(crate) fn name(&self, addr: u64) -> Cow<'_, str> {
        if self.implicit_name {
            Cow::Owned(format!("sub_{addr:x}"))
        } else {
            Cow::Borrowed(self.info.view().map_or("", |v| v.name.as_str()))
        }
    }

    pub(crate) fn previous_names(&self) -> &[String] {
        self.info
            .view()
            .map_or(&[], |v| v.previous_names.as_slice())
    }

    fn disable_log(&mut self) {
        if let RecordInfo::Owned(v) = &mut self.info {
            v.log = None;
        }
    }

    pub(crate) fn info(&self) -> &Metadata {
        self.info.read()
    }

    // The scan asks about the same few fields on every frame and
    // call. Only user-supplied metadata needs a dictionary lookup.
    pub(crate) fn info_contains(&self, key: &str) -> bool {
        match &self.info {
            RecordInfo::Empty => false,
            RecordInfo::X86 { bp, .. } => {
                key == X87_INFO_KEY || (key == BP_INFO_KEY && bp.is_some())
            }
            RecordInfo::Owned(view) => view.info.contains_key(key),
        }
    }

    pub(crate) fn set_bp_as_gpr(&mut self, value: bool) {
        if let RecordInfo::X86 { bp, .. } = &mut self.info {
            *bp = Some(value);
        } else {
            self.info
                .write()
                .insert(BP_INFO_KEY.to_owned(), InfoValue::Bool(value));
        }
    }

    /// When copying into rebuilt functions x87 is recomputed from CFG nodes.
    pub(crate) fn only_base_pointer(&self) -> Option<bool> {
        match &self.info {
            RecordInfo::X86 { bp, .. } => *bp,
            // Publishing a name or view also promotes the inline flags
            // to a map. A lone frame flag after discarding the old x87
            // fields must still use the shared immutable combination.
            RecordInfo::Owned(view) => {
                let InfoValue::Bool(bp) = view.info.get(BP_INFO_KEY)? else {
                    return None;
                };
                view.info
                    .keys()
                    .all(|k| matches!(k.as_str(), BP_INFO_KEY | X87_INFO_KEY | "x87_ret_ftops"))
                    .then_some(*bp)
            }
            RecordInfo::Empty => None,
        }
    }

    pub(crate) fn add_x87_node(&mut self, uses_x87_stack: Option<bool>) {
        let uses = uses_x87_stack != Some(false);
        match &mut self.info {
            RecordInfo::Empty => {
                self.info = RecordInfo::X86 {
                    x87: uses,
                    bp: None,
                }
            }
            RecordInfo::X86 { x87, .. } => *x87 |= uses,
            RecordInfo::Owned(view) => {
                let info = &mut view.info;
                if uses {
                    if !matches!(info.get(X87_INFO_KEY), Some(InfoValue::Bool(true))) {
                        info.insert(X87_INFO_KEY.to_owned(), InfoValue::Bool(true));
                    }
                } else if !info.contains_key(X87_INFO_KEY) {
                    info.insert(X87_INFO_KEY.to_owned(), InfoValue::Bool(false));
                }
            }
        }
    }
}

/// The name of a callgraph edge type; None for `CG_NONE`.
fn cg_type_name(ty: u8) -> Option<&'static str> {
    match ty {
        CG_CALL => Some("call"),
        CG_FAKERET => Some("fakeret"),
        CG_TRANSITION => Some("transition"),
        CG_EXCEPTION => Some("exception"),
        _ => None,
    }
}

fn cg_type_id(name: &str) -> Option<u8> {
    match name {
        "call" => Some(CG_CALL),
        "fakeret" => Some(CG_FAKERET),
        "transition" => Some(CG_TRANSITION),
        "exception" => Some(CG_EXCEPTION),
        _ => None,
    }
}

/// A node of a networkx graph as a callgraph node: an int (not a bool) that fits 64 bits.
fn cg_node(n: &Bound<'_, PyAny>) -> Option<u64> {
    if n.is_exact_instance_of::<PyInt>() {
        n.extract().ok()
    } else {
        None
    }
}

/// The number of neighbors from which a callgraph node keeps its neighbors in a hash-indexed map. A node with
/// fewer neighbors scans a vector. This is a tuning value.
const CG_HUB_MIN_LEN: usize = 32;

/// The types of the edges of one node pair, in insertion order.
#[derive(Clone)]
enum EdgeTypes {
    Inline {
        len: u8,
        types: [u8; 14],
    },
    #[expect(clippy::box_collection, reason = "the box keeps EdgeTypes at 16 bytes")]
    Heap(Box<Vec<u8>>),
}

impl Default for EdgeTypes {
    fn default() -> Self {
        EdgeTypes::Inline {
            len: 0,
            types: [0; 14],
        }
    }
}

impl EdgeTypes {
    fn as_slice(&self) -> &[u8] {
        match self {
            EdgeTypes::Inline { len, types } => &types[..*len as usize],
            EdgeTypes::Heap(types) => types,
        }
    }

    fn push(&mut self, ty: u8) {
        match self {
            EdgeTypes::Inline { len, types } => {
                if (*len as usize) < types.len() {
                    types[*len as usize] = ty;
                    *len += 1;
                } else {
                    let mut heap = types.to_vec();
                    heap.push(ty);
                    *self = EdgeTypes::Heap(Box::new(heap));
                }
            }
            EdgeTypes::Heap(types) => types.push(ty),
        }
    }

    fn pop(&mut self) {
        match self {
            EdgeTypes::Inline { len, .. } => *len = len.saturating_sub(1),
            EdgeTypes::Heap(types) => {
                types.pop();
            }
        }
    }
}

/// The neighbors of a callgraph node on one side, in insertion order, each with a value.
#[derive(Clone)]
enum Adjacency<V> {
    // Leaves need no allocation. Preserve insertion order on promotion.
    One(u64, V),
    Small(Vec<(u64, V)>),
    Hub(Box<OrderedMap<u64, V>>),
}

impl<V> Default for Adjacency<V> {
    fn default() -> Self {
        Adjacency::Small(Vec::new())
    }
}

impl<V: Default> Adjacency<V> {
    fn len(&self) -> usize {
        match self {
            Adjacency::One(..) => 1,
            Adjacency::Small(items) => items.len(),
            Adjacency::Hub(map) => map.len(),
        }
    }

    fn get(&self, n: u64) -> Option<&V> {
        match self {
            Adjacency::One(k, v) => (*k == n).then_some(v),
            Adjacency::Small(items) => items.iter().find(|(k, _)| *k == n).map(|(_, v)| v),
            Adjacency::Hub(map) => map.get(&n),
        }
    }

    fn get_mut(&mut self, n: u64) -> Option<&mut V> {
        match self {
            Adjacency::One(k, v) => (*k == n).then_some(v),
            Adjacency::Small(items) => items.iter_mut().find(|(k, _)| *k == n).map(|(_, v)| v),
            Adjacency::Hub(map) => map.get_mut(&n),
        }
    }

    fn contains(&self, n: u64) -> bool {
        self.get(n).is_some()
    }

    /// The value of `n`. A missing neighbor is added at the end with the default value first.
    fn get_or_insert_default(&mut self, n: u64) -> &mut V {
        if let Adjacency::Small(items) = self
            && items.is_empty()
            && items.capacity() == 0
        {
            *self = Adjacency::One(n, V::default());
        } else if let Adjacency::One(k, v) = self
            && *k != n
        {
            *self = Adjacency::Small(vec![(*k, std::mem::take(v)), (n, V::default())]);
        } else if let Adjacency::Small(items) = self
            && items.len() >= CG_HUB_MIN_LEN
        {
            let mut map = OrderedMap::new();
            for (k, v) in std::mem::take(items) {
                map.insert(k, v);
            }
            *self = Adjacency::Hub(Box::new(map));
        }
        match self {
            Adjacency::One(_, v) => v,
            Adjacency::Small(items) => {
                let i = match items.iter().position(|(k, _)| *k == n) {
                    Some(i) => i,
                    None => {
                        if items.len() == items.capacity() && items.len() < 4 {
                            items.reserve_exact(1);
                        }
                        items.push((n, V::default()));
                        items.len() - 1
                    }
                };
                &mut items[i].1
            }
            Adjacency::Hub(map) => map.get_or_insert_default(n),
        }
    }

    /// Removes `n` and keeps the order of the remaining neighbors.
    fn shift_remove(&mut self, n: u64) -> Option<V> {
        match self {
            Adjacency::One(k, v) => {
                if *k != n {
                    return None;
                }
                let value = std::mem::take(v);
                *self = Self::default();
                Some(value)
            }
            Adjacency::Small(items) => {
                let i = items.iter().position(|(k, _)| *k == n)?;
                Some(items.remove(i).1)
            }
            Adjacency::Hub(map) => map.shift_remove(&n),
        }
    }

    fn for_each(&self, mut f: impl FnMut(u64, &V)) {
        match self {
            Adjacency::One(k, v) => f(*k, v),
            Adjacency::Small(items) => {
                for (k, v) in items {
                    f(*k, v);
                }
            }
            Adjacency::Hub(map) => {
                for (k, v) in map.iter() {
                    f(*k, v);
                }
            }
        }
    }

    fn keys(&self) -> Vec<u64> {
        let mut keys = Vec::with_capacity(self.len());
        self.for_each(|k, _| keys.push(k));
        keys
    }

    fn shrink(&mut self) {
        match self {
            Adjacency::One(..) => {}
            Adjacency::Small(items) => items.shrink_to_fit(),
            Adjacency::Hub(map) => map.shrink_to_fit(),
        }
    }
}

#[derive(Clone, Default)]
struct CallGraphNode {
    succ: Adjacency<EdgeTypes>,
    pred: Adjacency<()>,
}

/// A networkx MultiDiGraph of function addresses whose edges have at most a `type`; insertion orders are kept.
/// The key of an edge is its position among the edges of the same node pair.
#[pyclass(module = "angr.rustylib.recovery_functions")]
#[derive(Clone, Default)]
pub struct CallGraph {
    nodes: OrderedMap<u64, CallGraphNode>,
}

impl CallGraph {
    pub(crate) fn reserve(&mut self, count: usize) {
        self.nodes.reserve(count);
    }
    pub(crate) fn add_node_at(&mut self, n: u64, position: usize) {
        self.nodes.get_or_insert_at(n, position);
    }
    pub(crate) fn add_edge_at(&mut self, u: u64, v: u64, ty: u8, src: usize, dst: usize) -> bool {
        self.add_node_at(u, src);
        self.add_node_at(v, dst);
        let types = self
            .nodes
            .get_mut(&u)
            .unwrap()
            .succ
            .get_or_insert_default(v);
        if types.as_slice().contains(&ty) {
            return false;
        }
        types.push(ty);
        self.nodes
            .get_mut(&v)
            .unwrap()
            .pred
            .get_or_insert_default(u);
        true
    }

    pub(crate) fn for_each_predecessor(&self, addr: u64, mut visit: impl FnMut(u64)) {
        if let Some(node) = self.nodes.get(&addr) {
            node.pred.for_each(|n, _| visit(n));
        }
    }
}

impl CallGraph {
    fn edges_of(&self, u: u64, out: &mut Vec<(u64, u64, u8)>) {
        if let Some(node) = self.nodes.get(&u) {
            node.succ.for_each(|v, types| {
                for &t in types.as_slice() {
                    out.push((u, v, t));
                }
            });
        }
    }

    fn edges_to(&self, v: u64, out: &mut Vec<(u64, u64, u8)>) {
        if let Some(node) = self.nodes.get(&v) {
            node.pred.for_each(|u, _| {
                for &t in self.types_of(u, v) {
                    out.push((u, v, t));
                }
            });
        }
    }

    fn types_of(&self, u: u64, v: u64) -> &[u8] {
        self.nodes
            .get(&u)
            .and_then(|node| node.succ.get(v))
            .map_or(&[], EdgeTypes::as_slice)
    }

    /// Give back the unused capacity of the tables.
    pub fn shrink(&mut self) {
        self.nodes.shrink_to_fit();
        for node in self.nodes.values_mut() {
            node.succ.shrink();
            node.pred.shrink();
        }
    }

    /// The graph that a MultiDiGraph holds, or None if this class cannot hold it.
    fn read_networkx(g: &Bound<'_, PyAny>) -> PyResult<Option<CallGraph>> {
        let (Ok(node_d), Ok(succ_d), Ok(pred_d)) = (
            g.getattr("_node")?.cast_into::<PyDict>(),
            g.getattr("_succ")?.cast_into::<PyDict>(),
            g.getattr("_pred")?.cast_into::<PyDict>(),
        ) else {
            return Ok(None);
        };
        let mut cg = CallGraph::default();
        for (n, attrs) in node_d.iter() {
            let Some(n) = cg_node(&n) else {
                return Ok(None);
            };
            if attrs.len()? != 0 {
                return Ok(None);
            }
            cg.add_node(n);
        }
        for (u, nbrs) in succ_d.iter() {
            let (Some(u), Ok(nbrs)) = (cg_node(&u), nbrs.cast::<PyDict>()) else {
                return Ok(None);
            };
            if !cg.contains(u) {
                return Ok(None);
            }
            for (v, keyed) in nbrs.iter() {
                let (Some(v), Ok(keyed)) = (cg_node(&v), keyed.cast::<PyDict>()) else {
                    return Ok(None);
                };
                if !cg.contains(v) || keyed.is_empty() {
                    return Ok(None);
                }
                let mut types = EdgeTypes::default();
                for (i, (key, data)) in keyed.iter().enumerate() {
                    if cg_node(&key) != Some(i as u64) {
                        return Ok(None);
                    }
                    let Ok(data) = data.cast::<PyDict>() else {
                        return Ok(None);
                    };
                    let ty = match data.len() {
                        0 => Some(CG_NONE),
                        1 => match data.get_item("type")? {
                            Some(name) => match name.cast::<PyString>() {
                                Ok(name) => cg_type_id(name.to_str()?),
                                Err(_) => None,
                            },
                            None => None,
                        },
                        _ => None,
                    };
                    let Some(ty) = ty else {
                        return Ok(None);
                    };
                    types.push(ty);
                }
                *cg.nodes.get_mut(&u).unwrap().succ.get_or_insert_default(v) = types;
            }
        }
        for (v, nbrs) in pred_d.iter() {
            let (Some(v), Ok(nbrs)) = (cg_node(&v), nbrs.cast::<PyDict>()) else {
                return Ok(None);
            };
            if !cg.contains(v) {
                return Ok(None);
            }
            for u in nbrs.keys() {
                let Some(u) = cg_node(&u) else {
                    return Ok(None);
                };
                if !cg.has_edge(u, v) {
                    return Ok(None);
                }
                cg.nodes.get_mut(&v).unwrap().pred.get_or_insert_default(u);
            }
        }
        Ok(Some(cg))
    }
}

#[pymethods]
impl CallGraph {
    #[new]
    fn py_new() -> Self {
        CallGraph::default()
    }

    /// The graph that a networkx MultiDiGraph holds, with its node, adjacency and key orders. None if the graph
    /// has something that this class cannot hold: a node that is not an address, node attributes, edge
    /// attributes other than a known `type`, or keys other than 0, 1, ...
    #[staticmethod]
    fn from_networkx(g: &Bound<'_, PyAny>) -> PyResult<Option<CallGraph>> {
        Self::read_networkx(g)
    }

    pub fn copy(&self) -> CallGraph {
        self.clone()
    }

    pub fn clear(&mut self) {
        *self = CallGraph::default();
    }

    pub fn add_node(&mut self, n: u64) {
        self.nodes.get_or_insert_default(n);
    }

    pub fn contains(&self, n: u64) -> bool {
        self.nodes.contains_key(&n)
    }

    /// Adds the edge unless an edge of the same type exists (what `FunctionManager._add_*` check first).
    #[pyo3(name = "add_edge_once")]
    pub fn add_edge(&mut self, u: u64, v: u64, ty: u8) -> bool {
        self.add_edge_at(u, v, ty, usize::MAX, usize::MAX)
    }

    /// networkx `add_edge`: adds another edge between the two nodes. Returns its key.
    #[pyo3(name = "add_edge")]
    pub fn push_edge(&mut self, u: u64, v: u64, ty: u8) -> PyResult<usize> {
        if ty > CG_NONE {
            return Err(PyValueError::new_err(format!(
                "unknown callgraph edge type {ty}"
            )));
        }
        self.add_node(u);
        self.add_node(v);
        let types = self
            .nodes
            .get_mut(&u)
            .unwrap()
            .succ
            .get_or_insert_default(v);
        types.push(ty);
        let key = types.as_slice().len() - 1;
        self.nodes
            .get_mut(&v)
            .unwrap()
            .pred
            .get_or_insert_default(u);
        Ok(key)
    }

    /// networkx `remove_edge(u, v)`: removes the edge that was added last between the two nodes.
    pub fn remove_edge(&mut self, u: u64, v: u64) -> bool {
        let Some(succ) = self.nodes.get_mut(&u).map(|node| &mut node.succ) else {
            return false;
        };
        let Some(types) = succ.get_mut(v) else {
            return false;
        };
        types.pop();
        if types.as_slice().is_empty() {
            succ.shift_remove(v);
            self.nodes.get_mut(&v).unwrap().pred.shift_remove(u);
        }
        true
    }

    pub fn remove_node(&mut self, n: u64) -> bool {
        let Some(node) = self.nodes.shift_remove(&n) else {
            return false;
        };
        node.succ.for_each(|v, _| {
            if let Some(other) = self.nodes.get_mut(&v) {
                other.pred.shift_remove(n);
            }
        });
        node.pred.for_each(|u, _| {
            if let Some(other) = self.nodes.get_mut(&u) {
                other.succ.shift_remove(n);
            }
        });
        true
    }

    pub fn nodes(&self) -> Vec<u64> {
        self.nodes.keys().copied().collect()
    }

    pub fn number_of_nodes(&self) -> usize {
        self.nodes.len()
    }

    pub fn number_of_edges(&self) -> usize {
        let mut count = 0;
        for node in self.nodes.values() {
            node.succ
                .for_each(|_, types| count += types.as_slice().len());
        }
        count
    }

    /// Visit each caller once in the same order as the final Python
    /// fake-return pass (sorted callees, per-callee set of predecessors).
    fn nonreturning_callers(
        &self,
        index: &crate::function_core::FunctionIndex,
    ) -> PyResult<Vec<u64>> {
        use crate::cfg::jobs::{cpython_set_order, py_hash_u64};
        let mut seen = rustc_hash::FxHashSet::default();
        let mut result = Vec::new();
        let mut callers = Vec::new();
        for addr in index.nonreturning_addrs() {
            callers.clear();
            callers.extend(self.predecessors(addr)?.into_iter().filter(|&p| p != addr));
            let mut visit = |caller| {
                if seen.insert(caller) && index.contains_addr(caller) {
                    result.push(caller);
                }
            };
            match callers.as_slice() {
                [] => (),
                &[only] => visit(only),
                _ => {
                    let hashes: Vec<_> = callers.iter().copied().map(py_hash_u64).collect();
                    for i in cpython_set_order(&hashes) {
                        visit(callers[i]);
                    }
                }
            }
        }
        Ok(result)
    }

    pub fn predecessors(&self, n: u64) -> PyResult<Vec<u64>> {
        Ok(self.nodes.get(&n).ok_or_else(|| missing(n))?.pred.keys())
    }

    pub fn successors(&self, n: u64) -> PyResult<Vec<u64>> {
        Ok(self.nodes.get(&n).ok_or_else(|| missing(n))?.succ.keys())
    }

    /// The successors of every node, in node order.
    pub fn successor_lists(&self) -> Vec<(u64, Vec<u64>)> {
        self.nodes
            .iter()
            .map(|(u, node)| (*u, node.succ.keys()))
            .collect()
    }

    pub fn in_degree(&self, n: u64) -> PyResult<usize> {
        let node = self.nodes.get(&n).ok_or_else(|| missing(n))?;
        let mut degree = 0;
        node.pred
            .for_each(|u, _| degree += self.types_of(u, n).len());
        Ok(degree)
    }

    pub fn out_degree(&self, n: u64) -> PyResult<usize> {
        let node = self.nodes.get(&n).ok_or_else(|| missing(n))?;
        let mut degree = 0;
        node.succ
            .for_each(|_, types| degree += types.as_slice().len());
        Ok(degree)
    }

    pub fn has_edge(&self, u: u64, v: u64) -> bool {
        self.nodes.get(&u).is_some_and(|node| node.succ.contains(v))
    }

    /// `(u, v, type)` of every out-edge of `n`, or of every edge when `n` is None.
    #[pyo3(signature = (n=None))]
    pub fn out_edges(&self, n: Option<u64>) -> PyResult<Vec<(u64, u64, u8)>> {
        let mut out = Vec::new();
        match n {
            Some(u) => {
                if !self.contains(u) {
                    return Err(missing(u));
                }
                self.edges_of(u, &mut out);
            }
            None => {
                for &u in self.nodes.keys() {
                    self.edges_of(u, &mut out);
                }
            }
        }
        Ok(out)
    }

    /// `(u, v, type)` of every in-edge of `n`, or of every edge when `n` is None.
    #[pyo3(signature = (n=None))]
    pub fn in_edges(&self, n: Option<u64>) -> PyResult<Vec<(u64, u64, u8)>> {
        let mut out = Vec::new();
        match n {
            Some(v) => {
                if !self.contains(v) {
                    return Err(missing(v));
                }
                self.edges_to(v, &mut out);
            }
            None => {
                for &v in self.nodes.keys() {
                    self.edges_to(v, &mut out);
                }
            }
        }
        Ok(out)
    }

    /// The edge types of (u, v) in insertion order.
    pub fn edge_types(&self, u: u64, v: u64) -> Vec<u8> {
        self.types_of(u, v).to_vec()
    }

    /// Fills an empty networkx MultiDiGraph with this graph, with the same node, adjacency and key orders.
    pub fn fill_networkx(&self, py: Python<'_>, graph: &Bound<'_, PyAny>) -> PyResult<()> {
        let node_d = graph.getattr("_node")?.cast_into::<PyDict>()?;
        let succ_d = graph.getattr("_succ")?.cast_into::<PyDict>()?;
        let pred_d = graph.getattr("_pred")?.cast_into::<PyDict>()?;
        if !node_d.is_empty() {
            return Err(PyValueError::new_err("the graph is not empty"));
        }
        let types = [CG_CALL, CG_FAKERET, CG_TRANSITION, CG_EXCEPTION]
            .map(|kind| pyo3::types::PyString::intern(py, cg_type_name(kind).unwrap()));
        // Reuse a single Python integer per address. The successor dictionary
        // already indexes each edge, including parallel edges.
        let mut nodes = FxHashMap::default();
        nodes.reserve(self.nodes.len());
        for &n in self.nodes.keys() {
            let addr = n.into_pyobject(py)?;
            node_d.set_item(&addr, PyDict::new(py))?;
            let succ = PyDict::new(py);
            let pred = PyDict::new(py);
            succ_d.set_item(&addr, &succ)?;
            pred_d.set_item(&addr, &pred)?;
            nodes.insert(n, (addr, succ, pred));
        }
        for (u, node) in self.nodes.iter() {
            for v in node.succ.keys() {
                let keydict = PyDict::new(py);
                for (i, &t) in self.types_of(*u, v).iter().enumerate() {
                    let data = PyDict::new(py);
                    if let Some(name) = types.get(t as usize) {
                        data.set_item(pyo3::intern!(py, "type"), name)?;
                    }
                    keydict.set_item(i, data)?;
                }
                nodes[u].1.set_item(&nodes[&v].0, keydict)?;
            }
        }
        for (v, node) in self.nodes.iter() {
            let (dst, _, pred) = &nodes[v];
            for u in node.pred.keys() {
                let (src, succ, _) = &nodes[&u];
                let keydict = succ.get_item(dst)?.expect("predecessor has a successor");
                pred.set_item(src, keydict)?;
            }
        }
        Ok(())
    }
}

/// Four packed positions per 64 code bytes cover most function
/// addresses. Only outliers and further collisions use the sparse
/// map. The scanner and final builder maintain independent orders.
#[derive(Clone, Default)]
pub(crate) struct FunctionSlots {
    base: u64,
    groups: Vec<[u32; 4]>,
    overflow: FxHashMap<u64, usize>,
}

impl FunctionSlots {
    const BITS: u32 = 6;
    const MASK: u32 = (1 << Self::BITS) - 1;

    fn new(base: u64, len: usize) -> Self {
        Self {
            base,
            overflow: FxHashMap::default(),
            groups: vec![[0; 4]; len.div_ceil(1 << Self::BITS)],
        }
    }

    fn location(&self, addr: u64) -> (usize, u32) {
        let d = addr.wrapping_sub(self.base);
        (
            usize::try_from(d >> Self::BITS).unwrap_or(usize::MAX),
            d as u32 & Self::MASK,
        )
    }

    // Nonempty positions always have a positive high part. Mark a
    // group as sparse by storing a tag with no position in lane 0.
    // This makes every negative lookup in a normal group definitive.
    const SPARSE: u32 = 1;

    pub(crate) fn record(&mut self, addr: u64, i: usize) {
        let (index, tag) = self.location(addr);
        if let Some(group) = self.groups.get_mut(index)
            && group[0] != Self::SPARSE
        {
            if i < (u32::MAX >> Self::BITS) as usize
                && let Some(slot) = group
                    .iter_mut()
                    .find(|x| **x == 0 || **x & Self::MASK == tag)
            {
                *slot = ((i as u32 + 1) << Self::BITS) | tag;
                return;
            }
            // Move the entire group once. It stays sparse even if its
            // population drops during overlap removal.
            let base = addr.wrapping_sub(u64::from(tag));
            for &word in group.iter().take_while(|x| **x != 0) {
                self.overflow.insert(
                    base.wrapping_add(u64::from(word & Self::MASK)),
                    ((word >> Self::BITS) - 1) as usize,
                );
            }
            *group = [Self::SPARSE, 0, 0, 0];
        }
        self.overflow.insert(addr, i);
    }

    fn remove(&mut self, addr: u64) {
        let (index, tag) = self.location(addr);
        if let Some(group) = self.groups.get_mut(index)
            && group[0] != Self::SPARSE
        {
            if let Some(i) = group.iter().position(|&x| x != 0 && x & Self::MASK == tag) {
                group[i..].rotate_left(1);
                group[3] = 0;
            }
        } else {
            self.overflow.remove(&addr);
        }
    }

    #[inline]
    pub(crate) fn lookup(&self, addr: u64) -> Option<usize> {
        let (index, tag) = self.location(addr);
        if let Some(group) = self.groups.get(index)
            && group[0] != Self::SPARSE
        {
            // Zero denotes an empty lane, even for tag zero. At most
            // one lane can contribute a nonzero position.
            let lanes = group.map(|x| {
                if x & Self::MASK == tag {
                    x >> Self::BITS
                } else {
                    0
                }
            });
            let hit = lanes.into_iter().fold(0, |a, b| a | b);
            return (hit as usize).checked_sub(1);
        }
        self.overflow.get(&addr).copied()
    }
}

#[pyclass(module = "angr.rustylib.recovery_functions")]
pub struct RecoveryFunctions {
    // Keep the insertion order separate so address-only passes can
    // scan contiguous keys without reading the large graph histories.
    pub(crate) funcs: Vec<FuncRecord>,
    keys: Vec<u64>,
    /// Dense scans only need the bitmap for short lookaheads. Bulk build
    /// the ordered index on its first read, then maintain it incrementally.
    addresses: OnceLock<BTreeSet<u64>>,
    // A callback can change the scan-time function set, even while
    // the function builder has workers reading a snapshot of its keys.
    pub(crate) head_revision: u64,
    /// Scan-time accelerator for short lookaheads within dense executable code.
    heads: Option<ScanAddresses>,
    head_slots: FunctionSlots,
    nonreturning: FxHashSet<u64>,
    pub callgraph: ScanCalls,
    /// `factory(addr, syscall)` creates a missing function (and its record) on the Python side.
    pub factory: Option<Py<PyAny>>,
    /// Lets the store create a missing function by itself when nothing but its address determines its record.
    pub plain: Option<PlainFactory>,
    /// Opt-in log of function additions and removals.
    pub changes: ChangeLog,
    last_binary_name: Option<Arc<str>>,
    python_calls: AtomicU64,
}

/// What tells whether a missing function is plain: no label, no hook, not a syscall address, and in an object whose
/// binary name and PLT stubs the index has cached.
pub struct PlainFactory {
    labels: Py<PyAny>,
    hooks: Py<PyAny>,
    is_syscall_addr: Py<PyAny>,
    index: Py<FunctionIndex>,
}

fn missing(addr: u64) -> PyErr {
    PyKeyError::new_err(addr)
}

fn delta_of(spec: NodeSpec) -> i32 {
    if spec.0 == NodeKind::Block && spec.3 {
        -1
    } else {
        0
    }
}

/// Only scan-time function views observe individual graph mutations.
/// The reconstruction pass publishes its graphs once they are complete.
pub(crate) trait MutationLog {
    fn log(&mut self, op: u8, a: u32, b: u32);
}

impl MutationLog for FuncFields {
    fn log(&mut self, op: u8, a: u32, b: u32) {
        let view = self.view_mut();
        view.generation += 1;
        if let Some(log) = &mut view.log {
            log.push((op, a, b));
        }
    }
}

impl MutationLog for () {
    fn log(&mut self, _op: u8, _a: u32, _b: u32) {}
}

/// Graph mutators replicating the `Function` methods.
pub(crate) struct FuncOps<'a, G = WriteGraph<'a>, R = FuncFields> {
    pub(crate) rec: &'a mut R,
    pub(crate) g: G,
}

impl<G: std::ops::DerefMut<Target = FunctionGraph>, R: MutationLog> FuncOps<'_, G, R> {
    /// `Function.register`
    pub(crate) fn register(&mut self, is_local: bool, spec: NodeSpec) -> u32 {
        let (kind, addr, size, thumb) = spec;
        let (idx, _created, new_local, changed) =
            self.g
                .register_node(is_local, kind, addr, size, thumb, delta_of(spec), 0);
        if !changed {
            return idx;
        }
        let mut bits = 0;
        if new_local {
            bits |= REG_NEW_LOCAL;
        }
        if self.g.contains_node(idx) {
            bits |= REG_IN_GRAPH;
        }
        self.rec.log(LOG_REGISTER, idx, bits);
        idx
    }

    /// `Function._graph_node`
    pub(crate) fn graph_node(&mut self, spec: NodeSpec) -> u32 {
        let (kind, addr, size, thumb) = spec;
        let (idx, created) = self.g.add_node(kind, addr, size, thumb, delta_of(spec), 0);
        self.rec.log(LOG_GRAPH_NODE, idx, created as u32);
        idx
    }

    /// `Function._add_edge`
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn add_edge(
        &mut self,
        src: u32,
        dst: u32,
        kind: EdgeKind,
        present: u8,
        outside: bool,
        ins_addr: Option<u64>,
        stmt_idx: Option<i64>,
        confirmed: bool,
    ) {
        self.g
            .add_edge(
                src, dst, kind, present, outside, ins_addr, stmt_idx, confirmed,
            )
            .expect("node ids come from this graph");
        self.rec.log(LOG_ADD_EDGE, src, dst);
    }

    pub(crate) fn set_edge_confirmed(&mut self, src: u32, dst: u32, confirmed: bool) {
        self.g
            .set_edge_confirmed(src, dst, confirmed)
            .expect("edge exists");
        self.rec.log(LOG_SET_CONFIRMED, src, dst);
    }

    /// `Function.transit_to`
    pub(crate) fn transit_to(
        &mut self,
        from: NodeSpec,
        to: Option<NodeSpec>,
        outside: bool,
        ins_addr: Option<u64>,
        stmt_idx: Option<i64>,
        is_exception: bool,
    ) {
        let src = self.register(true, from);
        let dst = to.map(|t| self.register(!outside, t));
        self.transit_registered(src, dst, outside, ins_addr, stmt_idx, is_exception);
    }

    /// Ordered registration and edge creation are distinct operations.
    /// A private walk can reuse its own local IDs for the latter.
    pub(crate) fn transit_registered(
        &mut self,
        src: u32,
        dst: Option<u32>,
        outside: bool,
        ins_addr: Option<u64>,
        stmt_idx: Option<i64>,
        is_exception: bool,
    ) {
        if outside {
            let _ = self.g.add_site(src, SiteKind::Jumpout);
        }
        let kind = if is_exception {
            EdgeKind::Exception
        } else {
            EdgeKind::Transition
        };
        if let Some(dst) = dst {
            self.add_edge(
                src,
                dst,
                kind,
                PRESENT_TYPE | PRESENT_OUTSIDE | PRESENT_INS_ADDR | PRESENT_STMT_IDX,
                outside,
                ins_addr,
                stmt_idx,
                false,
            );
        }
        if outside {
            let ep = if is_exception {
                EndpointKind::Exception
            } else {
                EndpointKind::Transition
            };
            let _ = self.g.add_endpoint(src, ep);
        }
    }

    /// `Function.call_to`
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn call_to(
        &mut self,
        from: NodeSpec,
        to_func: NodeSpec,
        ret: Option<NodeSpec>,
        stmt_idx: Option<i64>,
        ins_addr: Option<u64>,
        return_to_outside: bool,
        syscall: bool,
    ) {
        let src = self.register(true, from);
        self.call_registered(src, to_func, stmt_idx, ins_addr, syscall);
        if let Some(ret) = ret
            && !syscall
        {
            self.register(!return_to_outside, ret);
            self.fakeret_to(from, ret, None, return_to_outside);
        }
    }

    pub(crate) fn call_registered(
        &mut self,
        src: u32,
        to_func: NodeSpec,
        stmt_idx: Option<i64>,
        ins_addr: Option<u64>,
        syscall: bool,
    ) {
        let dst = self.graph_node(to_func);
        let kind = if syscall {
            EdgeKind::Syscall
        } else {
            EdgeKind::Call
        };
        self.add_edge(
            src,
            dst,
            kind,
            PRESENT_TYPE | PRESENT_STMT_IDX | PRESENT_INS_ADDR,
            false,
            ins_addr,
            stmt_idx,
            false,
        );
    }

    /// `Function.fakeret_to`
    pub(crate) fn fakeret_to(
        &mut self,
        from: NodeSpec,
        to: NodeSpec,
        confirmed: Option<bool>,
        to_outside: bool,
    ) {
        let src = self.register(true, from);
        let dst = if confirmed == Some(true) {
            self.register(!to_outside, to)
        } else {
            self.graph_node(to)
        };
        self.fakeret_registered(src, dst, confirmed, to_outside);
    }

    pub(crate) fn fakeret_registered(
        &mut self,
        src: u32,
        dst: u32,
        confirmed: Option<bool>,
        to_outside: bool,
    ) {
        match confirmed {
            None => self.add_edge(
                src,
                dst,
                EdgeKind::FakeReturn,
                PRESENT_TYPE | PRESENT_OUTSIDE,
                to_outside,
                None,
                None,
                false,
            ),
            Some(c) => self.add_edge(
                src,
                dst,
                EdgeKind::FakeReturn,
                PRESENT_TYPE | PRESENT_OUTSIDE | PRESENT_CONFIRMED,
                to_outside,
                None,
                None,
                c,
            ),
        }
    }

    /// `Function.remove_edge`; returns False when the edge does not exist.
    pub(crate) fn remove_edge(&mut self, from: NodeSpec, to: NodeSpec) -> bool {
        let (Some(s), Some(d)) = (
            self.g.find_node(from.0, from.1, from.2, from.3, 0),
            self.g.find_node(to.0, to.1, to.2, to.3, 0),
        ) else {
            return false;
        };
        if !self.g.remove_edge(s, d) {
            return false;
        }
        self.rec.log(LOG_REMOVE_EDGE, s, d);
        true
    }

    /// `Function.return_from_call` with confirm_fakeret=True
    pub(crate) fn return_from_call(&mut self, from_func: NodeSpec, to: NodeSpec, to_outside: bool) {
        let src = self.graph_node(from_func);
        let dst = self.graph_node(to);
        self.add_edge(
            src,
            dst,
            EdgeKind::Return,
            PRESENT_TYPE | PRESENT_OUTSIDE,
            to_outside,
            None,
            None,
            false,
        );
        let preds = self.g.predecessors(dst).expect("node exists");
        for pred in preds {
            if self.g.edge_kind(pred, dst) == Some(EdgeKind::FakeReturn) {
                self.set_edge_confirmed(pred, dst, true);
            }
        }
    }

    /// `Function.add_return_site`
    pub(crate) fn add_return_site(&mut self, node: NodeSpec) {
        let idx = self.register(true, node);
        self.return_registered(idx);
    }

    pub(crate) fn return_registered(&mut self, idx: u32) {
        let _ = self.g.add_site(idx, SiteKind::Ret);
        let _ = self.g.add_endpoint(idx, EndpointKind::Return);
    }

    /// `Function.add_jumpout_site`
    pub(crate) fn add_jumpout_site(&mut self, node: NodeSpec) {
        let idx = self.register(true, node);
        let _ = self.g.add_site(idx, SiteKind::Jumpout);
        let _ = self.g.add_endpoint(idx, EndpointKind::Transition);
    }

    /// `Function.add_retout_site`
    pub(crate) fn add_retout_site(&mut self, node: NodeSpec) {
        let idx = self.register(true, node);
        let _ = self.g.add_site(idx, SiteKind::Retout);
        let _ = self.g.add_endpoint(idx, EndpointKind::Return);
    }
}

impl RecoveryFunctions {
    pub(crate) fn reserve_entries(&mut self, py: Python<'_>, count: usize) {
        if let Some(plain) = &self.plain
            && let Ok(mut index) = plain.index.bind(py).try_borrow_mut()
        {
            index.reserve_labels(count);
        }
        let additional = count.saturating_sub(self.funcs.len());
        self.funcs.reserve(additional);
        self.keys.reserve(additional);
        self.callgraph.reserve(additional);
    }

    pub(crate) fn head_keys(&self) -> &[u64] {
        &self.keys
    }

    fn ordered_heads(&self) -> &BTreeSet<u64> {
        self.addresses
            .get_or_init(|| self.keys.iter().copied().collect())
    }

    pub(crate) fn index_heads(&mut self, start: u64, end: u64) {
        // A Python handoff can restart the scanner on the same range.
        // Insertions and deletions already maintain its membership.
        if let Some(heads) = &self.heads {
            let (base, bits) = heads.dense();
            if base == start && bits.len() as u64 == end - start {
                return;
            }
        }
        let mut heads = ScanAddresses::default();
        heads.enable_dense(start, end);
        let mut slots = FunctionSlots::new(start, (end - start) as usize);
        for (i, &addr) in self.keys.iter().enumerate() {
            heads.insert(addr);
            slots.record(addr, i);
        }
        self.head_slots = slots;
        self.heads = Some(heads);
    }

    /// Entry filtering can borrow the scan index directly. Speculative
    /// walks take their own copy before callbacks can modify the store.
    pub(crate) fn head_addresses(&self) -> Cow<'_, ScanAddresses> {
        match &self.heads {
            Some(heads) => Cow::Borrowed(heads),
            None => Cow::Owned(ScanAddresses::from_sparse(self.keys.iter().copied())),
        }
    }

    fn update_head(&mut self, addr: u64, present: bool) {
        self.head_revision = self.head_revision.saturating_add(1);
        if let Some(addresses) = self.addresses.get_mut() {
            if present {
                addresses.insert(addr);
            } else {
                addresses.remove(&addr);
            }
        }
        if let Some(heads) = &mut self.heads {
            if present {
                heads.insert(addr);
            } else {
                heads.remove(&addr);
            }
        }
    }

    /// Only function starts inside the maximum lift window can shorten
    /// a block. Usually we need to inspect at most seven machine words.
    pub(crate) fn next_head(&self, addr: u64, width: u64) -> Option<u64> {
        if width == 0 {
            return None;
        }
        let first = addr.checked_add(1)?;
        let last = addr.saturating_add(width);
        if let Some((base, bits)) = self.heads.as_ref().map(ScanAddresses::dense)
            && first >= base
            && last - base < bits.len() as u64
        {
            const BITS: usize = usize::BITS as usize;
            let lo = (first - base) as usize;
            let hi = (last - base) as usize;
            let mut mask = usize::MAX << (lo % BITS);
            for i in lo / BITS..=hi / BITS {
                let word = bits.as_slice()[i] & mask;
                if word != 0 {
                    let bit = i * BITS + word.trailing_zeros() as usize;
                    return (bit <= hi).then_some(base + bit as u64);
                }
                mask = usize::MAX;
            }
            return None;
        }
        self.ceiling_addr(first).filter(|&head| head <= last)
    }

    pub(crate) fn builder_slots(&self) -> FunctionSlots {
        self.heads
            .as_ref()
            .map_or_else(FunctionSlots::default, |heads| {
                let (base, bits) = heads.dense();
                FunctionSlots::new(base, bits.len())
            })
    }

    #[inline]
    pub(crate) fn head_index(&self, addr: u64) -> Option<usize> {
        let i = self.head_slots.lookup(addr)?;
        debug_assert_eq!(self.keys[i], addr);
        Some(i)
    }

    /// A queued call can cross an insertion, removal or swap. Only
    /// bypass the address directory if this is still the caller's row.
    #[inline]
    pub(crate) fn caller_index(&self, addr: u64, hint: u32) -> Option<usize> {
        if self.keys.get(hint as usize) == Some(&addr) {
            Some(hint as usize)
        } else {
            self.head_index(addr)
        }
    }

    // Creating a function normally also appends it to the call graph.
    // Both indexes validate slots independently: a graph-only node or
    // a swap removal can put them in different orders.
    fn link_functions(&mut self, src: u64, dst: u64, ty: u8) {
        self.callgraph.link(
            src,
            dst,
            ty,
            self.head_slots.lookup(src).unwrap_or(usize::MAX),
            self.head_slots.lookup(dst).unwrap_or(usize::MAX),
            self.funcs.len(),
        );
    }

    #[inline]
    pub(crate) fn lookup(&self, addr: u64) -> Option<&FuncRecord> {
        Some(&self.funcs[self.head_index(addr)?])
    }

    pub(crate) fn rec(&self, addr: u64) -> PyResult<&FuncRecord> {
        self.lookup(addr).ok_or_else(|| missing(addr))
    }

    #[inline]
    pub(crate) fn lookup_mut(&mut self, addr: u64) -> Option<&mut FuncRecord> {
        let i = self.head_index(addr)?;
        Some(&mut self.funcs[i])
    }

    pub(crate) fn rec_mut(&mut self, addr: u64) -> PyResult<&mut FuncRecord> {
        self.lookup_mut(addr).ok_or_else(|| missing(addr))
    }

    pub(crate) fn ops<'a>(&'a mut self, py: Python<'a>, addr: u64) -> PyResult<FuncOps<'a>> {
        let rec = self.rec_mut(addr)?;
        rec.ops(py)
    }

    /// Both functions have already been looked up or created by the caller.
    /// Commit an ordinary scan call using the same two row positions
    /// for both stores. The independent call index validates each hint
    /// before using it, including after removals and graph-only inserts.
    pub(crate) fn link_direct_call(
        &mut self,
        py: Python<'_>,
        (caller, hint): (u64, u32),
        from: NodeSpec,
        (target, dst): (u64, usize),
        stmt: Option<i64>,
        ins: Option<u64>,
    ) -> PyResult<()> {
        let src = self
            .caller_index(caller, hint)
            .ok_or_else(|| missing(caller))?;
        self.funcs[src].step_with(py, || Step::Call {
            from,
            target,
            ins,
            stmt,
        })?;
        self.callgraph
            .link(caller, target, CG_CALL, src, dst, self.funcs.len());
        Ok(())
    }

    #[expect(clippy::too_many_arguments)]
    pub(crate) fn link_call(
        &mut self,
        py: Python<'_>,
        function_addr: u64,
        from_node: NodeSpec,
        to_addr: Option<u64>,
        retn_node: Option<NodeSpec>,
        syscall: bool,
        stmt_idx: Option<i64>,
        ins_addr: Option<u64>,
        return_to_outside: bool,
    ) -> PyResult<()> {
        if let Some(target) = to_addr
            && retn_node.is_none()
            && !syscall
            && !return_to_outside
        {
            let dst = self.head_slots.lookup(target).unwrap_or(usize::MAX);
            return self.link_direct_call(
                py,
                (function_addr, u32::MAX),
                from_node,
                (target, dst),
                stmt_idx,
                ins_addr,
            );
        } else {
            let mut ops = self.ops(py, function_addr)?;
            ops.g
                .add_call_site(from_node.1, to_addr, retn_node.map(|n| n.1));
            if let Some(to_addr) = to_addr {
                ops.call_to(
                    from_node,
                    (NodeKind::Func, to_addr, 0, false),
                    retn_node,
                    stmt_idx,
                    ins_addr,
                    return_to_outside,
                    syscall,
                );
            }
            if return_to_outside {
                ops.add_retout_site(from_node);
            }
        }
        if let Some(to_addr) = to_addr {
            self.link_functions(function_addr, to_addr, CG_CALL);
        }
        Ok(())
    }

    #[expect(clippy::too_many_arguments)]
    pub(crate) fn link_outside(
        &mut self,
        py: Python<'_>,
        function_addr: u64,
        from_node: NodeSpec,
        to_node: Option<NodeSpec>,
        to_function_addr: Option<u64>,
        ins_addr: Option<u64>,
        stmt_idx: Option<i64>,
        is_exception: bool,
    ) -> PyResult<()> {
        let Some(to_node) = to_node else {
            self.ops(py, function_addr)?.add_jumpout_site(from_node);
            return Ok(());
        };
        // An outside alias of the entry can set its block size before
        // it becomes local. Leave that unusual case to the live graph.
        if to_node.1 == function_addr {
            self.ops(py, function_addr)?.transit_to(
                from_node,
                Some(to_node),
                true,
                ins_addr,
                stmt_idx,
                is_exception,
            );
        } else {
            self.rec_mut(function_addr)?.step(
                py,
                Step::Outside {
                    from: from_node,
                    to: to_node,
                    ins: ins_addr,
                    stmt: stmt_idx,
                    exception: is_exception,
                },
            )?;
        }
        if let Some(to_function_addr) = to_function_addr {
            let ty = if is_exception {
                CG_EXCEPTION
            } else {
                CG_TRANSITION
            };
            self.link_functions(function_addr, to_function_addr, ty);
        }
        Ok(())
    }

    /// Register the scanned node and read its function's current status in
    /// one map lookup on the common path where the function already exists.
    pub(crate) fn add_scanned_node(
        store: &Bound<'_, Self>,
        addr: u64,
        spec: NodeSpec,
        x87: Option<Option<bool>>,
    ) -> PyResult<Option<bool>> {
        let py = store.py();
        let mut st = store.shared_mut()?;
        let rec = match st.lookup_mut(addr) {
            Some(rec) => rec,
            None => {
                drop(st);
                Self::ensure_function(store, addr, false)?;
                st = store.shared_mut()?;
                st.rec_mut(addr)?
            }
        };
        rec.step(py, Step::Local(spec))?;
        if let Some(flag) = x87 {
            rec.add_x87_node(flag);
        }
        Ok(rec.returning)
    }

    fn update_nonreturning(&mut self, addr: u64, value: Option<bool>) {
        if value == Some(false) {
            self.nonreturning.insert(addr);
        } else {
            self.nonreturning.remove(&addr);
        }
    }

    fn append_record(&mut self, addr: u64, rec: FuncRecord) {
        debug_assert!(self.head_slots.lookup(addr).is_none());
        self.head_slots.record(addr, self.funcs.len());
        self.keys.push(addr);
        self.funcs.push(rec);
        self.update_head(addr, true);
        self.changes.record(addr, true);
        self.callgraph.add_node(addr);
    }

    /// Creates the record of a new function (returning unknown, callgraph node added).
    fn create_record(&mut self, addr: u64, graph: ScanGraph) -> PyResult<()> {
        if self.contains(addr) {
            return Err(PyValueError::new_err(format!(
                "function {addr:#x} already exists"
            )));
        }
        self.append_record(addr, FuncRecord::new(graph));
        Ok(())
    }

    /// Creates a missing function through the factory; no borrow is held while it runs.
    pub fn ensure_function(slf: &Bound<'_, Self>, addr: u64, syscall: bool) -> PyResult<()> {
        let factory = {
            let this = slf.shared()?;
            if this.contains(addr) {
                return Ok(());
            }
            this.python_calls.fetch_add(1, Ordering::Relaxed);
            match &this.factory {
                Some(f) => f.clone_ref(slf.py()),
                None => return Err(missing(addr)),
            }
        };
        if !syscall && Self::create_plain(slf, addr)? {
            return Ok(());
        }
        factory.call1(slf.py(), (addr, syscall))?;
        if slf.shared()?.contains(addr) {
            Ok(())
        } else {
            Err(PyValueError::new_err(format!(
                "the factory did not create function {addr:#x}"
            )))
        }
    }

    /// Creates the record of a missing plain function the way `RecoveryFunction.__init__` and
    /// `RecoveryFunctionManager._function_added` do. Returns false if the function is not plain.
    fn create_plain(slf: &Bound<'_, Self>, addr: u64) -> PyResult<bool> {
        let py = slf.py();
        // no borrow is held while Python runs
        let (labels, hooks, is_syscall_addr, index) = {
            let this = slf.shared()?;
            let Some(plain) = &this.plain else {
                return Ok(false);
            };
            (
                plain.labels.clone_ref(py),
                plain.hooks.clone_ref(py),
                plain.is_syscall_addr.clone_ref(py),
                plain.index.clone_ref(py),
            )
        };
        if labels.bind(py).contains(addr)?
            || hooks.bind(py).contains(addr)?
            || is_syscall_addr.bind(py).call1((addr,))?.is_truthy()?
        {
            return Ok(false);
        }
        slf.shared_mut()?.add_plain(py, addr, &index)
    }

    // During the scanner's native drain, we already checked hooks and
    // the built-in syscall policy. Only consult exact label dictionaries
    // here. A custom policy can re-enter Python and needs the usual path.
    pub(crate) fn add_unhooked_entry(
        &mut self,
        py: Python<'_>,
        addr: u64,
        hooks: &Bound<'_, PyDict>,
    ) -> PyResult<bool> {
        let Some(plain) = &self.plain else {
            return Ok(false);
        };
        if self.factory.is_none() || !plain.hooks.bind(py).is(hooks) {
            return Ok(false);
        }
        let Ok(labels) = plain.labels.bind(py).cast_exact::<PyDict>() else {
            return Ok(false);
        };
        if labels.contains(addr)? {
            return Ok(false);
        }
        let index = plain.index.clone_ref(py);
        self.add_plain(py, addr, &index)
    }

    fn add_plain(
        &mut self,
        py: Python<'_>,
        addr: u64,
        index: &Py<FunctionIndex>,
    ) -> PyResult<bool> {
        let mut index = index.bind(py).try_borrow_mut()?;
        let Some(is_plt) = index.plt_cached(addr) else {
            return Ok(false);
        };
        let Some(binary_name) = index.shared_binary_name(addr) else {
            return Ok(false);
        };
        {
            self.create_record(addr, ScanGraph::Private(Recipe::new(addr)))?;
            // create_record appends an absent key. No view or factory
            // can move it before the initial attributes are installed.
            let rec = self.funcs.last_mut().expect("new function");
            debug_assert_eq!(self.keys.last(), Some(&addr));
            rec.is_plt = is_plt;
            index.add_generated(addr, None);
            rec.implicit_name = true;
            rec.is_default_name = true;
            rec.binary_name = binary_name;
        }
        Ok(true)
    }

    /// A binary name as a string that consecutive functions of the same binary share.
    fn shared_binary_name(&mut self, name: Option<String>) -> Option<Arc<str>> {
        let name = name?;
        match &self.last_binary_name {
            Some(last) if **last == *name => Some(last.clone()),
            _ => {
                let shared: Arc<str> = name.into();
                self.last_binary_name = Some(shared.clone());
                Some(shared)
            }
        }
    }

    pub(crate) fn python_calls(&self) -> u64 {
        self.python_calls.load(Ordering::Relaxed)
    }
}

#[pymethods]
impl RecoveryFunctions {
    #[new]
    pub fn new() -> Self {
        RecoveryFunctions {
            funcs: Vec::new(),
            keys: Vec::new(),
            addresses: OnceLock::new(),
            head_revision: 0,
            heads: None,
            head_slots: FunctionSlots::default(),
            nonreturning: FxHashSet::default(),
            callgraph: ScanCalls::default(),
            factory: None,
            plain: None,
            changes: ChangeLog::default(),
            last_binary_name: None,
            python_calls: AtomicU64::new(0),
        }
    }

    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        if let Some(f) = &self.factory {
            visit.call(f)?;
        }
        if let Some(p) = &self.plain {
            visit.call(&p.labels)?;
            visit.call(&p.hooks)?;
            visit.call(&p.is_syscall_addr)?;
            visit.call(&p.index)?;
        }
        Ok(())
    }

    fn __clear__(&mut self) {
        self.factory = None;
        self.plain = None;
    }

    /// Sets the callable that the recovery API uses to create missing functions: `factory(addr, syscall)`.
    pub fn set_factory(&mut self, factory: Py<PyAny>) {
        self.factory = Some(factory);
    }

    /// Lets the store create missing plain functions without the factory. `labels` and `hooks` are the containers of
    /// labelled and hooked addresses, `is_syscall_addr(addr)` tells syscall addresses, and `index` is the index of
    /// the function manager.
    pub fn set_plain_factory(
        &mut self,
        labels: Py<PyAny>,
        hooks: Py<PyAny>,
        is_syscall_addr: Py<PyAny>,
        index: Py<FunctionIndex>,
    ) {
        self.plain = Some(PlainFactory {
            labels,
            hooks,
            is_syscall_addr,
            index,
        });
    }

    // --- records -------------------------------------------------------------------------------

    /// Creates a record with default flags and a fresh graph; returns the graph.
    pub fn create(&mut self, py: Python<'_>, addr: u64) -> PyResult<Py<FunctionGraph>> {
        let graph = FunctionGraph::untracked(py, FunctionGraph::new(addr))?;
        self.create_record(addr, ScanGraph::Shared(graph.clone_ref(py)))?;
        Ok(graph)
    }

    /// Imports an existing function (its graph is shared, not copied).
    #[expect(clippy::too_many_arguments)]
    #[pyo3(signature = (addr, graph, name, is_default_name, previous_names, binary_name, is_syscall, is_simprocedure, is_plt, is_alignment, returning, info))]
    pub fn import_record(
        &mut self,
        addr: u64,
        graph: Py<FunctionGraph>,
        name: String,
        is_default_name: bool,
        previous_names: Vec<String>,
        binary_name: Option<String>,
        is_syscall: bool,
        is_simprocedure: bool,
        is_plt: bool,
        is_alignment: bool,
        returning: Option<bool>,
        info: &Bound<'_, PyDict>,
    ) -> PyResult<()> {
        if self.contains(addr) {
            return Err(PyValueError::new_err(format!(
                "function {addr:#x} already exists"
            )));
        }
        let mut rec = FuncRecord::new(ScanGraph::Shared(graph));
        rec.view_mut().name = name;
        rec.is_default_name = is_default_name;
        rec.view_mut().previous_names = previous_names;
        rec.binary_name = self.shared_binary_name(binary_name);
        rec.is_syscall = is_syscall;
        rec.is_simprocedure = is_simprocedure;
        rec.is_plt = is_plt;
        rec.is_alignment = is_alignment;
        rec.returning = returning;
        for (k, v) in info.iter() {
            rec.info
                .write()
                .insert(k.extract::<String>()?, InfoValue::from_py(&v));
        }
        self.append_record(addr, rec);
        self.update_nonreturning(addr, returning);
        Ok(())
    }

    pub fn remove(&mut self, addr: u64) -> bool {
        let Some(row) = self.head_index(addr) else {
            return false;
        };
        self.head_slots.remove(addr);
        self.keys.swap_remove(row);
        self.funcs.swap_remove(row);
        if let Some(&moved) = self.keys.get(row) {
            // A previously overflowing key may now fit into the vacant
            // lane. Remove its old position before choosing a new one.
            self.head_slots.remove(moved);
            self.head_slots.record(moved, row);
        }
        self.update_head(addr, false);
        self.changes.record(addr, false);
        self.nonreturning.remove(&addr);
        self.callgraph.remove_node(addr);
        true
    }

    pub fn contains(&self, addr: u64) -> bool {
        match &self.heads {
            Some(heads) => heads.contains(&addr),
            None => self.head_slots.lookup(addr).is_some(),
        }
    }

    /// `FunctionIndex.changes_cursor` for the function set of the store.
    pub fn changes_cursor(&mut self) -> ChangeCursor {
        self.changes.cursor()
    }

    /// `FunctionIndex.changes_since` for the function set of the store.
    pub fn changes_since(&self, cursor: ChangeCursor) -> Option<NetChanges> {
        self.changes.since(cursor)
    }

    pub fn __len__(&self) -> usize {
        self.funcs.len()
    }

    /// All function addresses in ascending order.
    pub fn addrs(&self) -> Vec<u64> {
        self.ordered_heads().iter().copied().collect()
    }

    /// `SortedDict.irange`
    #[pyo3(signature = (minimum=None, maximum=None, inclusive=(true, true), reverse=false))]
    pub fn addrs_in_range(
        &self,
        minimum: Option<u64>,
        maximum: Option<u64>,
        inclusive: (bool, bool),
        reverse: bool,
    ) -> Vec<u64> {
        use std::ops::Bound;
        let lo = match (minimum, inclusive.0) {
            (None, _) => Bound::Unbounded,
            (Some(m), true) => Bound::Included(m),
            (Some(m), false) => Bound::Excluded(m),
        };
        let hi = match (maximum, inclusive.1) {
            (None, _) => Bound::Unbounded,
            (Some(m), true) => Bound::Included(m),
            (Some(m), false) => Bound::Excluded(m),
        };
        if matches!((lo, hi), (Bound::Included(a) | Bound::Excluded(a), Bound::Included(b) | Bound::Excluded(b)) if a > b)
        {
            return Vec::new();
        }
        let it = self.ordered_heads().range((lo, hi)).copied();
        if reverse {
            it.rev().collect()
        } else {
            it.collect()
        }
    }

    pub fn ceiling_addr(&self, addr: u64) -> Option<u64> {
        self.ordered_heads().range(addr..).next().copied()
    }

    pub fn floor_addr(&self, addr: u64) -> Option<u64> {
        self.ordered_heads().range(..=addr).next_back().copied()
    }

    pub fn graph(&mut self, py: Python<'_>, addr: u64) -> PyResult<Py<FunctionGraph>> {
        self.rec_mut(addr)?.publish(py, addr)
    }

    /// Replaces the graph of a function (`Function.clear_transition_graph`).
    pub fn reset_graph(&mut self, py: Python<'_>, addr: u64) -> PyResult<Py<FunctionGraph>> {
        let graph = FunctionGraph::untracked(py, FunctionGraph::new(addr))?;
        let rec = self.rec_mut(addr)?;
        let replayed = rec.graph.initial_generation();
        rec.view_mut().generation += replayed + 1;
        rec.graph = ScanGraph::Shared(graph.clone_ref(py));
        rec.disable_log();
        Ok(graph)
    }

    /// Release the scan graphs once their data has been transferred.
    pub fn drop_graphs(&mut self, py: Python<'_>) -> PyResult<()> {
        let empty = FunctionGraph::untracked(py, FunctionGraph::new(0))?;
        for rec in &mut self.funcs {
            // Asking for a private graph's generation replays all of its
            // queued edits. Only an existing view keeps a generation across
            // this reset. Discard other recipes without ever building them.
            if let RecordInfo::Owned(view) = &mut rec.fields.info {
                view.generation += rec.graph.initial_generation() + 1;
                view.log = None;
            }
            rec.graph = ScanGraph::Shared(empty.clone_ref(py));
        }
        self.callgraph = ScanCalls::default();
        Ok(())
    }

    pub fn generation(&self, addr: u64) -> PyResult<u64> {
        let rec = self.rec(addr)?;
        Ok(rec.info.view().map_or(0, |v| v.generation) + rec.graph.initial_generation())
    }

    /// Start recording mutations for the view's mirrors.
    pub fn enable_log(&mut self, addr: u64) -> PyResult<()> {
        let rec = self.rec_mut(addr)?;
        if let ScanGraph::Private(r) = &mut rec.graph {
            r.write();
        }
        rec.view_mut().log.get_or_insert_default();
        Ok(())
    }

    pub fn disable_log(&mut self, addr: u64) -> PyResult<()> {
        self.rec_mut(addr)?.disable_log();
        Ok(())
    }

    /// Returns and clears the recorded mutations: `(op, a, b)` tuples.
    pub fn take_log(&mut self, addr: u64) -> PyResult<Vec<(u8, u32, u32)>> {
        Ok(match &mut self.rec_mut(addr)?.info {
            RecordInfo::Owned(v) => v.log.as_mut().map(std::mem::take).unwrap_or_default(),
            _ => Vec::new(),
        })
    }

    // --- fields --------------------------------------------------------------------------------

    pub fn name(&self, addr: u64) -> PyResult<Cow<'_, str>> {
        Ok(self.rec(addr)?.name(addr))
    }

    pub fn set_name(&mut self, addr: u64, name: String) -> PyResult<()> {
        let rec = self.rec_mut(addr)?;
        rec.implicit_name = false;
        rec.view_mut().name = name;
        Ok(())
    }

    pub fn is_default_name(&self, addr: u64) -> PyResult<bool> {
        Ok(self.rec(addr)?.is_default_name)
    }

    pub fn set_is_default_name(&mut self, addr: u64, v: bool) -> PyResult<()> {
        self.rec_mut(addr)?.is_default_name = v;
        Ok(())
    }

    pub fn previous_names(&self, addr: u64) -> PyResult<Vec<String>> {
        Ok(self.rec(addr)?.previous_names().to_vec())
    }

    pub fn set_previous_names(&mut self, addr: u64, names: Vec<String>) -> PyResult<()> {
        self.rec_mut(addr)?.view_mut().previous_names = names;
        Ok(())
    }

    pub fn add_previous_name(&mut self, addr: u64, name: String) -> PyResult<()> {
        let rec = self.rec_mut(addr)?.view_mut();
        if !rec.previous_names.contains(&name) {
            rec.previous_names.push(name);
        }
        Ok(())
    }

    pub fn binary_name(&self, addr: u64) -> PyResult<Option<&str>> {
        Ok(self.rec(addr)?.binary_name.as_deref())
    }

    pub fn set_binary_name(&mut self, addr: u64, v: Option<String>) -> PyResult<()> {
        let v = self.shared_binary_name(v);
        self.rec_mut(addr)?.binary_name = v;
        Ok(())
    }

    pub fn is_syscall(&self, addr: u64) -> PyResult<bool> {
        Ok(self.rec(addr)?.is_syscall)
    }

    pub fn set_is_syscall(&mut self, addr: u64, v: bool) -> PyResult<()> {
        self.rec_mut(addr)?.is_syscall = v;
        Ok(())
    }

    pub fn is_simprocedure(&self, addr: u64) -> PyResult<bool> {
        Ok(self.rec(addr)?.is_simprocedure)
    }

    pub fn set_is_simprocedure(&mut self, addr: u64, v: bool) -> PyResult<()> {
        self.rec_mut(addr)?.is_simprocedure = v;
        Ok(())
    }

    pub fn is_plt(&self, addr: u64) -> PyResult<bool> {
        Ok(self.rec(addr)?.is_plt)
    }

    pub fn set_is_plt(&mut self, addr: u64, v: bool) -> PyResult<()> {
        self.rec_mut(addr)?.is_plt = v;
        Ok(())
    }

    pub fn is_alignment(&self, addr: u64) -> PyResult<bool> {
        Ok(self.rec(addr)?.is_alignment)
    }

    pub fn set_is_alignment(&mut self, addr: u64, v: bool) -> PyResult<()> {
        self.rec_mut(addr)?.is_alignment = v;
        Ok(())
    }

    pub fn returning(&self, addr: u64) -> PyResult<Option<bool>> {
        Ok(self.rec(addr)?.returning)
    }

    pub fn set_returning(&mut self, addr: u64, v: Option<bool>) -> PyResult<()> {
        self.rec_mut(addr)?.returning = v;
        self.update_nonreturning(addr, v);
        Ok(())
    }

    // --- info ----------------------------------------------------------------------------------

    pub fn info_get(&self, py: Python<'_>, addr: u64, key: &str) -> PyResult<Option<Py<PyAny>>> {
        self.rec(addr)?
            .info()
            .get(key)
            .map(|v| v.to_py(py).map(Bound::unbind))
            .transpose()
    }

    pub fn info_set(&mut self, addr: u64, key: String, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.rec_mut(addr)?
            .info
            .write()
            .insert(key, InfoValue::from_py(value));
        Ok(())
    }

    pub fn info_del(&mut self, addr: u64, key: &str) -> PyResult<bool> {
        Ok(self.rec_mut(addr)?.info.write().shift_remove(key).is_some())
    }

    pub fn info_contains(&self, addr: u64, key: &str) -> PyResult<bool> {
        Ok(self.rec(addr)?.info_contains(key))
    }

    pub fn info_len(&self, addr: u64) -> PyResult<usize> {
        Ok(self.rec(addr)?.info().len())
    }

    pub fn info_keys(&self, addr: u64) -> PyResult<Vec<String>> {
        Ok(self.rec(addr)?.info().keys().cloned().collect())
    }

    /// The info of a function as a new dict, in insertion order.
    pub fn info_dict<'py>(&self, py: Python<'py>, addr: u64) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in self.rec(addr)?.info() {
            d.set_item(k, v.to_py(py)?)?;
        }
        Ok(d)
    }

    pub fn info_replace(&mut self, addr: u64, info: &Bound<'_, PyDict>) -> PyResult<()> {
        let mut map = IndexMap::with_capacity(info.len());
        for (k, v) in info.iter() {
            map.insert(k.extract::<String>()?, InfoValue::from_py(&v));
        }
        self.rec_mut(addr)?.view_mut().info = map;
        Ok(())
    }

    /// `CFGBase._function_add_x87_node`: update `info["uses_x87_stack"]` with the flag of a node of the function.
    pub fn add_x87_node(&mut self, addr: u64, uses_x87_stack: Option<bool>) -> PyResult<()> {
        self.rec_mut(addr)?.add_x87_node(uses_x87_stack);
        Ok(())
    }

    /// `info["gp"]`-style integer lookups from Rust.
    pub fn info_int(&self, addr: u64, key: &str) -> PyResult<Option<i64>> {
        Ok(match self.rec(addr)?.info().get(key) {
            Some(InfoValue::Int(v)) => Some(*v),
            Some(InfoValue::Bool(b)) => Some(*b as i64),
            _ => None,
        })
    }

    pub fn info_bool(&self, addr: u64, key: &str) -> PyResult<Option<bool>> {
        Ok(match self.rec(addr)?.info().get(key) {
            Some(InfoValue::Bool(b)) => Some(*b),
            Some(InfoValue::Int(v)) => Some(*v != 0),
            _ => None,
        })
    }

    // --- returning sets and block counts ----------------------------------------------------------

    pub fn nonreturning_addrs(&self) -> Vec<u64> {
        let mut addrs: Vec<_> = self.nonreturning.iter().copied().collect();
        addrs.sort_unstable();
        addrs
    }

    pub fn unknown_returning_addrs(&self) -> Vec<u64> {
        // Enumeration is a bulk operation. Point queries already have
        // the function record, so discovery need not keep a second
        // hash set of all functions that have yet to return.
        let mut addrs: Vec<_> = self
            .keys
            .iter()
            .zip(&self.funcs)
            .filter_map(|(&addr, f)| f.returning.is_none().then_some(addr))
            .collect();
        addrs.sort_unstable();
        addrs
    }

    pub fn is_nonreturning(&self, addr: u64) -> bool {
        self.nonreturning.contains(&addr)
    }

    pub fn is_returning_unknown(&self, addr: u64) -> bool {
        self.lookup(addr).is_some_and(|f| f.returning.is_none())
    }

    /// The number of local blocks of a function, or None if it does not exist.
    pub fn block_count(&self, py: Python<'_>, addr: u64) -> PyResult<Option<usize>> {
        let Some(r) = self.lookup(addr) else {
            return Ok(None);
        };
        if let Some(short) = r.graph.short_locals()
            && let Some(addrs) = short.complete()
        {
            return Ok(Some(addrs.len()));
        }
        Ok(Some(r.graph.try_borrow(py)?.local_count()))
    }

    pub fn addrs_with_block_count(&self, py: Python<'_>, count: usize) -> PyResult<Vec<u64>> {
        let mut addrs = Vec::new();
        for (&addr, record) in self.keys.iter().zip(&self.funcs) {
            let g = &record.graph;
            let n = match g.short_summary() {
                Some((n, _)) if count <= 4 || n <= 4 => n,
                _ => g.try_borrow(py)?.local_count(),
            };
            if count == n {
                addrs.push(addr);
            }
        }
        addrs.sort_unstable();
        Ok(addrs)
    }

    // --- callgraph -----------------------------------------------------------------------------

    pub fn cg_add_node(&mut self, n: u64) {
        self.callgraph.add_node(n);
    }

    pub fn cg_add_edge(&mut self, u: u64, v: u64, ty: u8) -> PyResult<bool> {
        if ty > CG_EXCEPTION {
            return Err(PyValueError::new_err(format!(
                "unknown callgraph edge type {ty}"
            )));
        }
        Ok(self.callgraph.add_edge(u, v, ty))
    }

    pub fn cg_remove_node(&mut self, n: u64) -> bool {
        self.callgraph.remove_node(n)
    }

    pub fn cg_contains(&self, n: u64) -> bool {
        self.callgraph.contains(n)
    }

    pub fn cg_nodes(&self) -> Vec<u64> {
        self.callgraph.nodes()
    }

    pub fn cg_number_of_nodes(&self) -> usize {
        self.callgraph.number_of_nodes()
    }

    pub fn cg_number_of_edges(&self) -> usize {
        self.callgraph.number_of_edges()
    }

    pub fn cg_predecessors(&self, n: u64) -> PyResult<Vec<u64>> {
        self.callgraph
            .scan_predecessors(n)
            .ok_or_else(|| missing(n))
    }

    pub fn cg_successors(&self, n: u64) -> PyResult<Vec<u64>> {
        self.callgraph.successors(n)
    }

    pub fn cg_in_degree(&self, n: u64) -> PyResult<usize> {
        self.callgraph.in_degree(n)
    }

    pub fn cg_out_degree(&self, n: u64) -> PyResult<usize> {
        self.callgraph.out_degree(n)
    }

    pub fn cg_has_edge(&self, u: u64, v: u64) -> bool {
        self.callgraph.has_edge(u, v)
    }

    /// `(u, v, type)` of every out-edge of `n`, or of every edge when `n` is None.
    #[pyo3(signature = (n=None))]
    pub fn cg_out_edges(&self, n: Option<u64>) -> PyResult<Vec<(u64, u64, u8)>> {
        self.callgraph.out_edges(n)
    }

    pub fn cg_in_edges(&self, n: u64) -> PyResult<Vec<(u64, u64, u8)>> {
        self.callgraph.in_edges(Some(n))
    }

    /// The edge types of (u, v) in insertion order.
    pub fn cg_edge_types(&self, u: u64, v: u64) -> Vec<u8> {
        self.callgraph.edge_types(u, v)
    }

    pub fn cg_clear(&mut self) {
        self.callgraph = ScanCalls::default();
        for addr in self.addrs() {
            self.callgraph.add_node(addr);
        }
    }

    // --- recovery API: the int-only `FunctionManager._add_*` ------------------------------------

    /// `FunctionManager.add_node`. Like every `add_*` method, it creates missing functions through the factory.
    #[pyo3(signature = (function_addr, node, syscall=None))]
    pub fn add_node(
        slf: &Bound<'_, Self>,
        function_addr: u64,
        node: NodeSpec,
        syscall: Option<bool>,
    ) -> PyResult<()> {
        let py = slf.py();
        Self::ensure_function(slf, function_addr, false)?;
        let mut this = slf.shared_mut()?;
        if let Some(s) = syscall {
            this.rec_mut(function_addr)?.is_syscall = s;
        }
        this.ops(py, function_addr)?.register(true, node);
        Ok(())
    }

    /// `FunctionManager.add_call_to`; the callee is created before the caller.
    #[expect(clippy::too_many_arguments)]
    #[pyo3(signature = (function_addr, from_node, to_addr, retn_node=None, syscall=false, stmt_idx=None, ins_addr=None, return_to_outside=false))]
    pub fn add_call_to(
        slf: &Bound<'_, Self>,
        function_addr: u64,
        from_node: NodeSpec,
        to_addr: Option<u64>,
        retn_node: Option<NodeSpec>,
        syscall: bool,
        stmt_idx: Option<i64>,
        ins_addr: Option<u64>,
        return_to_outside: bool,
    ) -> PyResult<()> {
        let py = slf.py();
        if let Some(to_addr) = to_addr {
            Self::ensure_function(slf, to_addr, syscall)?;
        }
        Self::ensure_function(slf, function_addr, false)?;
        slf.shared_mut()?.link_call(
            py,
            function_addr,
            from_node,
            to_addr,
            retn_node,
            syscall,
            stmt_idx,
            ins_addr,
            return_to_outside,
        )
    }

    /// `FunctionManager.add_fakeret_to`
    #[expect(clippy::too_many_arguments)]
    #[pyo3(signature = (function_addr, from_node, to_node, confirmed=None, syscall=None, to_outside=false, to_function_addr=None))]
    pub fn add_fakeret_to(
        slf: &Bound<'_, Self>,
        function_addr: u64,
        from_node: NodeSpec,
        to_node: NodeSpec,
        confirmed: Option<bool>,
        syscall: Option<bool>,
        to_outside: bool,
        to_function_addr: Option<u64>,
    ) -> PyResult<()> {
        let py = slf.py();
        Self::ensure_function(slf, function_addr, false)?;
        let mut this = slf.shared_mut()?;
        if let Some(s) = syscall {
            this.rec_mut(function_addr)?.is_syscall = s;
        }
        this.ops(py, function_addr)?
            .fakeret_to(from_node, to_node, confirmed, to_outside);
        if to_outside && let Some(to_function_addr) = to_function_addr {
            this.callgraph
                .add_edge(function_addr, to_function_addr, CG_FAKERET);
        }
        Ok(())
    }

    /// `FunctionManager._remove_fakeret`; returns False when the edge does not exist.
    pub fn remove_fakeret(
        slf: &Bound<'_, Self>,
        function_addr: u64,
        from_node: NodeSpec,
        to_node: NodeSpec,
    ) -> PyResult<bool> {
        let py = slf.py();
        Self::ensure_function(slf, function_addr, false)?;
        let mut this = slf.shared_mut()?;
        Ok(this.ops(py, function_addr)?.remove_edge(from_node, to_node))
    }

    /// `FunctionManager.add_return_from`
    pub fn add_return_from(
        slf: &Bound<'_, Self>,
        function_addr: u64,
        from_node: NodeSpec,
    ) -> PyResult<()> {
        let py = slf.py();
        Self::ensure_function(slf, function_addr, false)?;
        let mut this = slf.shared_mut()?;
        this.rec_mut(function_addr)?
            .step(py, Step::Return(from_node))?;
        Ok(())
    }

    /// `FunctionManager.add_transition_to`
    #[pyo3(signature = (function_addr, from_node, to_node, ins_addr=None, stmt_idx=None, is_exception=false))]
    pub fn add_transition_to(
        slf: &Bound<'_, Self>,
        function_addr: u64,
        from_node: NodeSpec,
        to_node: NodeSpec,
        ins_addr: Option<u64>,
        stmt_idx: Option<i64>,
        is_exception: bool,
    ) -> PyResult<()> {
        let py = slf.py();
        Self::ensure_function(slf, function_addr, false)?;
        let mut this = slf.shared_mut()?;
        this.ops(py, function_addr)?.transit_to(
            from_node,
            Some(to_node),
            false,
            ins_addr,
            stmt_idx,
            is_exception,
        );
        Ok(())
    }

    /// `FunctionManager.add_outside_transition_to`. `to_node=None` is the "snippet could not be lifted"
    /// fallback that only records a jump-out site.
    #[expect(clippy::too_many_arguments)]
    #[pyo3(signature = (function_addr, from_node, to_node, to_function_addr=None, ins_addr=None, stmt_idx=None, is_exception=false))]
    pub fn add_outside_transition_to(
        slf: &Bound<'_, Self>,
        function_addr: u64,
        from_node: NodeSpec,
        to_node: Option<NodeSpec>,
        to_function_addr: Option<u64>,
        ins_addr: Option<u64>,
        stmt_idx: Option<i64>,
        is_exception: bool,
    ) -> PyResult<()> {
        let py = slf.py();
        Self::ensure_function(slf, function_addr, false)?;
        slf.shared_mut()?.link_outside(
            py,
            function_addr,
            from_node,
            to_node,
            to_function_addr,
            ins_addr,
            stmt_idx,
            is_exception,
        )
    }

    /// `FunctionManager.add_return_from_call`
    #[pyo3(signature = (function_addr, src_function_addr, to_node, to_outside=false))]
    pub fn add_return_from_call(
        slf: &Bound<'_, Self>,
        function_addr: u64,
        src_function_addr: u64,
        to_node: NodeSpec,
        to_outside: bool,
    ) -> PyResult<()> {
        let py = slf.py();
        Self::ensure_function(slf, function_addr, false)?;
        slf.shared_mut()?.rec_mut(function_addr)?.step(
            py,
            Step::Confirm {
                callee: src_function_addr,
                to: to_node,
                outside: to_outside,
            },
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "<RecoveryFunctions: {} functions, {} non-returning, {} callgraph edges>",
            self.funcs.len(),
            self.nonreturning.len(),
            self.callgraph.number_of_edges()
        )
    }
}

impl Default for RecoveryFunctions {
    fn default() -> Self {
        Self::new()
    }
}

pub fn recovery_functions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RecoveryFunctions>()?;
    m.add_class::<CallGraph>()?;
    m.add("LOG_REGISTER", LOG_REGISTER)?;
    m.add("LOG_GRAPH_NODE", LOG_GRAPH_NODE)?;
    m.add("LOG_ADD_EDGE", LOG_ADD_EDGE)?;
    m.add("LOG_SET_CONFIRMED", LOG_SET_CONFIRMED)?;
    m.add("LOG_REMOVE_EDGE", LOG_REMOVE_EDGE)?;
    m.add("REG_NEW_LOCAL", REG_NEW_LOCAL)?;
    m.add("REG_IN_GRAPH", REG_IN_GRAPH)?;
    m.add("CG_CALL", CG_CALL)?;
    m.add("CG_FAKERET", CG_FAKERET)?;
    m.add("CG_TRANSITION", CG_TRANSITION)?;
    m.add("CG_EXCEPTION", CG_EXCEPTION)?;
    m.add("CG_NONE", CG_NONE)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_status_tracks_missing_and_moved_records() {
        let mut functions = RecoveryFunctions::new();
        functions.index_heads(0x100, 0x200);
        for addr in [0x102, 0x8000, 0x100] {
            assert!(!functions.is_returning_unknown(addr));
            functions
                .create_record(addr, ScanGraph::Private(Recipe::new(addr)))
                .unwrap();
        }
        assert_eq!(functions.unknown_returning_addrs(), [0x100, 0x102, 0x8000]);
        functions.set_returning(0x102, Some(false)).unwrap();
        functions.set_returning(0x8000, Some(true)).unwrap();
        assert!(functions.is_nonreturning(0x102));
        assert_eq!(functions.unknown_returning_addrs(), [0x100]);
        assert!(functions.remove(0x102));
        assert!(!functions.is_nonreturning(0x102));
        assert!(!functions.is_returning_unknown(0x102));
        assert!(functions.is_returning_unknown(0x100));
        functions.set_returning(0x8000, None).unwrap();
        assert_eq!(functions.unknown_returning_addrs(), [0x100, 0x8000]);
    }

    #[test]
    fn filter_by_count_keeps_address_order_without_materializing_short_graphs() {
        Python::initialize();
        Python::attach(|py| {
            let mut store = RecoveryFunctions::new();
            for (addr, n) in [(0x60, 1), (0x20, 6), (0x10, 1), (0x40, 5), (0x30, 0)] {
                store
                    .create_record(addr, ScanGraph::Private(Recipe::new(addr)))
                    .unwrap();
                for i in 0..n {
                    store
                        .rec_mut(addr)
                        .unwrap()
                        .step(py, Step::Local((NodeKind::Block, addr + i, 1, false)))
                        .unwrap();
                }
            }
            assert_eq!(store.addrs_with_block_count(py, 1).unwrap(), [0x10, 0x60]);
            assert_eq!(store.addrs_with_block_count(py, 0).unwrap(), [0x30]);
            assert_eq!(store.addrs_with_block_count(py, 5).unwrap(), [0x40]);
            assert_eq!(store.addrs_with_block_count(py, 6).unwrap(), [0x20]);
            assert!(store.rec(0x10).unwrap().graph.short_summary().is_some());
            assert!(store.addresses.get().is_none());
        });
    }

    #[test]
    fn x86_metadata_is_ordered_and_copy_on_write() {
        let mut info = RecordInfo::X86 {
            x87: false,
            bp: Some(true),
        };
        assert_eq!(info.read().get_index(0).unwrap().0, X87_INFO_KEY);
        assert_eq!(info.read().get_index(1).unwrap().0, BP_INFO_KEY);
        info.write()
            .insert(BP_INFO_KEY.into(), InfoValue::Bool(false));
        let other = RecordInfo::X86 {
            x87: false,
            bp: Some(true),
        };
        assert!(matches!(
            other.read().get(BP_INFO_KEY),
            Some(InfoValue::Bool(true))
        ));
        assert!(matches!(
            info.read().get(BP_INFO_KEY),
            Some(InfoValue::Bool(false))
        ));
    }

    #[test]
    fn writing_inline_metadata_preserves_order_and_isolation() {
        let mut info = RecordInfo::X86 {
            x87: true,
            bp: None,
        };
        info.write().insert("gp".to_owned(), InfoValue::Int(3));
        assert_eq!(info.read().get_index(0).unwrap().0, X87_INFO_KEY);
        assert_eq!(info.read().get_index(1).unwrap().0, "gp");
        info.write().shift_remove(X87_INFO_KEY);
        assert!(!info.read().contains_key(X87_INFO_KEY));
        let other = RecordInfo::X86 {
            x87: true,
            bp: None,
        };
        assert!(matches!(
            other.read().get(X87_INFO_KEY),
            Some(InfoValue::Bool(true))
        ));
        assert_eq!(other.read().len(), 1);
    }

    #[test]
    fn head_snapshot_includes_sparse_functions_and_survives_later_edits() {
        let mut store = RecoveryFunctions::new();
        let add = |s: &mut RecoveryFunctions, a| {
            s.create_record(a, ScanGraph::Private(Recipe::new(a)))
                .unwrap()
        };
        for a in [0, 0x105, 0x120, u64::MAX] {
            add(&mut store, a);
        }
        assert!(matches!(store.head_addresses(), Cow::Owned(_)));
        store.index_heads(0x100, 0x120);
        assert!(matches!(store.head_addresses(), Cow::Borrowed(_)));
        let heads = store.head_addresses().into_owned();
        for a in [0, 0x105, 0x120, u64::MAX] {
            store.remove(a);
            assert!(heads.contains(&a));
            assert!(!store.head_addresses().contains(&a));
        }
        for a in [0x101, 0x130] {
            add(&mut store, a);
            assert!(store.head_addresses().contains(&a));
            assert!(!heads.contains(&a));
        }
        store.index_heads(0x110, 0x200);
        for a in [0x101, 0x130] {
            assert!(store.head_addresses().contains(&a));
        }
    }

    #[test]
    fn next_head_matches_the_range_index_across_word_and_region_boundaries() {
        let base = u64::MAX - 1023;
        let mut funcs = RecoveryFunctions::new();
        let mut expected_heads = BTreeSet::from([1, base - 31, base + 64, base + 856, u64::MAX]);
        for &addr in &expected_heads {
            funcs
                .create_record(addr, ScanGraph::Private(Recipe::new(addr)))
                .unwrap();
        }
        funcs.index_heads(base, base + 857);
        assert_eq!(funcs.next_head(base, 65), Some(base + 64));
        assert!(funcs.addresses.get().is_none());
        for (addr, present) in [(base + 7, true), (base + 63, true), (base + 64, false)] {
            if present {
                funcs
                    .create_record(addr, ScanGraph::Private(Recipe::new(addr)))
                    .unwrap();
                expected_heads.insert(addr);
            } else {
                assert!(funcs.remove(addr));
                expected_heads.remove(&addr);
            }
            for offset in 0..1100 {
                let start = u64::MAX - offset;
                for width in [0, 1, 63, 64, 65, 400] {
                    let expected = expected_heads
                        .iter()
                        .copied()
                        .find(|&a| a > start && a - start <= width);
                    assert_eq!(funcs.next_head(start, width), expected);
                }
            }
        }
    }

    #[test]
    fn builder_slots_preserve_positions_on_collision_and_map_fallback() {
        let mut records = IndexMap::<u64, (), rustc_hash::FxBuildHasher>::default();
        let mut slots = FunctionSlots::new(0x100, 65);
        let addrs = [
            0x100, 0xff, 0x101, 0x102, 0x120, 0x13f, 0x140, 0x180, 0x13f, 0x120,
        ];
        for a in addrs {
            slots.record(a, records.insert_full(a, ()).0);
            for b in (0xff..=0x180).chain([u64::MAX]) {
                assert_eq!(slots.lookup(b), records.get_index_of(&b));
            }
        }
        let max = (u32::MAX >> FunctionSlots::BITS) as usize;
        slots.record(0x143, max);
        assert_eq!(slots.lookup(0x143), Some(max));
        assert_eq!(slots.lookup(0x140), records.get_index_of(&0x140));
        slots.remove(0x102);
        slots.record(0x120, 123);
        slots.remove(0x120);
        assert_eq!(slots.lookup(0x120), None);
        assert_eq!(slots.lookup(0x13f), records.get_index_of(&0x13f));
        let mut wrapped = FunctionSlots::new(u64::MAX - 1, 64);
        for i in 0..6u64 {
            wrapped.record(i.wrapping_sub(2), i as usize);
        }
        for i in 0..6u64 {
            assert_eq!(wrapped.lookup(i.wrapping_sub(2)), Some(i as usize));
        }
    }

    #[test]
    fn record_lookup_checks_unaligned_heads_and_swapped_indices() {
        let mut store = RecoveryFunctions::new();
        for a in [0xff, 0x100, 0x104, 0x10c, 0x118, 0x131, 0x140, u64::MAX] {
            store
                .create_record(a, ScanGraph::Private(Recipe::new(a)))
                .unwrap();
        }
        store.index_heads(0x100, 0x131);
        store
            .create_record(0x12c, ScanGraph::Private(Recipe::new(0x12c)))
            .unwrap();
        for drop in [0x104, 0x10c, 0xff, 0x12c] {
            assert!(store.remove(drop));
            for a in (0xf0..0x150).chain([u64::MAX]) {
                let expected = store.keys.iter().position(|&k| k == a);
                assert_eq!(store.head_index(a), expected);
                for hint in [0, 2, 3, 5, 8, u32::MAX] {
                    assert_eq!(store.caller_index(a, hint), expected);
                }
            }
        }
        store.rec_mut(0x100).unwrap().returning = Some(true);
        assert_eq!(store.rec(0x100).unwrap().returning, Some(true));
        assert!(store.rec_mut(0x104).is_err());
    }

    #[test]
    fn overflow_positions_follow_swap_removal_and_reindexing() {
        let mut store = RecoveryFunctions::new();
        store.index_heads(0x100, 0x180);
        let mut expected = IndexMap::new();
        // After the first removal the last item moves out of the
        // overflow map. Removing that item must leave no stale row.
        for addr in [0x100, 0x101, 0x102, 0x103, 0x104, u64::MAX, 0x105] {
            store
                .create_record(addr, ScanGraph::Private(Recipe::new(addr)))
                .unwrap();
            expected.insert(addr, ());
        }
        for addr in [0x100, 0x105, 0x104, 0x101, u64::MAX] {
            assert!(store.remove(addr));
            assert!(!store.remove(addr));
            expected.swap_remove(&addr);
            for key in (0xf0..0x190).chain([u64::MAX]) {
                assert_eq!(store.head_index(key), expected.get_index_of(&key));
                assert_eq!(store.contains(key), expected.contains_key(&key));
            }
            assert!(store.head_keys().iter().eq(expected.keys()));
        }
        store.index_heads(0, 0x80);
        for addr in [0x100, 0x104, u64::MAX] {
            store
                .create_record(addr, ScanGraph::Private(Recipe::new(addr)))
                .unwrap();
            expected.insert(addr, ());
        }
        store.index_heads(0x100, 0x180);
        for addr in expected.keys() {
            assert_eq!(store.head_index(*addr), expected.get_index_of(addr));
        }
    }

    #[test]
    fn callgraph_keeps_insertion_order_and_dedupes_types() {
        let mut cg = CallGraph::default();
        assert!(cg.add_edge(1, 2, CG_CALL));
        assert!(!cg.add_edge(1, 2, CG_CALL));
        assert!(cg.add_edge(1, 2, CG_FAKERET));
        assert!(cg.add_edge(3, 2, CG_CALL));
        assert_eq!(cg.predecessors(2).unwrap(), vec![1, 3]);
        assert_eq!(cg.number_of_edges(), 3);
        assert!(cg.remove_node(1));
        assert_eq!(cg.predecessors(2).unwrap(), vec![3]);
        assert!(!cg.contains(1));
    }

    #[test]
    fn callgraph_removes_self_edges_and_reinserts_neighbors_last() {
        let mut cg = CallGraph::default();
        assert!(cg.add_edge(9, 9, CG_CALL));
        assert!(cg.add_edge(9, 2, CG_CALL));
        assert!(cg.add_edge(9, 7, CG_TRANSITION));
        assert!(cg.add_edge(2, 9, CG_CALL));
        assert!(cg.remove_node(2));
        assert!(cg.add_edge(9, 2, CG_FAKERET));
        assert_eq!(cg.nodes(), vec![9, 7, 2]);
        assert_eq!(cg.successors(9).unwrap(), vec![9, 7, 2]);
        assert_eq!(cg.predecessors(9).unwrap(), vec![9]);
        assert!(cg.remove_node(9));
        assert_eq!(cg.in_edges(None).unwrap().len(), 0);
        assert_eq!(cg.number_of_edges(), 0);
        assert!(cg.add_edge(7, 2, CG_CALL));
        assert!(cg.remove_node(2));
        assert_eq!(cg.number_of_edges(), 0);
    }

    /// The callgraph layout before the compact one: two insertion-ordered maps of insertion-ordered maps.
    #[derive(Default)]
    struct ReferenceCallGraph {
        succ: OrderedMap<u64, OrderedMap<u64, Vec<u8>>>,
        pred: OrderedMap<u64, OrderedMap<u64, ()>>,
    }

    impl ReferenceCallGraph {
        fn add_node(&mut self, n: u64) {
            self.succ.get_or_insert_default(n);
            self.pred.get_or_insert_default(n);
        }

        fn add_edge(&mut self, u: u64, v: u64, ty: u8) -> bool {
            self.add_node(u);
            self.add_node(v);
            let types = self.succ.get_mut(&u).unwrap().get_or_insert_default(v);
            if types.contains(&ty) {
                return false;
            }
            types.push(ty);
            self.pred.get_mut(&v).unwrap().get_or_insert_default(u);
            true
        }

        fn push_edge(&mut self, u: u64, v: u64, ty: u8) -> usize {
            self.add_node(u);
            self.add_node(v);
            let types = self.succ.get_mut(&u).unwrap().get_or_insert_default(v);
            types.push(ty);
            let key = types.len() - 1;
            self.pred.get_mut(&v).unwrap().get_or_insert_default(u);
            key
        }

        fn remove_edge(&mut self, u: u64, v: u64) -> bool {
            let Some(types) = self.succ.get_mut(&u).and_then(|m| m.get_mut(&v)) else {
                return false;
            };
            types.pop();
            if types.is_empty() {
                self.succ.get_mut(&u).unwrap().shift_remove(&v);
                self.pred.get_mut(&v).unwrap().shift_remove(&u);
            }
            true
        }

        fn remove_node(&mut self, n: u64) -> bool {
            let Some(succs) = self.succ.shift_remove(&n) else {
                return false;
            };
            for v in succs.keys() {
                if let Some(p) = self.pred.get_mut(v) {
                    p.shift_remove(&n);
                }
            }
            if let Some(preds) = self.pred.shift_remove(&n) {
                for u in preds.keys() {
                    if let Some(s) = self.succ.get_mut(u) {
                        s.shift_remove(&n);
                    }
                }
            }
            true
        }

        fn out_edges(&self, u: u64) -> Vec<(u64, u64, u8)> {
            let mut out = Vec::new();
            for (v, types) in self.succ[&u].iter() {
                out.extend(types.iter().map(|&t| (u, *v, t)));
            }
            out
        }

        fn in_edges(&self, v: u64) -> Vec<(u64, u64, u8)> {
            let mut out = Vec::new();
            for u in self.pred[&v].keys() {
                out.extend(self.succ[u][&v].iter().map(|&t| (*u, v, t)));
            }
            out
        }
    }

    fn assert_same_callgraph(cg: &CallGraph, reference: &ReferenceCallGraph, node_count: u64) {
        let nodes: Vec<u64> = reference.succ.keys().copied().collect();
        assert_eq!(cg.nodes(), nodes);
        assert_eq!(nodes, reference.pred.keys().copied().collect::<Vec<_>>());
        assert_eq!(cg.number_of_nodes(), nodes.len());
        let mut all_out = Vec::new();
        let mut all_in = Vec::new();
        let mut succ_lists = Vec::new();
        for &n in &nodes {
            let succs: Vec<u64> = reference.succ[&n].keys().copied().collect();
            let preds: Vec<u64> = reference.pred[&n].keys().copied().collect();
            assert_eq!(cg.successors(n).unwrap(), succs);
            assert_eq!(cg.predecessors(n).unwrap(), preds);
            let out_edges = reference.out_edges(n);
            let in_edges = reference.in_edges(n);
            assert_eq!(cg.out_edges(Some(n)).unwrap(), out_edges);
            assert_eq!(cg.in_edges(Some(n)).unwrap(), in_edges);
            assert_eq!(cg.out_degree(n).unwrap(), out_edges.len());
            assert_eq!(cg.in_degree(n).unwrap(), in_edges.len());
            for v in 0..node_count {
                let types = reference.succ[&n].get(&v).cloned().unwrap_or_default();
                assert_eq!(cg.has_edge(n, v), reference.succ[&n].contains_key(&v));
                assert_eq!(cg.edge_types(n, v), types);
            }
            all_out.extend(out_edges);
            all_in.extend(in_edges);
            succ_lists.push((n, succs));
        }
        assert_eq!(cg.out_edges(None).unwrap(), all_out);
        assert_eq!(cg.in_edges(None).unwrap(), all_in);
        assert_eq!(cg.number_of_edges(), all_out.len());
        assert_eq!(cg.successor_lists(), succ_lists);
        for n in node_count..node_count + 3 {
            assert!(!cg.contains(n));
            assert!(!cg.has_edge(n, 0));
            assert!(cg.edge_types(n, 0).is_empty());
        }
    }

    /// Replays random mutations on the compact callgraph and on the layout before it. The hub ratio makes some
    /// nodes cross `CG_HUB_MIN_LEN` neighbors on both sides, and removals bring them below it again.
    #[test]
    fn callgraph_answers_like_the_ordered_map_layout() {
        for (seed, node_count, hubs, op_count) in [
            (1u64, 12u64, 0u64, 400usize),
            (2, 90, 3, 6000),
            (3, 150, 2, 9000),
            (4, 60, 6, 5000),
        ] {
            let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            let mut next = |bound: u64| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 11) % bound
            };
            let mut cg = CallGraph::default();
            let mut reference = ReferenceCallGraph::default();
            let mut hub_succ = false;
            let mut hub_pred = false;
            for step in 0..op_count {
                let mut u = next(node_count);
                let mut v = next(node_count);
                // a few nodes take part in most edges
                if hubs > 0 && next(2) == 0 {
                    u = next(hubs);
                }
                if hubs > 0 && next(2) == 0 {
                    v = next(hubs);
                }
                let ty = next(5) as u8;
                match next(100) {
                    0..5 => {
                        cg.add_node(u);
                        reference.add_node(u);
                    }
                    5..55 => assert_eq!(cg.add_edge(u, v, ty), reference.add_edge(u, v, ty)),
                    55..70 => {
                        assert_eq!(
                            cg.push_edge(u, v, ty).unwrap(),
                            reference.push_edge(u, v, ty)
                        )
                    }
                    70..92 => assert_eq!(cg.remove_edge(u, v), reference.remove_edge(u, v)),
                    92..97 => {
                        // twenty parallel edges do not fit the inline edge types
                        for _ in 0..20 {
                            assert_eq!(
                                cg.push_edge(u, v, ty).unwrap(),
                                reference.push_edge(u, v, ty)
                            );
                        }
                    }
                    _ => {
                        let n = next(node_count);
                        assert_eq!(cg.remove_node(n), reference.remove_node(n));
                    }
                }
                if step % 500 == 499 {
                    for node in cg.nodes.values() {
                        hub_succ |= matches!(node.succ, Adjacency::Hub(_));
                        hub_pred |= matches!(node.pred, Adjacency::Hub(_));
                    }
                    let copy = cg.copy();
                    cg.shrink();
                    assert_same_callgraph(&cg, &reference, node_count);
                    assert_same_callgraph(&copy, &reference, node_count);
                }
            }
            assert_same_callgraph(&cg, &reference, node_count);
            assert_eq!(hub_succ && hub_pred, hubs > 0);
        }
    }

    #[test]
    fn callgraph_edge_types_are_small() {
        assert_eq!(std::mem::size_of::<EdgeTypes>(), 16);
        let mut types = EdgeTypes::default();
        for i in 0..40u8 {
            types.push(i % 5);
            assert_eq!(types.as_slice().len(), i as usize + 1);
        }
        for i in (0..40usize).rev() {
            assert_eq!(types.as_slice()[i], (i % 5) as u8);
            types.pop();
        }
        assert!(types.as_slice().is_empty());
    }
}
