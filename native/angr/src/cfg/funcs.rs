//! `CFGBase.make_functions` in Rust.
//!
//! `FunctionsBuilder` (`angr.rustylib.cfg.funcs.FunctionsBuilder`) rebuilds the functions of a CFG from the
//! `CfgGraph` and the scan-time `RecoveryFunctions` store: the block-to-function map, `_addr_to_funcaddr`, the
//! traversal of `_graph_bfs_custom` / `_graph_traversal_handler` and the `FunctionManager._add_*` calls it makes.
//! The new functions are records of a private `BuildStore` (graphs, flags, callgraph, all with the
//! mutation semantics of `Function` and `FunctionManager`). The builder transfers them in creation order.

use std::collections::VecDeque;
use std::sync::Arc;

use crate::function_record_encode::{PlainFunction, encode, put_info_json};
use crate::shared_borrow::SharedBorrow;
use fixedbitset::FixedBitSet;
use indexmap::IndexMap;
use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PySet, PyString, PyType};
use rustc_hash::{FxBuildHasher, FxHashMap, FxHashSet};
use smallvec::SmallVec;

mod closed;
mod graph_batch;
mod owners;
use graph_batch::{Batch, CallEdit, Edit};
use owners::{Claim, Owners};

use crate::cfg::graph::{CfgGraph, FLAG_SYSCALL, FLAG_THUMB, NodeBrief, WalkBlock, WalkRows};
use crate::cfg::jobs::ScanAddresses;
use crate::cfg::scan::LoaderSnapshot;
use crate::function_core::{
    CoreRecord, FuncName, FunctionCore, FunctionIndex, FunctionRows, IndexRow, RecordMeta,
    recover_objects,
};
use crate::function_graph::{EndpointKind, FunctionGraph, NodeKind, SiteKind, StoredGraph};
use crate::recovery_functions::{
    BP_INFO_KEY, CG_CALL, CG_EXCEPTION, CG_FAKERET, CG_TRANSITION, CallGraph, InfoValue, NodeSpec,
    RecoveryFunctions, X87_INFO_KEY,
};

type Key = (u64, i64);
type Entry = (u64, i64, Option<String>);

/// Same identity and hash as an integer CFGNode. Keeping the three fields
/// unboxed avoids tracking a Python tuple and two large integers per head.
#[derive(Clone, Hash, PartialEq, Eq)]
#[pyclass(frozen, eq, get_all, module = "angr.rustylib.cfg.funcs")]
struct FunctionEntry {
    addr: u64,
    size: i64,
    simprocedure_name: Option<String>,
}

impl FunctionEntry {
    /// A set can hold hundreds of thousands of these until the second
    /// traversal. Each entry owns only integers and an optional Rust string.
    fn insert(self, set: &Bound<'_, PySet>) -> PyResult<()> {
        let obj = Py::new(set.py(), self)?;
        // SAFETY: as with FunctionGraph::untracked this is a new, owned
        // instance with no Python referents or mutable Python attributes.
        unsafe { pyo3::ffi::PyObject_GC_UnTrack(obj.as_ptr().cast()) };
        set.add(obj)
    }
}

#[pymethods]
impl FunctionEntry {
    #[new]
    fn new(addr: u64, size: i64, simprocedure_name: Option<String>) -> Self {
        Self {
            addr,
            size,
            simprocedure_name,
        }
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<i64> {
        use crate::cfg::jobs::{PY_HASH_NONE, py_hash_tuple, py_hash_u64};
        let name = match &self.simprocedure_name {
            Some(s) => pyo3::types::PyString::new(py, s).hash()? as i64,
            None => PY_HASH_NONE,
        };
        Ok(py_hash_tuple(&[py_hash_u64(self.addr), name]))
    }
}

/// Keep the heads of a large rebuild native. The first two iterations
/// (called addresses and thunk detection) observe CPython set order.
/// Until the first deletion all keys are distinct in insertion order,
/// so the same set-order model as scan-time return sites applies.
/// For deletions replay the insertions into a real Python set first.
#[pyclass(module = "angr.rustylib.cfg.funcs")]
#[derive(Default)]
struct FunctionStarts {
    inserted: indexmap::IndexSet<FunctionEntry, FxBuildHasher>,
}

impl FunctionStarts {
    fn order(&self, py: Python<'_>) -> PyResult<Vec<usize>> {
        let hashes = self
            .inserted
            .iter()
            .map(|h| h.__hash__(py))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(crate::cfg::jobs::cpython_set_order(&hashes))
    }

    fn keys(&self, py: Python<'_>) -> PyResult<Vec<Key>> {
        Ok(self
            .order(py)?
            .into_iter()
            .map(|i| {
                let h = &self.inserted[i];
                (h.addr, h.size)
            })
            .collect())
    }
}

#[pymethods]
impl FunctionStarts {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn add(&mut self, item: &FunctionEntry) {
        self.inserted.insert(item.clone());
    }

    /// No change to the insertion-only history when graph repairs
    /// affected only blocks that weren't in the original entry set.
    fn isdisjoint(&self, adjusted: &Bound<'_, PySet>) -> PyResult<bool> {
        for item in adjusted.iter() {
            if self.inserted.contains(item.cast::<FunctionEntry>()?.get()) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn addresses<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PySet>> {
        let addrs = PySet::empty(py)?;
        for i in self.order(py)? {
            addrs.add(self.inserted[i].addr)?;
        }
        Ok(addrs)
    }

    fn as_set<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PySet>> {
        let set = PySet::empty(py)?;
        for h in &self.inserted {
            h.clone().insert(&set)?;
        }
        Ok(set)
    }

    /// First-pass BFS is sorted by address. If no two addresses
    /// coincide, the order of the union cannot affect any tie. Let
    /// CPython do the actual set union for duplicates and aliases.
    fn unique_order(&self, extra: &Bound<'_, PySet>) -> PyResult<Option<TraversalKeys>> {
        let mut keys = Vec::with_capacity(self.inserted.len() + extra.len());
        keys.extend(self.inserted.iter().map(|h| (h.addr, h.size)));
        for item in extra.iter() {
            let h = item.cast::<FunctionEntry>()?.get();
            // A thunk can select an entry we already have. Ignore
            // identical keys, as a real set union would. Keep aliases
            // so that equal addresses still trigger the ordered path.
            if !self.inserted.contains(h) {
                keys.push((h.addr, h.size));
            }
        }
        keys.sort_unstable_by_key(|k| k.0);
        Ok((!keys.windows(2).any(|pair| pair[0].0 == pair[1].0)).then_some(TraversalKeys(keys)))
    }
}

#[pyclass(frozen, module = "angr.rustylib.cfg.funcs")]
struct TraversalKeys(Vec<Key>);

#[pymethods]
impl TraversalKeys {
    fn __len__(&self) -> usize {
        self.0.len()
    }
}

/// First-pass starts retain the order of the Python set. A stable sort
/// must preserve that order for nodes with the same address. Explicit
/// lists (including the secondary starts) are already in traversal order.
fn start_keys(starts: &Bound<'_, PyAny>, sort: bool) -> PyResult<Vec<Key>> {
    if let Ok(keys) = starts.cast::<TraversalKeys>() {
        return Ok(keys.get().0.clone());
    }
    if let Ok(native) = starts.cast::<FunctionStarts>() {
        let mut keys = native.try_borrow()?.keys(starts.py())?;
        if sort {
            keys.sort_by_key(|k| k.0);
        }
        return Ok(keys);
    }
    let Ok(entries) = starts.cast::<PySet>() else {
        return starts.extract();
    };
    let mut keys = Vec::with_capacity(entries.len());
    for item in entries.iter() {
        let head = item.cast::<FunctionEntry>()?.get();
        keys.push((head.addr, head.size));
    }
    if sort {
        keys.sort_by_key(|k| k.0);
    }
    Ok(keys)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Jk {
    Call,
    Sys,
    Ret,
    /// Ijk_Boring, Ijk_InvalICache, Ijk_Privileged
    Boring,
    Exception,
    FakeRet,
    Other,
    /// absent or None: the Python handler raises on these
    Missing,
}

impl Jk {
    fn of(s: Option<&str>) -> Jk {
        match s {
            None => Jk::Missing,
            Some("Ijk_Call") => Jk::Call,
            Some("Ijk_Ret") => Jk::Ret,
            Some("Ijk_Boring" | "Ijk_InvalICache" | "Ijk_Privileged") => Jk::Boring,
            Some("Ijk_Exception") => Jk::Exception,
            Some("Ijk_FakeRet") => Jk::FakeRet,
            Some(s) if s.starts_with("Ijk_Sys") => Jk::Sys,
            Some(_) => Jk::Other,
        }
    }
}

type OutEdge = crate::cfg::graph::WalkEdge<Jk>;

/// A node argument of the `FunctionManager._add_*` calls: a node spec, or a bare address that Python turns into a
/// snippet.
#[derive(Clone, Copy)]
enum Snip {
    Spec(NodeSpec),
    Addr(u64),
}

struct Visit {
    id: u64,
    /// (address, owner) already registered by the incoming edge.
    local: Option<(u64, u64)>,
}

/// A graph ID is a pair of dense indices. One bit covers both queued
/// and visited nodes: during BFS both mean "do not enqueue again". No
/// other consumer observes the marks before the queue drains or cancel
/// removes the unprocessed suffix on an error.
#[derive(Default)]
struct Visits {
    segments: Vec<FixedBitSet>,
    count: usize,
}

impl Visits {
    #[inline]
    fn mark(&mut self, id: u64) -> bool {
        let (slot, local) = crate::cfg::graph::split_id(id);
        let (slot, local) = (slot as usize, local as usize);
        if slot >= self.segments.len() {
            self.segments.resize_with(slot + 1, FixedBitSet::new);
        }
        let flags = &mut self.segments[slot];
        if local >= flags.len() {
            flags.grow((local + 1).max(flags.len().saturating_mul(2)));
        }
        !flags.put(local)
    }
    #[inline]
    fn enqueue(&mut self, id: u64, registration: Option<(u64, u64)>, queue: &mut VecDeque<Visit>) {
        if self.mark(id) {
            queue.push_back(Visit {
                id,
                local: registration,
            });
        }
    }

    fn contains(&self, id: u64) -> bool {
        let (slot, local) = crate::cfg::graph::split_id(id);
        self.segments
            .get(slot as usize)
            .is_some_and(|s| s.contains(local as usize))
    }

    fn cancel(&mut self, queue: VecDeque<Visit>) {
        for Visit { id, .. } in queue {
            let (slot, local) = crate::cfg::graph::split_id(id);
            self.segments[slot as usize].remove(local as usize);
        }
    }
}

/// First function -> verified jumpout address, size, and whether the sole
/// edge is a default fallthrough. None rejects a pair, absent means defer.
type MergePlans = FxHashMap<u64, Option<(u64, u32, bool)>>;
// Copied once, then iterated in order. No keyed access is needed.
enum CopiedInfo {
    BasePointer(bool),
    Other(Vec<(String, InfoValue)>),
}

impl CopiedInfo {
    fn is_empty(&self) -> bool {
        matches!(self, Self::Other(info) if info.is_empty())
    }

    fn items(&self) -> impl Iterator<Item = (&str, &InfoValue)> {
        let (bp, others) = match self {
            Self::BasePointer(b) => (
                Some((
                    BP_INFO_KEY,
                    if *b {
                        &InfoValue::Bool(true)
                    } else {
                        &InfoValue::Bool(false)
                    },
                )),
                &[][..],
            ),
            Self::Other(info) => (None, info.as_slice()),
        };
        bp.into_iter()
            .chain(others.iter().map(|(k, v)| (k.as_str(), v)))
    }
    fn dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        match self {
            Self::BasePointer(b) => d.set_item(BP_INFO_KEY, b)?,
            Self::Other(info) => {
                for (k, v) in info {
                    d.set_item(k, v.to_py(py)?)?;
                }
            }
        }
        Ok(d)
    }
}

/// The rebuild only needs insertion order and exact lookups. Scan-time
/// range queries, change tracking and returning sets stay in the old store.
pub(crate) struct BuildStore {
    pub(crate) funcs: Vec<BuildRecord>,
    callgraph: crate::cfg::parallel::ScanIndex<CallGraph>,
    slots: crate::recovery_functions::FunctionSlots,
}

pub(crate) struct BuildRecord {
    pub(crate) addr: u64,
    // None until the first edit, or while a private graph is owned by a worker.
    pub(crate) graph: Option<StoredGraph>,
    edits: graph_batch::EditList,
    // A private graph in flight also has graph=None and an empty edit list.
    // True even while a private graph is out on a worker.
    submitted: bool,
    // None means no scan-time verdict was copied. Only these functions
    // consult the final manager's PLT cache at publication.
    is_plt: Option<bool>,
    is_syscall: bool,
    is_simprocedure: bool,
    returning: Option<bool>,
}

impl BuildRecord {
    fn graph_mut(&mut self, addr: u64) -> &mut StoredGraph {
        self.graph
            .get_or_insert_with(|| StoredGraph::Private(Box::new(FunctionGraph::new(addr))))
    }
}

impl BuildStore {
    // The caller has already established vacancy. Neither Python
    // callbacks nor workers can append while it holds the builder.
    fn append(&mut self, rec: BuildRecord) -> usize {
        debug_assert!(self.slots.lookup(rec.addr).is_none());
        let i = self.funcs.len();
        self.slots.record(rec.addr, i);
        self.funcs.push(rec);
        i
    }

    fn take_records(&mut self) -> Vec<BuildRecord> {
        // The packed positions are valid only for the current insertion
        // order. Invalidate them before any fallible export or callback.
        self.slots = Default::default();
        std::mem::take(&mut self.funcs)
    }

    fn index(&self, addr: u64) -> PyResult<usize> {
        self.slots
            .lookup(addr)
            .ok_or_else(|| PyKeyError::new_err(addr))
    }
    fn rec(&self, addr: u64) -> PyResult<&BuildRecord> {
        Ok(&self.funcs[self.index(addr)?])
    }
    fn rec_mut(&mut self, addr: u64) -> PyResult<&mut BuildRecord> {
        let i = self.index(addr)?;
        Ok(&mut self.funcs[i])
    }
}

#[pyclass(module = "angr.rustylib.cfg.funcs")]
pub struct FunctionsBuilder {
    graph: Py<CfgGraph>,
    /// the scan-time functions (`known_functions`); read only
    known: Py<RecoveryFunctions>,
    /// the new functions
    pub(crate) store: BuildStore,
    /// The return pass needs the same graphs after the manager takes
    /// ownership. Keep the functions alive until that pass is ready.
    pub(crate) published: Vec<Py<FunctionCore>>,
    /// A hole stands for the next public object in published. Deferred
    /// records are strictly private graphs and never own Python references.
    staged: Option<Vec<Option<CoreRecord>>>,
    batch: Option<Batch>,
    /// `info` copies, in the order they were made
    info_events: Vec<(u64, CopiedInfo)>,
    /// names of functions created through `new_function` (hooks and syscalls); others have default names
    names: FxHashMap<u64, String>,
    b2f: Owners,
    traversed: Visits,
    updated_nonreturning: Vec<u64>,
    /// hooked address -> length of the hook node
    hooks: FxHashMap<u64, u32>,
    first_hook: u64,
    syscall_from: Option<u64>,
    syscall_cache: FxHashMap<u64, bool>,
    is_syscall_addr: Py<PyAny>,
    /// `new_function(addr) -> (is_syscall, is_simprocedure, returning, name)`, for hooks and syscalls
    new_function: Py<PyAny>,
    /// `snippet(addr, size, thumb, mode) -> spec | None` for the snippets Rust does not build; `mode` is one of the
    /// `SNIP_*` constants
    snippet: Py<PyAny>,
    snapshot: Option<Py<LoaderSnapshot>>,
    /// `CFGBase._addrs_belong_to_same_section` when there is no snapshot
    same_section: Py<PyAny>,
    is_arm: bool,
    skip_unmapped_addrs: bool,
    tail_calls: Vec<u64>,
    irrational_starts: Option<IrrationalStarts>,
    pending: Vec<PendingFunction>,
    /// Own the unexported suffix, in original creation order, across batches.
    remaining: Option<std::vec::IntoIter<BuildRecord>>,
    info_last: FxHashMap<u64, u32>,
}
struct IrrationalStarts {
    /// the known functions that are not hooked and not syscalls, in ascending order
    addrs: Vec<u64>,
    predetermined: FxHashSet<u64>,
}

struct PendingFunction {
    addr: u64,
    /// None for a function that Python creates as an object
    record: Option<RecordMeta>,
}

/// `(addr, graph, is_syscall, is_simprocedure, is_plt or None, returning, last info copy or None)`
type TakenFunction<'py> = (
    u64,
    Py<FunctionGraph>,
    bool,
    bool,
    Option<bool>,
    Option<bool>,
    Option<Bound<'py, PyDict>>,
);

/// `(records as (LMDB key, serialized function), their addresses, the other functions, the addresses of the
/// records that are normalized, the addresses of the records that are PLT stubs)`
type TakenRecords<'py> = (
    Vec<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)>,
    Vec<u64>,
    Vec<TakenFunction<'py>>,
    Vec<u64>,
    Vec<u64>,
);

/// `CFGBase._to_snippet(addr=..., size=..., thumb=..., base_state=...)`
const SNIP_CFG: u8 = 0;
/// the same, None on SimEngineError
const SNIP_CFG_MAY_FAIL: u8 = 1;
/// `project.factory.snippet(addr)` (a bare address passed to `FunctionManager._add_*`)
const SNIP_FM: u8 = 2;

enum Export {
    Shared,
    Take,
    Stage,
    Deferred,
}

impl FunctionsBuilder {
    fn export_functions<'py>(
        &mut self,
        cls: &Bound<'py, PyType>,
        manager: &Bound<'py, PyAny>,
        labels: Option<Bound<'py, PyAny>>,
        export: Export,
    ) -> PyResult<Vec<Bound<'py, PyAny>>> {
        let take_graphs = !matches!(export, Export::Shared);
        let stage = matches!(export, Export::Stage | Export::Deferred);
        if self.staged.is_some() || !self.published.is_empty() {
            return Err(PyRuntimeError::new_err(
                "function records already transferred",
            ));
        }
        if !cls.is_subclass_of::<FunctionCore>()? {
            return Err(PyValueError::new_err(
                "cls must be a subclass of FunctionCore",
            ));
        }
        let py = cls.py();
        let index = manager.getattr("_index")?.cast_into::<FunctionIndex>()?;
        let labels = match labels {
            Some(labels) => labels,
            None => manager.getattr("kb")?.getattr("labels")?,
        };
        let mut deferred =
            matches!(export, Export::Deferred).then(|| Vec::with_capacity(self.store.funcs.len()));
        let mut records = Vec::with_capacity(if deferred.is_some() {
            0
        } else {
            self.store.funcs.len()
        });
        // The normal Python API shares each graph with the builder.
        // A final export can instead take ownership of the records.
        let owned = if take_graphs {
            self.store.take_records()
        } else {
            Vec::new()
        };
        let shared = self.store.funcs.iter_mut().map(|r| {
            let addr = r.addr;
            Ok::<_, PyErr>(BuildRecord {
                addr,
                graph: Some(StoredGraph::Shared(r.graph_mut(addr).publish(py)?)),
                edits: graph_batch::EditList::default(),
                submitted: true,
                is_syscall: r.is_syscall,
                is_simprocedure: r.is_simprocedure,
                is_plt: r.is_plt,
                returning: r.returning,
            })
        });
        for record in owned.into_iter().map(Ok).chain(shared) {
            let r = record?;
            let addr = r.addr;
            let plain = !r.is_simprocedure
                && !r.is_syscall
                && !self.names.contains_key(&addr)
                && !labels.contains(addr)?;
            // Use one index borrow on cache hits. If the manager has
            // to fill the PLT cache, re-read the binary after its callback.
            let (plt, binary) = {
                let idx = index.borrow();
                let plt = r.is_plt.or_else(|| idx.plt_cached(addr));
                (
                    plt,
                    if plain && plt.is_some() {
                        idx.shared_binary_name(addr)
                    } else {
                        None
                    },
                )
            };
            let (is_plt, cached) = match plt {
                Some(v) => (v, binary),
                None => {
                    let v = manager.call_method1("is_plt_cached", (addr,))?.extract()?;
                    (v, index.borrow().shared_binary_name(addr))
                }
            };
            let binary_name = if plain {
                match cached {
                    Some(name) => name,
                    None => manager
                        .call_method1("get_binary_name_cached", (addr,))?
                        .extract::<Option<String>>()?
                        .map(Into::into),
                }
            } else {
                None
            };
            let record = CoreRecord {
                addr,
                name: if plain {
                    FuncName::Generated(addr)
                } else {
                    FuncName::Text(Box::default())
                },
                is_default_name: plain,
                binary_name,
                is_syscall: r.is_syscall,
                is_simprocedure: r.is_simprocedure,
                is_plt,
                is_alignment: false,
                returning: r.returning,
                graph: r
                    .graph
                    .unwrap_or_else(|| StoredGraph::Private(Box::new(FunctionGraph::new(addr)))),
            };
            if let Some(rows) = &mut deferred {
                if plain && !is_plt && matches!(&record.graph, StoredGraph::Private(_)) {
                    rows.push(Some(record));
                    continue;
                }
                rows.push(None);
            }
            records.push(record);
        }
        let objects = recover_objects(cls, records, stage)?;
        self.staged = deferred;
        if take_graphs {
            self.published = objects
                .iter()
                .map(|obj| Ok::<_, PyErr>(obj.cast::<FunctionCore>()?.clone().unbind()))
                .collect::<PyResult<_>>()?;
        }
        Ok(objects)
    }

    fn complete_batch<'py>(
        &mut self,
        py: Python<'py>,
        mut cache: Option<(&mut FunctionRows, &[bool])>,
        mut install: impl FnMut(usize, &Bound<'py, PyAny>) -> PyResult<()>,
    ) -> PyResult<()> {
        let pending = self
            .staged
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("no staged functions"))?;
        let mut all = if let Some((store, _)) = &mut cache {
            store
                .rows
                .reserve_exact(pending.len() - self.published.len());
            Vec::with_capacity(self.published.len())
        } else {
            Vec::with_capacity(pending.len())
        };
        let mut visible = self.published.iter();
        for (i, row) in pending.into_iter().enumerate() {
            let obj = match row {
                Some(rec) if cache.as_ref().is_some_and(|(_, eligible)| eligible[i]) => {
                    let store = &mut cache.as_mut().unwrap().0.rows;
                    let offset = store.len();
                    store.push(FunctionCore::recovered(rec));
                    install(i, offset.into_pyobject(py)?.as_any())?;
                    continue;
                }
                Some(rec) => Bound::new(py, FunctionCore::recovered(rec))?,
                None => visible.next().unwrap().bind(py).clone(),
            };
            install(i, obj.as_any())?;
            all.push(obj.unbind());
        }
        self.published = all;
        Ok(())
    }

    fn assign_owners(
        &self,
        py: Python<'_>,
        tracks_x87: bool,
    ) -> PyResult<IndexMap<u64, bool, FxBuildHasher>> {
        let b2f = &self.b2f;
        let mut x87 = IndexMap::default();
        if tracks_x87 {
            x87.reserve(self.store.funcs.len());
        }
        self.graph.bind(py).get().with_store(|s| {
            s.update_owners(
                |addr| b2f.get(&addr),
                tracks_x87,
                |f, flag| (f, flag),
                |(f, flag)| *x87.entry(f).or_default() |= flag,
            )
        })?;
        Ok(x87)
    }

    // --- CFG queries ----------------------------------------------------------------------------

    fn find_node(&self, py: Python<'_>, key: Key) -> PyResult<Option<u64>> {
        self.graph
            .bind(py)
            .get()
            .with_store(|s| s.find_node(key.0, key.1))
    }

    /// `model.get_any_node(addr, is_syscall=..., force_fastpath=True)`
    fn any_node(
        &self,
        py: Python<'_>,
        addr: u64,
        is_syscall: Option<bool>,
    ) -> PyResult<Option<NodeBrief>> {
        self.graph
            .bind(py)
            .get()
            .with_store(|s| s.first_node_brief(addr, is_syscall))
    }

    fn is_syscall_addr(&mut self, py: Python<'_>, addr: u64) -> PyResult<bool> {
        match self.syscall_from {
            Some(from) if addr >= from => {}
            _ => return Ok(false),
        }
        if let Some(&v) = self.syscall_cache.get(&addr) {
            return Ok(v);
        }
        let v: bool = self.is_syscall_addr.call1(py, (addr,))?.extract(py)?;
        self.syscall_cache.insert(addr, v);
        Ok(v)
    }

    fn same_section(&self, py: Python<'_>, a: u64, b: u64) -> PyResult<bool> {
        match &self.snapshot {
            Some(snap) => Ok(snap.bind(py).get().inner.addrs_belong_to_same_section(a, b)),
            None => self.same_section.call1(py, (a, b))?.extract(py),
        }
    }

    fn size_u32(size: i64) -> PyResult<u32> {
        u32::try_from(size).map_err(|_| PyValueError::new_err(format!("invalid block size {size}")))
    }

    // Imports and other synthetic hooks often follow all loaded code.
    fn hook_at(&self, addr: u64) -> Option<&u32> {
        if addr < self.first_hook {
            return None;
        }
        self.hooks.get(&addr)
    }

    /// `CFGBase._to_snippet(cfg_node=n)`
    fn snippet_of_node(&mut self, py: Python<'_>, node: NodeBrief) -> PyResult<Snip> {
        let (addr, size, flags, _, has_sp) = node;
        if let Some(&len) = self.hook_at(addr) {
            return Ok(Snip::Spec((NodeKind::Hook, addr, len, false)));
        }
        let thumb = flags & FLAG_THUMB != 0;
        if !has_sp && flags & FLAG_SYSCALL == 0 {
            return Ok(Snip::Spec((
                NodeKind::Block,
                addr,
                Self::size_u32(size)?,
                thumb,
            )));
        }
        self.snip(py, addr, Some(size), thumb, SNIP_CFG)
            .map(Snip::Spec)
    }

    /// `CFGBase._node_key_to_snippet(key)`
    #[inline]
    fn snippet_of_key(&mut self, py: Python<'_>, key: Key) -> PyResult<NodeSpec> {
        let (addr, size) = key;
        if let Some(&len) = self.hook_at(addr) {
            return Ok((NodeKind::Hook, addr, len, false));
        }
        let thumb = self.is_arm && addr % 2 == 1;
        if self.is_syscall_addr(py, addr)? {
            return self.snip(py, addr, Some(size), thumb, SNIP_CFG);
        }
        Ok((NodeKind::Block, addr, Self::size_u32(size)?, thumb))
    }

    /// `model.get_any_node(addr)` converted with `_to_snippet`, or the bare address
    fn first_spec(&self, block: WalkBlock) -> Option<NodeSpec> {
        let thumb = block.first_thumb?;
        let (addr, size) = block.key();
        if let Some(&length) = self.hook_at(addr) {
            Some((NodeKind::Hook, addr, length, false))
        } else {
            Some((NodeKind::Block, addr, size.try_into().ok()?, thumb))
        }
    }

    fn first_snippet(&mut self, py: Python<'_>, block: WalkBlock) -> PyResult<Snip> {
        match self.first_spec(block) {
            Some(spec) => Ok(Snip::Spec(spec)),
            None => self.snippet_at(py, block.addr, None),
        }
    }

    fn snippet_at(
        &mut self,
        py: Python<'_>,
        addr: u64,
        is_syscall: Option<bool>,
    ) -> PyResult<Snip> {
        match self.any_node(py, addr, is_syscall)? {
            Some(node) => self.snippet_of_node(py, node),
            None => Ok(Snip::Addr(addr)),
        }
    }

    fn call_snippet(
        &self,
        py: Python<'_>,
        addr: u64,
        size: Option<i64>,
        thumb: bool,
        mode: u8,
    ) -> PyResult<Option<NodeSpec>> {
        self.snippet
            .call1(py, (addr, size, thumb, mode))?
            .extract::<Option<NodeSpec>>(py)
    }

    /// `call_snippet` in a mode that raises instead of returning None.
    fn snip(
        &self,
        py: Python<'_>,
        addr: u64,
        size: Option<i64>,
        thumb: bool,
        mode: u8,
    ) -> PyResult<NodeSpec> {
        self.call_snippet(py, addr, size, thumb, mode)?
            .ok_or_else(|| PyRuntimeError::new_err("snippet() returned None"))
    }

    /// The spec of a node argument; a bare address becomes `project.factory.snippet(addr)`.
    fn resolve(&self, py: Python<'_>, s: Snip) -> PyResult<NodeSpec> {
        match s {
            Snip::Spec(spec) => Ok(spec),
            Snip::Addr(a) => self.snip(py, a, None, false, SNIP_FM),
        }
    }

    // --- the new function manager ---------------------------------------------------------------

    /// Publish edits before handing the builder back to Python, even
    /// if a callback or an invalid address interrupted the walk.
    fn finish_batch(&mut self, py: Python<'_>) -> PyResult<()> {
        if let Some(mut batch) = self.batch.take() {
            let flushed = batch.flush(py, &mut self.store);
            self.store.callgraph.finish();
            flushed?;
        }
        Ok(())
    }

    fn has_func(&self, addr: u64) -> bool {
        self.store.slots.lookup(addr).is_some()
    }

    /// Creates the function as `Function(function_manager, addr)` would.
    fn create_func(&mut self, py: Python<'_>, addr: u64) -> PyResult<usize> {
        let special = self.hook_at(addr).is_some() || self.is_syscall_addr(py, addr)?;
        let (is_syscall, is_simprocedure, returning, name) = if special {
            let (a, b, c, d): (bool, bool, Option<bool>, String) =
                self.new_function.call1(py, (addr,))?.extract(py)?;
            (a, b, c, Some(d))
        } else {
            (false, false, None, None)
        };
        let rec = BuildRecord {
            addr,
            graph: None,
            edits: graph_batch::EditList::default(),
            submitted: false,
            is_plt: None,
            is_syscall,
            is_simprocedure,
            returning,
        };
        let i = self.store.append(rec);
        self.record_call(CallEdit::Node(addr));
        if let Some(name) = name {
            self.names.insert(addr, name);
        }
        Ok(i)
    }

    /// `FunctionManager.function(addr, create=True, syscall=syscall)`.
    /// The builder only appends records. Carry the insertion
    /// position through registration and the first graph edit, before
    /// the manager can take the records.
    fn function_create(&mut self, py: Python<'_>, addr: u64, syscall: bool) -> PyResult<usize> {
        if let Some(i) = self.store.slots.lookup(addr) {
            return Ok(i);
        }
        let i = self.create_func(py, addr)?;
        if syscall {
            self.store.funcs[i].is_syscall = true;
        }
        Ok(i)
    }

    fn returning(&self, addr: u64) -> PyResult<Option<bool>> {
        Ok(self.store.rec(addr)?.returning)
    }

    /// `FunctionManager.add_node`
    fn add_node(
        &mut self,
        py: Python<'_>,
        func: u64,
        node: Snip,
        syscall: Option<bool>,
    ) -> PyResult<usize> {
        let spec = self.resolve(py, node)?;
        let row = self.function_create(py, func, false)?;
        if let Some(s) = syscall {
            self.store.funcs[row].is_syscall = s;
        }
        self.edit_at(py, func, row, Edit::Node(spec))?;
        Ok(row)
    }

    /// `FunctionManager.add_return_from`
    fn add_return_from(&mut self, py: Python<'_>, func: u64, node: Snip) -> PyResult<()> {
        let spec = self.resolve(py, node)?;
        self.edit(py, func, Edit::Return(spec))
    }

    /// `FunctionManager.add_call_to`
    #[expect(clippy::too_many_arguments)]
    fn add_call_to(
        &mut self,
        py: Python<'_>,
        func: u64,
        from: NodeSpec,
        to_addr: u64,
        callee: u64,
        retn: Option<NodeSpec>,
        syscall: bool,
        stmt_idx: Option<i64>,
        ins_addr: Option<u64>,
        return_to_outside: bool,
    ) -> PyResult<()> {
        // The BFS just read the callee's returning flag. Only a call
        // into the middle of a function can require another function.
        if callee != to_addr {
            self.function_create(py, to_addr, syscall)?;
        }
        self.edit(
            py,
            func,
            Edit::Call {
                from,
                target: to_addr,
                ret: retn,
                syscall,
                stmt: stmt_idx,
                ins: ins_addr,
                outside: return_to_outside,
            },
        )?;
        self.record_call(CallEdit::Edge(func, to_addr, CG_CALL));
        Ok(())
    }

    /// `FunctionManager.add_fakeret_to`
    #[expect(clippy::too_many_arguments)]
    fn add_fakeret_to(
        &mut self,
        py: Python<'_>,
        func: u64,
        from: Snip,
        to: Snip,
        confirmed: Option<bool>,
        to_outside: bool,
        to_function_addr: Option<u64>,
    ) -> PyResult<()> {
        let from = self.resolve(py, from)?;
        let to = self.resolve(py, to)?;
        self.edit(
            py,
            func,
            Edit::FakeRet {
                from,
                to,
                confirmed,
                outside: to_outside,
            },
        )?;
        if to_outside && let Some(t) = to_function_addr {
            self.record_call(CallEdit::Edge(func, t, CG_FAKERET));
        }
        Ok(())
    }

    /// Both endpoints of a traversal edge have CFG keys. The optional
    /// owner describes a cross-function transition, including tail calls.
    #[expect(clippy::too_many_arguments)]
    fn add_transition_to(
        &mut self,
        py: Python<'_>,
        func: u64,
        from: NodeSpec,
        to: NodeSpec,
        to_function_addr: Option<u64>,
        ins_addr: Option<u64>,
        stmt_idx: Option<i64>,
        is_exception: bool,
    ) -> PyResult<()> {
        self.edit(
            py,
            func,
            Edit::Transition {
                from,
                to,
                outside: to_function_addr.is_some(),
                ins: ins_addr,
                stmt: stmt_idx,
                exception: is_exception,
            },
        )?;
        if let Some(t) = to_function_addr {
            self.record_call(CallEdit::Edge(
                func,
                t,
                if is_exception {
                    CG_EXCEPTION
                } else {
                    CG_TRANSITION
                },
            ));
        }
        Ok(())
    }

    /// Publish the owner together with the known metadata. A change
    /// of return status must also invalidate existing worker targets,
    /// even when the address still owns itself.
    fn register_head(&mut self, py: Python<'_>, addr: u64, row: usize) -> PyResult<bool> {
        debug_assert_eq!(self.store.slots.lookup(addr), Some(row));
        let (is_plt, info, returning) = {
            let known = self.known.borrow(py);
            let Some(k) = known.lookup(addr) else {
                self.b2f.insert(addr, addr);
                return Ok(false);
            };
            // _clear_function_x87_info: the rebuilt function gets its flag from its nodes, and stored scan
            // results do not describe it any more
            let info = if let Some(b) = k.only_base_pointer() {
                CopiedInfo::BasePointer(b)
            } else {
                CopiedInfo::Other(
                    k.info()
                        .iter()
                        .filter(|(key, _)| {
                            key.as_str() != X87_INFO_KEY && key.as_str() != "x87_ret_ftops"
                        })
                        .map(|(key, v)| {
                            let v = match v {
                                InfoValue::Other(o) => InfoValue::Other(o.clone_ref(py)),
                                other => other.clone(),
                            };
                            (key.clone(), v)
                        })
                        .collect(),
                )
            };
            (k.is_plt, info, k.returning == Some(true))
        };
        let rec = &mut self.store.funcs[row];
        rec.is_plt = Some(is_plt);
        if returning {
            rec.returning = Some(true);
        }
        self.info_events.push((addr, info));
        self.b2f.insert(addr, addr);
        Ok(returning)
    }

    /// Publication is the same for explicitly supplied heads and
    /// worker-built heads inserted after a successful vacancy check.
    fn publish_predetermined(&mut self, py: Python<'_>, addr: u64, row: usize) -> PyResult<()> {
        self.register_head(py, addr, row)?;
        if self.store.funcs[row].returning != Some(true) {
            self.updated_nonreturning.push(addr);
        }
        Ok(())
    }

    fn known_contains(&self, py: Python<'_>, addr: u64) -> bool {
        self.known.borrow(py).contains(addr)
    }

    /// The call and fake-return handlers agree on who owns a fallthrough.
    /// A known entry point needs normal registration and metadata copying.
    fn fallthrough_owner(&mut self, py: Python<'_>, addr: u64, caller: u64) -> PyResult<u64> {
        match self
            .b2f
            .claim(addr, caller, || self.known.borrow(py).contains(addr))
        {
            Claim::Owned(owner) => Ok(owner),
            Claim::New => Ok(caller),
            Claim::External => self.addr_to_funcaddr_impl(py, addr),
        }
    }

    /// `CFGBase._addr_to_funcaddr`
    fn addr_to_funcaddr_impl(&mut self, py: Python<'_>, addr: u64) -> PyResult<u64> {
        if let Some(f) = self.b2f.get(&addr) {
            return Ok(f);
        }
        let is_syscall = self.is_syscall_addr(py, addr)?;
        let node = self.snippet_at(py, addr, Some(is_syscall))?;
        self.register_owner(py, addr, node, is_syscall)
    }

    fn register_owner(
        &mut self,
        py: Python<'_>,
        addr: u64,
        node: Snip,
        is_syscall: bool,
    ) -> PyResult<u64> {
        let row = self.add_node(py, addr, node, Some(is_syscall))?;
        let returning = self.register_head(py, addr, row)?;
        if !returning {
            self.updated_nonreturning.push(addr);
        }
        Ok(addr)
    }

    /// A unique live block outside the syscall range is also the result
    /// of get_any_node(addr, is_syscall=False). Register it directly. The
    /// registration itself already makes a new entry local.
    fn walked_owner(
        &mut self,
        py: Python<'_>,
        block: WalkBlock,
        ensure_local: bool,
    ) -> PyResult<u64> {
        let addr = block.addr;
        if let Some(owner) = self.b2f.get(&addr) {
            if ensure_local {
                self.ensure_local(py, block, owner)?;
            }
            return Ok(owner);
        }
        self.register_unowned(py, block, ensure_local)
    }

    fn register_unowned(
        &mut self,
        py: Python<'_>,
        block: WalkBlock,
        ensure_local: bool,
    ) -> PyResult<u64> {
        let addr = block.addr;
        debug_assert!(!self.b2f.contains_key(&addr));
        if self.batch.is_some()
            && self.syscall_from.is_none_or(|from| addr < from)
            && let Some(spec) = self.first_spec(block)
        {
            return self.register_owner(py, addr, Snip::Spec(spec), false);
        }
        let owner = self.addr_to_funcaddr_impl(py, addr)?;
        if ensure_local {
            self.ensure_local(py, block, owner)?;
        }
        Ok(owner)
    }

    fn ensure_local(&mut self, py: Python<'_>, block: WalkBlock, owner: u64) -> PyResult<()> {
        if self.batch.is_some()
            && let Some(spec) = self.first_spec(block)
        {
            // This check depends only on the preceding edits to this owner.
            self.edit(py, owner, Edit::EnsureLocal(spec))?;
        } else if !self.is_local(py, owner, block.addr)? {
            let node = self.first_snippet(py, block)?;
            self.add_node(py, owner, node, None)?;
        }
        Ok(())
    }

    fn name_of(&self, addr: u64) -> Option<&str> {
        self.names.get(&addr).map(String::as_str)
    }

    // --- the traversal ------------------------------------------------------------------------

    /// `CFGBase._graph_bfs_custom` from one start node.
    fn bfs(
        &mut self,
        py: Python<'_>,
        start: u64,
        has_return: &ScanAddresses,
        queue: &mut VecDeque<Visit>,
        edges: &mut SmallVec<[OutEdge; 2]>,
        rows: Option<&WalkRows<Jk>>,
    ) -> PyResult<()> {
        self.traversed.enqueue(start, None, queue);
        self.drain_bfs(py, has_return, queue, edges, rows, None)
    }
    fn drain_bfs(
        &mut self,
        py: Python<'_>,
        has_return: &ScanAddresses,
        queue: &mut VecDeque<Visit>,
        edges: &mut SmallVec<[OutEdge; 2]>,
        rows: Option<&WalkRows<Jk>>,
        mut plans: Option<&mut closed::Plans>,
    ) -> PyResult<()> {
        while let Some(Visit { id, local }) = queue.pop_front() {
            // With no earlier siblings on the FIFO, this start can
            // consume its local walk before the next ordered decision.
            if local.is_none()
                && queue.is_empty()
                && let Some(rows) = rows
                && let Some(plan) = plans.as_deref_mut().and_then(|p| p.take(id))
                && self.commit_walk(py, rows, plan, id, queue)?
            {
                continue;
            }
            self.traversed.count += 1;
            let source = if let Some(source) = rows.and_then(|plan| plan.collect(id, edges)) {
                source
            } else {
                edges.clear();
                let source = self.graph.bind(py).get().with_store(|s| {
                    s.walk_block(id, |dst, block, rec, jk| {
                        edges.push(OutEdge {
                            dst,
                            block,
                            rec,
                            jk: Jk::of(jk),
                        })
                    })
                })?;
                edges.reverse();
                source
            };
            let addr = source.addr;
            // The first incoming local transition or confirmed fake return
            // already claimed this address and registered the target. Owners
            // do not change during BFS, and edits for each owner are ordered.
            // Recheck the key as callbacks may have replaced the node.
            let owner = if let Some((target, owner)) = local
                && addr == target
            {
                debug_assert_eq!(self.b2f.get(&addr), Some(owner));
                owner
            } else {
                self.walked_owner(py, source, true)?
            };
            if has_return.contains(&addr) {
                let node = self.first_snippet(py, source)?;
                self.add_return_from(py, owner, node)?;
            }
            let mut confirmed_fallthrough = false;
            for e in edges.iter() {
                let local = confirmed_fallthrough || self.handle(py, source, owner, e, edges)?;
                confirmed_fallthrough = local && e.jk == Jk::Call;
                if !matches!(e.jk, Jk::Call | Jk::Ret | Jk::Sys) {
                    self.traversed
                        .enqueue(e.dst, local.then_some((e.block.addr, owner)), queue);
                }
            }
        }
        Ok(())
    }

    /// Edge-specific part of `CFGBase._graph_traversal_handler`. A node's
    /// owner and local registration are common to all of its outgoing edges.
    /// A true result means the destination was registered as a local node.
    /// For a call, this refers to the immediately following fake return.
    fn handle(
        &mut self,
        py: Python<'_>,
        source: WalkBlock,
        src_func: u64,
        edge: &OutEdge,
        all_edges: &[OutEdge],
    ) -> PyResult<bool> {
        let src_key = source.key();
        let src_addr = src_key.0;
        let jk = edge.jk;
        if jk == Jk::Missing {
            return Err(PyKeyError::new_err("jumpkind"));
        }
        if jk == Jk::Ret {
            let node = self.first_snippet(py, source)?;
            self.add_return_from(py, src_func, node)?;
        }
        let dst_addr = edge.block.addr;
        let ins_addr = edge.rec.ins_addr_opt();
        let stmt_idx = edge.rec.stmt_idx_opt();

        match jk {
            Jk::Call | Jk::Sys => {
                let is_syscall = jk == Jk::Sys;
                let dst_func = self.walked_owner(py, edge.block, false)?;
                let dst_returning = self.returning(dst_func)?;
                // Both endpoints came from live graph records in walk_block.
                let src_snippet = self.snippet_of_key(py, src_key)?;
                let fakeret_dst = if all_edges.is_empty()
                    || (dst_returning == Some(false)
                        && self.name_of(dst_func) != Some("UnresolvableCallTarget"))
                {
                    None
                } else {
                    all_edges
                        .iter()
                        .find(|e| e.jk == Jk::FakeRet)
                        .map(|e| e.block)
                };
                let mut return_to_outside = false;
                let mut returning_snippet: Option<NodeSpec> = None;
                if dst_returning == Some(true)
                    && let Some(fakeret) = fakeret_dst
                {
                    let returning_target = (src_addr as i128 + src_key.1 as i128) as u64;
                    return_to_outside =
                        self.fallthrough_owner(py, returning_target, src_func)? != src_func;
                    returning_snippet = if fakeret.addr == returning_target {
                        let s = self.first_snippet(py, fakeret)?;
                        Some(self.resolve(py, s)?)
                    } else {
                        match self.any_node(py, returning_target, None)? {
                            None => self.call_snippet(
                                py,
                                returning_target,
                                None,
                                false,
                                SNIP_CFG_MAY_FAIL,
                            )?,
                            Some(node) => {
                                let s = self.snippet_of_node(py, node)?;
                                Some(self.resolve(py, s)?)
                            }
                        }
                    };
                }
                self.add_call_to(
                    py,
                    src_func,
                    src_snippet,
                    dst_addr,
                    dst_func,
                    returning_snippet,
                    is_syscall,
                    stmt_idx,
                    ins_addr,
                    return_to_outside,
                )?;
                // In this exact two-edge shape the next handler would
                // confirm the same local edge with the same two snippets.
                // Still enqueue the fallthrough at its usual BFS position.
                if !is_syscall
                    && !return_to_outside
                    && dst_addr == dst_func
                    && all_edges.len() == 2
                    && all_edges[1].jk == Jk::FakeRet
                    && let Some(ret) = returning_snippet
                    && ret.1 == src_addr.wrapping_add_signed(src_key.1)
                    && ret.1 == all_edges[1].block.addr
                    && self.first_spec(source) == Some(src_snippet)
                    && self.first_spec(all_edges[1].block) == Some(ret)
                {
                    return Ok(true);
                }
            }
            Jk::Boring | Jk::Exception => {
                let is_exception = jk == Jk::Exception;
                let src_node = self.snippet_of_key(py, src_key)?;
                let dst_node = self.snippet_of_key(py, edge.block.key())?;
                if self.skip_unmapped_addrs && !self.same_section(py, src_addr, dst_addr)? {
                    self.addr_to_funcaddr_impl(py, dst_addr)?;
                }
                // Claim a new local destination in the same lookup. An
                // outside edge must still precede creating its new callee.
                let known = || dst_addr != src_func && self.known.borrow(py).contains(dst_addr);
                let (b2f_dst, outside) = match self.b2f.claim(dst_addr, src_func, known) {
                    Claim::Owned(owner) => (Some(owner), owner != src_func || known()),
                    Claim::External => (None, true),
                    Claim::New => (None, false),
                };
                if b2f_dst == Some(dst_addr) {
                    // A normal tail call is already an outside transition
                    // below. Self-edges and exceptions also need the
                    // distinct transition endpoint and callgraph relation.
                    if dst_addr == src_func || is_exception {
                        self.add_transition_to(
                            py,
                            src_func,
                            src_node,
                            dst_node,
                            Some(dst_addr),
                            None,
                            None,
                            false,
                        )?;
                    }
                    self.tail_calls.push(dst_addr);
                }
                if outside {
                    let dst_function_addr = b2f_dst.unwrap_or(dst_addr);
                    self.add_transition_to(
                        py,
                        src_func,
                        src_node,
                        dst_node,
                        Some(dst_function_addr),
                        ins_addr,
                        stmt_idx,
                        is_exception,
                    )?;
                    if b2f_dst.is_none() {
                        self.addr_to_funcaddr_impl(py, dst_addr)?;
                    }
                } else {
                    self.add_transition_to(
                        py,
                        src_func,
                        src_node,
                        dst_node,
                        None,
                        ins_addr,
                        stmt_idx,
                        is_exception,
                    )?;
                    return Ok(dst_node.1 == dst_addr);
                }
            }
            Jk::FakeRet => {
                let src_node = self.first_snippet(py, source)?;
                let dst_node = self.first_snippet(py, edge.block)?;
                let target_func = self.fallthrough_owner(py, dst_addr, src_func)?;
                let mut called = None;
                let mut called_returning = None;
                for e in all_edges {
                    if e.jk == Jk::Call && self.b2f.contains_key(&e.block.addr) {
                        let row = self.function_create(py, e.block.addr, false)?;
                        called_returning = self.store.funcs[row].returning;
                        called = Some(e.block.addr);
                        break;
                    }
                }
                if called_returning == Some(false) {
                    return Ok(false);
                }
                let to_outside = target_func != src_func;
                let confirmed = called.is_none() || called_returning == Some(true);
                self.add_fakeret_to(
                    py,
                    src_func,
                    src_node,
                    dst_node,
                    Some(confirmed),
                    to_outside,
                    called,
                )?;
                return Ok(confirmed
                    && !to_outside
                    && matches!(dst_node, Snip::Spec(spec) if spec.1 == dst_addr));
            }
            _ => {}
        }
        Ok(false)
    }
}

#[pymethods]
impl FunctionsBuilder {
    #[new]
    #[pyo3(signature = (graph, known, hooks, syscall_from, is_syscall_addr, new_function, snippet, snapshot,
                        same_section, is_arm, skip_unmapped_addrs))]
    #[expect(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        graph: Py<CfgGraph>,
        known: Py<RecoveryFunctions>,
        hooks: FxHashMap<u64, u32>,
        syscall_from: Option<u64>,
        is_syscall_addr: Py<PyAny>,
        new_function: Py<PyAny>,
        snippet: Py<PyAny>,
        snapshot: Option<Py<LoaderSnapshot>>,
        same_section: Py<PyAny>,
        is_arm: bool,
        skip_unmapped_addrs: bool,
    ) -> PyResult<Self> {
        let capacity = known.borrow(py).funcs.len();
        let mut store = BuildStore {
            funcs: Vec::with_capacity(capacity),
            callgraph: Default::default(),
            slots: known.borrow(py).builder_slots(),
        };
        store.callgraph.reserve(capacity);
        Ok(FunctionsBuilder {
            graph,
            known,
            store,
            published: Vec::new(),
            staged: None,
            batch: None,
            info_events: Vec::with_capacity(capacity),
            names: FxHashMap::default(),
            b2f: Owners::default(),
            traversed: Visits::default(),
            updated_nonreturning: Vec::new(),
            first_hook: hooks.keys().copied().min().unwrap_or(u64::MAX),
            hooks,
            syscall_from,
            syscall_cache: FxHashMap::default(),
            is_syscall_addr,
            new_function,
            snippet,
            snapshot,
            same_section,
            is_arm,
            skip_unmapped_addrs,
            tail_calls: Vec::new(),
            irrational_starts: None,
            pending: Vec::new(),
            remaining: None,
            info_last: FxHashMap::default(),
        })
    }

    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        visit.call(&self.graph)?;
        visit.call(&self.known)?;
        for f in &self.published {
            visit.call(f)?;
        }
        visit.call(&self.is_syscall_addr)?;
        visit.call(&self.new_function)?;
        visit.call(&self.snippet)?;
        visit.call(&self.same_section)?;
        if let Some(s) = &self.snapshot {
            visit.call(s)?;
        }
        for (_, info) in &self.info_events {
            let CopiedInfo::Other(info) = info else {
                continue;
            };
            for (_, v) in info {
                if let InfoValue::Other(o) = v {
                    visit.call(o)?;
                }
            }
        }
        Ok(())
    }

    // --- blockaddr_to_funcaddr as a mapping, for the Python helpers -------------------------------

    fn __contains__(&self, addr: u64) -> bool {
        self.b2f.contains_key(&addr)
    }

    fn __getitem__(&self, addr: u64) -> PyResult<u64> {
        self.b2f.get(&addr).ok_or_else(|| PyKeyError::new_err(addr))
    }

    fn __setitem__(&mut self, addr: u64, func: u64) {
        self.b2f.insert(addr, func);
    }

    fn __delitem__(&mut self, addr: u64) -> PyResult<()> {
        self.b2f
            .remove(&addr)
            .map(|_| ())
            .ok_or_else(|| PyKeyError::new_err(addr))
    }

    fn __len__(&self) -> usize {
        self.b2f.len()
    }

    #[pyo3(signature = (addr, default=None))]
    fn get(&self, addr: u64, default: Option<u64>) -> Option<u64> {
        self.b2f.get(&addr).or(default)
    }

    // --- make_functions steps ----------------------------------------------------------------------

    /// `CFGBase._addr_to_funcaddr(addr, blockaddr_to_funcaddr, known_functions)`
    fn addr_to_funcaddr(&mut self, py: Python<'_>, addr: u64) -> PyResult<u64> {
        self.addr_to_funcaddr_impl(py, addr)
    }

    /// The loop over `predetermined_function_addrs` in `make_functions`, for one address.
    fn add_predetermined(&mut self, py: Python<'_>, addr: u64) -> PyResult<()> {
        let row = self.function_create(py, addr, false)?;
        self.publish_predetermined(py, addr, row)
    }

    /// The loop over `predetermined_function_addrs` in `make_functions`.
    fn add_predetermined_all(&mut self, py: Python<'_>, addrs: Vec<u64>) -> PyResult<()> {
        for addr in addrs {
            self.add_predetermined(py, addr)?;
        }
        Ok(())
    }

    /// `(addr, size, SimProcedure name)` of the call destination nodes, in node order.
    fn call_destination_keys(&self, py: Python<'_>) -> PyResult<Vec<Entry>> {
        self.function_entries(py, None)
    }

    /// The thunk loop of `make_functions` over the function nodes with the given keys. A function node is a thunk
    /// as `CFGBase._is_likely_function_thunk` decides. The jump target of each thunk is mapped to its known
    /// function when it is not mapped yet. Returns `(addr, size, SimProcedure name)` of the targets that were mapped.
    fn map_thunk_targets(&mut self, py: Python<'_>, keys: Vec<Key>) -> PyResult<Vec<Entry>> {
        let mut out = Vec::new();
        // (dst, dst address, whether the edge is a FakeRet edge, or None without a jumpkind)
        let mut edges: Vec<(u64, u64, Option<bool>)> = Vec::new();
        for key in keys {
            let id = self
                .find_node(py, key)?
                .ok_or_else(|| PyKeyError::new_err(format!("no CFG node {key:?}")))?;
            let (addr, size, _, instruction_count, _) =
                self.graph.bind(py).get().with_store(|s| s.node_brief(id))?;
            if instruction_count != 1 {
                continue;
            }
            edges.clear();
            self.graph.bind(py).get().with_store(|s| {
                for (dst, rec) in s.out_edges_rec(id)? {
                    let fakeret = rec
                        .jumpkind_code()
                        .map(|code| s.jumpkind_str(code) == Some("Ijk_FakeRet"));
                    edges.push((dst, s.node_key(dst)?.0, fakeret));
                }
                Ok(())
            })?;
            if edges.iter().any(|e| e.2.is_none()) {
                return Err(PyKeyError::new_err("jumpkind"));
            }
            let mut targets = edges.iter().filter(|e| e.2 == Some(false));
            let (Some(&(dst, dst_addr, _)), None) = (targets.next(), targets.next()) else {
                continue;
            };
            if size < 0 {
                return Err(PyTypeError::new_err("the size of the node is unknown"));
            }
            // a jump to the next instruction is not a thunk
            if addr as i128 + size as i128 == dst_addr as i128 {
                continue;
            }
            if !self.b2f.contains_key(&dst_addr) && self.known_contains(py, dst_addr) {
                self.addr_to_funcaddr_impl(py, dst_addr)?;
                out.push(self.graph.bind(py).get().with_store(|s| {
                    let (addr, size) = s.node_key(dst)?;
                    Ok((addr, size, s.node_simprocedure_name(dst)?))
                })?);
            }
        }
        Ok(out)
    }

    /// Collects the function addresses that `CFGBase._process_irrational_function_starts` walks in pairs.
    fn begin_irrational_starts(
        &mut self,
        py: Python<'_>,
        predetermined: &Bound<'_, PySet>,
    ) -> PyResult<()> {
        let known: Vec<u64> = self.known.borrow(py).addrs();
        let mut addrs = Vec::with_capacity(known.len());
        for addr in known {
            if !self.hooks.contains_key(&addr) && !self.is_syscall_addr(py, addr)? {
                addrs.push(addr);
            }
        }
        let mut addr_set = FxHashSet::default();
        for addr in predetermined.iter() {
            if let Ok(addr) = addr.extract::<u64>() {
                addr_set.insert(addr);
            }
        }
        self.irrational_starts = Some(IrrationalStarts {
            addrs,
            predetermined: addr_set,
        });
        Ok(())
    }

    /// The next pair of adjacent function addresses, at or after index `pos`, that passes the checks of
    /// `CFGBase._process_irrational_function_starts` before the first function is looked at as a `Function`:
    /// `(index, first address, second address)`. The second function is not predetermined, its node has
    /// predecessors over edges that are not FakeRet edges, all these edges are Ijk_Boring, and the first function
    /// has blocks and exactly one jumpout site. The checks read the current CFG. None, which also frees the
    /// addresses, when no pair is left.
    fn next_irrational_start(
        &mut self,
        py: Python<'_>,
        pos: usize,
    ) -> PyResult<Option<(usize, u64, u64)>> {
        let Some(starts) = &self.irrational_starts else {
            return Err(PyRuntimeError::new_err(
                "begin_irrational_starts() was not called",
            ));
        };
        let known = self.known.borrow(py);
        let found = self.graph.bind(py).get().with_store(|s| {
            for i in pos..starts.addrs.len().saturating_sub(1) {
                let (addr_0, addr_1) = (starts.addrs[i], starts.addrs[i + 1]);
                if starts.predetermined.contains(&addr_1) {
                    continue;
                }
                let Some(node_1) = s.first_node_at_addr(addr_1)? else {
                    continue;
                };
                let mut has_predecessor = false;
                let mut all_boring = true;
                for (_, rec) in s.in_edges_rec(node_1)? {
                    match rec.jumpkind_code().and_then(|code| s.jumpkind_str(code)) {
                        Some("Ijk_FakeRet") => {}
                        Some("Ijk_Boring") => has_predecessor = true,
                        _ => {
                            all_boring = false;
                            break;
                        }
                    }
                }
                if !has_predecessor || !all_boring {
                    continue;
                }
                let Some(func_0) = known.lookup(addr_0) else {
                    continue;
                };
                if func_0.graph.single_jump().is_some() {
                    return Ok(Some((i, addr_0, addr_1)));
                }
                let graph_0 = func_0.graph.borrow(py);
                if graph_0.local_count() == 0 || graph_0.sites(SiteKind::Jumpout).len() != 1 {
                    continue;
                }
                return Ok(Some((i, addr_0, addr_1)));
            }
            Ok(None)
        })?;
        drop(known);
        if found.is_none() {
            self.irrational_starts = None;
        }
        Ok(found)
    }

    /// Keep Python set order for function creation and its metadata events.
    fn register_predetermined(&mut self, py: Python<'_>, addrs: &Bound<'_, PySet>) -> PyResult<()> {
        // Use the traversal's ownership table for the initial heads too.
        // Otherwise the whole set is hashed, then migrated one key at a
        // time as soon as traversal begins.
        if addrs.len() >= 4096
            && let Some(snap) = &self.snapshot
        {
            let code = &snap.bind(py).get().inner.hot_code;
            let n = self.graph.bind(py).get().number_of_nodes()?;
            let keys = self
                .graph
                .bind(py)
                .get()
                .with_store(|s| Ok(s.start_masks(code)))?;
            self.b2f.prepare_with_keys(code, n, keys.as_deref());
        } else {
            self.b2f.reserve(addrs.len());
        }
        // Registration consults scan-time metadata and owners, never
        // the new call graph. Build its ordered node index on Rayon
        // while the Python thread continues registering function heads.
        if addrs.len() >= 16 * 1024 && crate::cfg::parallel::pool().is_some() {
            self.batch = Some(Batch::default());
        }
        let result = addrs
            .iter()
            .try_for_each(|item| self.add_predetermined(py, item.extract()?));
        self.finish_batch(py)?;
        result
    }

    /// `_graph_bfs_custom` from each start key in turn. `has_return` is `model._block_addrs_with_return`;
    /// `progress(i)` is called before each start when given.
    #[pyo3(signature = (starts, has_return, progress=None))]
    fn traverse(
        &mut self,
        py: Python<'_>,
        starts: &Bound<'_, PyAny>,
        has_return: &Bound<'_, PySet>,
        progress: Option<Py<PyAny>>,
    ) -> PyResult<()> {
        let starts = start_keys(starts, true)?;
        if starts.is_empty() {
            return Ok(());
        }
        let mut ret = ScanAddresses::default();
        if let Some(snap) = &self.snapshot {
            let code = &snap.bind(py).get().inner.hot_code;
            let size = code.end.saturating_sub(code.start);
            // Every visited block tests for a return. Up to 32 bytes per
            // site (8 MiB total), prefer a bitmap over a sparse lookup for
            // each of those tests. Other mappings stay sparse.
            if size > 0
                && size
                    <= (has_return.len() as u64)
                        .saturating_mul(256)
                        .min(64 * 1024 * 1024)
            {
                ret.enable_dense(code.start, code.end);
            }
        }
        for a in has_return.iter() {
            if let Ok(a) = a.extract::<u64>() {
                ret.insert(a);
            }
        }
        let n = self.graph.bind(py).get().number_of_nodes()?;
        let mut queue = VecDeque::new();
        let mut edges = SmallVec::new();
        if progress.is_none()
            && let Some(snap) = &self.snapshot
        {
            let code = &snap.bind(py).get().inner.hot_code;
            self.b2f.prepare(code, n);
        } else {
            self.b2f.reserve(n.saturating_sub(self.b2f.len()));
        }
        if progress.is_none() && n >= 16 * 1024 && crate::cfg::parallel::pool().is_some() {
            self.batch = Some(Batch::default());
        }
        let prepare =
            self.batch.is_some() && starts.len() >= 4096 && n >= 65536 && self.b2f.len() < n / 2;
        let rows = if prepare {
            self.graph
                .bind(py)
                .get()
                .with_store(|s| Ok(s.prepare_walk(Jk::of)))?
        } else {
            None
        };
        let result = if !self.is_arm
            && (!self.skip_unmapped_addrs || self.snapshot.is_some())
            && let Some(rows) = &rows
        {
            self.independent(py, &starts, &ret, rows, &mut queue, &mut edges)
        } else {
            starts.into_iter().enumerate().try_for_each(|(i, key)| {
                if let Some(p) = &progress {
                    p.call1(py, (i,))?;
                }
                let id = self
                    .find_node(py, key)?
                    .ok_or_else(|| PyKeyError::new_err(format!("no CFG node {key:?}")))?;
                self.bfs(py, id, &ret, &mut queue, &mut edges, rows.as_ref())
            })
        };
        if rows.is_some() {
            self.graph.bind(py).get().with_store(|s| {
                s.finish_walk();
                Ok(())
            })?;
        }
        self.traversed.cancel(queue);
        self.finish_batch(py)?;
        result
    }

    /// The secondary start nodes of `make_functions`, sorted by address: the first node of every known function
    /// whose address is not mapped yet, and every untraversed node that has a function address. Returns
    /// `(keys, ambiguous)`; `ambiguous` is True when two of them share an address, so that their order depends on
    /// Python's set order and the caller must compute it.
    fn secondary_starts(&self, py: Python<'_>) -> PyResult<(Vec<Key>, bool)> {
        let traversed = &self.traversed;
        // Only unmapped heads need a graph lookup. Preserve their
        // original address order, including when the scan index is sparse.
        let mut missing: Vec<_> = self
            .known
            .borrow(py)
            .head_keys()
            .iter()
            .copied()
            .filter(|a| !self.b2f.contains_key(a))
            .collect();
        missing.sort_unstable();
        let mut ids: Vec<(u64, i64, u64)> = self.graph.bind(py).get().with_store(|s| {
            let mut seen: FxHashSet<u64> = FxHashSet::default();
            let mut out = Vec::new();
            for a in missing {
                if let Some(id) = s.first_node_at_addr(a)? {
                    let (addr, size) = s.node_key(id)?;
                    if seen.insert(id) {
                        out.push((addr, size, id));
                    }
                }
            }
            for id in s.select_nodes(|id| !traversed.contains(id)) {
                if s.node_func(id)?.is_none() {
                    continue;
                }
                if seen.insert(id) {
                    let (addr, size) = s.node_key(id)?;
                    out.push((addr, size, id));
                }
            }
            Ok(out)
        })?;
        ids.sort_by_key(|&(a, s, _)| (a, s));
        let ambiguous = ids.windows(2).any(|w| w[0].0 == w[1].0);
        Ok((ids.into_iter().map(|(a, s, _)| (a, s)).collect(), ambiguous))
    }

    /// Include SimProcedure names so the starts retain Python node identity.
    fn function_node_keys(&self, py: Python<'_>, removed: FxHashSet<u64>) -> PyResult<Vec<Entry>> {
        self.function_entries(py, Some(removed))
    }

    #[pyo3(signature = (removed=None))]
    fn function_entries(
        &self,
        py: Python<'_>,
        removed: Option<FxHashSet<u64>>,
    ) -> PyResult<Vec<Entry>> {
        let graph = self.graph.bind(py).get();
        let Some(removed) = removed else {
            return graph.with_store(|s| {
                if let Some(entries) = s.select_entries(|_, call_dst| call_dst) {
                    return Ok(entries);
                }
                s.call_destinations()?
                    .into_iter()
                    .map(|id| s.node_view(id))
                    .collect()
            });
        };
        let known = self.known.borrow(py);
        let heads = known.head_addresses();
        let keep = |addr: u64| heads.contains(&addr) || removed.contains(&addr);
        graph.with_store(|s| {
            if let Some(entries) = s.select_entries(|addr, _| keep(addr)) {
                return Ok(entries);
            }
            Ok(s.node_views()?
                .into_iter()
                .filter_map(|(_, addr, size, name)| keep(addr).then_some((addr, size, name)))
                .collect())
        })
    }

    /// Pre-filter CFGBase._is_likely_function_thunk without materializing Python edges.
    /// A missing jumpkind is left for Python, which raises on an absent attribute.
    fn thunk_candidates(&self, py: Python<'_>, keys: &Bound<'_, PyAny>) -> PyResult<Vec<Key>> {
        let keys = start_keys(keys, false)?;
        self.graph.bind(py).get().with_store(|s| {
            Ok(s.filter_entries(
                keys,
                |&(a, size)| (a, Some(size)),
                |node| node.thunk_target() != Some(None),
            ))
        })
    }

    /// Discover the independent targets on Rayon, then register each
    /// function in Python set order so its ownership precedes the BFS.
    fn register_thunk_targets(
        &mut self,
        py: Python<'_>,
        heads: &Bound<'_, PyAny>,
        discovered: &Bound<'_, PySet>,
    ) -> PyResult<bool> {
        let keys = start_keys(heads, false)?;
        let graph = self.graph.bind(py).clone();
        let Some(targets) = graph.get().with_store(|s| Ok(s.thunk_targets(keys)))? else {
            return Ok(false);
        };
        for (addr, id) in targets {
            if !self.b2f.contains_key(&addr) && self.known_contains(py, addr) {
                self.addr_to_funcaddr_impl(py, addr)?;
                let (addr, size, name) = graph.get().node_view(id)?;
                FunctionEntry::new(addr, size, name).insert(discovered)?;
            }
        }
        Ok(true)
    }

    /// The insert-only path needs no Python object per entry. A real
    /// set is still used after removals and for custom thunk policies.
    #[pyo3(signature = (entries, removed=None))]
    fn update_entries(
        &self,
        py: Python<'_>,
        entries: &Bound<'_, PyAny>,
        removed: Option<FxHashSet<u64>>,
    ) -> PyResult<()> {
        let heads = self.function_entries(py, removed)?;
        if let Ok(native) = entries.cast::<FunctionStarts>() {
            let mut native = native.try_borrow_mut()?;
            for (addr, size, name) in heads {
                native.inserted.insert(FunctionEntry::new(addr, size, name));
            }
        } else {
            let set = entries.cast::<PySet>()?;
            for (addr, size, name) in heads {
                FunctionEntry::new(addr, size, name).insert(set)?;
            }
        }
        Ok(())
    }

    /// Addresses of the new functions that have no startpoint, in creation order.
    fn empty_functions(&self, py: Python<'_>) -> PyResult<Vec<u64>> {
        let mut out = Vec::new();
        for obj in &self.published {
            let f = obj.bind(py).try_borrow()?;
            if let Some(graph) = &f.graph
                && graph.read(py)?.get_startpoint().is_none()
            {
                out.push(f.addr);
            }
        }
        for rec in &self.store.funcs {
            let addr = rec.addr;
            if match &rec.graph {
                Some(g) => g.read(py)?.get_startpoint().is_none(),
                None => true,
            } {
                out.push(addr);
            }
        }
        Ok(out)
    }

    /// Keys of the traversed nodes.
    fn traversed_keys(&self, py: Python<'_>) -> PyResult<Vec<Key>> {
        self.graph.bind(py).get().with_store(|s| {
            let visited = &self.traversed;
            s.select_nodes(|id| visited.contains(id))
                .into_iter()
                .map(|id| s.node_key(id))
                .collect()
        })
    }

    fn updated_nonreturning(&self) -> Vec<u64> {
        self.updated_nonreturning.clone()
    }

    fn tail_calls(&self) -> Vec<u64> {
        self.tail_calls.clone()
    }

    /// Remove fake returns in CFG order. Then inspect the independent caller
    /// graphs on Rayon. Existing Python views use their regular marking method.
    fn prepare_nonreturning_calls(
        &self,
        py: Python<'_>,
        views: &Bound<'_, PyDict>,
    ) -> PyResult<Vec<u64>> {
        let known = self.known.borrow(py);
        let addrs = known.nonreturning_addrs();
        self.graph.bind(py).get().with_store(|s| {
            for &addr in &addrs {
                let Some(id) = s.first_node_at_addr(addr)? else {
                    continue;
                };
                for (src, call) in s.in_edges_rec(id)? {
                    if call.jumpkind_code().and_then(|jk| s.jumpkind_str(jk)) != Some("Ijk_Call") {
                        continue;
                    }
                    let outgoing = s.out_edges_rec(src)?;
                    let mut may_return = false;
                    for &(dst, ref edge) in &outgoing {
                        if edge.jumpkind_code().and_then(|jk| s.jumpkind_str(jk))
                            == Some("Ijk_Call")
                            && !known.is_nonreturning(s.node_key(dst)?.0)
                        {
                            may_return = true;
                            break;
                        }
                    }
                    if may_return {
                        continue;
                    }
                    for (dst, edge) in outgoing {
                        if edge.jumpkind_code().and_then(|jk| s.jumpkind_str(jk))
                            == Some("Ijk_FakeRet")
                        {
                            s.remove_edge(src, dst)?;
                        }
                    }
                }
            }
            Ok(())
        })?;
        let mut seen = FxHashSet::default();
        let mut fallback = Vec::new();
        let mut graphs = Vec::new();
        for &callee in &addrs {
            for caller in known.cg_predecessors(callee)? {
                if caller == callee || !seen.insert(caller) {
                    continue;
                }
                if views.contains(caller)? {
                    fallback.push(caller);
                } else {
                    graphs.push((caller, known.rec(caller)?.graph.try_borrow(py)?));
                }
            }
        }
        let callees = addrs.into_iter().collect();
        let updates = crate::cfg::parallel::filter_map_graphs(&graphs, |caller, g| {
            let sites = g.nonreturning_calls(&callees);
            (!sites.is_empty()).then_some((caller, sites))
        });
        drop(graphs);
        drop(known);
        let mut known = self.known.borrow_mut(py);
        for (addr, sites) in updates {
            let mut g = known.rec_mut(addr)?.graph.try_borrow_mut(py)?;
            for id in sites {
                g.add_site(id, SiteKind::Callout)?;
                g.add_endpoint(id, EndpointKind::Call)?;
            }
            // RecoveryFunction._attach marks a newly materialized view dirty.
        }
        Ok(fallback)
    }

    /// Pair adjacent ordinary function heads in address order. A protected
    /// head cannot be absorbed but can still absorb the following head.
    fn adjacent_candidates(
        &mut self,
        py: Python<'_>,
        predetermined: &Bound<'_, PySet>,
    ) -> PyResult<Vec<(u64, u64)>> {
        self.begin_irrational_starts(py, predetermined)?;
        let starts = self.irrational_starts.take().unwrap();
        let pairs = starts
            .addrs
            .windows(2)
            .filter(|pair| !starts.predetermined.contains(&pair[1]))
            .map(|pair| (pair[0], pair[1]))
            .collect();
        Ok(self.merge_candidates(py, pairs))
    }

    /// The scan-time graphs stay unchanged throughout the adjacent-function merge
    /// pass. Mutations of CFG nodes and the decision to merge stay in Python.
    fn merge_candidates(&self, py: Python<'_>, pairs: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
        let known = self.known.borrow(py);
        // Keep the two paths in input order. One-jump functions can
        // decide from the compact scan record. The other candidates
        // still require a full graph check, in parallel when profitable.
        let mut accepted = vec![false; pairs.len()];
        let mut graphs = Vec::new();
        for (i, &(first, second)) in pairs.iter().enumerate() {
            let Some(record) = known.lookup(first) else {
                return pairs;
            };
            if record.graph.simple_merge(second).is_some() {
                accepted[i] = true;
            } else if record.graph.may_jump_to_next(second) {
                graphs.push(((i, second), record.graph.borrow(py)));
            }
        }
        for i in crate::cfg::parallel::filter_map_graphs(&graphs, |(i, second), g| {
            g.jumps_to_next_function(second).then_some(i)
        }) {
            accepted[i] = true;
        }
        pairs
            .into_iter()
            .zip(accepted)
            .filter_map(|(pair, keep)| keep.then_some(pair))
            .collect()
    }

    /// Batch the immutable factory-block checks, including IR statements.
    /// Nothing here depends on the live CFG, which can change between pairs.
    fn merge_plans(
        &self,
        py: Python<'_>,
        scanner: &crate::cfg::block::BlockScanner,
        pairs: Vec<(u64, u64)>,
    ) -> MergePlans {
        let mut plans = MergePlans::default();
        if pairs.len() < 256 {
            return plans;
        }
        let known = self.known.borrow(py);
        let mut requests = Vec::with_capacity(pairs.len());
        let mut heads = Vec::with_capacity(pairs.len());
        for (first, second) in pairs {
            if let Some(record) = known.lookup(first)
                && let Some((addr, size, join)) = record.graph.simple_merge(second).or_else(|| {
                    record
                        .graph
                        .may_jump_to_next(second)
                        .then(|| record.graph.borrow(py).merge_jumpout(second))
                        .flatten()
                })
            {
                // The Python path also checks for a jump over a loop body.
                let end = addr.saturating_add(u64::from(size));
                if end < second
                    && known
                        .lookup(second)
                        .is_some_and(|r| r.graph.is_local(py, end))
                {
                    continue;
                }
                // The factory also rejects a nonempty block of 90 or
                // CC bytes. Every possible shorter prefix is padding as
                // well. Test the live mapping before requesting full IR.
                if scanner.has_worker_lifters()
                    && (1..=32).contains(&size)
                    && scanner.is_x86_padding(py, addr, size) == Some(true)
                    && (0..size).all(|i| self.hook_at(addr.wrapping_add(u64::from(i))).is_none())
                {
                    plans.insert(first, None);
                    continue;
                }
                requests.push((addr, size));
                heads.push((first, join));
            }
        }
        let hooks = &self.hooks;
        let Some(verdicts) = scanner.post_lifts(py, &requests, true, |s| {
            if s.instruction_addresses
                .iter()
                .skip(1)
                .any(|a| hooks.contains_key(a))
            {
                return None;
            }
            let ok = !s.is_noop_block
                && !s.only_imarks
                && matches!(
                    crate::vexlift::jumpkind_name(s.jumpkind),
                    "Ijk_Boring" | "Ijk_InvalICache"
                );
            Some((s.size, ok))
        }) else {
            return plans;
        };
        for (((first, join), (addr, size)), verdict) in
            heads.into_iter().zip(requests).zip(verdicts)
        {
            if let Some((lifted_size, ok)) = verdict
                && lifted_size == size
            {
                if !ok {
                    plans.insert(first, None);
                } else if let Some(padding) = scanner.jumpout_padding(py, addr, size) {
                    plans.insert(first, (!padding).then_some((addr, size, join)));
                }
            }
        }
        plans
    }

    /// Keep the second function's block order and look up the owner at
    /// the time of the merge, just like the Python block-to-function loop.
    fn merge_blocks(
        &mut self,
        py: Python<'_>,
        first: u64,
        second: u64,
        joined: bool,
    ) -> PyResult<()> {
        let blocks = {
            let known = self.known.borrow(py);
            let graph = &known.rec(second)?.graph;
            graph
                .short_locals()
                .as_ref()
                .and_then(|p| p.complete())
                .map_or_else(|| graph.borrow(py).local_addrs(), <[u64]>::to_vec)
        };
        for addr in blocks {
            if !joined || addr != second {
                let owner = self.addr_to_funcaddr_impl(py, first)?;
                self.b2f.insert(addr, owner);
            }
        }
        Ok(())
    }

    /// Predecessors can change after a preceding merge. Read them from the
    /// live CFG at the point the pair is visited, before constructing Python
    /// nodes, transition graphs and VEX statements for the remaining checks.
    fn merge_predecessors(&self, py: Python<'_>, first: u64, second: u64) -> PyResult<usize> {
        let known = self.known.borrow(py);
        let left = &known.rec(first)?.graph;
        let right = &known.rec(second)?.graph;
        self.graph.bind(py).get().with_store(|s| {
            let Some(id) = s.first_node_at_addr(second)? else {
                return Ok(0);
            };
            let mut count = 0;
            for (pred, edge) in s.in_edges_rec(id)? {
                match edge.jumpkind_code().and_then(|jk| s.jumpkind_str(jk)) {
                    Some("Ijk_FakeRet") => continue,
                    Some("Ijk_Boring") => {}
                    _ => return Ok(0),
                }
                let (addr, _) = s.node_key(pred)?;
                if !left.is_local(py, addr) && !right.is_local(py, addr) {
                    return Ok(0);
                }
                count += 1;
            }
            Ok(count)
        })
    }

    /// The new functions in creation order:
    /// `[(addr, graph, is_syscall, is_simprocedure, is_plt or None, returning)]`, and the `info` copies in the
    /// order they were made: `[(addr, info dict)]`.
    #[expect(clippy::type_complexity)]
    fn functions<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<(
        Vec<(
            u64,
            Py<FunctionGraph>,
            bool,
            bool,
            Option<bool>,
            Option<bool>,
        )>,
        Vec<(u64, Bound<'py, PyDict>)>,
    )> {
        let mut funcs = Vec::with_capacity(self.store.funcs.len());
        for r in &mut self.store.funcs {
            let addr = r.addr;
            funcs.push((
                addr,
                r.graph_mut(addr).publish(py)?,
                r.is_syscall,
                r.is_simprocedure,
                r.is_plt,
                r.returning,
            ));
        }
        Ok((funcs, self.info_copies(py, false)?))
    }

    /// Build the real Python objects without a round trip through two lists
    /// of graph and metadata tuples. Only initialize the Rust-owned fields.
    /// Leave labels, hooks and syscall handling to Function._init_derived.
    #[pyo3(signature = (cls, manager, labels=None))]
    fn new_functions<'py>(
        &mut self,
        cls: &Bound<'py, PyType>,
        manager: &Bound<'py, PyAny>,
        labels: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Vec<Bound<'py, PyAny>>> {
        self.export_functions(cls, manager, labels, Export::Shared)
    }

    /// Final export for CFGBase. Keep the graphs native until first
    /// access and retain the owners for the return and empty-function
    /// passes. The builder can no longer accept another export.
    #[pyo3(signature = (cls, manager, labels=None))]
    fn _take_functions<'py>(
        &mut self,
        cls: &Bound<'py, PyType>,
        manager: &Bound<'py, PyAny>,
        labels: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Vec<Bound<'py, PyAny>>> {
        self.export_functions(cls, manager, labels, Export::Take)
    }

    /// As _take_functions, but with private FunctionCore records for the
    /// unlabelled ordinary functions of an active construction batch.
    fn _stage_functions<'py>(
        &mut self,
        cls: &Bound<'py, PyType>,
        manager: &Bound<'py, PyAny>,
        labels: Bound<'py, PyAny>,
    ) -> PyResult<Vec<Bound<'py, PyAny>>> {
        self.export_functions(cls, manager, Some(labels), Export::Stage)
    }

    /// Return just the functions that require Python initialization.
    /// Consume the remaining private rows together at registration.
    fn _defer_functions<'py>(
        &mut self,
        cls: &Bound<'py, PyType>,
        manager: &Bound<'py, PyAny>,
        labels: Bound<'py, PyAny>,
    ) -> PyResult<(Vec<Bound<'py, PyAny>>, usize)> {
        let count = self.store.funcs.len();
        Ok((
            self.export_functions(cls, manager, Some(labels), Export::Deferred)?,
            count,
        ))
    }

    /// A custom initializer may replace the indexes or populate the
    /// function manager. In that case publish the full, ordered list.
    fn _materialize_staged<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Vec<Bound<'py, FunctionCore>>> {
        self.complete_batch(py, None, |_, _| Ok(()))?;
        Ok(self.published.iter().map(|f| f.bind(py).clone()).collect())
    }

    #[pyo3(signature = (skip_empty=false))]
    fn info_copies<'py>(
        &self,
        py: Python<'py>,
        skip_empty: bool,
    ) -> PyResult<Vec<(u64, Bound<'py, PyDict>)>> {
        let mut infos = Vec::new();
        let mut populated = FxHashSet::default();
        for (addr, info) in &self.info_events {
            // Replaying an empty dict is a no-op unless it clears an earlier
            // copy. In particular, x87-only functions have nothing to replay.
            if skip_empty {
                if info.is_empty() {
                    if !populated.remove(addr) {
                        continue;
                    }
                } else {
                    populated.insert(*addr);
                }
            }
            infos.push((*addr, info.dict(py)?));
        }
        Ok(infos)
    }

    /// Index every copy in event order, keeping only the last value per
    /// function. A lone bp_as_gpr flag cannot contribute any is_* keys.
    fn index_info_copies<'py>(
        &self,
        py: Python<'py>,
        index: &mut FunctionIndex,
    ) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for &(addr, ref info) in &self.info_events {
            if let CopiedInfo::BasePointer(b) = info {
                out.set_item(addr, *b)?;
            } else if info.is_empty() {
                if !out.is_empty() && out.contains(addr)? {
                    out.del_item(addr)?;
                }
            } else {
                let d = info.dict(py)?;
                index.index_info(addr, &d)?;
                out.set_item(addr, d)?;
            }
        }
        Ok(out)
    }

    /// Index metadata in copy order, then gather x87 observations while
    /// assigning the final owners. For a fresh manager the caller needs just
    /// one lookup per record. Keep the common immutable combination as a
    /// default and materialize only the exceptions and actual dictionaries.
    fn _final_metadata<'py>(
        &self,
        py: Python<'py>,
        index: &mut FunctionIndex,
        tracks_x87: bool,
        shared: &Bound<'py, PyDict>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyDict>)> {
        let records = &self.store.funcs;
        let position = |a| self.store.slots.lookup(a);
        // The common frame flags are already native. Only user metadata
        // needs a Python dict. As with index_info_copies, index every
        // non-empty dict in event order, even if a later event clears it.
        let mut fields = vec![(None, None); records.len()];
        let mut first = vec![usize::MAX; records.len()];
        let mut custom = FxHashMap::default();
        for (order, (addr, info)) in self.info_events.iter().enumerate() {
            let mut dict = None;
            let bp = match info {
                CopiedInfo::BasePointer(b) => Some(*b),
                _ if info.is_empty() => None,
                _ => {
                    let d = info.dict(py)?;
                    index.index_info(*addr, &d)?;
                    dict = Some(d);
                    None
                }
            };
            let Some(i) = position(*addr) else {
                continue;
            };
            fields[i].0 = bp;
            // A replacement keeps the original position, deletion
            // followed by reinsertion gets a new position.
            if info.is_empty() {
                first[i] = usize::MAX;
            } else {
                first[i] = first[i].min(order);
            }
            if let Some(d) = dict {
                custom.insert(i, d);
            } else if !custom.is_empty() {
                custom.remove(&i);
            }
        }
        let mut custom: Vec<_> = custom.into_iter().collect();
        custom.sort_unstable_by_key(|(i, _)| first[*i]);
        drop(first);
        // This consumer needs a flag per row, not the order in which
        // owners were encountered. A worker can reduce each run directly
        // into a shared byte (absent < false < true) without staging a
        // row number and flag for every run of blocks. The pool joins
        // before any flags are read back.
        use std::sync::atomic::{AtomicU8, Ordering};
        let flags: Vec<_> = (0..if tracks_x87 { records.len() } else { 0 })
            .map(|_| AtomicU8::new(0))
            .collect();
        self.graph.bind(py).get().with_store(|s| {
            s.update_owners(
                |addr| self.b2f.get(&addr),
                tracks_x87,
                |addr, flag| {
                    if let Some(i) = position(addr) {
                        let value = 1 + u8::from(flag);
                        if flags[i].load(Ordering::Relaxed) < value {
                            flags[i].fetch_max(value, Ordering::Relaxed);
                        }
                    }
                },
                |()| {},
            )
        })?;
        for (pair, flag) in fields.iter_mut().zip(flags) {
            pair.1 = match flag.into_inner() {
                0 => None,
                v => Some(v == 2),
            };
        }
        // Missing and false are distinct for both flags.
        let rank = |v: Option<bool>| v.map_or(0, |b| usize::from(b) + 1);
        let key = |(bp, x87)| 3 * rank(bp) + rank(x87);
        let mut counts = [0usize; 9];
        for &pair in &fields {
            counts[key(pair)] += 1;
        }
        let common = (0..9).max_by_key(|&i| counts[i]).unwrap();
        let values = [None, Some(false), Some(true)];
        let mut table = Vec::with_capacity(9);
        for bp in values {
            for x87 in values {
                if bp.is_none() && x87.is_none() {
                    table.push(py.None().into_bound(py));
                } else {
                    table.push(
                        shared.get_item((bp, x87))?.ok_or_else(|| {
                            PyKeyError::new_err("missing shared function metadata")
                        })?,
                    );
                }
            }
        }
        let overrides = PyDict::new(py);
        for (record, &pair) in records.iter().zip(&fields) {
            let addr = record.addr;
            let k = key(pair);
            if k != common {
                overrides.set_item(addr, &table[k])?;
            }
        }
        // Merge only after indexing, as in the per-function Python loop.
        for (i, d) in custom {
            let addr = records[i].addr;
            if let Some(flag) = fields[i].1 {
                d.set_item(X87_INFO_KEY, flag)?;
            }
            overrides.set_item(addr, d)?;
        }
        Ok((table[common].clone(), overrides))
    }

    /// Up to `count` of the `info` copies, in the order they were made and beginning with copy `start`:
    /// `[(addr, info dict)]`.
    fn function_infos<'py>(
        &self,
        py: Python<'py>,
        start: usize,
        count: usize,
    ) -> PyResult<Vec<(u64, Bound<'py, PyDict>)>> {
        let end = self.info_events.len().min(start.saturating_add(count));
        let events = self.info_events.get(start..end).unwrap_or(&[]);
        let mut infos = Vec::with_capacity(events.len());
        for (addr, info) in events {
            infos.push((*addr, info.dict(py)?));
        }
        Ok(infos)
    }

    /// Moves the next `count` new functions out of the builder, in creation order:
    /// `[(addr, graph, is_syscall, is_simprocedure, is_plt or None, returning, last info copy or None)]`. The list
    /// is empty when all are taken. The first call frees the block-to-function map and the traversed nodes, so the
    /// builder cannot traverse or map blocks after it.
    fn take_functions<'py>(
        &mut self,
        py: Python<'py>,
        count: usize,
    ) -> PyResult<Vec<TakenFunction<'py>>> {
        if self.remaining.is_none() {
            self.finish_batch(py)?;
            self.remaining = Some(self.store.take_records().into_iter());
            self.b2f = Owners::default();
            self.traversed = Visits::default();
            for (i, (addr, _)) in self.info_events.iter().enumerate() {
                self.info_last.insert(*addr, i as u32);
            }
        }
        let records = self.remaining.as_mut().unwrap();
        let mut funcs = Vec::with_capacity(records.len().min(count));
        for mut r in records.take(count) {
            let addr = r.addr;
            funcs.push((
                addr,
                r.graph_mut(addr).publish(py)?,
                r.is_syscall,
                r.is_simprocedure,
                r.is_plt,
                r.returning,
                match self.info_last.get(&addr) {
                    Some(&i) => Some(self.info_events[i as usize].1.dict(py)?),
                    None => None,
                },
            ));
        }
        Ok(funcs)
    }

    /// Like `take_functions`, but the plain functions are returned as serialized records: the functions that are not
    /// hooked, not syscalls, and whose `info` only has bool, int and str values. None when all are taken.
    ///
    /// The first call indexes the key functions of all `info` copies in `index`. `labels` is `dict(kb.labels)`,
    /// `x87_funcs` the dict of `update_node_functions`, `prenormalize` whether a function without blocks sharing an
    /// end address is stored as normalized, and `binary_name_of` and `is_plt_of` are
    /// `FunctionManager.get_binary_name_cached` and `FunctionManager.is_plt_cached`.
    ///
    /// `register_records` must be called before the next call.
    #[expect(clippy::too_many_arguments)]
    fn take_records<'py>(
        &mut self,
        py: Python<'py>,
        count: usize,
        index: &Bound<'py, FunctionIndex>,
        labels: &Bound<'py, PyDict>,
        x87_funcs: &Bound<'py, PyDict>,
        prenormalize: bool,
        binary_name_of: &Bound<'py, PyAny>,
        is_plt_of: &Bound<'py, PyAny>,
    ) -> PyResult<Option<TakenRecords<'py>>> {
        if !self.pending.is_empty() {
            return Err(PyRuntimeError::new_err("register_records() was not called"));
        }
        if self.remaining.is_none() {
            // frees the traversal tables and finds the last info copy of each function
            self.take_functions(py, 0)?;
            // a later copy replaces the info, and the key functions of every copy are indexed
            let mut index = index.shared_mut()?;
            index.reserve_functions(self.remaining.as_ref().unwrap().len());
            for (addr, info) in &self.info_events {
                for (key, value) in info.items() {
                    if let Some(func_type) = key.strip_prefix("is_")
                        && matches!(value, InfoValue::Bool(true))
                    {
                        index.add_key_func(func_type, *addr);
                    }
                }
            }
        }
        let n = self.remaining.as_ref().unwrap().len().min(count);
        if n == 0 {
            return Ok(None);
        }
        let mut items = Vec::with_capacity(n);
        let mut addrs = Vec::with_capacity(n);
        let mut others = Vec::new();
        let mut normalized_addrs = Vec::new();
        let mut plt_addrs = Vec::new();
        let mut info_json = Vec::new();
        let mut record = Vec::new();
        for _ in 0..n {
            let mut r = self.remaining.as_mut().unwrap().next().unwrap();
            let addr = r.addr;
            let is_syscall_addr = self.is_syscall_addr(py, addr)?;
            let info = self
                .info_last
                .get(&addr)
                .map(|&i| &self.info_events[i as usize].1);
            let x87 = match x87_funcs.get_item(addr)? {
                Some(v) => Some(v.extract::<bool>()?),
                None => None,
            };
            let x87_value = x87.map(InfoValue::Bool);
            // None for a label that is not a str: Python decides the name of the function
            let label = match labels.get_item(addr)? {
                None => Some(None),
                Some(v) if v.is_none() => Some(None),
                Some(v) => match v.cast_exact::<PyString>() {
                    Ok(s) => s.to_str().ok().map(|s| Some(s.to_owned())),
                    Err(_) => None,
                },
            };
            info_json.clear();
            let plain = !r.is_syscall
                && !r.is_simprocedure
                && label.is_some()
                && !self.hooks.contains_key(&addr)
                && !is_syscall_addr
                && !info.is_some_and(|info| info.items().any(|(k, _)| k == X87_INFO_KEY))
                && put_info_json(
                    &mut info_json,
                    info.into_iter()
                        .flat_map(CopiedInfo::items)
                        .chain(x87_value.as_ref().map(|v| (X87_INFO_KEY, v))),
                );
            let Some(label) = label.filter(|_| plain) else {
                others.push((
                    addr,
                    r.graph_mut(addr).publish(py)?,
                    r.is_syscall,
                    r.is_simprocedure,
                    r.is_plt,
                    r.returning,
                    match info {
                        Some(info) => Some(info.dict(py)?),
                        None => None,
                    },
                ));
                self.pending.push(PendingFunction { addr, record: None });
                continue;
            };
            let (is_plt, binary_name) = {
                let idx = index.shared()?;
                (
                    r.is_plt.or_else(|| idx.plt_cached(addr)),
                    idx.shared_binary_name(addr),
                )
            };
            let (is_plt, binary_name) = match is_plt {
                Some(v) => (v, binary_name),
                None => {
                    let v = is_plt_of.call1((addr,))?.extract()?;
                    (v, index.shared()?.shared_binary_name(addr))
                }
            };
            let binary_name = match binary_name {
                Some(name) => name,
                None => binary_name_of
                    .call1((addr,))?
                    .extract::<Option<String>>()?
                    .map(Arc::from),
            };
            let is_default_name = label.is_none();
            let name = label.unwrap_or_else(|| format!("sub_{addr:x}"));
            let returning = r.returning;
            let graph = r.graph_mut(addr).read(py)?;
            let normalized =
                prenormalize && graph.get_startpoint().is_some() && !graph.has_same_end_blocks();
            let graph_blob = graph.encode()?;
            record.clear();
            encode(
                &PlainFunction {
                    ea: addr,
                    name: &name,
                    is_default_name,
                    is_plt,
                    returning,
                    binary_name: binary_name.as_deref(),
                    normalized,
                    info_json: &info_json,
                    graph_blob: &graph_blob,
                },
                &mut record,
            );
            items.push((
                PyBytes::new(py, addr.to_string().as_bytes()),
                PyBytes::new(py, &record),
            ));
            addrs.push(addr);
            if normalized {
                normalized_addrs.push(addr);
            }
            if is_plt {
                plt_addrs.push(addr);
            }
            self.pending.push(PendingFunction {
                addr,
                record: Some(RecordMeta {
                    name: (!is_default_name).then_some(name),
                    returning,
                    block_count: graph.local_count(),
                    size: graph.local_size(),
                    cyclomatic_complexity: graph.cyclomatic_complexity(),
                }),
            });
        }
        Ok(Some((items, addrs, others, normalized_addrs, plt_addrs)))
    }

    /// Registers the functions of the last `take_records` call in `index`, in creation order, as
    /// `FunctionManager._function_added` does. The addresses of the records are also added to the index.
    /// `others` are the `Function` objects of the functions that were not returned as records, in the order
    /// `take_records` returned them.
    fn register_records(
        &mut self,
        py: Python<'_>,
        index: &Bound<'_, FunctionIndex>,
        others: Vec<PyRef<'_, FunctionCore>>,
    ) -> PyResult<()> {
        let mut index = index.shared_mut()?;
        let mut others = others.iter();
        let mut rows = Vec::with_capacity(self.pending.len());
        for p in &self.pending {
            let Some(meta) = &p.record else {
                let func = others.next().filter(|f| f.addr == p.addr).ok_or_else(|| {
                    PyValueError::new_err(format!("function {:#x} is expected", p.addr))
                })?;
                let block_count = match func.checked_graph(py)? {
                    Some(g) => g.read(py)?.local_count(),
                    None => 0,
                };
                rows.push(IndexRow::new(func, block_count, func.index_flags()));
                continue;
            };
            rows.push(IndexRow {
                addr: p.addr,
                returning: meta.returning,
                blocks: meta.block_count,
                object: None,
                flags: 0,
                stored: Some(meta),
            });
        }
        index.index_recovered(&rows);
        self.pending.clear();
        Ok(())
    }

    /// Gives up the callgraph of the new functions.
    fn take_callgraph(&mut self) -> CallGraph {
        let mut callgraph = std::mem::take(&mut *self.store.callgraph);
        callgraph.shrink();
        callgraph
    }

    /// The end of `make_functions`: `node.function_address = blockaddr_to_funcaddr[node.addr]` for every CFG node.
    /// With `tracks_x87`, also returns `(function address, uses_x87_stack)` of every function that has a node. A
    /// function uses the x87 register stack when a node of it does or does not know.
    #[pyo3(signature = (tracks_x87=false))]
    fn update_node_functions(
        &self,
        py: Python<'_>,
        tracks_x87: bool,
    ) -> PyResult<Vec<(u64, bool)>> {
        Ok(self.assign_owners(py, tracks_x87)?.into_iter().collect())
    }

    /// Build the Python map directly: a list of (address, bool) tuples
    /// unnecessarily puts one short-lived object per function on the GC.
    fn update_node_function_map<'py>(
        &self,
        py: Python<'py>,
        tracks_x87: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for (addr, flag) in self.assign_owners(py, tracks_x87)? {
            out.set_item(addr, flag)?;
        }
        Ok(out)
    }

    /// Populate a fresh function map and its caches in the builder's creation
    /// order. The builder already indexed info in copy order. No function has
    /// tags yet, and isolated nodes must also appear in the callgraph.
    /// Capture empty graphs here for the final batch only, after
    /// public functions have completed their Python initializers.
    #[staticmethod]
    #[pyo3(signature=(callgraph, index, data, funcs, *, collect_empty=false))]
    fn register_functions(
        callgraph: &mut CallGraph,
        index: &mut FunctionIndex,
        data: &Bound<'_, PyDict>,
        funcs: &Bound<'_, PyList>,
        collect_empty: bool,
    ) -> PyResult<Option<Vec<u64>>> {
        let mut empty = collect_empty.then(Vec::new);
        index.reserve_functions(funcs.len());
        let pool = (funcs.len() >= 8192)
            .then(crate::cfg::parallel::pool)
            .flatten();
        let mut guards = Vec::with_capacity(if pool.is_some() { funcs.len() } else { 0 });
        for (i, obj) in funcs.iter().enumerate() {
            let func = obj.cast::<FunctionCore>()?.try_borrow()?;
            let addr = func.addr;
            let graph = func
                .graph
                .as_ref()
                .ok_or_else(|| PyValueError::new_err("missing graph"))?;
            let blocks = {
                let graph = graph.read(data.py())?;
                if let Some(empty) = &mut empty
                    && graph.get_startpoint().is_none()
                {
                    empty.push(addr);
                }
                graph.local_count()
            };
            let flags = func.index_flags();
            if pool.is_some() {
                guards.push((func, blocks, flags));
                continue;
            }
            index.add(addr);
            index.function_added(
                addr,
                func.returning,
                blocks,
                func.get_from_signature().map(str::to_owned),
                &func.name(),
                flags,
            );
            callgraph.add_node_at(addr, i);
            data.set_item(addr, &obj)?;
        }
        if let Some(pool) = pool {
            // Keep Python borrow guards on this thread. The workers read
            // only native fields while we populate the Python dictionary.
            let rows: Vec<_> = guards
                .iter()
                .map(|(g, n, bits)| IndexRow::new(g, *n, *bits))
                .collect();
            pool.in_place_scope(|scope| -> PyResult<()> {
                scope.spawn(|_| index.index_recovered(&rows));
                for (i, (func, _, _)) in guards.iter().enumerate() {
                    callgraph.add_node_at(func.addr, i);
                    data.set_item(func.addr, func)?;
                }
                Ok(())
            })?;
        }
        Ok(empty)
    }

    /// Register staged graphs in creation order. Large batches can keep
    /// private records in FunctionRows even when no worker pool is available.
    /// Public initializers and edited names still use their Python objects.
    #[staticmethod]
    #[pyo3(signature=(callgraph, index, data, builder, cache=None))]
    fn _register_staged(
        callgraph: &mut CallGraph,
        index: &mut FunctionIndex,
        data: &Bound<'_, PyDict>,
        builder: &mut FunctionsBuilder,
        cache: Option<&mut FunctionRows>,
    ) -> PyResult<Vec<u64>> {
        let py = data.py();
        let pending = builder
            .staged
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("no staged functions"))?;
        let large = pending.len() >= 8192;
        let pool = large.then(crate::cfg::parallel::pool).flatten();
        if !large || (pool.is_none() && cache.is_none()) {
            let funcs = PyList::new(py, builder._materialize_staged(py)?)?;
            return Ok(Self::register_functions(callgraph, index, data, &funcs, true)?.unwrap());
        }
        let guards = builder
            .published
            .iter()
            .map(|f| f.bind(py).try_borrow())
            .collect::<Result<Vec<_>, _>>()?;
        let mut visible = guards.iter();
        let mut rows = Vec::with_capacity(pending.len());
        let mut empty = Vec::new();
        // Withhold empty functions from the dense cache. They still
        // need an object for the builder's empty-function pass. Read
        // this alongside the block count while each graph is hot.
        let mut eligible = Vec::with_capacity(pending.len());
        for row in pending {
            let (graph, addr, returning, flags, object) = if let Some(r) = row {
                debug_assert!(
                    r.is_default_name
                        && !r.is_plt
                        && !r.is_syscall
                        && !r.is_simprocedure
                        && !r.is_alignment
                );
                (&r.graph, r.addr, r.returning, 0, None)
            } else {
                let f = &**visible.next().unwrap();
                let graph = f
                    .graph
                    .as_ref()
                    .ok_or_else(|| PyValueError::new_err("missing graph"))?;
                (graph, f.addr, f.returning, f.index_flags(), Some(f))
            };
            let g = graph.read(py)?;
            let has_entry = g.get_startpoint().is_some();
            eligible.push(has_entry);
            if !has_entry {
                empty.push(addr);
            }
            rows.push(IndexRow {
                addr,
                blocks: g.local_count(),
                flags,
                returning,
                object,
                stored: None,
            });
        }
        index.reserve_functions(rows.len());
        let mut add_nodes = || {
            for (i, row) in rows.iter().enumerate() {
                callgraph.add_node_at(row.addr, i);
            }
        };
        let publish = || {
            builder.complete_batch(py, cache.map(|c| (c, eligible.as_slice())), |i, obj| {
                data.set_item(rows[i].addr, obj)
            })
        };
        if let Some(pool) = pool {
            pool.in_place_scope(|scope| {
                scope.spawn(|_| index.index_recovered(&rows));
                scope.spawn(|_| add_nodes());
                publish()
            })?;
        } else {
            index.index_recovered_serial(&rows);
            add_nodes();
            publish()?;
        }
        Ok(empty)
    }

    fn __repr__(&self) -> String {
        format!(
            "<FunctionsBuilder: {} functions, {} mapped blocks, {} traversed nodes>",
            self.store.funcs.len(),
            self.b2f.len(),
            self.traversed.count
        )
    }
}

pub fn import(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<FunctionEntry>()?;
    m.add_class::<FunctionStarts>()?;
    m.add_class::<TraversalKeys>()?;
    m.add_class::<FunctionsBuilder>()?;
    Ok(())
}

#[cfg(test)]
mod visit_tests {
    use super::*;

    #[test]
    fn transferring_records_invalidates_builder_positions() {
        let mut known = RecoveryFunctions::new();
        known.index_heads(0x1000, 0x1100);
        let mut store = BuildStore {
            funcs: Vec::new(),
            callgraph: Default::default(),
            slots: known.builder_slots(),
        };
        let record = |addr| BuildRecord {
            addr,
            graph: None,
            edits: Default::default(),
            submitted: false,
            is_plt: None,
            is_syscall: false,
            is_simprocedure: false,
            returning: None,
        };
        store.append(record(0x1010));
        assert_eq!(store.slots.lookup(0x1010), Some(0));
        let transferred = store.take_records();
        assert_eq!(transferred[0].addr, 0x1010);
        assert_eq!(store.slots.lookup(0x1010), None);
        // Reusing row zero for another address must not revive the old key.
        store.append(record(0x1018));
        assert_eq!(store.slots.lookup(0x1010), None);
        assert_eq!(store.slots.lookup(0x1018), Some(0));
    }

    #[test]
    fn cancel_retry_keeps_completed_nodes_and_first_owner() {
        let mut seen = Visits::default();
        let mut q = VecDeque::new();
        let a = 17;
        let b = (3u64 << 32) | a;
        seen.enqueue(a, Some((4, 5)), &mut q);
        seen.enqueue(b, None, &mut q);
        seen.enqueue(a, Some((4, 6)), &mut q);
        seen.enqueue(4097, None, &mut q);
        assert_eq!(q.len(), 3);
        assert_eq!(q.pop_front().unwrap().local, Some((4, 5)));
        seen.cancel(q);
        assert!(seen.contains(a));
        assert!(!seen.contains(b));
        assert!(!seen.contains(4097));
        let mut retry = VecDeque::new();
        seen.enqueue(a, None, &mut retry);
        seen.enqueue(b, Some((6, 7)), &mut retry);
        assert_eq!(retry.len(), 1);
        assert_eq!(retry[0].local, Some((6, 7)));
    }
}
