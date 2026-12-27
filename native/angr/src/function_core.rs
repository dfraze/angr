//! Core state of `Function` and the address index of `FunctionManager`.
//!
//! Exposed as `angr.rustylib.function_core`:
//! - `FunctionCore`: the plain-data state of a function (address, names, flags, returning status, dirty
//!   bookkeeping, the `FunctionGraph`). The Python `Function` subclasses it and keeps the Python-object state
//!   (prototypes, calling convention, info, tags, back-references, CodeNode caches, networkx mirrors) in slots.
//!   The getters and setters use the names of the former Python slots, so `func._is_plt = v` still works.
//! - Bulk construction (`FunctionCore._bulk_new`, `FunctionCore._bulk_from_store`, and `new_function_objects`
//!   for Rust callers): many function objects from records in one call, without `Function.__init__`.
//! - `FunctionIndex`: the ordered address set of a function map plus the address-keyed caches of
//!   `FunctionManager` (returning sets, block counts, names, signature sources, key functions, binary-name and
//!   PLT ranges), and an opt-in log of address-set changes (`changes_cursor` / `changes_since`).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Bound as RangeBound;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use indexmap::{IndexMap, IndexSet};
use pyo3::exceptions::PyValueError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyList, PySet, PyTuple, PyType};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::function_graph::{FunctionGraph, StoredGraph};
use crate::recovery_functions::RecoveryFunctions;

use crate::shared_borrow::SharedBorrow;

mod spill;

// Skipped keys, candidate keys and matching functions.
type AlignmentChunk<'py> = (
    Vec<Bound<'py, PyAny>>,
    Vec<Bound<'py, PyAny>>,
    Vec<Bound<'py, PyAny>>,
);
// Original eviction order, records in write order, and their optional
// LMDB keys. Without a sort, the two orders are identical.
type Victims<'py> = (
    Vec<Bound<'py, PyAny>>,
    Vec<Bound<'py, PyAny>>,
    Option<Vec<Bound<'py, PyBytes>>>,
);

// Parallel lists in the byte order used for the first LMDB append.
type InitialWrite<'py> = (Vec<Bound<'py, PyBytes>>, Vec<Bound<'py, PyAny>>);

/// LMDB compares the ASCII decimal keys lexicographically. A zero
/// byte orders before every digit, so a fixed array also preserves
/// the order of prefixes. Carry it inline through the parallel sort.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct SpillKey {
    digits: [u8; 20],
    len: u8,
}

impl SpillKey {
    fn new(addr: u64) -> Self {
        use std::io::Write;
        let mut digits = [0; 20];
        let mut dst = &mut digits[..];
        write!(dst, "{addr}").expect("a u64 has at most 20 digits");
        let len = (20 - dst.len()) as u8;
        Self { digits, len }
    }

    fn as_bytes(&self) -> &[u8] {
        &self.digits[..self.len as usize]
    }
}

/// Store the original address so that changing addr or is_default_name
/// does not change the spelling. An explicit assignment always replaces it.
pub(crate) enum FuncName {
    Generated(u64),
    // Names are replaced wholesale. Spare String capacity would also
    // enlarge the generated representation of every ordinary function.
    Text(Box<str>),
}

// Neither string is populated for an ordinary CFGFast record. Store
// one optional pointer per function until a signature or a library is set.
#[derive(Default)]
struct PrototypeOrigin {
    signature: Option<String>,
    library: Option<String>,
}

#[pyclass(subclass, module = "angr.rustylib.function_core")]
pub struct FunctionCore {
    #[pyo3(get, set)]
    pub addr: u64,
    pub(crate) name: FuncName,
    #[pyo3(get, set, name = "_is_default_name")]
    pub is_default_name: bool,
    /// A Python list so that in-place changes (`func.previous_names.append(...)`) stick; created on demand.
    pub previous_names: Option<Py<PyList>>,
    // Most functions belong to the same object. Keep the index's allocation
    // through recovery and materialization, replacing only this field on edits.
    pub binary_name: Option<Arc<str>>,
    origin: Option<Box<PrototypeOrigin>>,
    #[pyo3(get, set, name = "_is_syscall")]
    pub is_syscall: bool,
    #[pyo3(get, set, name = "_is_simprocedure")]
    pub is_simprocedure: bool,
    #[pyo3(get, set, name = "_is_plt")]
    pub is_plt: bool,
    #[pyo3(get, set, name = "_is_alignment")]
    pub is_alignment: bool,
    #[pyo3(get, set, name = "_returning")]
    pub returning: Option<bool>,
    #[pyo3(get, set, name = "_normalized")]
    pub normalized: bool,
    #[pyo3(get, set, name = "_ran_cca")]
    pub ran_cca: bool,
    #[pyo3(get, set)]
    pub bp_on_stack: bool,
    #[pyo3(get, set)]
    pub retaddr_on_stack: bool,
    #[pyo3(get, set, name = "_dirty")]
    pub dirty: bool,
    #[pyo3(get, set)]
    pub meta_only: bool,
    #[pyo3(get, set)]
    pub read_only: bool,
    #[pyo3(get, set)]
    pub evicted: bool,
    pub(crate) graph: Option<StoredGraph>,
}

impl Default for FunctionCore {
    fn default() -> Self {
        FunctionCore {
            addr: 0,
            name: FuncName::Text(Box::default()),
            is_default_name: false,
            previous_names: None,
            binary_name: None,
            origin: None,
            is_syscall: false,
            is_simprocedure: false,
            is_plt: false,
            is_alignment: false,
            returning: None,
            normalized: false,
            ran_cca: false,
            bp_on_stack: false,
            retaddr_on_stack: false,
            dirty: true,
            meta_only: false,
            read_only: false,
            evicted: false,
            graph: None,
        }
    }
}

/// The fields a bulk-created function gets; everything else keeps its default.
pub struct CoreRecord {
    pub addr: u64,
    pub(crate) name: FuncName,
    pub is_default_name: bool,
    pub binary_name: Option<Arc<str>>,
    pub is_syscall: bool,
    pub is_simprocedure: bool,
    pub is_plt: bool,
    pub is_alignment: bool,
    pub returning: Option<bool>,
    pub(crate) graph: StoredGraph,
}

/// Private records of a single build. The batch dictionary stores
/// their offsets until a Python caller needs the corresponding object.
/// Offsets never escape the batch and do not change on first eviction.
#[pyclass(module = "angr.rustylib.function_core")]
#[derive(Default)]
pub(crate) struct FunctionRows {
    pub(crate) rows: Vec<FunctionCore>,
}

impl FunctionRows {
    fn get(&self, i: usize) -> PyResult<&FunctionCore> {
        self.rows
            .get(i)
            .filter(|f| f.graph.is_some())
            .ok_or_else(|| PyValueError::new_err("missing function record"))
    }
}

#[pymethods]
impl FunctionRows {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn address(&self, i: usize) -> PyResult<u64> {
        Ok(self.get(i)?.addr)
    }

    /// Inspect a private record before allocating a FunctionCore wrapper.
    /// Leave recency to the usual lookup if the full matcher has to run.
    fn _skip_cookie_reader(
        &self,
        data: &Bound<'_, PyDict>,
        order: &Bound<'_, PyDict>,
        addr: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        if let Some(row) = data.get_item(addr)?
            && row.is_exact_instance_of::<pyo3::types::PyInt>()
            && !self
                .get(row.extract()?)?
                ._possible_cookie_initializer(data.py())?
            && order.contains(addr)?
        {
            FunctionIndex::_touch_order(order, addr)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// After a successful initial write, retire the next run of private
    /// row numbers. Stop before a published object so the caller can
    /// preserve its weak reference and any concurrent promotion, in order.
    #[staticmethod]
    fn _drop_private(
        data: &Bound<'_, PyDict>,
        spilled: &Bound<'_, PySet>,
        keys: &Bound<'_, PyList>,
        start: usize,
    ) -> PyResult<usize> {
        use pyo3::types::PyInt;
        let mut i = start;
        while i < keys.len() {
            let key = keys.get_item(i)?;
            if !key.is_exact_instance_of::<PyInt>()
                || !data
                    .get_item(&key)?
                    .is_some_and(|row| row.is_exact_instance_of::<PyInt>())
            {
                break;
            }
            spilled.add(&key)?;
            data.del_item(&key)?;
            i += 1;
        }
        Ok(i)
    }

    fn redirty(&mut self, i: usize) -> PyResult<()> {
        self.get(i)?;
        self.rows[i].evicted = false;
        self.rows[i].dirty = true;
        Ok(())
    }

    fn promote<'py>(&mut self, py: Python<'py>, i: usize) -> PyResult<Bound<'py, FunctionCore>> {
        self.get(i)?;
        let obj = Bound::new(py, FunctionCore::default())?;
        obj.try_borrow_mut()?.take_record(py, &mut self.rows[i])?;
        Ok(obj)
    }

    /// Move a row directly into the already initialized Python subclass.
    /// In-flight writers retain their view until they commit or roll back.
    fn promote_into(&mut self, py: Python<'_>, i: usize, dst: &mut FunctionCore) -> PyResult<()> {
        self.get(i)?;
        if dst.graph.is_some() {
            return Err(PyValueError::new_err("expected a fresh function"));
        }
        dst.take_record(py, &mut self.rows[i])
    }

    fn finish(&mut self) {
        use rayon::prelude::*;
        let rows = std::mem::take(&mut self.rows);
        if rows.len() >= 8192
            && let Some(pool) = crate::cfg::parallel::pool()
        {
            pool.install(|| rows.into_par_iter().for_each(drop));
        }
    }
}

pub(crate) enum CoreRef<'a, 'py> {
    Row(&'a FunctionCore),
    Object(PyRef<'py, FunctionCore>),
}

impl std::ops::Deref for CoreRef<'_, '_> {
    type Target = FunctionCore;
    fn deref(&self) -> &Self::Target {
        match self {
            CoreRef::Row(r) => r,
            CoreRef::Object(o) => o,
        }
    }
}

impl<'a, 'py> CoreRef<'a, 'py> {
    pub(crate) fn read(obj: &Bound<'py, PyAny>, rows: Option<&'a FunctionRows>) -> PyResult<Self> {
        if let Some(store) = rows
            && obj.is_exact_instance_of::<pyo3::types::PyInt>()
        {
            Ok(Self::Row(store.get(obj.extract()?)?))
        } else {
            Ok(Self::Object(obj.cast::<FunctionCore>()?.try_borrow()?))
        }
    }
}

pub(crate) fn update_core<T>(
    obj: &Bound<'_, PyAny>,
    rows: Option<&mut FunctionRows>,
    update: impl FnOnce(&mut FunctionCore) -> T,
) -> PyResult<T> {
    if let Some(store) = rows
        && obj.is_exact_instance_of::<pyo3::types::PyInt>()
    {
        let i = obj.extract()?;
        store.get(i)?;
        Ok(update(&mut store.rows[i]))
    } else {
        let mut f = obj.cast::<FunctionCore>()?.try_borrow_mut()?;
        Ok(update(&mut f))
    }
}

/// What the function index records of a function that `take_records` stored as a record.
pub(crate) struct RecordMeta {
    pub(crate) name: Option<String>,
    pub(crate) returning: Option<bool>,
    pub(crate) block_count: usize,
    pub(crate) size: u64,
    pub(crate) cyclomatic_complexity: i64,
}

/// The independent index passes read only these fields. For a private
/// generated record no Python object or borrow guard is required.
pub(crate) struct IndexRow<'a> {
    pub(crate) addr: u64,
    pub(crate) blocks: usize,
    pub(crate) flags: u8,
    pub(crate) returning: Option<bool>,
    pub(crate) object: Option<&'a FunctionCore>,
    /// Borrow the serialized record's metadata. Most rows are generated
    /// or public and need no space for its name or graph metrics.
    pub(crate) stored: Option<&'a RecordMeta>,
}

impl<'a> IndexRow<'a> {
    pub(crate) fn new(f: &'a FunctionCore, blocks: usize, flags: u8) -> Self {
        Self {
            addr: f.addr,
            blocks,
            flags,
            returning: f.returning,
            object: Some(f),
            stored: None,
        }
    }
}

impl FunctionCore {
    // FLAG_SYSCALL, FLAG_SIMPROCEDURE, FLAG_ALIGNMENT in function_index.py
    pub(crate) fn index_flags(&self) -> u8 {
        u8::from(self.is_syscall)
            | (u8::from(self.is_simprocedure) << 1)
            | (u8::from(self.is_alignment) << 2)
    }

    pub(crate) fn recovered(rec: CoreRecord) -> Self {
        let mut f = Self::default();
        f.apply(rec);
        f
    }

    fn take_record(&mut self, py: Python<'_>, rec: &mut FunctionCore) -> PyResult<()> {
        if rec.graph.is_none() {
            return Err(PyValueError::new_err("record already published"));
        }
        if rec.evicted {
            // The writer may still be holding this (already stale)
            // record. Preserve its graph until the transaction commits.
            let graph = rec.graph.as_mut().unwrap().publish(py)?;
            self.apply(CoreRecord {
                addr: rec.addr,
                name: FuncName::Generated(rec.addr),
                is_default_name: true,
                binary_name: rec.binary_name.clone(),
                is_syscall: false,
                is_simprocedure: false,
                is_plt: false,
                is_alignment: rec.is_alignment,
                returning: rec.returning,
                graph: StoredGraph::Shared(graph),
            });
            self.evicted = true;
        } else {
            *self = std::mem::take(rec);
        }
        Ok(())
    }

    fn apply(&mut self, rec: CoreRecord) {
        self.addr = rec.addr;
        self.name = rec.name;
        self.is_default_name = rec.is_default_name;
        self.binary_name = rec.binary_name;
        self.is_syscall = rec.is_syscall;
        self.is_simprocedure = rec.is_simprocedure;
        self.is_plt = rec.is_plt;
        self.is_alignment = rec.is_alignment;
        self.returning = rec.returning;
        self.graph = Some(rec.graph);
    }
}

impl FunctionCore {
    /// Sets a field. A new value marks the function as modified. Raises AngrReadOnlyFunctionError when a
    /// read-only function gets a new value.
    fn set_field<T: PartialEq>(
        slf: &Bound<'_, Self>,
        field: impl FnOnce(&mut Self) -> &mut T,
        v: T,
    ) -> PyResult<()> {
        let read_only = {
            let mut core = slf.shared_mut()?;
            let read_only = core.read_only;
            let slot = field(&mut core);
            if *slot == v {
                return Ok(());
            }
            if !read_only {
                *slot = v;
            }
            read_only
        };
        if read_only {
            return Self::_check_writable(slf);
        }
        Self::mark_dirty(slf)
    }

    /// Returns the graph. Raises AngrMetaOnlyFunctionError for a meta-only function.
    pub(crate) fn checked_graph(&self, py: Python<'_>) -> PyResult<Option<&StoredGraph>> {
        self.graph_or_meta_only().map_err(|e| e.into_pyerr(py))
    }

    /// Returns the graph, or a `MetaOnly` error for a meta-only function. A caller that holds a borrow of the function
    /// must release the borrow before it calls `into_pyerr`, because creating the exception runs Python code.
    fn graph_or_meta_only(&self) -> Result<Option<&StoredGraph>, MetaOnly> {
        if self.meta_only {
            return Err(MetaOnly {
                name: self.name().into_owned(),
                addr: self.addr,
            });
        }
        Ok(self.graph.as_ref())
    }
}

struct MetaOnly {
    name: String,
    addr: u64,
}

impl MetaOnly {
    fn into_pyerr(self, py: Python<'_>) -> PyErr {
        let msg = format!(
            "Function {} ({:#x}) was loaded with meta_only=True and has no graph. Load it with \
             kb.functions.get_by_addr({:#x}) to access its blocks, edges, endpoints or call sites.",
            self.name, self.addr, self.addr
        );
        let cls = py
            .import(intern!(py, "angr.errors"))
            .and_then(|m| m.getattr(intern!(py, "AngrMetaOnlyFunctionError")));
        match cls.and_then(|cls| cls.call1((msg,))) {
            Ok(exc) => PyErr::from_value(exc),
            Err(e) => e,
        }
    }
}

/// Creates instances of `cls` (a `FunctionCore` subclass) from records, without running `cls.__init__`.
/// The Python-side state of the objects is left uninitialized; the caller initializes it.
pub fn new_function_objects<'py>(
    cls: &Bound<'py, PyType>,
    records: Vec<CoreRecord>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    recover_objects(cls, records, false)
}

/// A fresh spillable batch may keep ordinary functions as private
/// records until a Python reader first needs their extended state.
pub(crate) fn recover_objects<'py>(
    cls: &Bound<'py, PyType>,
    records: Vec<CoreRecord>,
    stage: bool,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let py = cls.py();
    if !cls.is_subclass_of::<FunctionCore>()? {
        return Err(PyValueError::new_err(
            "cls must be a subclass of FunctionCore",
        ));
    }
    let new = cls.getattr(intern!(py, "__new__"))?;
    let args = PyTuple::new(py, [cls])?;
    let mut out = Vec::with_capacity(records.len());
    for rec in records {
        if stage && rec.is_default_name && !rec.is_plt {
            out.push(Bound::new(py, FunctionCore::recovered(rec))?.into_any());
            continue;
        }
        let obj = new.call1(&args)?;
        obj.cast::<FunctionCore>()?.borrow_mut().apply(rec);
        out.push(obj);
    }
    Ok(out)
}

/// `(functions, their info dicts)`
type BulkFunctions<'py> = (Vec<Bound<'py, PyAny>>, Vec<Bound<'py, PyDict>>);

type RecordTuple = (
    u64,
    String,
    bool,
    Option<String>,
    bool,
    bool,
    bool,
    bool,
    Option<bool>,
    Py<FunctionGraph>,
);

#[pymethods]
impl FunctionCore {
    /// Move an unobserved record into its Python Function on first access.
    fn _take_record(&mut self, src: &Bound<'_, Self>) -> PyResult<()> {
        if !src.is_exact_instance_of::<Self>() || self.graph.is_some() {
            return Err(PyValueError::new_err(
                "expected a fresh function and a private record",
            ));
        }
        let mut rec = src.try_borrow_mut()?;
        self.take_record(src.py(), &mut rec)
    }

    /// Cheap necessary conditions from is_function_security_init_cookie.
    /// Read the native graph of a private function before constructing its
    /// Python views. Potential matches still use the complete matcher.
    fn _possible_cookie_initializer(&self, py: Python<'_>) -> PyResult<bool> {
        use crate::function_graph::SiteKind;
        let Some(graph) = &self.graph else {
            return Ok(false);
        };
        let graph = graph.read(py)?;
        let mut sites = graph.iter_sites(SiteKind::Ret);
        let Some(first) = sites.next() else {
            return Ok(false);
        };
        if sites.next().is_none() {
            return Ok(graph.local_predecessors(first)?.len() == 2);
        }
        Ok(sites.next().is_none())
    }

    /// Finalize native graphs directly. An existing Python wrapper is
    /// borrowed exclusively, exactly as in FunctionGraph.finalize_call_batch.
    #[staticmethod]
    fn _finalize_calls(
        py: Python<'_>,
        mut funcs: Vec<PyRefMut<'_, Self>>,
        index: &FunctionIndex,
    ) -> PyResult<Vec<(usize, bool)>> {
        let mut graphs = funcs
            .iter_mut()
            .map(|f| {
                f.graph
                    .as_mut()
                    .ok_or_else(|| PyValueError::new_err("missing function graph"))?
                    .write(py)
            })
            .collect::<PyResult<Vec<_>>>()?;
        FunctionGraph::finalize_batch(graphs.iter_mut().map(|g| &mut **g), index)
    }

    /// Arguments are accepted and ignored so that subclass constructors keep their own signatures.
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn py_new(_args: &Bound<'_, PyTuple>, _kwargs: Option<&Bound<'_, PyDict>>) -> Self {
        FunctionCore::default()
    }

    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        if let Some(StoredGraph::Shared(g)) = &self.graph {
            visit.call(g)?;
        }
        if let Some(l) = &self.previous_names {
            visit.call(l)?;
        }
        Ok(())
    }

    fn __clear__(&mut self) {
        self.graph = None;
        self.previous_names = None;
    }

    #[getter(_graph)]
    fn get_graph(slf: &Bound<'_, Self>) -> PyResult<Option<Py<FunctionGraph>>> {
        let py = slf.py();
        let graph = {
            let mut core = slf.shared_mut()?;
            match core.graph_or_meta_only() {
                Ok(_) => Ok(core.graph.as_mut().map(|g| g.publish(py)).transpose()?),
                Err(e) => Err(e),
            }
        };
        graph.map_err(|e| e.into_pyerr(py))
    }

    #[setter(_graph)]
    fn set_graph(slf: &Bound<'_, Self>, graph: Option<Py<FunctionGraph>>) -> PyResult<()> {
        let old = {
            let mut core = slf.shared_mut()?;
            match core.graph_or_meta_only() {
                Ok(_) => Ok(std::mem::replace(
                    &mut core.graph,
                    graph.map(StoredGraph::Shared),
                )),
                Err(e) => Err(e),
            }
        };
        // We free the old graph and create the exception after the borrow is released
        old.map(drop).map_err(|e| e.into_pyerr(slf.py()))
    }

    #[getter]
    fn previous_names<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyList> {
        self.previous_names
            .get_or_insert_with(|| PyList::empty(py).unbind())
            .bind(py)
            .clone()
    }

    /// Lists are kept as they are (aliased, like a plain attribute); other iterables are copied into a list.
    #[setter]
    fn set_previous_names(slf: &Bound<'_, Self>, names: &Bound<'_, PyAny>) -> PyResult<()> {
        // Iterating runs Python code, so we borrow the function after the iteration
        let list = match names.cast::<PyList>() {
            Ok(l) => l.clone(),
            Err(_) => PyList::new(names.py(), names.try_iter()?.collect::<PyResult<Vec<_>>>()?)?,
        };
        let old = slf.shared_mut()?.previous_names.replace(list.unbind());
        drop(old);
        Ok(())
    }

    /// Records `name` as a previous name unless it already is one.
    fn _add_previous_name(slf: &Bound<'_, Self>, name: &Bound<'_, PyAny>) -> PyResult<()> {
        let list = slf.shared_mut()?.previous_names(slf.py());
        // Comparing names runs Python code, so we must not borrow the function here
        if !list.contains(name)? {
            list.append(name)?;
        }
        Ok(())
    }

    #[getter]
    pub(crate) fn name(&self) -> Cow<'_, str> {
        match &self.name {
            FuncName::Text(s) => Cow::Borrowed(s),
            FuncName::Generated(a) => Cow::Owned(format!("sub_{a:x}")),
        }
    }

    #[getter(_name)]
    fn raw_name(&self) -> Cow<'_, str> {
        self.name()
    }

    #[setter(_name)]
    fn set_raw_name(&mut self, value: String) {
        self.name = FuncName::Text(value.into_boxed_str());
    }

    #[getter]
    fn returning(&self) -> Option<bool> {
        self.returning
    }

    #[getter(from_signature)]
    pub(crate) fn get_from_signature(&self) -> Option<&str> {
        self.origin.as_ref()?.signature.as_deref()
    }

    #[getter(_from_signature)]
    fn stored_signature(&self) -> Option<&str> {
        self.get_from_signature()
    }

    #[setter(_from_signature)]
    fn assign_signature(&mut self, value: Option<String>) {
        if self.origin.is_some() || value.is_some() {
            self.origin.get_or_insert_default().signature = value;
        }
    }

    #[getter]
    fn prototype_libname(&self) -> Option<&str> {
        self.origin.as_ref()?.library.as_deref()
    }

    #[getter(_prototype_libname)]
    fn stored_library(&self) -> Option<&str> {
        self.prototype_libname()
    }

    #[setter(_prototype_libname)]
    fn assign_library(&mut self, value: Option<String>) {
        if self.origin.is_some() || value.is_some() {
            self.origin.get_or_insert_default().library = value;
        }
    }

    #[getter]
    fn dirty(&self) -> bool {
        self.dirty
    }

    /// Records that this function was modified. We must call this method after the modification, so that the
    /// function manager can put an evicted function back into the cache.
    fn mark_dirty(slf: &Bound<'_, Self>) -> PyResult<()> {
        let evicted = {
            let mut core = slf.shared_mut()?;
            core.dirty = true;
            core.evicted
        };
        if evicted {
            slf.call_method0(intern!(slf.py(), "_readopt"))?;
        }
        Ok(())
    }

    /// Puts this evicted function back into the cache of its function manager. `Function` overrides this method.
    fn _readopt(&self) {}

    /// Raises AngrReadOnlyFunctionError if this function is read-only.
    fn _check_writable(slf: &Bound<'_, Self>) -> PyResult<()> {
        let py = slf.py();
        let msg = {
            let core = slf.shared()?;
            if !core.read_only {
                return Ok(());
            }
            format!(
                "Function {} ({:#x}) is read-only. Get it with kb.functions.get_by_addr({:#x}) to modify it.",
                core.name(),
                core.addr,
                core.addr
            )
        };
        // We create the exception after the borrow is released
        let cls = py
            .import(intern!(py, "angr.errors"))?
            .getattr(intern!(py, "AngrReadOnlyFunctionError"))?;
        Err(PyErr::from_value(cls.call1((msg,))?))
    }

    #[getter]
    fn is_plt(&self) -> bool {
        self.is_plt
    }

    #[setter]
    fn set_is_plt(slf: &Bound<'_, Self>, v: bool) -> PyResult<()> {
        Self::set_field(slf, |core| &mut core.is_plt, v)
    }

    #[getter]
    fn normalized(&self) -> bool {
        self.normalized
    }

    #[setter]
    fn set_normalized(slf: &Bound<'_, Self>, v: bool) -> PyResult<()> {
        Self::set_field(slf, |core| &mut core.normalized, v)
    }

    #[getter]
    fn is_default_name(&self) -> bool {
        self.is_default_name
    }

    #[setter]
    fn set_is_default_name(slf: &Bound<'_, Self>, v: bool) -> PyResult<()> {
        Self::set_field(slf, |core| &mut core.is_default_name, v)
    }

    #[getter]
    fn binary_name(&self) -> Option<&str> {
        self.binary_name.as_deref()
    }

    #[setter]
    fn set_binary_name(slf: &Bound<'_, Self>, v: Option<String>) -> PyResult<()> {
        Self::set_field(slf, |core| &mut core.binary_name, v.map(Arc::from))
    }

    #[getter(_binary_name)]
    fn raw_binary_name(&self) -> Option<&str> {
        self.binary_name.as_deref()
    }

    #[setter(_binary_name)]
    fn set_raw_binary_name(&mut self, name: Option<String>) {
        self.binary_name = name.map(Arc::from);
    }

    #[getter]
    fn ran_cca(&self) -> bool {
        self.ran_cca
    }

    #[setter]
    fn set_ran_cca(slf: &Bound<'_, Self>, v: bool) -> PyResult<()> {
        Self::set_field(slf, |core| &mut core.ran_cca, v)
    }

    #[getter]
    fn is_simprocedure(&self) -> bool {
        self.is_simprocedure
    }

    #[setter]
    fn set_is_simprocedure(&mut self, v: bool) {
        if self.is_simprocedure != v {
            self.is_simprocedure = v;
            self.dirty = true;
        }
    }

    #[getter]
    fn is_syscall(&self) -> bool {
        self.is_syscall
    }

    #[setter]
    fn set_is_syscall(&mut self, v: bool) {
        if self.is_syscall != v {
            self.is_syscall = v;
            self.dirty = true;
        }
    }

    #[getter]
    fn is_alignment(&self) -> bool {
        self.is_alignment
    }

    #[setter]
    fn set_is_alignment(&mut self, v: bool) {
        if self.is_alignment != v {
            self.is_alignment = v;
            self.dirty = true;
        }
    }

    /// The core fields as a dict keyed by the former slot names (pickling). Raises AngrMetaOnlyFunctionError
    /// for a meta-only function.
    fn _core_state<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyDict>> {
        let py = slf.py();
        // Building the dict may run Python code, so we copy the fields and release the borrow before we build the dict
        let state = {
            let mut core = slf.shared_mut()?;
            match core.graph_or_meta_only() {
                Ok(_) => {
                    let graph = core.graph.as_mut().map(|g| g.publish(py)).transpose()?;
                    let previous_names = core.previous_names(py);
                    Ok((
                        graph,
                        previous_names,
                        core.addr,
                        core.name().into_owned(),
                        core.is_default_name,
                        core.binary_name.clone(),
                        core.get_from_signature().map(str::to_owned),
                        core.prototype_libname().map(str::to_owned),
                        [
                            core.is_syscall,
                            core.is_simprocedure,
                            core.is_plt,
                            core.is_alignment,
                            core.normalized,
                            core.ran_cca,
                            core.bp_on_stack,
                            core.retaddr_on_stack,
                            core.dirty,
                            core.meta_only,
                            core.evicted,
                        ],
                        core.returning,
                    ))
                }
                Err(e) => Err(e),
            }
        };
        let (
            graph,
            previous_names,
            addr,
            name,
            is_default_name,
            binary_name,
            from_signature,
            prototype_libname,
            flags,
            returning,
        ) = state.map_err(|e| e.into_pyerr(py))?;
        let [
            is_syscall,
            is_simprocedure,
            is_plt,
            is_alignment,
            normalized,
            ran_cca,
            bp_on_stack,
            retaddr_on_stack,
            dirty,
            meta_only,
            evicted,
        ] = flags;
        let d = PyDict::new(py);
        d.set_item(intern!(py, "addr"), addr)?;
        d.set_item(intern!(py, "_name"), name)?;
        d.set_item(intern!(py, "is_default_name"), is_default_name)?;
        d.set_item(intern!(py, "previous_names"), previous_names)?;
        d.set_item(intern!(py, "binary_name"), binary_name.as_deref())?;
        d.set_item(intern!(py, "_from_signature"), from_signature)?;
        d.set_item(intern!(py, "_prototype_libname"), prototype_libname)?;
        d.set_item(intern!(py, "_is_syscall"), is_syscall)?;
        d.set_item(intern!(py, "_is_simprocedure"), is_simprocedure)?;
        d.set_item(intern!(py, "_is_plt"), is_plt)?;
        d.set_item(intern!(py, "_is_alignment"), is_alignment)?;
        d.set_item(intern!(py, "_returning"), returning)?;
        d.set_item(intern!(py, "normalized"), normalized)?;
        d.set_item(intern!(py, "ran_cca"), ran_cca)?;
        d.set_item(intern!(py, "bp_on_stack"), bp_on_stack)?;
        d.set_item(intern!(py, "retaddr_on_stack"), retaddr_on_stack)?;
        d.set_item(intern!(py, "_dirty"), dirty)?;
        d.set_item(intern!(py, "meta_only"), meta_only)?;
        d.set_item(intern!(py, "evicted"), evicted)?;
        d.set_item(intern!(py, "_graph"), graph)?;
        Ok(d)
    }

    /// Instances of `cls` from `(addr, name, is_default_name, binary_name, is_syscall, is_simprocedure, is_plt,
    /// is_alignment, returning, graph)` records. Only the core is initialized.
    #[classmethod]
    fn _bulk_new<'py>(
        cls: &Bound<'py, PyType>,
        records: Vec<RecordTuple>,
    ) -> PyResult<Vec<Bound<'py, PyAny>>> {
        let recs = records
            .into_iter()
            .map(|r| CoreRecord {
                addr: r.0,
                name: FuncName::Text(r.1.into_boxed_str()),
                is_default_name: r.2,
                binary_name: r.3.map(Arc::from),
                is_syscall: r.4,
                is_simprocedure: r.5,
                is_plt: r.6,
                is_alignment: r.7,
                returning: r.8,
                graph: StoredGraph::Shared(r.9),
            })
            .collect();
        new_function_objects(cls, recs)
    }

    /// Instances of `cls` from the records of a RecoveryFunctions store (all of them, in address order, or the
    /// given addresses), and the info dict of each. Graphs are shared with the store.
    #[classmethod]
    #[pyo3(signature = (store, addrs=None))]
    fn _bulk_from_store<'py>(
        cls: &Bound<'py, PyType>,
        store: &Bound<'py, RecoveryFunctions>,
        addrs: Option<Vec<u64>>,
    ) -> PyResult<BulkFunctions<'py>> {
        let py = cls.py();
        let mut store = store.try_borrow_mut()?;
        let addrs = addrs.unwrap_or_else(|| store.addrs());
        let mut recs = Vec::with_capacity(addrs.len());
        let mut extra = Vec::with_capacity(addrs.len());
        for addr in addrs {
            let r = store
                .lookup_mut(addr)
                .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(addr))?;
            recs.push(CoreRecord {
                addr,
                name: FuncName::Text(r.name(addr).into()),
                is_default_name: r.is_default_name,
                binary_name: r.binary_name.clone(),
                is_syscall: r.is_syscall,
                is_simprocedure: r.is_simprocedure,
                is_plt: r.is_plt,
                is_alignment: r.is_alignment,
                returning: r.returning,
                graph: StoredGraph::Shared(r.publish(py, addr)?),
            });
            extra.push((r.previous_names().to_vec(), store.info_dict(py, addr)?));
        }
        drop(store);
        let objs = new_function_objects(cls, recs)?;
        let mut infos = Vec::with_capacity(objs.len());
        for (obj, (previous_names, info)) in objs.iter().zip(extra) {
            if !previous_names.is_empty() {
                obj.cast::<FunctionCore>()?.borrow_mut().previous_names =
                    Some(PyList::new(py, previous_names)?.unbind());
            }
            infos.push(info);
        }
        Ok((objs, infos))
    }
}

/// A plain recovered function usually needs both a generated name
/// and a place in signature insertion order. Store the common state
/// once. A name-only assignment must not establish signature order.
#[derive(Clone, Copy, Default)]
struct LabelState {
    signature_position: Option<std::num::NonZeroU64>,
    generated: bool,
}

#[derive(Clone, Default)]
struct LabelIndex {
    states: FxHashMap<u64, LabelState>,
    next: u64,
    signatures: FxHashMap<u64, String>,
}

impl LabelIndex {
    fn is_generated(&self, addr: u64) -> bool {
        self.states.get(&addr).is_some_and(|row| row.generated)
    }

    fn set_signature(&mut self, addr: u64, label: Option<String>) -> &mut LabelState {
        let row = self.states.entry(addr).or_default();
        if row.signature_position.is_none() {
            self.next += 1;
            row.signature_position = std::num::NonZeroU64::new(self.next);
        }
        if let Some(label) = label {
            self.signatures.insert(addr, label);
        } else if !self.signatures.is_empty() {
            self.signatures.remove(&addr);
        }
        row
    }

    fn remove(&mut self, addr: u64) {
        self.states.remove(&addr);
        self.signatures.remove(&addr);
    }

    fn matching(&self, label: &str) -> Vec<u64> {
        let mut matches: Vec<_> = self
            .signatures
            .iter()
            .filter_map(|(&a, s)| (s == label).then_some(a))
            .collect();
        matches.sort_unstable_by_key(|addr| self.states[addr].signature_position);
        matches
    }
}

static NEXT_CHANGE_EPOCH: AtomicU64 = AtomicU64::new(1);

/// A process-wide unique epoch for a change log.
#[pyfunction]
pub fn new_change_epoch() -> u64 {
    NEXT_CHANGE_EPOCH.fetch_add(1, Ordering::Relaxed)
}

/// `(epoch, position)` in a change log.
pub type ChangeCursor = (u64, usize);
/// Net `(added, removed, new_cursor)` since a cursor.
pub type NetChanges = (Vec<u64>, Vec<u64>, ChangeCursor);

/// Opt-in log of address-set membership changes. Logging starts with the first cursor. Every log gets a fresh
/// epoch, including clones, so a cursor never reads the log of a copied, cleared or replaced address set.
pub struct ChangeLog {
    epoch: u64,
    enabled: bool,
    entries: Vec<(u64, bool)>,
}

impl Default for ChangeLog {
    fn default() -> Self {
        ChangeLog {
            epoch: new_change_epoch(),
            enabled: false,
            entries: Vec::new(),
        }
    }
}

impl Clone for ChangeLog {
    /// A fresh log: cursors of the original are not valid on the clone.
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl ChangeLog {
    /// Records a successful insertion (`added`) or removal.
    #[inline]
    pub fn record(&mut self, addr: u64, added: bool) {
        if self.enabled {
            self.entries.push((addr, added));
        }
    }

    pub fn cursor(&mut self) -> ChangeCursor {
        self.enabled = true;
        (self.epoch, self.entries.len())
    }

    /// Net membership changes since `cursor`, in ascending address order; None if the cursor is from another log.
    pub fn since(&self, cursor: ChangeCursor) -> Option<NetChanges> {
        let (epoch, pos) = cursor;
        if epoch != self.epoch || !self.enabled || pos > self.entries.len() {
            return None;
        }
        // addr -> (first op was an insertion, last op was an insertion); ops on one address alternate
        let mut net: FxHashMap<u64, (bool, bool)> = FxHashMap::default();
        for &(addr, added) in &self.entries[pos..] {
            net.entry(addr)
                .and_modify(|e| e.1 = added)
                .or_insert((added, added));
        }
        let mut added = Vec::new();
        let mut removed = Vec::new();
        for (addr, (first, last)) in net {
            match (first, last) {
                (true, true) => added.push(addr),
                (false, false) => removed.push(addr),
                _ => {}
            }
        }
        added.sort_unstable();
        removed.sort_unstable();
        Some((added, removed, (self.epoch, self.entries.len())))
    }
}

/// Most function names identify a single address. Allocate an ordered set
/// only when two functions actually share a name.
#[derive(Clone)]
struct NameAddrs {
    first: u64,
    others: Option<Box<IndexSet<u64>>>,
}

impl NameAddrs {
    fn insert(&mut self, addr: u64) {
        if addr != self.first {
            self.others.get_or_insert_default().insert(addr);
        }
    }

    /// Return true when removing the last address of this name.
    fn remove_and_check_empty(&mut self, addr: u64) -> bool {
        if self.first == addr {
            let Some(next) = self
                .others
                .as_mut()
                .and_then(|set| set.shift_remove_index(0))
            else {
                return true;
            };
            self.first = next;
        } else if let Some(set) = &mut self.others {
            set.shift_remove(&addr);
        }
        false
    }

    fn iter(&self) -> impl Iterator<Item = u64> + '_ {
        std::iter::once(self.first).chain(self.others.iter().flat_map(|set| set.iter().copied()))
    }
}

// Membership is independent of the cached properties. In particular,
// discarding an address leaves the cached flags and return state alone.
// Block-count insertion order is independent of address membership
// and of the first status or flag assignment. Keep its own rank.
#[derive(Clone, Copy)]
struct Attributes {
    active: bool,
    flags: Option<u8>,
    returning: Option<bool>,
    block_count: usize,
    block_order: Option<std::num::NonZeroU64>,
}

impl Attributes {
    fn new(active: bool) -> Self {
        Self {
            active,
            flags: None,
            returning: Some(true),
            block_count: 0,
            block_order: None,
        }
    }

    fn set_count(&mut self, count: usize, next: &mut u64) {
        if self.block_order.is_none() {
            *next += 1;
            self.block_order = std::num::NonZeroU64::new(*next);
        }
        self.block_count = count;
    }

    fn recover(
        &mut self,
        active: bool,
        flags: u8,
        returning: Option<bool>,
        blocks: usize,
        next: &mut u64,
    ) {
        self.active = active;
        self.flags = Some(flags);
        self.returning = returning;
        self.set_count(blocks, next);
    }
}

/// The ordered address set of a function map and the address-keyed caches of its FunctionManager.
///
/// The caches follow the Python containers they replace: dict-like caches keep insertion order, and set results
/// are built in insertion order so that the returned Python sets iterate as before.
#[pyclass(module = "angr.rustylib.function_core")]
#[derive(Clone, Default)]
pub struct FunctionIndex {
    addrs: BTreeSet<u64>,
    attributes: FxHashMap<u64, Attributes>,
    next_count: u64,
    /// Only explicit names and aliases need to own a string.
    labels: LabelIndex,
    names: FxHashMap<u64, Arc<str>>,
    name_to_addrs: FxHashMap<Arc<str>, NameAddrs>,
    // Only an explicit sub_* name could alias a new generated name.
    // Remain conservative if one is later removed.
    has_sub_labels: bool,
    old_name_to_addrs: FxHashMap<String, IndexSet<u64>>,
    /// (size, cyclomatic complexity) of each function that is not in memory.
    size_info: FxHashMap<u64, (u64, i64)>,
    key_funcs: IndexMap<String, IndexSet<u64>>,
    /// min_addr -> (max_addr, binary basename) of objects whose binary name was looked up.
    binnames: BTreeMap<u64, (u64, Option<Arc<str>>)>,
    /// min_addr -> max_addr of objects whose PLT stubs were collected, and the stubs.
    plt_ranges: BTreeMap<u64, u64>,
    plt_addrs: FxHashSet<u64>,
    changes: ChangeLog,
}

fn set_of<'py>(
    py: Python<'py>,
    items: impl IntoIterator<Item = u64>,
) -> PyResult<Bound<'py, PySet>> {
    let s = PySet::empty(py)?;
    for a in items {
        s.add(a)?;
    }
    Ok(s)
}

impl FunctionIndex {
    fn eviction_order<'a>(
        &mut self,
        py: Python<'_>,
        functions: impl ExactSizeIterator<Item = &'a FunctionCore>,
        first_write: bool,
    ) -> PyResult<Option<Vec<(SpillKey, usize)>>> {
        use rayon::prelude::*;
        let mut graphs = Vec::with_capacity(functions.len());
        for f in functions {
            let graph = f
                .graph
                .as_ref()
                .ok_or_else(|| PyValueError::new_err("missing graph"))?;
            graphs.push((f.addr, graph.read(py)?));
        }
        // The first spill can sort the keys as part of this pass. Keep
        // the cached property updates in eviction order, even for duplicate
        // keys. A subsequent write may need arbitrary metadata and order.
        if first_write && let Some(pool) = crate::cfg::parallel::pool() {
            let results = crate::cfg::parallel::filter_map_graphs(&graphs, |addr, g| {
                Some((
                    addr,
                    (g.local_size(), g.cyclomatic_complexity()),
                    SpillKey::new(addr),
                ))
            });
            let mut order = Vec::with_capacity(results.len());
            self.size_info.reserve(results.len());
            for (i, (addr, values, key)) in results.into_iter().enumerate() {
                self.size_info.insert(addr, values);
                order.push((key, i));
            }
            pool.install(|| order.par_sort_unstable());
            return Ok(Some(order));
        }
        self.size_info
            .extend(crate::cfg::parallel::filter_map_graphs(
                &graphs,
                |addr, g| Some((addr, (g.local_size(), g.cyclomatic_complexity()))),
            ));
        Ok(None)
    }

    fn mark_alignment(&mut self, f: &mut FunctionCore, flag: u8) {
        if !f.is_alignment {
            f.set_is_alignment(true);
            self.set_flag(f.addr, flag, true);
        }
    }

    pub(crate) fn contains_addr(&self, addr: u64) -> bool {
        self.attributes
            .get(&addr)
            .map_or_else(|| self.addrs.contains(&addr), |a| a.active)
    }

    /// Addresses without cached return information default to returning.
    pub(crate) fn status(&self, addr: u64) -> Option<bool> {
        self.attributes
            .get(&addr)
            .map_or(Some(true), |a| a.returning)
    }

    fn ordered_counts(&self, filter: Option<usize>) -> impl Iterator<Item = (u64, usize)> {
        let mut items: Vec<_> = self
            .attributes
            .iter()
            .filter_map(|(&addr, row)| {
                let rank = row.block_order?;
                filter
                    .is_none_or(|n| row.block_count == n)
                    .then_some((rank, addr, row.block_count))
            })
            .collect();
        items.sort_unstable_by_key(|&(rank, ..)| rank);
        items.into_iter().map(|(_, addr, count)| (addr, count))
    }

    /// An absent function is distinct from an active function with unknown status.
    pub(crate) fn jump_status(&self, addr: u64) -> Option<Option<bool>> {
        match self.attributes.get(&addr) {
            Some(a) => a.active.then_some(a.returning),
            None => self.addrs.contains(&addr).then_some(Some(true)),
        }
    }

    /// A missing callee, like an undecided one, cannot justify a conclusion.
    pub(crate) fn active_status(&self, addr: u64) -> Option<bool> {
        self.jump_status(addr).flatten()
    }

    fn matching_status(&self, status: Option<bool>) -> Vec<u64> {
        let mut addrs: Vec<_> = self
            .attributes
            .iter()
            .filter_map(|(&addr, a)| (a.returning == status).then_some(addr))
            .collect();
        addrs.sort_unstable();
        addrs
    }
}

impl FunctionIndex {
    pub(crate) fn shared_binary_name(&self, addr: u64) -> Option<Option<Arc<str>>> {
        let (_, (end, name)) = self.binnames.range(..=addr).next_back()?;
        (addr < *end).then(|| name.clone())
    }

    pub(crate) fn add_generated(&mut self, addr: u64, signature: Option<String>) {
        let state = self.labels.set_signature(addr, signature);
        if !self.has_sub_labels && !state.generated && !self.names.contains_key(&addr) {
            state.generated = true;
        } else {
            self.name_changed(addr, None, &format!("sub_{addr:x}"));
        }
    }

    pub(crate) fn reserve_labels(&mut self, count: usize) {
        let states = &mut self.labels.states;
        states.reserve(count.saturating_sub(states.len()));
    }

    pub(crate) fn reserve_functions(&mut self, count: usize) {
        self.attributes.reserve(count);
        self.labels.states.reserve(count);
    }

    /// Build the independent indexes concurrently inside a worker pool.
    pub(crate) fn index_recovered(&mut self, rows: &[IndexRow<'_>]) {
        self.fill_recovered(rows, true);
    }

    /// Build the same indexes on the caller without starting the global pool.
    pub(crate) fn index_recovered_serial(&mut self, rows: &[IndexRow<'_>]) {
        self.fill_recovered(rows, false);
    }

    // Each ordered map sees the records in creation order. Only the address set sorts.
    fn fill_recovered(&mut self, rows: &[IndexRow<'_>], parallel: bool) {
        let mut membership = Self {
            addrs: std::mem::take(&mut self.addrs),
            changes: std::mem::take(&mut self.changes),
            ..Default::default()
        };
        let mut next_count = self.next_count;
        let mut attributes = std::mem::take(&mut self.attributes);
        let mut add_addresses = || {
            if membership.addrs.is_empty() && !membership.changes.enabled {
                membership.addrs = rows.iter().map(|f| f.addr).collect();
            } else {
                for f in rows {
                    membership.add(f.addr);
                }
            }
        };
        let mut add_attributes = || {
            for f in rows {
                attributes
                    .entry(f.addr)
                    .or_insert_with(|| Attributes::new(true))
                    .recover(true, f.flags, f.returning, f.blocks, &mut next_count);
            }
        };
        let mut add_names = || {
            for f in rows {
                let Some(f) = f.object else {
                    if let Some(meta) = f.stored {
                        self.set_size_info(f.addr, meta.size, meta.cyclomatic_complexity);
                        if let Some(name) = meta.name.as_deref() {
                            self.labels.set_signature(f.addr, None);
                            self.name_changed(f.addr, None, name);
                            continue;
                        }
                    }
                    self.add_generated(f.addr, None);
                    continue;
                };
                if matches!(f.name, FuncName::Generated(a) if a == f.addr) {
                    self.add_generated(f.addr, f.get_from_signature().map(str::to_owned));
                } else {
                    self.labels
                        .set_signature(f.addr, f.get_from_signature().map(str::to_owned));
                    self.name_changed(f.addr, None, &f.name());
                }
            }
        };
        if parallel {
            rayon::scope(|scope| {
                scope.spawn(|_| add_addresses());
                scope.spawn(|_| add_attributes());
                add_names();
            });
        } else {
            add_addresses();
            add_attributes();
            add_names();
        }
        self.addrs = membership.addrs;
        self.changes = membership.changes;
        self.next_count = next_count;
        self.attributes = attributes;
    }

    fn default_addr(name: &str) -> Option<u64> {
        let hex = name.strip_prefix("sub_")?;
        if (hex.len() > 1 && hex.starts_with('0'))
            || !hex.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
        {
            return None;
        }
        u64::from_str_radix(hex, 16).ok()
    }

    fn implicit_addr(&self, name: &str) -> Option<u64> {
        Self::default_addr(name).filter(|&a| self.labels.is_generated(a))
    }

    fn index_name(&mut self, name: Arc<str>, addr: u64) {
        self.has_sub_labels |= name.starts_with("sub_");
        // A label or bulk-loaded alias may have the same spelling as an
        // existing default name. Preserve the original insertion order.
        if let Some(first) = self.implicit_addr(&name) {
            self.labels.states.get_mut(&first).unwrap().generated = false;
            self.names.insert(first, name.clone());
            self.name_to_addrs.insert(
                name.clone(),
                NameAddrs {
                    first,
                    others: None,
                },
            );
        }
        self.name_to_addrs
            .entry(name)
            .and_modify(|addrs| addrs.insert(addr))
            .or_insert(NameAddrs {
                first: addr,
                others: None,
            });
    }

    fn remove_name_addr(&mut self, name: &str, addr: u64) {
        if self
            .name_to_addrs
            .get_mut(name)
            .is_some_and(|addrs| addrs.remove_and_check_empty(addr))
        {
            self.name_to_addrs.remove(name);
        }
    }

    fn current_addrs(&self, name: &str) -> impl Iterator<Item = u64> + '_ {
        self.implicit_addr(name).into_iter().chain(
            self.name_to_addrs
                .get(name)
                .into_iter()
                .flat_map(NameAddrs::iter),
        )
    }
}

#[pymethods]
impl FunctionIndex {
    #[new]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn copy(&self) -> Self {
        self.clone()
    }

    // --- ordered addresses ----------------------------------------------------------------------

    /// Returns True if the address is new.
    pub fn add(&mut self, addr: u64) -> bool {
        let new = self.addrs.insert(addr);
        if new {
            if let Some(a) = self.attributes.get_mut(&addr) {
                a.active = true;
            }
            self.changes.record(addr, true);
        }
        new
    }

    /// Returns True if the address was present.
    pub fn discard(&mut self, addr: u64) -> bool {
        let present = self.addrs.remove(&addr);
        if present {
            if let Some(a) = self.attributes.get_mut(&addr) {
                a.active = false;
            }
            self.changes.record(addr, false);
        }
        present
    }

    /// Also starts a new change log: cursors taken before are invalid.
    pub fn clear_addrs(&mut self) {
        self.addrs.clear();
        for a in self.attributes.values_mut() {
            a.active = false;
        }
        self.changes = ChangeLog::default();
    }

    /// Starts logging address changes (if not yet) and returns the current `(epoch, position)`.
    pub fn changes_cursor(&mut self) -> ChangeCursor {
        self.changes.cursor()
    }

    /// `(added, removed, new_cursor)`: the net address changes since `cursor`, in ascending order. None if the
    /// cursor belongs to another epoch (the index was copied or cleared since); the caller then reloads in full.
    pub fn changes_since(&self, cursor: ChangeCursor) -> Option<NetChanges> {
        self.changes.since(cursor)
    }

    pub fn __contains__(&self, addr: &Bound<'_, PyAny>) -> bool {
        match addr.extract::<u64>() {
            Ok(a) => self.contains_addr(a),
            Err(_) => false,
        }
    }

    pub fn __len__(&self) -> usize {
        self.addrs.len()
    }

    pub fn addrs(&self) -> Vec<u64> {
        self.addrs.iter().copied().collect()
    }

    /// The smallest address greater than `addr` (or the smallest address if `addr` is None). Iterating with it
    /// sees insertions after the current position and skips removed addresses.
    #[pyo3(signature = (addr=None))]
    pub fn next_addr(&self, addr: Option<u64>) -> Option<u64> {
        match addr {
            None => self.addrs.first().copied(),
            Some(a) => self
                .addrs
                .range((RangeBound::Excluded(a), RangeBound::Unbounded))
                .next()
                .copied(),
        }
    }

    pub fn floor(&self, addr: u64) -> Option<u64> {
        self.addrs.range(..=addr).next_back().copied()
    }

    pub fn ceiling(&self, addr: u64) -> Option<u64> {
        self.addrs.range(addr..).next().copied()
    }

    /// `SortedList.irange`
    #[pyo3(signature = (minimum=None, maximum=None, inclusive=(true, true), reverse=false))]
    pub fn irange(
        &self,
        minimum: Option<u64>,
        maximum: Option<u64>,
        inclusive: (bool, bool),
        reverse: bool,
    ) -> Vec<u64> {
        if let (Some(a), Some(b)) = (minimum, maximum)
            && (a > b || (a == b && !(inclusive.0 && inclusive.1)))
        {
            return Vec::new();
        }
        let lo = match (minimum, inclusive.0) {
            (None, _) => RangeBound::Unbounded,
            (Some(m), true) => RangeBound::Included(m),
            (Some(m), false) => RangeBound::Excluded(m),
        };
        let hi = match (maximum, inclusive.1) {
            (None, _) => RangeBound::Unbounded,
            (Some(m), true) => RangeBound::Included(m),
            (Some(m), false) => RangeBound::Excluded(m),
        };
        let it = self.addrs.range((lo, hi)).copied();
        if reverse {
            it.rev().collect()
        } else {
            it.collect()
        }
    }

    // --- returning status -----------------------------------------------------------------------

    pub fn set_returning(&mut self, addr: u64, v: Option<bool>) {
        if let Some(a) = self.attributes.get_mut(&addr) {
            if a.flags.is_none() && a.block_order.is_none() && v == Some(true) {
                self.attributes.remove(&addr);
            } else {
                a.returning = v;
            }
        } else if v != Some(true) {
            self.attributes.insert(
                addr,
                Attributes {
                    returning: v,
                    ..Attributes::new(self.addrs.contains(&addr))
                },
            );
        }
    }

    pub fn is_nonreturning(&self, addr: u64) -> bool {
        self.status(addr) == Some(false)
    }

    /// Apply a run of known-positive results in the same order as the
    /// Function.is_alignment setter, including its clean no-op case.
    #[pyo3(signature=(funcs,flag,rows=None))]
    fn mark_alignments(
        &mut self,
        funcs: &Bound<'_, PyList>,
        flag: u8,
        mut rows: Option<&mut FunctionRows>,
    ) -> PyResult<()> {
        for obj in funcs.iter() {
            update_core(&obj, rows.as_deref_mut(), |f| self.mark_alignment(f, flag))?;
        }
        Ok(())
    }

    /// The resident passes encounter long runs of ordinary private
    /// records. Validate the whole run before the first LRU or flag
    /// change. Any published, duplicate or borrowed record can still
    /// go through the manager's usual checked lookup.
    fn _mark_staged_alignments(
        &mut self,
        data: &Bound<'_, PyDict>,
        order: &Bound<'_, PyDict>,
        addresses: &Bound<'_, PyList>,
        flag: u8,
    ) -> PyResult<bool> {
        if !data.is_exact_instance_of::<PyDict>() || !order.is_exact_instance_of::<PyDict>() {
            return Ok(false);
        }
        let mut selected = Vec::with_capacity(addresses.len());
        for key in addresses.iter() {
            let Some(obj) = data.get_item(&key)? else {
                return Ok(false);
            };
            let Ok(core) = obj.cast_exact::<FunctionCore>() else {
                return Ok(false);
            };
            let Ok(f) = core.try_borrow_mut() else {
                return Ok(false);
            };
            selected.push(f);
        }
        Self::_touch_all(order, addresses)?;
        for mut f in selected {
            self.mark_alignment(&mut f, flag);
        }
        Ok(true)
    }

    /// Commit the batch in order only if all decisions are local. A call
    /// to the unresolved target can require reachability through other
    /// functions, so leave the original order and LRU intact in that case.
    #[pyo3(signature = (funcs, unresolved=None,rows=None))]
    fn finish_returns(
        &mut self,
        funcs: &Bound<'_, PyList>,
        unresolved: Option<u64>,
        mut rows: Option<&mut FunctionRows>,
    ) -> PyResult<bool> {
        let mut results = Vec::with_capacity(funcs.len());
        for obj in funcs.iter() {
            let f = CoreRef::read(&obj, rows.as_deref())?;
            if f.returning.is_some() {
                results.push(None);
                continue;
            }
            let graph = f
                .graph
                .as_ref()
                .ok_or_else(|| PyValueError::new_err("missing graph"))?
                .read(funcs.py())?;
            let returns = graph.has_any_endpoint();
            if !returns && unresolved.is_some_and(|target| graph.has_call_to(target)) {
                return Ok(false);
            }
            results.push(Some(returns));
        }
        for (obj, result) in funcs.iter().zip(results) {
            if result.is_some() {
                update_core(&obj, rows.as_deref_mut(), |f| {
                    f.returning = result;
                    f.dirty = true;
                    self.set_returning(f.addr, result);
                })?;
            }
        }
        Ok(true)
    }

    pub fn is_returning_unknown(&self, addr: u64) -> bool {
        self.status(addr).is_none()
    }

    pub fn nonreturning_addrs(&self) -> Vec<u64> {
        self.matching_status(Some(false))
    }

    pub fn unknown_returning_addrs(&self) -> Vec<u64> {
        self.matching_status(None)
    }

    // --- block counts ---------------------------------------------------------------------------

    pub fn set_block_count(&mut self, addr: u64, count: usize) {
        self.attributes
            .entry(addr)
            .or_insert_with(|| Attributes::new(self.addrs.contains(&addr)))
            .set_count(count, &mut self.next_count);
    }

    pub fn block_count(&self, addr: u64) -> Option<usize> {
        let row = self.attributes.get(&addr)?;
        row.block_order.map(|_| row.block_count)
    }

    /// Live addresses only, in the same order as the function map's cursor.
    fn active_addrs_with_block_count(&self, count: usize) -> Vec<u64> {
        // The count lives with membership. Scan those rows once and
        // order only matches, without probing the map for every address.
        let mut matches: Vec<_> = self
            .attributes
            .iter()
            .filter_map(|(&addr, row)| {
                (row.active && row.block_order.is_some() && row.block_count == count)
                    .then_some(addr)
            })
            .collect();
        matches.sort_unstable();
        matches
    }

    /// The block counts as a dict, in insertion order.
    pub fn block_counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (a, c) in self.ordered_counts(None) {
            d.set_item(a, c)?;
        }
        Ok(d)
    }

    pub fn addrs_with_block_count<'py>(
        &self,
        py: Python<'py>,
        count: usize,
    ) -> PyResult<Bound<'py, PySet>> {
        set_of(py, self.ordered_counts(Some(count)).map(|(a, _)| a))
    }

    // --- names ----------------------------------------------------------------------------------

    /// `FunctionManager.function_name_changed`
    #[pyo3(signature = (addr, old_name, new_name))]
    pub fn name_changed(&mut self, addr: u64, old_name: Option<&str>, new_name: &str) {
        if let Some(state) = self.labels.states.get_mut(&addr)
            && std::mem::take(&mut state.generated)
        {
            // Replacing the forward entry without supplying its old name
            // leaves the previous reverse entry intact, as for named labels.
            if old_name.and_then(Self::default_addr) != Some(addr) {
                self.index_name(Arc::from(format!("sub_{addr:x}")), addr);
            }
        }
        if let Some(old) = old_name {
            self.remove_name_addr(old, addr);
            self.old_name_to_addrs
                .entry(old.to_owned())
                .or_default()
                .insert(addr);
        }
        if Self::default_addr(new_name) == Some(addr) && !self.name_to_addrs.contains_key(new_name)
        {
            self.names.remove(&addr);
            self.labels.states.entry(addr).or_default().generated = true;
            return;
        }
        let name = Arc::<str>::from(new_name);
        self.index_name(name.clone(), addr);
        self.names.insert(addr, name);
    }

    /// Adds an address under a name without touching the address-to-name cache (bulk loading).
    pub fn add_name_addr(&mut self, name: &str, addr: u64) {
        self.index_name(Arc::from(name), addr);
    }

    /// Adds an address under a previous name.
    pub fn add_old_name_addr(&mut self, name: &str, addr: u64) {
        self.old_name_to_addrs
            .entry(name.to_owned())
            .or_default()
            .insert(addr);
    }

    pub fn name(&self, addr: u64) -> Option<Cow<'_, str>> {
        if let Some(name) = self.names.get(&addr) {
            Some(Cow::Borrowed(name.as_ref()))
        } else {
            self.labels
                .is_generated(addr)
                .then(|| Cow::Owned(format!("sub_{addr:x}")))
        }
    }

    /// Addresses of the functions named `name` (and, optionally, previously named `name`), in ascending order.
    #[pyo3(signature = (name, check_previous_names=false))]
    pub fn addrs_by_name(&self, name: &str, check_previous_names: bool) -> Vec<u64> {
        let mut out: Vec<_> = self.current_addrs(name).collect();
        if check_previous_names {
            out.extend(
                self.old_name_to_addrs
                    .get(name)
                    .into_iter()
                    .flatten()
                    .copied(),
            );
            out.sort_unstable();
            out.dedup();
        } else {
            out.sort_unstable();
        }
        out
    }

    /// The same addresses as a set: the current-name set or, with previous names, the previous-name set updated
    /// with the current-name set, each in insertion order.
    #[pyo3(signature = (name, check_previous_names=false))]
    pub fn addrs_by_name_set<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        check_previous_names: bool,
    ) -> PyResult<Bound<'py, PySet>> {
        let cur = self.current_addrs(name);
        if check_previous_names {
            set_of(
                py,
                self.old_name_to_addrs
                    .get(name)
                    .into_iter()
                    .flatten()
                    .copied()
                    .chain(cur),
            )
        } else {
            set_of(py, cur)
        }
    }

    // --- signature sources ----------------------------------------------------------------------

    #[pyo3(signature = (addr, from_signature))]
    pub fn set_from_signature(&mut self, addr: u64, from_signature: Option<String>) {
        self.labels.set_signature(addr, from_signature);
    }

    pub fn from_signature(&self, addr: u64) -> Option<&str> {
        self.labels.signatures.get(&addr).map(String::as_str)
    }

    pub fn addrs_from_signature<'py>(
        &self,
        py: Python<'py>,
        from_signature: &str,
    ) -> PyResult<Bound<'py, PySet>> {
        set_of(py, self.labels.matching(from_signature))
    }

    // --- key functions --------------------------------------------------------------------------

    pub fn add_key_func(&mut self, func_type: &str, addr: u64) {
        self.key_funcs
            .entry(func_type.to_owned())
            .or_default()
            .insert(addr);
    }

    pub fn key_func_addrs<'py>(
        &self,
        py: Python<'py>,
        func_type: &str,
    ) -> PyResult<Bound<'py, PySet>> {
        set_of(
            py,
            self.key_funcs.get(func_type).into_iter().flatten().copied(),
        )
    }

    pub fn key_funcs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (t, addrs) in &self.key_funcs {
            d.set_item(t, set_of(py, addrs.iter().copied())?)?;
        }
        Ok(d)
    }

    /// Indexes every `is_<type>` entry of an info dict whose value is True.
    pub fn index_info(&mut self, addr: u64, info: &Bound<'_, PyDict>) -> PyResult<()> {
        for (k, v) in info.iter() {
            let Ok(key) = k.extract::<&str>() else {
                continue;
            };
            if let Some(t) = key.strip_prefix("is_")
                && v.is_exact_instance_of::<PyBool>()
                && v.is_truthy()?
            {
                self.add_key_func(t, addr);
            }
        }
        Ok(())
    }

    // --- flags ----------------------------------------------------------------------------------

    /// The FLAG_* bits of a function, or None if the function's flags were never recorded.
    pub fn flags(&self, addr: u64) -> Option<u8> {
        self.attributes.get(&addr).and_then(|a| a.flags)
    }

    pub fn set_flags(&mut self, addr: u64, flags: u8) {
        self.attributes
            .entry(addr)
            .or_insert_with(|| Attributes::new(self.addrs.contains(&addr)))
            .flags = Some(flags);
    }

    /// Sets or clears one flag of a function whose flags are recorded.
    pub fn set_flag(&mut self, addr: u64, flag: u8, v: bool) {
        if let Some(f) = self
            .attributes
            .get_mut(&addr)
            .and_then(|a| a.flags.as_mut())
        {
            if v {
                *f |= flag;
            } else {
                *f &= !flag;
            }
        }
    }

    // --- sizes ----------------------------------------------------------------------------------

    /// The recorded (size, cyclomatic complexity) of a function, or None.
    pub fn size_info(&self, addr: u64) -> Option<(u64, i64)> {
        self.size_info.get(&addr).copied()
    }

    pub fn set_size_info(&mut self, addr: u64, size: u64, complexity: i64) {
        self.size_info.insert(addr, (size, complexity));
    }

    /// Partition a fully resident chunk before changing the LRU. Keep
    /// the original keys for the touches and retain only candidate graphs.
    /// Custom records must use the Python properties and lookup path.
    #[staticmethod]
    #[pyo3(signature=(data,addresses,cls,manager,rows=None))]
    fn _alignment_chunk<'py>(
        data: &Bound<'py, PyDict>,
        addresses: &Bound<'py, PyList>,
        cls: &Bound<'py, PyType>,
        manager: &Bound<'py, PyAny>,
        rows: Option<&FunctionRows>,
    ) -> PyResult<Option<AlignmentChunk<'py>>> {
        let mut skipped = Vec::new();
        let mut candidates = Vec::with_capacity(addresses.len());
        let mut graphs = Vec::with_capacity(addresses.len());
        for key in addresses.iter() {
            let Some(obj) = data.get_item(&key)? else {
                return Ok(None);
            };
            if !(rows.is_some() && obj.is_exact_instance_of::<pyo3::types::PyInt>())
                && !obj.is_exact_instance_of::<FunctionCore>()
                && (!obj.get_type().is(cls)
                    || !obj
                        .getattr(intern!(data.py(), "_function_manager"))?
                        .is(manager))
            {
                return Ok(None);
            }
            let f = CoreRef::read(&obj, rows)?;
            if f.is_simprocedure || f.is_syscall || f.is_plt {
                skipped.push(key);
            } else {
                candidates.push(key);
                graphs.push(obj);
            }
        }
        Ok(Some((skipped, candidates, graphs)))
    }

    /// A new batch needs only insertion order until its first spill.
    /// Move an integer key to the end under the GIL. Keep the ordinary
    /// OrderedDict for stale, public or already evicting maps.
    #[staticmethod]
    pub(crate) fn _touch_order(order: &Bound<'_, PyDict>, addr: &Bound<'_, PyAny>) -> PyResult<()> {
        if !order.is_exact_instance_of::<PyDict>() {
            return Err(PyValueError::new_err("expected a private insertion order"));
        }
        order.del_item(addr)?;
        order.set_item(addr, order.py().None())
    }

    #[staticmethod]
    fn _touch_all(order: &Bound<'_, PyDict>, addresses: &Bound<'_, PyList>) -> PyResult<()> {
        if !order.is_exact_instance_of::<PyDict>() {
            return Err(PyValueError::new_err("expected a private insertion order"));
        }
        let none = order.py().None();
        for key in addresses.iter() {
            order.del_item(&key)?;
            order.set_item(&key, &none)?;
        }
        Ok(())
    }

    /// Select a full batch from the first, private recovery map. Check
    /// every entry before changing the LRU. Stale keys, clean records
    /// and subclasses need the ordinary per-function eviction path.
    #[pyo3(signature=(data, order, count, cls, rows=None))]
    fn _initial_victims<'py>(
        &mut self,
        data: &Bound<'py, PyDict>,
        order: &Bound<'py, PyAny>,
        count: usize,
        cls: &Bound<'py, PyType>,
        rows: Option<&mut FunctionRows>,
    ) -> PyResult<Option<Victims<'py>>> {
        if count > data.len() || count > order.len()? {
            return Ok(None);
        }
        enum Victim<'py> {
            Row(usize),
            Object(PyRefMut<'py, FunctionCore>),
        }
        impl Victim<'_> {
            fn core<'a>(&'a self, rows: &'a FunctionRows) -> &'a FunctionCore {
                match self {
                    Self::Row(i) => &rows.rows[*i],
                    Self::Object(f) => f,
                }
            }
        }
        let mut empty = FunctionRows::default();
        let rows = rows.unwrap_or(&mut empty);
        let mut selected = Vec::with_capacity(count);
        for key in order.try_iter()?.take(count) {
            let key = key?;
            if !key.is_exact_instance_of::<pyo3::types::PyInt>() {
                return Ok(None);
            }
            let Some(obj) = data.get_item(&key)? else {
                return Ok(None);
            };
            let victim = if obj.is_exact_instance_of::<pyo3::types::PyInt>() {
                let i = obj.extract()?;
                rows.get(i)?;
                Victim::Row(i)
            } else {
                if !obj.is_exact_instance_of::<FunctionCore>()
                    && (!obj.get_type().is(cls)
                        || obj.getattr(intern!(data.py(), "_block_ids"))?.is_truthy()?)
                {
                    // The Python eviction loop pins functions with interned block IDs.
                    return Ok(None);
                }
                let Ok(f) = obj.cast::<FunctionCore>()?.try_borrow_mut() else {
                    return Ok(None);
                };
                Victim::Object(f)
            };
            let f = victim.core(rows);
            if !f.dirty || f.graph.is_none() || key.extract::<u64>().ok() != Some(f.addr) {
                return Ok(None);
            }
            selected.push((key, obj, victim));
        }
        if selected.len() != count {
            return Ok(None);
        }
        // Keep the validated borrows through size collection. The
        // general path would first construct a Python list just to
        // unpack each item and acquire another guard on the same core.
        let ordered = self.eviction_order(
            data.py(),
            selected.iter().map(|(_, _, f)| f.core(rows)),
            true,
        )?;
        let mut addresses = Vec::with_capacity(count);
        for (key, _, f) in &mut selected {
            // OrderedDict has its own deletion slot.
            order.del_item(&*key)?;
            let f = match f {
                Victim::Row(i) => &mut rows.rows[*i],
                Victim::Object(f) => &mut **f,
            };
            f.evicted = true;
            f.dirty = false;
            addresses.push(key.clone());
        }
        if let Some(order) = ordered {
            let mut keys = Vec::with_capacity(count);
            let mut sorted = Vec::with_capacity(count);
            for (key, i) in order {
                keys.push(PyBytes::new(data.py(), key.as_bytes()));
                sorted.push(selected[i].1.clone());
            }
            return Ok(Some((addresses, sorted, Some(keys))));
        }
        let records = selected.into_iter().map(|(_, obj, _)| obj).collect();
        Ok(Some((addresses, records, None)))
    }

    /// Compute the cached properties before the LRU drops its graph references.
    /// Workers borrow plain graphs, leaving the Python functions and the
    /// insertion of results into the shared index on the calling thread.
    #[pyo3(signature = (funcs, *, first_write=false))]
    fn prepare_eviction<'py>(
        &mut self,
        funcs: &Bound<'py, PyList>,
        first_write: bool,
    ) -> PyResult<Option<InitialWrite<'py>>> {
        let functions: Vec<_> = funcs
            .iter()
            .map(|obj| Ok::<_, PyErr>(obj.cast::<FunctionCore>()?.try_borrow()?))
            .collect::<PyResult<_>>()?;
        if let Some(order) =
            self.eviction_order(funcs.py(), functions.iter().map(|f| &**f), first_write)?
        {
            let mut keys = Vec::with_capacity(order.len());
            let mut sorted = Vec::with_capacity(order.len());
            for (key, i) in order {
                keys.push(PyBytes::new(funcs.py(), key.as_bytes()));
                sorted.push(funcs.get_item(i)?);
            }
            return Ok(Some((keys, sorted)));
        }
        Ok(None)
    }

    pub fn discard_size_info(&mut self, addr: u64) {
        self.size_info.remove(&addr);
    }

    // --- function addition and removal ----------------------------------------------------------

    /// `FunctionManager._function_added` for the cached parts: returning status, block count, signature source
    /// name and flags. Key functions are indexed separately (index_info).
    #[pyo3(signature = (addr, returning, block_count, from_signature, name, flags))]
    pub fn function_added(
        &mut self,
        addr: u64,
        returning: Option<bool>,
        block_count: usize,
        from_signature: Option<String>,
        name: &str,
        flags: u8,
    ) {
        let active = self.addrs.contains(&addr);
        self.attributes
            .entry(addr)
            .or_insert_with(|| Attributes::new(active))
            .recover(active, flags, returning, block_count, &mut self.next_count);
        self.labels.set_signature(addr, from_signature);
        self.name_changed(addr, None, name);
    }

    /// The cache part of `FunctionManager.__delitem__`.
    pub fn function_removed(&mut self, addr: u64, previous_names: Vec<String>) {
        self.attributes.remove(&addr);
        if let Some(name) = self.names.remove(&addr) {
            self.remove_name_addr(&name, addr);
        }
        self.labels.remove(addr);
        self.size_info.remove(&addr);
        for old in previous_names {
            if let Some(s) = self.old_name_to_addrs.get_mut(&old) {
                s.shift_remove(&addr);
            }
        }
        for addrs in self.key_funcs.values_mut() {
            addrs.shift_remove(&addr);
        }
    }

    /// Drops every cache, keeping the addresses.
    pub fn clear_caches(&mut self) {
        let addrs = std::mem::take(&mut self.addrs);
        let changes = std::mem::take(&mut self.changes);
        *self = Self::default();
        self.addrs = addrs;
        self.changes = changes;
    }

    // --- binary names and PLT stubs -------------------------------------------------------------

    /// `(True, name)` if `addr` is in a cached object range, else `(False, None)`.
    pub fn binary_name_cached(&self, addr: u64) -> (bool, Option<&str>) {
        match self.binnames.range(..=addr).next_back() {
            Some((_, (max_addr, name))) if addr < *max_addr => (true, name.as_deref()),
            _ => (false, None),
        }
    }

    #[pyo3(signature = (min_addr, max_addr, name))]
    pub fn cache_binary_name(&mut self, min_addr: u64, max_addr: u64, name: Option<String>) {
        self.binnames
            .insert(min_addr, (max_addr, name.map(Arc::from)));
    }

    /// None if no cached object range contains `addr`; otherwise whether `addr` is a known PLT stub.
    pub fn plt_cached(&self, addr: u64) -> Option<bool> {
        match self.plt_ranges.range(..=addr).next_back() {
            Some((_, &max_addr)) if addr < max_addr => Some(self.plt_addrs.contains(&addr)),
            _ => None,
        }
    }

    pub fn is_plt_addr(&self, addr: u64) -> bool {
        self.plt_addrs.contains(&addr)
    }

    /// Caches an object range and, for objects with PLT information, its stubs.
    #[pyo3(signature = (min_addr, max_addr, plt_addrs=None))]
    pub fn cache_plt_range(&mut self, min_addr: u64, max_addr: u64, plt_addrs: Option<Vec<u64>>) {
        self.plt_ranges.entry(min_addr).or_insert(max_addr);
        if let Some(stubs) = plt_addrs {
            self.plt_addrs.extend(stubs);
        }
    }

    fn __repr__(&self) -> String {
        format!("<FunctionIndex: {} functions>", self.addrs.len())
    }
}

pub fn function_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(spill::encode_functions, m)?)?;
    m.add_class::<spill::SpillTable>()?;
    m.add_class::<FunctionRows>()?;
    m.add_class::<FunctionCore>()?;
    m.add_class::<FunctionIndex>()?;
    m.add_function(wrap_pyfunction!(new_change_epoch, m)?)?;
    m.add_function(wrap_pyfunction!(
        crate::function_record_encode::encode_function_record,
        m
    )?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spill_keys_sort_like_decimal_bytes() {
        let values = [u64::MAX, 42, 1, 10, 0, 1000000, 100, 11, 20, 1 << 63, 9, 42];
        let mut expected = values.map(|addr| addr.to_string().into_bytes());
        expected.sort_unstable();
        let mut keys = values.map(SpillKey::new);
        keys.sort_unstable();
        assert_eq!(keys.map(|k| k.as_bytes().to_vec()), expected);
    }

    #[test]
    fn name_registration_does_not_reserve_a_signature_position() {
        let mut index = FunctionIndex::new();
        index.name_changed(2, None, "sub_2");
        index.add_generated(3, None);
        index.set_from_signature(2, Some("lib".to_string()));
        index.set_from_signature(3, Some("lib".to_string()));
        assert_eq!(index.labels.matching("lib"), [3, 2]);
        index.name_changed(3, Some("sub_3"), "alias");
        assert_eq!(index.name(3).as_deref(), Some("alias"));
        assert_eq!(index.labels.matching("lib"), [3, 2]);
        index.function_removed(2, Vec::new());
        assert_eq!(index.name(2), None);
        index.add_generated(2, Some("lib".to_string()));
        assert_eq!(index.name(2).as_deref(), Some("sub_2"));
        assert_eq!(index.labels.matching("lib"), [3, 2]);
    }

    #[test]
    fn signature_order_includes_initially_unlabeled_entries() {
        let mut s = LabelIndex::default();
        s.set_signature(20, None);
        s.set_signature(10, Some("a".to_owned()));
        s.set_signature(20, Some("a".to_owned()));
        assert_eq!(s.matching("a"), [20, 10]);
        s.set_signature(20, None);
        assert_eq!(s.matching("a"), [10]);
        s.set_signature(20, Some("b".to_owned()));
        assert_eq!(s.matching("b"), [20]);
        s.remove(20);
        s.set_signature(20, Some("a".to_owned()));
        assert_eq!(s.matching("a"), [10, 20]);
        assert!(s.matching("b").is_empty());
    }

    #[test]
    fn block_count_order_survives_independent_status_and_membership_edits() {
        let mut idx = FunctionIndex::default();
        idx.set_returning(2, None);
        idx.set_flags(5, 1);
        idx.add(9);
        assert_eq!(idx.block_count(2), None);
        idx.set_block_count(9, usize::MAX);
        idx.set_block_count(2, 0);
        idx.set_returning(2, Some(true));
        idx.set_block_count(5, 0);
        idx.set_block_count(9, 4);
        assert_eq!(idx.block_count(2), Some(0));
        assert!(!idx.contains_addr(2));
        assert_eq!(
            idx.ordered_counts(None).collect::<Vec<_>>(),
            [(9, 4), (2, 0), (5, 0)]
        );
        assert!(idx.active_addrs_with_block_count(0).is_empty());
        idx.add(5);
        idx.add(2);
        idx.add(7); // no count yet
        assert_eq!(idx.active_addrs_with_block_count(0), [2, 5]);
        idx.discard(2);
        assert_eq!(idx.active_addrs_with_block_count(0), [5]);
        idx.function_removed(2, vec![]);
        idx.set_block_count(2, 0);
        assert_eq!(
            idx.ordered_counts(Some(0)).collect::<Vec<_>>(),
            [(5, 0), (2, 0)]
        );
    }

    #[test]
    fn recovered_indexes_keep_insertion_order_and_live_cursors() {
        let funcs = [30, 10, 20].map(|addr| FunctionCore {
            addr,
            name: FuncName::Text("shared".into()),
            returning: (addr != 10).then_some(addr == 30),
            origin: (addr == 10).then(|| {
                Box::new(PrototypeOrigin {
                    signature: Some("flirt".into()),
                    library: None,
                })
            }),
            ..Default::default()
        });
        let rows = funcs.each_ref().map(|f| IndexRow::new(f, 1, 2));
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        for parallel in [false, true] {
            for track in [false, true] {
                let mut idx = FunctionIndex::default();
                let cursor = track.then(|| idx.changes_cursor());
                if parallel {
                    pool.install(|| idx.index_recovered(&rows));
                } else {
                    idx.index_recovered_serial(&rows);
                }
                assert_eq!(idx.addrs(), [10, 20, 30]);
                assert_eq!(
                    idx.current_addrs("shared").collect::<Vec<_>>(),
                    [30, 10, 20]
                );
                assert_eq!(
                    idx.ordered_counts(None).map(|p| p.0).collect::<Vec<_>>(),
                    [30, 10, 20]
                );
                assert_eq!(idx.from_signature(10), Some("flirt"));
                assert_eq!(idx.flags(10), Some(2));
                assert!(idx.is_returning_unknown(10));
                assert!(idx.is_nonreturning(20));
                if let Some(c) = cursor {
                    let (added, removed, _) = idx.changes_since(c).unwrap();
                    assert_eq!(added, [10, 20, 30]);
                    assert!(removed.is_empty());
                }
            }
        }
    }

    #[test]
    fn address_membership_and_cached_properties_can_change_independently() {
        let mut index = FunctionIndex::default();
        index.set_returning(5, Some(false));
        index.set_flags(5, 0xff);
        index.set_returning(3, None);
        index.set_returning(2, None);
        assert_eq!(index.active_status(5), None);
        assert_eq!(index.status(5), Some(false));
        assert!(!index.contains_addr(5));
        assert_eq!(index.unknown_returning_addrs(), [2, 3]);
        index.add(5);
        assert_eq!(index.active_status(5), Some(false));
        index.discard(5);
        assert_eq!(index.flags(5), Some(0xff));
        assert_eq!(index.nonreturning_addrs(), [5]);
        assert_eq!(index.active_status(5), None);
        index.add(5);
        index.clear_addrs();
        assert!(!index.contains_addr(5));
        index.add(5);
        index.function_removed(5, vec![]);
        assert_eq!(index.active_status(5), Some(true));
        assert!(index.contains_addr(5));
        assert_eq!(index.flags(5), None);
        index.set_returning(2, Some(true));
        assert_eq!(index.unknown_returning_addrs(), [3]);
        index.clear_caches();
        assert!(index.contains_addr(5));
        assert!(index.unknown_returning_addrs().is_empty());
    }

    #[test]
    fn index_floor_ceiling_and_cursor() {
        let mut idx = FunctionIndex::new();
        for a in [0x30, 0x10, 0x20] {
            idx.add(a);
        }
        assert_eq!(idx.floor(0x1f), Some(0x10));
        assert_eq!(idx.floor(0x0f), None);
        assert_eq!(idx.ceiling(0x11), Some(0x20));
        assert_eq!(idx.ceiling(0x31), None);
        assert_eq!(idx.next_addr(None), Some(0x10));
        assert_eq!(idx.next_addr(Some(0x10)), Some(0x20));
        idx.discard(0x20);
        assert_eq!(idx.next_addr(Some(0x10)), Some(0x30));
        assert_eq!(
            idx.irange(Some(0x10), Some(0x30), (false, true), true),
            vec![0x30]
        );
    }

    #[test]
    fn change_log_net_changes_and_epochs() {
        let mut idx = FunctionIndex::new();
        idx.add(0x10);
        let c = idx.changes_cursor();
        idx.add(0x20);
        idx.add(0x30);
        idx.discard(0x30);
        idx.discard(0x10);
        idx.add(0x10);
        idx.discard(0x40);
        let (added, removed, c2) = idx.changes_since(c).unwrap();
        assert_eq!((added, removed), (vec![0x20], vec![]));
        idx.discard(0x20);
        assert_eq!(idx.changes_since(c2).unwrap().1, vec![0x20]);
        assert!(idx.copy().changes_since(c2).is_none());
        idx.clear_caches();
        assert!(idx.changes_since(c2).is_some());
        idx.clear_addrs();
        assert!(idx.changes_since(c2).is_none());
    }

    #[test]
    fn duplicate_names_keep_address_order_through_removal() {
        let mut idx = FunctionIndex::default();
        for addr in [30, 20, 30, 10, 20] {
            idx.name_changed(addr, None, "shared");
        }
        assert_eq!(
            idx.current_addrs("shared").collect::<Vec<_>>(),
            [30, 20, 10]
        );
        idx.name_changed(30, Some("shared"), "moved");
        idx.add_name_addr("shared", 30);
        idx.function_removed(10, Vec::new());
        assert_eq!(idx.current_addrs("shared").collect::<Vec<_>>(), [20, 30]);
        idx.function_removed(20, Vec::new());
        idx.remove_name_addr("shared", 30);
        assert!(!idx.name_to_addrs.contains_key("shared"));
        assert_eq!(idx.name(30).as_deref(), Some("moved"));
    }

    #[test]
    fn generated_names_survive_relocation_and_aliases() {
        let mut f = FunctionCore {
            name: FuncName::Generated(0xa),
            addr: 0xa,
            ..Default::default()
        };
        f.addr = 0xb;
        assert_eq!(f.raw_name(), "sub_a");
        f.set_raw_name("explicit".into());
        assert_eq!(f.name(), "explicit");

        let mut index = FunctionIndex::new();
        index.add_name_addr("entry", 1);
        index.add_generated(2, None);
        assert_eq!(index.addrs_by_name("sub_2", false), [2]);
        index.add_name_addr("sub_a", 3);
        index.add_generated(0xa, None);
        assert_eq!(index.current_addrs("sub_a").collect::<Vec<_>>(), [3, 0xa]);
    }

    #[test]
    fn default_names_and_explicit_aliases_keep_reverse_order() {
        let mut idx = FunctionIndex::new();
        for addr in [0, 0xab, u64::MAX] {
            let name = format!("sub_{addr:x}");
            idx.name_changed(addr, None, &name);
            assert_eq!(idx.name(addr).as_deref(), Some(name.as_str()));
            assert_eq!(idx.addrs_by_name(&name, false), [addr]);
        }
        assert!(idx.name_to_addrs.is_empty());
        for other in [
            "sub_00",
            "sub_0ab",
            "sub_aB",
            "sub_+ab",
            "sub_10000000000000000",
        ] {
            assert!(idx.addrs_by_name(other, false).is_empty());
        }
        idx.add_name_addr("sub_ab", 1);
        idx.name_changed(2, None, "sub_ab");
        assert_eq!(
            idx.current_addrs("sub_ab").collect::<Vec<_>>(),
            [0xab, 1, 2]
        );
        idx.name_changed(0xab, Some("sub_ab"), "foo");
        assert_eq!(idx.addrs_by_name("sub_ab", true), [1, 2, 0xab]);
        idx.name_changed(0xab, Some("foo"), "sub_ab");
        assert_eq!(
            idx.current_addrs("sub_ab").collect::<Vec<_>>(),
            [1, 2, 0xab]
        );
        idx.name_changed(0, Some("sub_0"), "zero");
        assert!(idx.addrs_by_name("sub_0", false).is_empty());
        assert_eq!(idx.addrs_by_name("sub_0", true), [0]);
        idx.function_removed(u64::MAX, Vec::new());
        assert!(idx.addrs_by_name("sub_ffffffffffffffff", false).is_empty());
    }

    #[test]
    fn name_changes_track_previous_names() {
        let mut idx = FunctionIndex::new();
        idx.name_changed(0x10, None, "a");
        idx.name_changed(0x10, Some("a"), "b");
        assert_eq!(idx.addrs_by_name("a", false), Vec::<u64>::new());
        assert_eq!(idx.addrs_by_name("a", true), vec![0x10]);
        assert_eq!(idx.name(0x10).as_deref(), Some("b"));
        idx.function_removed(0x10, vec!["a".into()]);
        assert!(idx.addrs_by_name("b", false).is_empty());
        assert_eq!(idx.addrs_by_name("a", true), Vec::<u64>::new());
    }
}
