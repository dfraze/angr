//! The returning fixpoint of CFGFast's scan: `CFGBase._analyze_function_features` and
//! `_determine_function_returning` over the RecoveryFunctions store, statement for statement.

use std::sync::atomic::{AtomicU64, Ordering};

use pyo3::prelude::*;
use pyo3::types::{PyDict, PySet, PyTuple, PyType};
use pyo3::{PyTraverseError, PyVisit, intern};
use rustc_hash::FxHashSet;

use crate::cfg::jobs::ScanState;
use crate::cfg::scan::LinearSweepState;
use crate::function_core::{CoreRef, FunctionCore, FunctionIndex, FunctionRows, update_core};
use crate::function_graph::{EdgeKind, FunctionGraph, NodeKind, Reach, SiteKind};
use crate::recovery_functions::{CallGraph, RecoveryFunctions, ScanGraph};

/// Both stages must interpret unresolved calls, fake returns, and reachable
/// exits identically. An absent callee needs a separate membership check:
/// the retout test uses only the two status flags, while reachability and
/// jump targets also test whether the function exists.
trait StatusTable {
    /// Only an existing jump target should be touched in the LRU.
    fn jump_status(&self, addr: u64) -> Option<Option<bool>>;
    fn status(&self, addr: u64) -> Option<bool>;
    fn active_status(&self, addr: u64) -> Option<bool>;
}

impl StatusTable for RecoveryFunctions {
    fn jump_status(&self, addr: u64) -> Option<Option<bool>> {
        self.lookup(addr).map(|f| f.returning)
    }
    fn status(&self, addr: u64) -> Option<bool> {
        self.lookup(addr).map_or(Some(true), |f| f.returning)
    }
    fn active_status(&self, addr: u64) -> Option<bool> {
        self.lookup(addr).and_then(|f| f.returning)
    }
}

impl StatusTable for FunctionIndex {
    fn jump_status(&self, addr: u64) -> Option<Option<bool>> {
        FunctionIndex::jump_status(self, addr)
    }
    fn status(&self, addr: u64) -> Option<bool> {
        FunctionIndex::status(self, addr)
    }
    fn active_status(&self, addr: u64) -> Option<bool> {
        FunctionIndex::active_status(self, addr)
    }
}

struct Targets {
    unresolvable_jump_target: u64,
    unresolvable_call_target: u64,
}

impl Targets {
    /// The call sites of a function that have an unresolvable callee and no return site
    /// (`CFGBase._ends_with_unresolvable_call`).
    fn unresolvable_calls_without_return_site(&self, g: &FunctionGraph) -> PyResult<Vec<u32>> {
        let mut sites = Vec::new();
        for (site, callee) in g.edges_of_kind(EdgeKind::Call) {
            if g.node_addr(callee)? == self.unresolvable_call_target
                && !g
                    .iter_successors(site)?
                    .any(|dst| g.edge_kind(site, dst) == Some(EdgeKind::FakeReturn))
            {
                sites.push(site);
            }
        }
        Ok(sites)
    }

    fn completed_status(
        &self,
        addr: u64,
        g: &FunctionGraph,
        store: &impl StatusTable,
        all_completed: bool,
        mut touch: impl FnMut(u64),
    ) -> PyResult<Option<bool>> {
        if g.local_count() == 0 {
            return Ok(Some(true));
        }
        let mut bail_out = false;
        let sites = g
            .iter_sites(SiteKind::Jumpout)
            .map(|s| (s, false))
            .chain(g.iter_sites(SiteKind::Retout).map(|s| (s, true)));
        // Sites and unresolved calls can ask for the same reachability
        // walk. Statuses stay fixed for just this invocation.
        let visited = std::cell::OnceCell::new();
        let reach = || visited.get_or_init(|| g.reachability(|callee| store.active_status(callee)));
        for (site, retout) in sites {
            if let Some(reached) = reach()
                && reached.status(site) != Reach::Reached
            {
                // This site is behind a call that is not known to return, so it does not prove that this function
                // returns. We only ignore the site when all functions are completed and the call does not return.
                if !all_completed || reached.status(site) == Reach::Undecided {
                    bail_out = true;
                }
                continue;
            }
            let mut known = false;
            let mut first = None;
            let mut has_callee = false;
            let mut live_callee = false;
            for (kind, target) in g.exit_targets(site)? {
                if target == self.unresolvable_jump_target {
                    // An unresolved jump could lead to a returning block.
                    bail_out = true;
                    continue;
                }
                known = true;
                if retout && kind == NodeKind::Func {
                    has_callee = true;
                    live_callee |= store.status(target) == Some(true);
                } else {
                    first.get_or_insert(target);
                }
            }
            if !known {
                bail_out = true;
                continue;
            }
            if has_callee && !live_callee {
                continue;
            }
            let Some(target_addr) = first else { continue };
            if target_addr == addr {
                // A jump to the start of this function does not tell whether this function returns
                continue;
            }
            let Some(status) = store.jump_status(target_addr) else {
                bail_out = true;
                continue;
            };
            touch(target_addr);
            match status {
                Some(true) => return Ok(Some(true)),
                None => bail_out = true,
                Some(false) => {}
            }
        }

        if bail_out {
            return Ok(None);
        }
        if !g.has_call_to(self.unresolvable_call_target) {
            return Ok(Some(false));
        }
        let unresolvable_calls = self.unresolvable_calls_without_return_site(g)?;
        let ends_with_unresolvable_call = !unresolvable_calls.is_empty()
            && (!all_completed
                || match reach() {
                    Some(reached) => unresolvable_calls
                        .iter()
                        .any(|&site| reached.status(site) != Reach::Unseen),
                    None => true,
                });
        if ends_with_unresolvable_call {
            // The callee may return, so the call never makes this function non-returning
            return Ok(None);
        }
        Ok(Some(false))
    }
}

/// Only eligibility is fixed. Read the current graph and callee statuses
/// on every visit, including after a caller acquires a new return edge.
#[pyclass(module = "angr.rustylib.cfg.returning")]
pub struct ReturnFacts {
    index: Py<FunctionIndex>,
    eligible: FxHashSet<u64>,
    targets: Targets,
}

type Staged<'py> = (
    Bound<'py, PyDict>,
    Bound<'py, PyDict>,
    Bound<'py, FunctionRows>,
);

#[pymethods]
impl ReturnFacts {
    /// One ordered pass of CFGBase._analyze_function_features after the
    /// rebuild. Both the LRU order and the live status index are observable.
    #[pyo3(signature = (seeds, graph, get_function, determine, manager_and_class=None, *, get_record=None, staged=None))]
    #[expect(clippy::too_many_arguments)]
    fn analyze<'py>(
        &self,
        seeds: &Bound<'py, PySet>,
        graph: &Bound<'py, CallGraph>,
        get_function: &Bound<'py, PyAny>,
        determine: &Bound<'py, PyAny>,
        manager_and_class: Option<(Bound<'py, PyAny>, Bound<'py, PyType>)>,
        get_record: Option<&Bound<'py, PyAny>>,
        staged: Option<Staged<'py>>,
    ) -> PyResult<(Vec<u64>, Vec<u64>)> {
        let py = seeds.py();
        let index = self.index.bind(py);
        // Keep the same sequence of LRU touches, including consulted
        // targets. Do not promote private records just to read one flag.
        let lookup = |addr: u64| -> PyResult<Bound<'py, PyAny>> {
            if let Some((data, order, _)) = &staged {
                let key = addr.into_pyobject(py)?;
                if let Some(obj) = data.get_item(&key)?
                    && order.contains(&key)?
                {
                    FunctionIndex::_touch_order(order, key.as_any())?;
                    return Ok(obj);
                }
            }
            get_record.unwrap_or(get_function).call1((addr,))
        };
        let rows = staged.as_ref().map(|(_, _, rows)| rows);
        let is_private = |obj: &Bound<'_, PyAny>| {
            (get_record.is_some() && obj.is_exact_instance_of::<FunctionCore>())
                || (rows.is_some() && obj.is_exact_instance_of::<pyo3::types::PyInt>())
        };
        let mut work: Vec<u64> = seeds
            .iter()
            .map(|item| item.extract())
            .collect::<PyResult<_>>()?;
        // The final pass frequently sees a large set of seeds whose
        // statuses were all resolved on the preceding pass. These do
        // not invoke a callback or enqueue callers, in any order.
        if work.len() >= 128 {
            let live = index.borrow();
            if !work.iter().any(|&addr| live.is_returning_unknown(addr)) {
                return Ok((Vec::new(), Vec::new()));
            }
        }
        work.sort_unstable();
        let mut seen = FxHashSet::default();
        seen.reserve(work.len());
        let (mut ret, mut noret) = (Vec::new(), Vec::new());
        let mut touched = Vec::new();
        while let Some(addr) = work.pop() {
            seen.insert(addr);
            if !index.borrow().is_returning_unknown(addr) {
                continue;
            }
            let mut native = None;
            let mut current = None;
            if self.eligible.contains(&addr)
                && get_record.is_some()
                && let Some((manager, cls)) = &manager_and_class
            {
                let obj = lookup(addr)?;
                if is_private(&obj)
                    || (obj.get_type().is(cls)
                        && obj.getattr(intern!(py, "_function_manager"))?.is(manager))
                {
                    let store = rows.map(|r| r.try_borrow()).transpose()?;
                    let f = CoreRef::read(&obj, store.as_deref())?;
                    if let Some(graph) = &f.graph {
                        let g = graph.read(py)?;
                        if g.has_sites(SiteKind::Ret) {
                            native = Some(Some(true));
                        } else if !g
                            .iter_sites(SiteKind::Jumpout)
                            .chain(g.iter_sites(SiteKind::Retout))
                            .any(|site| !g.contains_node(site))
                        {
                            native = Some(self.targets.completed_status(
                                addr,
                                &g,
                                &*index.try_borrow()?,
                                true,
                                |target| touched.push(target),
                            )?);
                        }
                    }
                }
                // Release the native borrows before doing Python lookups.
                // Only the targets actually consulted by the ordered walk
                // change recency. The original setter touches the seed again.
                if touched.is_empty()
                    && native.is_some()
                    && rows.is_some()
                    && obj.is_exact_instance_of::<pyo3::types::PyInt>()
                {
                    // This address is already last. No intervening lookup
                    // can have promoted the record or changed recency.
                    current = Some(obj);
                } else {
                    for target in touched.drain(..) {
                        lookup(target)?;
                    }
                }
            }
            let decision = match native {
                Some(status) => status,
                None => {
                    let function = get_function.call1((addr,))?;
                    determine
                        .call1((function, true))?
                        .extract::<Option<bool>>()?
                }
            };
            if let Some(returns) = decision {
                // A fallback decision can evict the old function.
                // Keep an unobserved builder record private when all
                // that's changing is its native return flag. The lookup
                // touches exactly the same LRU entry. Callbacks above
                // still receive the ordinary, published Function.
                let obj = match current {
                    Some(obj) => obj,
                    None => lookup(addr)?,
                };
                if let Some((manager, cls)) = &manager_and_class
                    && (is_private(&obj)
                        || (obj.get_type().is(cls)
                            && obj.getattr(intern!(py, "_function_manager"))?.is(manager)))
                    && manager.getattr(intern!(py, "_index"))?.is(index)
                {
                    // Function._set_returning for a plain function on this
                    // exact manager. Custom classes retain their setter.
                    let mut store = rows.map(|r| r.try_borrow_mut()).transpose()?;
                    update_core(&obj, store.as_deref_mut(), |f| {
                        if f.returning != Some(returns) {
                            f.returning = Some(returns);
                            f.dirty = true;
                            index.borrow_mut().set_returning(f.addr, f.returning);
                        }
                    })?;
                } else {
                    let public = if is_private(&obj) {
                        get_function.call1((addr,))?
                    } else {
                        obj
                    };
                    public.setattr(intern!(py, "returning"), returns)?;
                }
                if returns {
                    ret.push(addr);
                } else {
                    noret.push(addr);
                }
                let index = index.borrow();
                graph.try_borrow()?.for_each_predecessor(addr, |caller| {
                    if !seen.contains(&caller) && index.contains_addr(caller) {
                        work.push(caller);
                    }
                });
            }
        }
        Ok((ret, noret))
    }
}

/// Which addresses `simos.syscall_from_addr` can return a procedure for.
enum SyscallCheck {
    Never,
    /// `SimUserland.is_syscall_addr`
    Userland {
        kernel_base: u64,
        align: u64,
        max_number: u64,
    },
    /// `SimWindows`: membership in the syscall handler dict.
    Dict(Py<PyDict>),
    /// `is_syscall_addr(addr)`
    Callback(Py<PyAny>),
    /// No prefilter: ask Python for every address.
    Always,
}

#[pyclass(module = "angr.rustylib.cfg.returning")]
pub struct ReturningAnalyzer {
    scan: Py<ScanState>,
    store: Py<RecoveryFunctions>,
    sweep: Py<LinearSweepState>,
    sim_procedures: Py<PyDict>,
    unresolvable_jump_target: u64,
    unresolvable_call_target: u64,
    syscall: SyscallCheck,
    /// `syscall_returning(addr) -> bool | None`: `not NO_RET` of `syscall_from_addr(addr, allow_unsupported=False)`.
    syscall_returning: Py<PyAny>,
    /// How often the analysis ran Python code.
    python_calls: AtomicU64,
}

impl ReturningAnalyzer {
    fn targets(&self) -> Targets {
        Targets {
            unresolvable_jump_target: self.unresolvable_jump_target,
            unresolvable_call_target: self.unresolvable_call_target,
        }
    }

    /// A counter that changes whenever the analysis ran Python code.
    pub(crate) fn python_calls(&self) -> u64 {
        self.python_calls.load(Ordering::Relaxed)
    }

    pub(crate) fn same_scan(
        &self,
        scan: &Bound<'_, ScanState>,
        store: &Bound<'_, RecoveryFunctions>,
    ) -> bool {
        self.scan.bind(scan.py()).is(scan) && self.store.bind(store.py()).is(store)
    }

    pub(crate) fn quiet_seeds(
        &self,
        seeds: &Bound<'_, PySet>,
        first_seed: Option<u64>,
        scan: &ScanState,
        completing: &[u64],
        store: &RecoveryFunctions,
        excludes: impl Fn(&Bound<'_, PyDict>, u64) -> bool,
    ) -> bool {
        if matches!(
            self.syscall,
            SyscallCheck::Callback(_) | SyscallCheck::Always
        ) || !seeds.is_exact_instance_of::<PySet>()
            || seeds.len() > 8
            || (first_seed.is_some() && !seeds.is_empty())
        {
            return false;
        }
        let py = seeds.py();
        let quiet = |addr| {
            let Some(record) = store.lookup(addr) else {
                return true;
            };
            if record.returning.is_some() {
                return true;
            }
            if !excludes(self.sim_procedures.bind(py), addr)
                || match &self.syscall {
                    SyscallCheck::Never => false,
                    SyscallCheck::Dict(d) => !excludes(d.bind(py), addr),
                    _ => true,
                }
                || !self.sweep.borrow(py).inner.inside_regions(addr)
                || record.graph.has_return(py)
            {
                return false;
            }
            // An open function without a return gets no verdict. A
            // completed one may still depend on an undecided callee.
            if scan.completed.contains(&addr) || completing.contains(&addr) {
                match self.recorded_status(addr, &record.graph, store) {
                    Some(None) => return true,
                    Some(Some(_)) => return false,
                    None => {}
                }
                let Ok(g) = record.graph.try_borrow(py) else {
                    return false;
                };
                if !matches!(
                    self.targets()
                        .completed_status(addr, &g, store, false, |_| {}),
                    Ok(None)
                ) {
                    return false;
                }
            }
            true
        };
        if let Some(addr) = first_seed {
            return quiet(addr);
        }
        seeds.is_empty()
            || seeds.iter().all(|seed| {
                seed.cast_exact::<pyo3::types::PyInt>()
                    .ok()
                    .and_then(|n| n.extract::<u64>().ok())
                    .is_some_and(&quiet)
            })
    }

    /// A newly finished one-edge function has the same verdict as
    /// its jump target. Keep a full propagation or a possible view
    /// notification outside the graph lock.
    pub(crate) fn isolated_jump(
        &self,
        py: Python<'_>,
        addr: u64,
        scan: &ScanState,
        store: &RecoveryFunctions,
        excludes: impl Fn(&Bound<'_, PyDict>, u64) -> bool,
    ) -> Option<bool> {
        let record = store.lookup(addr)?;
        let target = record.graph.single_jump()?;
        let value = store.lookup(target)?.returning?;
        if target == self.unresolvable_jump_target
            || target == addr
            || record.returning.is_some()
            || record.graph.has_return(py)
            || !excludes(self.sim_procedures.bind(py), addr)
            || match &self.syscall {
                SyscallCheck::Never => false,
                SyscallCheck::Dict(d) => !excludes(d.bind(py), addr),
                _ => true,
            }
            || !self.sweep.borrow(py).inner.inside_regions(addr)
            || !Self::isolated(addr, scan, store)
        {
            return None;
        }
        Some(value)
    }

    fn isolated(addr: u64, scan: &ScanState, store: &RecoveryFunctions) -> bool {
        !store.callgraph.any_predecessor(addr, |&caller| {
            caller != addr && store.is_returning_unknown(caller)
        }) && !scan.function_returns.contains(Some(addr))
    }

    fn maybe_syscall(&self, py: Python<'_>, addr: u64) -> PyResult<bool> {
        Ok(match &self.syscall {
            SyscallCheck::Never => false,
            SyscallCheck::Userland {
                kernel_base,
                align,
                max_number,
            } => {
                addr >= *kernel_base && {
                    let off = addr - kernel_base;
                    off.is_multiple_of(*align) && off / align <= *max_number
                }
            }
            SyscallCheck::Dict(d) => d.bind(py).contains(addr)?,
            SyscallCheck::Callback(f) => {
                self.python_calls.fetch_add(1, Ordering::Relaxed);
                f.call1(py, (addr,))?.extract(py)?
            }
            SyscallCheck::Always => true,
        })
    }

    /// `CFGBase._determine_function_returning`
    fn determine(&self, py: Python<'_>, addr: u64, all_completed: bool) -> PyResult<Option<bool>> {
        // Check the seed and borrow its graph with one lookup. Drop the
        // store borrow before consulting a hook or invoking Python.
        {
            let store = self.store.borrow(py);
            let Some(rec) = store.lookup(addr) else {
                return Ok(None);
            };
            if rec.returning.is_some() {
                return Ok(None);
            }
            if !self.sweep.borrow(py).inner.inside_regions(addr) {
                return Ok(Some(true));
            }
            if rec.graph.has_return(py) {
                return Ok(Some(true));
            }
        }

        let no_ret = match self.sim_procedures.bind(py).get_item(addr)? {
            Some(proc) => match proc.getattr_opt(intern!(py, "NO_RET"))? {
                Some(v) => Some(!v.is_truthy()?),
                None => None,
            },
            None if self.maybe_syscall(py, addr)? => {
                self.python_calls.fetch_add(1, Ordering::Relaxed);
                self.syscall_returning.call1(py, (addr,))?.extract(py)?
            }
            None => None,
        };
        if no_ret.is_some() {
            return Ok(no_ret);
        }

        if !all_completed && !self.scan.borrow(py).completed.contains(&addr) {
            return Ok(None);
        }

        let store = self.store.borrow(py);
        let Some(rec) = store.lookup(addr) else {
            return Ok(None);
        };
        if let Some(status) = self.recorded_status(addr, &rec.graph, &store) {
            return Ok(status);
        }
        let graph = rec.graph.try_borrow(py)?;
        self.targets()
            .completed_status(addr, &graph, &*store, all_completed, |_| {})
    }

    /// Outer None requires a live graph. Multiple exits can be unreachable
    /// or depend on the current set of returning callees.
    fn recorded_status(
        &self,
        addr: u64,
        graph: &ScanGraph,
        store: &RecoveryFunctions,
    ) -> Option<Option<bool>> {
        if let Some(empty) = graph.empty_without_jumpouts() {
            return Some(Some(empty));
        }
        let target = graph.single_jump()?;
        if target == self.unresolvable_jump_target {
            return Some(None);
        }
        if target == addr {
            return Some(Some(false));
        }
        Some(store.lookup(target).and_then(|r| r.returning))
    }
}

#[pymethods]
impl ReturningAnalyzer {
    /// :param syscall: ("never",), ("userland", kernel_base, align, max_number), ("dict", handlers),
    ///                 ("callback", is_syscall_addr) or ("always",).
    #[new]
    #[expect(clippy::too_many_arguments)]
    fn new(
        scan: Py<ScanState>,
        store: Py<RecoveryFunctions>,
        sweep: Py<LinearSweepState>,
        sim_procedures: Py<PyDict>,
        unresolvable_jump_target: u64,
        unresolvable_call_target: u64,
        syscall: &Bound<'_, PyTuple>,
        syscall_returning: Py<PyAny>,
    ) -> PyResult<Self> {
        let kind: String = syscall.get_item(0)?.extract()?;
        let syscall = match kind.as_str() {
            "never" => SyscallCheck::Never,
            "userland" => SyscallCheck::Userland {
                kernel_base: syscall.get_item(1)?.extract()?,
                align: syscall.get_item(2)?.extract()?,
                max_number: syscall.get_item(3)?.extract()?,
            },
            "dict" => SyscallCheck::Dict(syscall.get_item(1)?.cast_into::<PyDict>()?.unbind()),
            "callback" => SyscallCheck::Callback(syscall.get_item(1)?.unbind()),
            _ => SyscallCheck::Always,
        };
        Ok(ReturningAnalyzer {
            scan,
            store,
            sweep,
            sim_procedures,
            unresolvable_jump_target,
            unresolvable_call_target,
            syscall,
            syscall_returning,
            python_calls: AtomicU64::new(0),
        })
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.scan)?;
        visit.call(&self.store)?;
        visit.call(&self.sweep)?;
        visit.call(&self.sim_procedures)?;
        visit.call(&self.syscall_returning)?;
        match &self.syscall {
            SyscallCheck::Dict(d) => visit.call(d)?,
            SyscallCheck::Callback(f) => visit.call(f)?,
            _ => {}
        }
        Ok(())
    }

    /// One `_analyze_function_features` pass seeded with `seeds` (`_updated_nonreturning_functions`). Returning
    /// statuses are written to the store as they are determined. Returns the `functions_return` and
    /// `functions_do_not_return` lists.
    pub(crate) fn analyze(
        &self,
        py: Python<'_>,
        seeds: Vec<u64>,
        all_completed: bool,
    ) -> PyResult<(Vec<u64>, Vec<u64>)> {
        let mut work = seeds;
        work.sort_unstable();
        let mut analyzed: FxHashSet<u64> = FxHashSet::default();
        let mut ret = Vec::new();
        let mut noret = Vec::new();
        while let Some(addr) = work.pop() {
            analyzed.insert(addr);
            let Some(returning) = self.determine(py, addr, all_completed)? else {
                continue;
            };
            let mut store = self.store.borrow_mut(py);
            store.set_returning(addr, Some(returning))?;
            if returning {
                ret.push(addr);
            } else {
                noret.push(addr);
            }
            store.callgraph.for_each_predecessor(addr, |caller| {
                if !analyzed.contains(&caller) && store.contains(caller) {
                    work.push(caller);
                }
            });
        }
        Ok((ret, noret))
    }

    /// Exclude hooked and potentially syscall addresses. Only addresses
    /// with unknown status can participate in the post-recovery fixpoint.
    fn prepare_final(
        &self,
        py: Python<'_>,
        index: Py<FunctionIndex>,
    ) -> PyResult<Option<ReturnFacts>> {
        if matches!(
            self.syscall,
            SyscallCheck::Always | SyscallCheck::Callback(_)
        ) {
            return Ok(None);
        }
        let sweep = self.sweep.borrow(py);
        let mut eligible = FxHashSet::default();
        for addr in index.borrow(py).unknown_returning_addrs() {
            if sweep.inner.inside_regions(addr)
                && !self.sim_procedures.bind(py).contains(addr)?
                && !self.maybe_syscall(py, addr)?
            {
                eligible.insert(addr);
            }
        }
        Ok(Some(ReturnFacts {
            index,
            eligible,
            targets: self.targets(),
        }))
    }
}

pub fn import(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ReturnFacts>()?;
    m.add_class::<ReturningAnalyzer>()?;
    Ok(())
}
