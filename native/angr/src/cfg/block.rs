//! CFGFast's per-block scan in Rust.
//!
//! Exposed as `angr.rustylib.cfg.block`. `BlockScanner.run` pops jobs off the `ScanState` queue and processes each
//! one the way `CFGFast._scan_block` does: `_generate_cfgnode` (block-size limits, lifting, nodecode handling, node
//! record), the graph edge from the job's source, function edges and the function node, returning bookkeeping,
//! data references, successor enumeration and `_create_jobs`/`_create_job_call`. No Python object is created for
//! the common case.
//!
//! Python keeps every decision that needs its state:
//! - A job whose processing cannot start in Rust (hooked or syscall addresses, lift fallbacks, ...) is left at the
//!   front of the queue untouched and `run` returns True; CFGFast then processes it with its own code. The decision
//!   is made before the job has any side effect.
//! - A successor whose job creation needs Python (indirect exits, syscalls, hooked or PLT callees, ...) is handed to
//!   `CFGFast._create_jobs` in place, so the job order stays the same.
//! - Data references are buffered and written to the memory data, xref and instruction stores before any
//!   Python code runs; their SegmentList effects happen here, in order.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::time::Instant;

use indexmap::IndexMap;
use pyo3::exceptions::PyTypeError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PySet, PyTuple};
use pyo3::{PyTraverseError, PyVisit};
use rustc_hash::FxHashSet;
use smallvec::SmallVec;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::cfb_store::CfbStore;
use crate::cfg::graph::{
    BYTES_LOADER, BYTES_MANUAL, CfgGraph, FLAG_SYSCALL, FLAG_THUMB, NodeFields, ScanNode,
    uses_x87_stack_of,
};
use crate::cfg::jobs::{
    DeferredEdges, FuncEdge, JK_BORING, JK_CALL, JK_EXCEPTION, JK_FAKERET, JK_RET, JobRec, JobType,
    NodeRef, PyIntSet, ScanState, SrcNode, cpython_set_order, jk_from_vex, jk_intern, jk_name,
    py_hash_u64,
};
use crate::cfg::mirror::{HookMirror, IntSetMirror, ThunkKind, ThunkMirror};
use crate::cfg::returning::ReturningAnalyzer;
use crate::cfg::scan::{
    BackendKind, ByteSource, LinearSweepState, LoaderSnapshot, MemReq, Snapshot, Sweep,
    addr_in_regions, signed_distance,
};
use crate::function_graph::NodeKind;
use crate::ijr::chain::{ResolverChain, TimelessScan};
use crate::memory_data::{InsnDataMap, MemoryDataStore};
use crate::recovery_functions::{InfoValue, NodeSpec, RecoveryFunctions};
use crate::segmentlist::SegmentList;
use crate::shared_borrow::SharedBorrow;
use crate::vexlift::{
    DataRefWindows, Fallback, IJK_BORING, IJK_NODECODE, LiftOptions, LiftSummary, NextExpr,
    VexLifter, data_ref_type_str, jumpkind_from_name,
};
use crate::x86_frame;
use crate::xrefs::{XRec, XRefStore};

mod ready;

const DEFAULT_STATEMENT: i64 = -2;
const VEX_IRSB_MAX_SIZE: i64 = 400;

const SORT_CODE: &str = "code";
const SORT_NODECODE: &str = "nodecode";
const SORT_ALIGNMENT: &str = "alignment";
const SORT_UNKNOWN: &str = "unknown";
const SORT_INTEGER: &str = "integer";
const SORT_SEGMENT_BOUNDARY: &str = "segment-boundary";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArchKind {
    Amd64,
    X86,
    Mips,
    /// ARMEL, ARMHF, ARMCortexM: addresses carry the THUMB bit.
    Arm,
    /// No architecture-specific per-block processing (AArch64, PPC, ...).
    Other,
}

/// `project.simos.is_syscall_addr`
enum SyscallCheck {
    Never,
    /// `SimUserland`: `(addr - kernel_base) % align == 0 and (addr - kernel_base) // align <= max_number`
    Userland {
        kernel_base: u64,
        align: u64,
        max_number: u64,
    },
    /// `SimWindows`: membership in the syscall handler dict.
    Dict(Py<PyDict>),
    Callback(Py<PyAny>),
}

/// Constants of one CFGFast run.
struct Config {
    arch: ArchKind,
    bits: u32,
    arch_bytes: i64,
    instruction_alignment: u64,
    branch_delay_slot: bool,
    call_pushes_ret: bool,
    skip_unmapped_addrs: bool,
    resolve_indirect_jumps: bool,
    collect_data_ref: bool,
    /// The architecture has an `ftop` register.
    tracks_x87: bool,
    fold_ro_const_loads: bool,
    repeating_threshold: u64,
    nop_byte: Option<u8>,
    padding_bytes: Vec<u8>,
    ibt_marker: Option<Vec<u8>>,
    /// `_exception_handling_by_endaddr`: end address -> handler address.
    exc_by_end: BTreeMap<u64, Option<u64>>,
    /// `MEMORY_DATA_SORTS` without None.
    memory_data_sorts: FxHashSet<String>,
    syscall: SyscallCheck,
    /// ARM `CFGArchOptions`: ret_jumpkind_heuristics, pattern_match_ifuncs, has_arm_code
    arm_ret_heuristics: bool,
    arm_pattern_match_ifuncs: bool,
    arm_has_arm_code: bool,
    /// Known-node jobs at hooked addresses are processed here.
    extern_jobs: bool,
    /// MIPS32: ($gp offset, $t9 offset) for the $gp prologue scan.
    mips32_gp: Option<(i32, i32)>,
    big_endian: bool,
}

/// Only the first reference to each address in a flush can supply
/// metadata. The ordered xref and instruction indexes still see every use.
enum Destination {
    Memory(Option<i64>, Cow<'static, str>),
    SegmentBoundary,
}

// Repeated references to the same few objects dominate some data-heavy
// images. This small direct-mapped index is a subset of the current
// batch's Memory destinations. A collision only costs a normal lookup.
const RECENT_DESTINATIONS: usize = 128;

/// Python containers of the CFGFast object, fetched at the start of every `run` (CFGFast reassigns some of them).
struct Ctx<'py> {
    cfg: Bound<'py, PyAny>,
    edge_refs: crate::cfg::jobs::Refs,
    index_pool: Option<&'static rayon::ThreadPool>,
    import_stub: Option<Bound<'py, pyo3::types::PyType>>,
    project: Bound<'py, PyAny>,
    sim_procedures: Bound<'py, PyDict>,
    model: Bound<'py, PyAny>,
    updated_nonreturning: Option<Bound<'py, PySet>>,
    queue_fields: Option<Bound<'py, PyDict>>,
    predecessor_dependent_calls: Bound<'py, PyDict>,
    propagations: Option<Bound<'py, PyDict>>,
    block_addrs_with_return: Bound<'py, PySet>,
    func_addrs_from_symbols: Bound<'py, PyAny>,
    eh_frame_boundary_addrs: Bound<'py, PyAny>,
    used_prologue_addrs: Bound<'py, PyAny>,
    known_thunks: Bound<'py, PyDict>,
    seg_list: Bound<'py, SegmentList>,
    /// `model.memory_data`, `kb.xrefs` and `model.insn_addr_to_memory_data`
    md_store: Bound<'py, MemoryDataStore>,
    xref_store: Bound<'py, XRefStore>,
    insn_to_data: Bound<'py, InsnDataMap>,
    /// `(time.perf_counter, PROGRESS_NOTIFY_INTERVAL)` when CFGFast reports progress.
    progress: Option<(Bound<'py, PyAny>, f64)>,
    /// ARM: `_decoding_assumptions`, `_decoding_assumption_relations`, `_function_prologue_addrs`
    arm: Option<ArmCtx<'py>>,
}

struct ArmCtx<'py> {
    assumptions: Bound<'py, PyAny>,
    relations: Bound<'py, PyAny>,
    prologue_addrs: Bound<'py, PyAny>,
}

/// What `run` returns.
/// The time budget has elapsed or the analysis was aborted.
const RUN_SLICE_END: u8 = 0;
/// The front job needs Python. It is still queued and untouched.
const RUN_FRONT_JOB: u8 = 1;
/// The queue is empty and CFGFast runs `_job_queue_empty`.
const RUN_QUEUE_EMPTY: u8 = 2;
/// The queue is empty, the returning stage found no job, and CFGFast continues at `_queue_empty_ijr_stage`.
const RUN_IJR_STAGE: u8 = 3;
/// The queue is empty, no pending job is left, and CFGFast continues at `_queue_empty_seed_stage`.
const RUN_SEED_STAGE: u8 = 4;
/// The queue is empty, no pending job is left, and CFGFast continues at `_queue_empty_eh_parse_stage`.
const RUN_EH_PARSE_STAGE: u8 = 5;
/// The queue is empty, no source has a job, and CFGFast continues at `_queue_empty_deferred_ijr_stage`.
const RUN_DEFERRED_IJR_STAGE: u8 = 6;
/// The queue is empty and every queue-empty stage has run.
const RUN_NO_JOB: u8 = 7;

/// The outcome of the queue-empty stages.
enum Step {
    /// A job was queued.
    Queued,
    /// `run` returns this code.
    Return(u8),
}

/// What the queue-empty stages need besides the scan state.
struct QueueEmpty {
    analyzer: Py<ReturningAnalyzer>,
    /// The `ScanState.take_completed` filter.
    completed_filter: u8,
    /// None when CFGFast runs `_queue_empty_seed_stage`.
    seed: Option<SeedStage>,
}

/// The sources of new jobs that `CFGFast._queue_empty_seed_stage` uses after the pending jobs.
#[derive(Clone, Copy)]
struct SeedStage {
    use_eh_frame: bool,
    use_function_prologues: bool,
    force_complete_scan: bool,
    force_smart_scan: bool,
}

/// Counters of the branches of `CFGFast._job_queue_empty` that ran here.
#[derive(Default)]
struct QueueEmptyStats {
    calls: u64,
    a_pending_nonempty: u64,
    a_clean1: u64,
    a_clean1_removed_jobs: u64,
    b_newly_completed: u64,
    b_candidates: u64,
    c_seeds_total: u64,
    c_inner_passes: u64,
    c_returning: u64,
    c_nonreturning: u64,
    c_calls_with_change: u64,
    d_pending_nonempty: u64,
    d_clean2_removed_jobs: u64,
    d_pop_returning: u64,
    e_ijr: u64,
    f_pending_nonempty: u64,
    f_pop_undecided: u64,
    seed_stage_in_python: u64,
    g_eh_enter: u64,
    g_eh_parse_in_python: u64,
    h_enter: u64,
    h_skipped: u64,
    h_job: u64,
    i_enter: u64,
    i_skipped: u64,
    i_job: u64,
    j_enter: u64,
    j_tidy_calls: u64,
    j_tidy_addrs: u64,
    j_job: u64,
    j_addr_none: u64,
}

impl QueueEmptyStats {
    fn items(&self) -> [(&'static str, u64); 31] {
        [
            ("qe:calls", self.calls),
            ("qe:A.pending_nonempty", self.a_pending_nonempty),
            ("qe:A.clean1", self.a_clean1),
            ("qe:A.clean1_removed_jobs", self.a_clean1_removed_jobs),
            ("qe:B.newly_completed", self.b_newly_completed),
            ("qe:B.function_completed", self.b_candidates),
            ("qe:C.seeds_total", self.c_seeds_total),
            ("qe:C.inner_passes", self.c_inner_passes),
            ("qe:C.returning", self.c_returning),
            ("qe:C.nonreturning", self.c_nonreturning),
            ("qe:C.calls_with_change", self.c_calls_with_change),
            ("qe:D.pending_nonempty", self.d_pending_nonempty),
            ("qe:D.clean2_removed_jobs", self.d_clean2_removed_jobs),
            ("qe:D.pop_returning", self.d_pop_returning),
            ("qe:E.ijr", self.e_ijr),
            ("qe:F.pending_nonempty", self.f_pending_nonempty),
            ("qe:F.pop_undecided", self.f_pop_undecided),
            ("qe:seed_stage_in_python", self.seed_stage_in_python),
            ("qe:G.eh_enter", self.g_eh_enter),
            ("qe:G.eh_parse_in_python", self.g_eh_parse_in_python),
            ("qe:H.eh_addrs_enter", self.h_enter),
            ("qe:H.eh_addr_skipped", self.h_skipped),
            ("qe:H.eh_addr_job", self.h_job),
            ("qe:I.prolog_enter", self.i_enter),
            ("qe:I.prolog_skipped", self.i_skipped),
            ("qe:I.prolog_job", self.i_job),
            ("qe:J.force_enter", self.j_enter),
            ("qe:J.tidy_calls", self.j_tidy_calls),
            ("qe:J.tidy_addrs", self.j_tidy_addrs),
            ("qe:J.force_job", self.j_job),
            ("qe:J.addr_none", self.j_addr_none),
        ]
    }
}

/// How many jobs `run` processes between two checks of its time budget.
const BUDGET_CHECK_JOBS: u64 = 64;

/// Only copy the planning inputs off the queue. A lift can release
/// the GIL, so there must be no outstanding queue borrow during plan().
struct PlanInput {
    addr: u64,
    jumpkind: u16,
    func_addr: u64,
    orphan: bool,
    has_source: bool,
    job_type: JobType,
    fakeret_source: Option<u64>,
}

impl From<&JobRec> for PlanInput {
    fn from(rec: &JobRec) -> Self {
        Self {
            addr: rec.addr,
            func_addr: rec.func_addr,
            jumpkind: rec.jumpkind,
            has_source: rec.src().is_some(),
            orphan: rec
                .src()
                .is_some_and(|s| !matches!(s.node, NodeRef::Id(..))),
            job_type: rec.job_type,
            fakeret_source: if rec.jumpkind == JK_FAKERET {
                rec.returning_source()
            } else {
                None
            },
        }
    }
}

enum Procedure {
    Existing(u64),
    Import { name: String, no_ret: bool },
}

/// What a job needs, decided before any of its side effects.
enum Plan {
    /// Python processes the job.
    Escape(&'static str),
    /// A node exists at the job address already.
    Existing { cur: u64, node: ScanNode, func: u64 },
    /// A traced hook, or the first visit to an ordinary import.
    Extern { cur: u64, procedure: Procedure },
    /// `_generate_cfgnode` gives up without creating a node; `occupy` is its only effect.
    NoNode {
        occupy: Option<(u64, u64, &'static str)>,
    },
    Lifted {
        cur: u64,
        summary: Box<LiftSummary>,
        next_func_addr: Option<u64>,
        next_func_adj: u64,
    },
}

/// A successor as `_scan_irsb` enumerates it.
#[derive(Clone, Copy)]
struct Succ {
    stmt_idx: i64,
    ins_addr: Option<u64>,
    target: Option<u64>,
    jk: u16,
}

type Successors = SmallVec<[Succ; 2]>;

/// The block being processed.
struct Block<'a> {
    addr: u64,
    id: u64,
    size: u64,
    ins_count: usize,
    last_ins: Option<u64>,
    func: u64,
    summary: &'a LiftSummary,
}

impl<'a> Block<'a> {
    fn new(addr: u64, id: u64, func: u64, summary: &'a LiftSummary) -> Self {
        Self {
            addr,
            id,
            size: summary.size as u64,
            ins_count: summary.instruction_addresses.len(),
            last_ins: summary.instruction_addresses.last().copied(),
            func,
            summary,
        }
    }

    fn src(&self) -> SrcNode {
        SrcNode {
            addr: self.addr,
            size: self.size as i64,
            node: NodeRef::Id(self.id, false),
        }
    }
}

/// What the escape-free indirect-jump path needs besides the chain.
struct IjrHook {
    chain: Py<ResolverChain>,
    /// `_resolve_plt` runs (symbolic execution) for every Boring jump: no ELF object is loaded.
    plt_all: bool,
    /// `obj.reverse_plt` addresses of the ELF objects, where `_resolve_plt` runs.
    reverse_plt: FxHashSet<u64>,
    /// `cfg.indirect_jumps`
    indirect_jumps: Py<PyDict>,
}

/// `CFGFast._should_abort`, which the block scan reads before every job.
#[pyclass(module = "angr.rustylib.cfg.block", frozen)]
pub struct AbortFlag(AtomicBool);

#[pymethods]
impl AbortFlag {
    #[new]
    #[pyo3(signature = (value=false))]
    fn py_new(value: bool) -> Self {
        AbortFlag(AtomicBool::new(value))
    }

    fn get(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }

    fn set(&self, value: bool) {
        self.0.store(value, Ordering::Relaxed);
    }

    fn __bool__(&self) -> bool {
        self.get()
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .cast::<AbortFlag>()
            .is_ok_and(|o| o.get().get() == self.get())
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> (Bound<'py, pyo3::types::PyType>, (bool,)) {
        (slf.get_type(), (slf.get().get(),))
    }
}

/// The counters that every job updates. `stats` reports them under their names, at the position of their first
/// update.
#[derive(Clone, Copy)]
enum Hot {
    Rust,
    LiftRust,
    ExternKnown,
    PendingReturning,
}

const HOT_NAMES: [&str; 4] = ["rust", "lift:rust", "extern:known", "pending:returning"];

#[pyclass(module = "angr.rustylib.cfg.block")]
pub struct BlockScanner {
    prefetch: Option<crate::vexlift::prefetch::Prefetch>,
    consumed: crate::vexlift::prefetch::Consumption,
    scan: Py<ScanState>,
    graph: Py<CfgGraph>,
    store: Py<RecoveryFunctions>,
    lifter: Py<VexLifter>,
    snapshot: Py<LoaderSnapshot>,
    sweep: Py<LinearSweepState>,
    // Only the resume cursor is mutable. Read regions and snapshot bytes
    // without acquiring the Python sweep object on every queued job.
    regions: Sweep,
    resolver: Py<PyAny>,
    /// `project.arch.registers`: name -> (offset, size)
    arch_registers: Py<PyAny>,
    conf: Config,
    /// The address ranges outside of which `add_data_reference` drops every data reference. None if the ranges
    /// cannot be data reference windows of libpyvex.
    data_ref_windows: Option<Vec<(u64, u64)>>,
    scan_node: NodeFields,
    data_refs: Vec<XRec>,
    insn_refs: Vec<(u64, u64)>,
    destinations: IndexMap<u64, Destination, rustc_hash::FxBuildHasher>,
    recent_memory: [Option<u64>; RECENT_DESTINATIONS],
    /// Addresses of the memory data of the recorded references, for `CFGFast._new_memory_data_addrs`. CFGFast
    /// holds this list and empties it.
    new_memory_data_addrs: Py<PyList>,
    new_node_addrs: Vec<u64>,
    /// `(addr, lifted size)` of each new node in creation order, for the CFBlanket; None without a CFB.
    cfb_blocks: Option<Vec<(u64, u32)>>,
    stats: IndexMap<String, u64, rustc_hash::FxBuildHasher>,
    hot: [u64; 4],
    abort: Py<AbortFlag>,
    /// Copies of `_function_addresses_from_symbols`, `_eh_frame_boundary_addrs`, `_used_function_prologue_addrs`,
    /// `_known_thunks` and `project._sim_procedures`, checked by `sync_mirrors`.
    symbols: IntSetMirror,
    eh_boundary: IntSetMirror,
    used_prologues: IntSetMirror,
    thunks: ThunkMirror,
    hooks: HookMirror,
    /// The keys of the `SyscallCheck::Dict` dict.
    syscall_addrs: IntSetMirror,
    /// Whether `kb.functions` is the scan's manager, as of the last `sync_mirrors`.
    fn_ours: bool,
    /// The functions added to `_updated_nonreturning_functions` since the last `sync_mirrors`. They are in the set.
    nonret_added: FxHashSet<u64>,
    /// `_eh_frame_boundary_addrs_sorted` and the list object it was copied from.
    eh_sorted: Vec<u64>,
    eh_list: Option<Py<PyAny>>,
    /// The Rust resolver chain, when indirect jumps can be resolved without escaping to `_create_jobs`.
    ijr: Option<IjrHook>,
    /// None when CFGFast runs every queue-empty stage.
    queue_empty: Option<QueueEmpty>,
    qe: QueueEmptyStats,
    /// Functions whose returning status was decided here. `flush` marks their Python views dirty.
    dirty_views: Vec<u64>,
    /// Nanoseconds spent in: lifting, Python callbacks, flushes.
    t_lift: std::sync::atomic::AtomicU64,
    t_callback: std::sync::atomic::AtomicU64,
    t_flush: std::sync::atomic::AtomicU64,
}

impl BlockScanner {
    pub(crate) fn has_worker_lifters(&self) -> bool {
        self.prefetch.is_some()
    }

    /// Verified full-window VEX predictions only. A miss needs a fresh lift.
    pub(crate) fn decoded_boundary(&self, addr: u64) -> Option<(u32, bool)> {
        self.prefetch.as_ref()?.decoded_boundary(addr)
    }

    pub(crate) fn is_x86_padding(&self, py: Python<'_>, addr: u64, size: u32) -> Option<bool> {
        let lifter = self.lifter.borrow(py);
        let bytes = lifter.core.load(addr, size as usize)?;
        Some(bytes.iter().all(|&b| b == 0x90) || bytes.iter().all(|&b| b == 0xcc))
    }

    /// The merge rule also checks Capstone when VEX reports effects.
    /// An uncertain instruction must reach the original per-block test.
    pub(crate) fn jumpout_padding(&self, py: Python<'_>, addr: u64, size: u32) -> Option<bool> {
        let lifter = self.lifter.borrow(py);
        let bytes = lifter.core.load(addr, size as usize)?;
        if bytes.len() != size as usize {
            return None;
        }
        if !bytes.is_empty() && bytes.iter().all(|&b| b == 0xcc) {
            return Some(true);
        }
        crate::cfg::post::x86_all_nops(bytes, self.conf.arch == ArchKind::Amd64)
    }

    /// Worker-side VEX checks for post-analysis. A serial or unsupported
    /// configuration simply leaves each decision to the regular lifter.
    pub(crate) fn post_lifts<T: Send>(
        &self,
        py: Python<'_>,
        blocks: &[(u64, u32)],
        cross_insn_opt: bool,
        map: impl Fn(&LiftSummary) -> Option<T> + Sync,
    ) -> Option<Vec<Option<T>>> {
        if blocks.len() < 16 {
            return None;
        }
        self.prefetch
            .as_ref()?
            .map_blocks(py, blocks, &LiftOptions::post(cross_insn_opt), map)
    }

    fn count(&mut self, key: &str) {
        match self.stats.get_mut(key) {
            Some(v) => *v += 1,
            None => {
                self.stats.insert(key.to_owned(), 1);
            }
        }
    }

    fn count_batch(&mut self, key: &str, amount: u64) {
        if amount != 0 {
            match self.stats.get_mut(key) {
                Some(v) => *v += amount,
                None => {
                    self.stats.insert(key.to_owned(), amount);
                }
            }
        }
    }

    fn count_hot(&mut self, key: Hot) {
        let i = key as usize;
        if self.hot[i] == 0 {
            // reserve the position in the report
            self.stats.entry(HOT_NAMES[i].to_owned()).or_insert(0);
        }
        self.hot[i] += 1;
    }

    /// Brings the copies of Python state up to date. This runs at every `run` entry and after every call into
    /// Python code from inside a run, so the copies are what Python holds whenever the scan reads them.
    fn sync_mirrors(&mut self, ctx: &Ctx<'_>) -> PyResult<()> {
        let py = ctx.cfg.py();
        self.symbols.sync(&ctx.func_addrs_from_symbols)?;
        self.eh_boundary.sync(&ctx.eh_frame_boundary_addrs)?;
        self.used_prologues.sync(&ctx.used_prologue_addrs)?;
        self.thunks.sync(&ctx.known_thunks)?;
        let version: u64 = ctx
            .project
            .getattr(intern!(py, "_hook_version"))?
            .extract()?;
        self.hooks.sync(&ctx.sim_procedures, version)?;
        if let SyscallCheck::Dict(d) = &self.conf.syscall {
            self.syscall_addrs.sync(d.bind(py).as_any())?;
        }
        self.fn_ours = self.scan.bind(py).borrow().functions_are_ours(py)?;
        self.forget_nonret_added();
        Ok(())
    }

    fn forget_nonret_added(&mut self) {
        if self.nonret_added.capacity() > 256 {
            self.nonret_added = FxHashSet::default();
        } else {
            self.nonret_added.clear();
        }
    }

    /// Every call into Python code from inside a run is made between `enter_python` and `leave_python`.
    /// `flush` hands the buffered effects to Python first, for a callee that may read them.
    fn enter_python(&mut self, ctx: &Ctx<'_>, flush: bool) -> PyResult<()> {
        if flush {
            self.flush(ctx)?;
        }
        Ok(())
    }

    fn leave_python(&mut self, ctx: &Ctx<'_>) -> PyResult<()> {
        self.sync_mirrors(ctx)
    }

    /// Calls Python code that does not read the buffered effects.
    fn call_py<'py, R>(
        &mut self,
        ctx: &Ctx<'py>,
        f: impl FnOnce(&Self) -> PyResult<R>,
    ) -> PyResult<R> {
        self.enter_python(ctx, false)?;
        let r = f(self);
        self.leave_python(ctx)?;
        r
    }

    fn is_syscall_addr(&mut self, ctx: &Ctx<'_>, addr: u64) -> PyResult<bool> {
        let py = ctx.cfg.py();
        if let SyscallCheck::Callback(f) = &self.conf.syscall {
            let f = f.clone_ref(py);
            return self.call_py(ctx, |_| f.call1(py, (addr,))?.extract(py));
        }
        Ok(match &self.conf.syscall {
            SyscallCheck::Never => false,
            SyscallCheck::Userland {
                kernel_base,
                align,
                max_number,
            } => {
                if addr < *kernel_base {
                    false
                } else {
                    let off = addr - kernel_base;
                    off.is_multiple_of(*align) && off / align <= *max_number
                }
            }
            SyscallCheck::Dict(_) => self.syscall_addrs.contains(py, addr)?,
            SyscallCheck::Callback(_) => unreachable!(),
        })
    }

    fn fetch<'py>(&mut self, cfg: &Bound<'py, PyAny>) -> PyResult<Ctx<'py>> {
        let py = cfg.py();
        // _eh_frame_boundary_addrs_sorted is replaced, not mutated, when it changes
        let eh = cfg.getattr(intern!(py, "_eh_frame_boundary_addrs_sorted"))?;
        let eh_len = eh.len()?;
        let stale = match &self.eh_list {
            Some(l) => !l.bind(py).is(&eh) || self.eh_sorted.len() != eh_len,
            None => true,
        };
        if stale {
            self.eh_sorted = eh.extract()?;
            self.eh_list = Some(eh.unbind());
        }
        let model = cfg.getattr(intern!(py, "_model"))?;
        let updated = cfg.getattr(intern!(py, "_updated_nonreturning_functions"))?;
        let progress = if cfg.getattr(intern!(py, "_show_progressbar"))?.is_truthy()?
            || !cfg.getattr(intern!(py, "_progress_callback"))?.is_none()
        {
            let interval: f64 = py
                .import(intern!(py, "angr.analyses.cfg.cfg_fast"))?
                .getattr("PROGRESS_NOTIFY_INTERVAL")?
                .extract()?;
            Some((
                py.import(intern!(py, "time"))?
                    .getattr(intern!(py, "perf_counter"))?,
                interval,
            ))
        } else {
            None
        };
        let project = cfg.getattr(intern!(py, "project"))?;
        Ok(Ctx {
            index_pool: if self.has_worker_lifters() && progress.is_none() {
                crate::cfg::parallel::pool()
            } else {
                None
            },
            edge_refs: self.scan.borrow(py).edge_refs(py)?,
            import_stub: self.prefetch.as_ref().and_then(|_| {
                py.import(intern!(py, "angr.procedures.stubs.ReturnUnconstrained"))
                    .ok()?
                    .getattr(intern!(py, "ReturnUnconstrained"))
                    .ok()?
                    .cast_into()
                    .ok()
            }),
            cfg: cfg.clone(),
            propagations: if self.queue_empty.is_some() && progress.is_none() && self.ijr.is_some()
            {
                cfg.call_method0(intern!(py, "_scan_propagations"))?
                    .extract()?
            } else {
                None
            },
            sim_procedures: project
                .getattr(intern!(py, "_sim_procedures"))?
                .cast_into::<PyDict>()?,
            project,
            model: model.clone(),
            queue_fields: if self.queue_empty.is_some() && progress.is_none() {
                cfg.getattr(intern!(py, "__dict__"))?
                    .cast_into_exact::<PyDict>()
                    .ok()
            } else {
                None
            },
            updated_nonreturning: if updated.is_none() {
                None
            } else {
                Some(updated.cast_into::<PySet>()?)
            },
            predecessor_dependent_calls: cfg
                .getattr(intern!(py, "_predecessor_dependent_calls"))?
                .cast_into::<PyDict>()?,
            block_addrs_with_return: model
                .getattr(intern!(py, "_block_addrs_with_return"))?
                .cast_into::<PySet>()?,
            func_addrs_from_symbols: cfg
                .getattr(intern!(py, "_function_addresses_from_symbols"))?,
            eh_frame_boundary_addrs: cfg.getattr(intern!(py, "_eh_frame_boundary_addrs"))?,
            used_prologue_addrs: cfg.getattr(intern!(py, "_used_function_prologue_addrs"))?,
            known_thunks: cfg
                .getattr(intern!(py, "_known_thunks"))?
                .cast_into::<PyDict>()?,
            seg_list: cfg
                .getattr(intern!(py, "_seg_list"))?
                .cast_into::<SegmentList>()?,
            md_store: model
                .getattr(intern!(py, "_memory_data"))?
                .getattr(intern!(py, "_store"))?
                .cast_into::<MemoryDataStore>()?,
            xref_store: cfg
                .getattr(intern!(py, "kb"))?
                .getattr(intern!(py, "xrefs"))?
                .getattr(intern!(py, "_store"))?
                .cast_into::<XRefStore>()?,
            insn_to_data: model
                .getattr(intern!(py, "_insn_to_data"))?
                .cast_into::<InsnDataMap>()?,
            progress,
            arm: if self.conf.arch == ArchKind::Arm {
                Some(ArmCtx {
                    assumptions: cfg.getattr(intern!(py, "_decoding_assumptions"))?,
                    relations: cfg.getattr(intern!(py, "_decoding_assumption_relations"))?,
                    prologue_addrs: cfg.getattr(intern!(py, "_function_prologue_addrs"))?,
                })
            } else {
                None
            },
        })
    }

    /// Hands buffered effects to Python; must run before any Python code that may read them.
    fn flush(&mut self, ctx: &Ctx<'_>) -> PyResult<()> {
        if self.cfb_blocks.as_ref().is_none_or(Vec::is_empty)
            && self.new_node_addrs.is_empty()
            && self.data_refs.is_empty()
            && self.dirty_views.is_empty()
        {
            return Ok(());
        }
        let t0 = Instant::now();
        let r = self.flush_inner(ctx);
        self.t_flush.fetch_add(
            t0.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        r?;
        // CFB event handlers are Python code
        self.sync_mirrors(ctx)
    }

    fn flush_inner(&mut self, ctx: &Ctx<'_>) -> PyResult<()> {
        let py = ctx.cfg.py();
        if let Some(blocks) = &mut self.cfb_blocks
            && !blocks.is_empty()
        {
            let blocks = std::mem::take(blocks);
            // (store, lift profile, whether the CFBlanket wants events, whether per object)
            let (store, profile, want, per_object): (Bound<'_, CfbStore>, u32, bool, bool) = ctx
                .cfg
                .call_method0(intern!(py, "_cfb_scan_args"))?
                .extract()?;
            if per_object {
                // on_object_added sees the blanket after each block, and on_objects_added gets one batch, as
                // with add_objs
                ctx.cfg.call_method0(intern!(py, "_cfb_begin_scan_batch"))?;
                for block in &blocks {
                    store
                        .get()
                        .add_scan_blocks(py, std::slice::from_ref(block), profile, true)?;
                    ctx.cfg.call_method0(intern!(py, "_cfb_deliver_events"))?;
                }
                ctx.cfg.call_method0(intern!(py, "_cfb_end_scan_batch"))?;
            } else {
                store.get().add_scan_blocks(py, &blocks, profile, want)?;
                if want {
                    ctx.cfg.call_method0(intern!(py, "_cfb_deliver_events"))?;
                }
            }
        }
        if !self.new_node_addrs.is_empty() {
            // A Python callback can materialize the address index at any flush.
            // Resolve it here so later batches also keep the new index current.
            let na = ctx.model.getattr(intern!(py, "_node_addrs"))?;
            if !na.is_none() {
                na.call_method1(
                    intern!(py, "update"),
                    (std::mem::take(&mut self.new_node_addrs),),
                )?;
            } else {
                self.new_node_addrs.clear();
            }
        }
        if !self.data_refs.is_empty() {
            self.record_data_refs(ctx)?;
        }
        if !self.dirty_views.is_empty() {
            let addrs = std::mem::take(&mut self.dirty_views);
            ctx.cfg
                .call_method1(intern!(py, "_mark_function_views_dirty"), (addrs,))?;
        }
        Ok(())
    }

    /// Calls CFGFast code from inside a run slice. We flush the buffered effects first because the callee may read
    /// them.
    fn call_cfg<'py, R>(
        &mut self,
        ctx: &Ctx<'py>,
        f: impl FnOnce(&Bound<'py, PyAny>) -> PyResult<R>,
    ) -> PyResult<R> {
        self.enter_python(ctx, true)?;
        let t0 = Instant::now();
        let r = f(&ctx.cfg);
        self.t_callback.fetch_add(
            t0.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        self.leave_python(ctx)?;
        r
    }

    /// What `_add_data_reference` does with the model, the xref manager and `insn_addr_to_memory_data`. The segment
    /// list is already updated.
    fn record_data_refs(&mut self, ctx: &Ctx<'_>) -> PyResult<()> {
        let pool = ctx.index_pool;
        let mut new_memory_data_addrs = Vec::with_capacity(self.destinations.len());
        {
            let mds = &mut ctx.md_store.shared_mut()?.inner;
            let xrefs = &mut ctx.xref_store.shared_mut()?.inner;
            let insn_to_data = &mut ctx.insn_to_data.shared_mut()?.inner;
            let refs = &mut self.data_refs;
            let data = &mut self.insn_refs;
            let new_addrs = &mut new_memory_data_addrs;
            // Record discovery order immediately. Each worker applies its
            // own ordered stream. Readers join it before looking up a record.
            for (addr, first) in self.destinations.drain(..) {
                let (sort, size) = match first {
                    Destination::Memory(size, sort) => {
                        new_addrs.push(addr);
                        (sort, size)
                    }
                    Destination::SegmentBoundary => (Cow::Borrowed(SORT_SEGMENT_BOUNDARY), Some(0)),
                };
                if let Some(pool) = pool {
                    mds.enqueue_one(pool, (addr, sort, size));
                } else {
                    mds.add_memory_data(addr, Some(&sort), size.map(i128::from));
                }
            }
            if let Some(pool) = pool {
                xrefs.enqueue(pool, refs);
                insn_to_data.enqueue(pool, data);
            } else {
                let mut add_xrefs = || {
                    for &x in refs.iter() {
                        xrefs.add(x);
                    }
                };
                let mut add_data = || {
                    for &(ins, dst) in data.iter() {
                        insn_to_data.insert(ins, dst);
                    }
                };
                if refs.len() >= 1024
                    && let Some(pool) = crate::cfg::parallel::pool()
                {
                    pool.in_place_scope(|scope| {
                        scope.spawn(|_| add_xrefs());
                        add_data();
                    });
                } else {
                    add_xrefs();
                    add_data();
                }
            }
            self.data_refs.clear();
            self.insn_refs.clear();
            self.recent_memory.fill(None);
        }
        if !new_memory_data_addrs.is_empty() {
            self.new_memory_data_addrs
                .bind(ctx.cfg.py())
                .call_method1(intern!(ctx.cfg.py(), "extend"), (new_memory_data_addrs,))?;
        }
        Ok(())
    }

    fn py_set_contains(set: &Bound<'_, PyAny>, addr: u64) -> PyResult<bool> {
        set.contains(addr)
    }

    fn is_hooked(&self, ctx: &Ctx<'_>, addr: u64) -> PyResult<bool> {
        self.hooks.contains(ctx.cfg.py(), addr)
    }

    /// Whether a job at `addr` starts a function of its own: a function symbol or an FDE start.
    fn starts_function(&self, ctx: &Ctx<'_>, addr: u64) -> PyResult<bool> {
        let py = ctx.cfg.py();
        Ok(self.symbols.contains(py, addr)? || self.eh_boundary.contains(py, addr)?)
    }

    // ------------------------------------------------------------------------------------------------------------
    // Planning (no side effects)
    // ------------------------------------------------------------------------------------------------------------

    fn plan(&mut self, ctx: &Ctx<'_>, rec: &PlanInput) -> PyResult<Plan> {
        let py = ctx.cfg.py();
        let addr = rec.addr;
        let Some(region_end) = self.regions.region_end(addr) else {
            // _pre_job_handling lets only the jobs in pseudo objects and at hooks outside all objects through
            let snap = &self.snapshot.bind(py).get().inner;
            let allowed = snap
                .find_object_containing(addr, true)
                .is_none_or(|oi| snap.objects[oi].kind == BackendKind::Pseudo);
            if allowed && let Some(plan) = self.plan_extern(ctx, rec)? {
                return Ok(plan);
            }
            return Ok(Plan::Escape("outside_regions"));
        };
        if rec.orphan {
            return Ok(Plan::Escape("orphan_source"));
        }

        // _scan_block
        let mut cur = rec.func_addr;
        if self.starts_function(ctx, addr)? {
            cur = addr;
        }
        if self.is_hooked(ctx, addr)? || self.is_syscall_addr(ctx, addr)? {
            if let Some(plan) = self.plan_extern(ctx, rec)? {
                return Ok(plan);
            }
            return Ok(Plan::Escape("hooked_or_syscall"));
        }
        let sweep = &self.regions;

        // _generate_cfgnode
        let graph = self.graph.bind(py).get();
        if let Some((node, func)) = graph.with_scan_nodes(|s| s.scan_node_at(addr))? {
            return Ok(match func {
                Some(func) => Plan::Existing { cur, node, func },
                None => Plan::Escape("existing_node_without_function"),
            });
        }
        let is_arm = self.conf.arch == ArchKind::Arm;
        let real_addr = if is_arm { addr & !1 } else { addr };

        if is_arm && ctx.seg_list.shared()?.occupied_by_sort(addr).as_deref() == Some(SORT_CODE) {
            // may split an existing node of the other mode (get_any_node(anyaddr=True))
            return Ok(Plan::Escape("arm_inside_code"));
        }

        if self.conf.repeating_threshold > 0 {
            let run = if real_addr == addr {
                sweep.repeating_before(
                    addr,
                    region_end,
                    self.conf.repeating_threshold,
                    self.conf.nop_byte,
                )
            } else {
                sweep.repeating_byte_run_length(
                    real_addr,
                    self.conf.repeating_threshold,
                    self.conf.nop_byte,
                )
            };
            if run > 0 {
                let snap = &self.snapshot.bind(py).get().inner;
                let is_padding = snap
                    .load_byte(real_addr)
                    .is_some_and(|b| self.conf.padding_bytes.contains(&b));
                let sort = if is_padding {
                    SORT_ALIGNMENT
                } else {
                    SORT_NODECODE
                };
                return Ok(Plan::NoNode {
                    occupy: Some((real_addr, run, sort)),
                });
            }
        }

        let mut distance: i64 = VEX_IRSB_MAX_SIZE;
        if !self.conf.exc_by_end.is_empty()
            && let Some((&end, _)) = self.conf.exc_by_end.range(real_addr..).next()
        {
            distance = distance.min((end - real_addr) as i64);
        }

        let snap = &self.snapshot.bind(py).get().inner;
        if snap.hot_code.contains(&addr) {
            distance = (snap.hot_code.end - real_addr).min(VEX_IRSB_MAX_SIZE as u64) as i64;
        } else if let Some(oi) = snap.find_object_containing(addr, false) {
            let obj = &snap.objects[oi];
            if obj.kind == BackendKind::MachO {
                return Ok(Plan::Escape("macho"));
            }
            let has_executable_section = obj.sections.iter().any(|s| s.is_executable);
            let section = obj.find_section_containing(addr);
            let mut segment = None;
            let mut has_executable_segment = false;
            if section.is_none() {
                has_executable_segment = obj.segments.iter().any(|s| s.is_executable);
                segment = obj.find_segment_containing(addr);
            }
            if has_executable_section
                && section.is_none()
                && has_executable_segment
                && segment.is_none()
                && self.conf.skip_unmapped_addrs
            {
                return Ok(Plan::NoNode { occupy: None });
            }
            if let Some(si) = section {
                let s = &obj.sections[si];
                if !s.is_executable {
                    return Ok(Plan::NoNode { occupy: None });
                }
                distance =
                    (s.end() as i128 - real_addr as i128).min(VEX_IRSB_MAX_SIZE as i128) as i64;
            } else if let Some(si) = segment {
                let s = &obj.segments[si];
                if !s.is_executable {
                    return Ok(Plan::NoNode { occupy: None });
                }
                distance =
                    (s.end() as i128 - real_addr as i128).min(VEX_IRSB_MAX_SIZE as i128) as i64;
            }
        }

        let store = self.store.bind(py).shared()?;
        let next_func_addr = store.next_head(addr, VEX_IRSB_MAX_SIZE as u64);
        let mut next_func_adj = 0u64;
        if let Some(nfa) = next_func_addr {
            if self.conf.instruction_alignment == 1 && self.used_prologues.contains(py, nfa)? {
                next_func_adj = 15;
            }
            let nfa_real = if is_arm { nfa & !1 } else { nfa };
            let distance_to_func =
                signed_distance(nfa_real, real_addr).saturating_add(next_func_adj as i64);
            if distance_to_func != 0 {
                distance = distance.min(distance_to_func);
            }
        }
        drop(store);

        let eh = &self.eh_sorted;
        if !eh.is_empty() {
            let idx = eh.partition_point(|&a| a <= real_addr);
            if idx < eh.len() {
                distance = distance.min((eh[idx] - real_addr) as i64);
            }
        }

        if distance < 0 {
            return Ok(Plan::Escape("negative_distance"));
        }
        let next_noncode = ctx.seg_list.shared()?.next_noncode(addr, distance as u64);
        if let Some(nc) = next_noncode {
            distance = distance.min(signed_distance(nc, real_addr));
        }

        if let Some(arm) = &ctx.arm {
            if Self::py_set_contains(&arm.assumptions, real_addr)? {
                return Ok(Plan::Escape("arm_decoding_assumption"));
            }
            if !self.conf.arm_has_arm_code && addr.is_multiple_of(2) {
                return Ok(Plan::NoNode {
                    occupy: Some((real_addr, 2, SORT_NODECODE)),
                });
            }
            if rec.job_type == JobType::CompleteScanning {
                return Ok(Plan::Escape("arm_complete_scanning"));
            }
        }

        // _get_initial_registers: X86 seeds the PIE pc register, MIPS t9 and gp, ARM r4
        let mut initial_regs: Vec<(u32, u32, u64)> = Vec::new();
        if is_arm && addr != cur {
            let store = self.store.bind(py).shared()?;
            if store.contains(cur) && store.info_contains(cur, "constant_r4")? {
                let Some(r4) = store.info_int(cur, "constant_r4")? else {
                    return Ok(Plan::Escape("arm_constant_r4_value"));
                };
                let (off, size): (u32, u32) =
                    self.arch_registers.bind(py).get_item("r4")?.extract()?;
                initial_regs.push((off, size, r4 as u64));
            }
        }
        let mut mips_gp_scan = None;
        if self.conf.arch == ArchKind::Mips {
            let regs = self.arch_registers.bind(py);
            let (t9_off, t9_size): (u32, u32) = regs.get_item("t9")?.extract()?;
            initial_regs.push((t9_off, t9_size, cur));
            let store = self.store.bind(py).shared()?;
            let has_gp = store.contains(cur) && store.info_contains(cur, "gp")?;
            if let Some((gp_off, t9_off)) = self.conf.mips32_gp
                && !has_gp
                && (0..15 * 4).contains(&(addr as i128 - cur as i128))
            {
                mips_gp_scan = Some((gp_off, t9_off, cur));
            }
            if has_gp {
                let Some(gp) = store.info_int(cur, "gp")? else {
                    return Ok(Plan::Escape("mips_gp_value"));
                };
                let (gp_off, gp_size): (u32, u32) = regs.get_item("gp")?.extract()?;
                initial_regs.push((gp_off, gp_size, gp as u64));
            }
        }
        if self.conf.arch == ArchKind::X86 {
            let store = self.store.bind(py).shared()?;
            if let Some(rs) = rec.fakeret_source
                && store.contains(rs)
                && store.info_contains(rs, "get_pc")?
            {
                return Ok(Plan::Escape("x86_get_pc_return"));
            }
            if store.contains(cur) && store.info_contains(cur, "pc_reg")? {
                let pc_reg = store.info_get(py, cur, "pc_reg")?.unwrap().into_bound(py);
                drop(store);
                let reg = pc_reg.get_item("reg")?;
                let value: u64 = pc_reg.get_item("value")?.extract()?;
                let (offset, size): (u32, u32) =
                    self.arch_registers.bind(py).get_item(reg)?.extract()?;
                initial_regs.push((offset, size, value));
            }
        }

        if let Some(prefetch) = &self.prefetch
            && let Some(summary) = prefetch.take(addr, distance, &mut self.consumed)
            && (!summary.projected
                || next_func_adj == 0
                || next_func_addr.is_none_or(|a| addr.saturating_add(u64::from(summary.size)) < a))
        {
            return Ok(Plan::Lifted {
                cur,
                summary: Box::new(summary),
                next_func_addr,
                next_func_adj,
            });
        }
        let lifter = self.lifter.bind(py).borrow();
        let lock = lifter.lock.bind(py);
        lock.call_method0(intern!(py, "acquire"))?;
        let t0 = Instant::now();
        let opts = LiftOptions::cfgfast_main(self.conf.fold_ro_const_loads);
        let result = match mips_gp_scan {
            Some(g) => lifter
                .core
                .lift_block_mips_gp(addr, distance, &initial_regs, &opts, g),
            None => lifter.core.lift_block(addr, distance, &initial_regs, &opts),
        };
        let partial = if matches!(result, Err(Fallback::PartialNoDecode))
            && self.conf.arch == ArchKind::Amd64
            && next_func_adj == 0
        {
            lifter.core.retry_partial_amd64(addr, distance, &opts)
        } else {
            None
        };
        self.t_lift.fetch_add(
            t0.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        lock.call_method0(intern!(py, "release"))?;
        if let Some(prefetch) = &self.prefetch
            && let Ok(s) = &result
        {
            prefetch.record(s);
        }
        // PyVEX retries a failed first instruction with the remaining
        // registered lifters. Only skip the round trip when none can
        // recognize this prefix. A partial block also needs this check at
        // the start of its undecodable suffix.
        let rejected = match result {
            Err(Fallback::NoInstructions | Fallback::LiftFailed) => Some(0),
            _ => partial.as_ref().map(|s| u64::from(s.size)),
        };
        if let Some(size) = rejected
            && self.conf.arch == ArchKind::Amd64
            && let Some(suffix) = addr.checked_add(size)
            && let Some(bytes) = lifter.core.load(suffix, 2)
            && ctx
                .cfg
                .call_method1(
                    intern!(py, "_empty_amd64_lift"),
                    (
                        bytes[0],
                        bytes[1],
                        if distance - size as i64 >= 3 {
                            lifter.core.load(suffix, 3).map(|b| b[2])
                        } else {
                            None
                        },
                    ),
                )?
                .is_truthy()?
        {
            if let Some(summary) = partial {
                return Ok(Plan::Lifted {
                    cur,
                    summary,
                    next_func_addr,
                    next_func_adj,
                });
            }
            let occupied = ctx
                .seg_list
                .shared()?
                .sort_at(addr)
                .is_some_and(|sort| !sort.is_empty() && sort != SORT_CODE);
            return Ok(Plan::NoNode {
                occupy: (!occupied).then_some((addr, 1, SORT_NODECODE)),
            });
        }
        match result {
            Ok(summary) if is_arm && (summary.size == 0 || summary.jumpkind == IJK_NODECODE) => {
                Ok(Plan::Escape("arm_nodecode"))
            }
            Ok(summary) => Ok(Plan::Lifted {
                cur,
                summary: Box::new(summary),
                next_func_addr,
                next_func_adj,
            }),
            Err(fb) => Ok(Plan::Escape(match fb.name() {
                "no_backer" => "lift:no_backer",
                "unsupported_backer" => "lift:unsupported_backer",
                "empty_window" => "lift:empty_window",
                "offset_overflow" => "lift:offset_overflow",
                "lift_failed" => "lift:lift_failed",
                "no_instructions" => "lift:no_instructions",
                "too_many_exits" => "lift:too_many_exits",
                "partial_nodecode" => "lift:partial_nodecode",
                "unsupported_const" => "lift:unsupported_const",
                _ => "lift:other",
            })),
        }
    }

    /// Handle traced hooks as usual. On a first visit only an import in a
    /// pseudo-object with static return behavior and no custom exits can
    /// avoid the full Python procedure scan.
    fn plan_extern(&mut self, ctx: &Ctx<'_>, rec: &PlanInput) -> PyResult<Option<Plan>> {
        let py = ctx.cfg.py();
        let addr = rec.addr;
        if !self.conf.extern_jobs || !rec.has_source || rec.orphan || !self.is_hooked(ctx, addr)? {
            return Ok(None);
        }
        let cur = if self.starts_function(ctx, addr)? {
            addr
        } else {
            rec.func_addr
        };
        let id = self.graph.bind(py).get().first_node_at_addr(addr)?;
        if self.scan.bind(py).shared()?.traced.contains(&addr) {
            return Ok(id.map(|id| Plan::Extern {
                cur,
                procedure: Procedure::Existing(id),
            }));
        }
        if id.is_some()
            || !self.fn_ours
            || ctx.progress.is_some()
            || ctx.updated_nonreturning.is_none()
            || !matches!(rec.jumpkind, JK_CALL | JK_BORING)
            || cur != addr
            || (rec.jumpkind == JK_CALL && !self.store.bind(py).shared()?.contains(addr))
            || matches!(self.conf.syscall, SyscallCheck::Callback(_))
            || self.is_syscall_addr(ctx, addr)?
        {
            return Ok(None);
        }
        let snapshot = &self.snapshot.bind(py).get().inner;
        if snapshot
            .find_object_containing(addr, true)
            .is_some_and(|i| snapshot.objects[i].kind == BackendKind::Pseudo)
            && let Some(hook) = ctx.sim_procedures.get_item(addr)?
            && !hook.getattr(intern!(py, "ADDS_EXITS"))?.is_truthy()?
            && !hook.getattr(intern!(py, "DYNAMIC_RET"))?.is_truthy()?
            && let Ok(no_ret) = hook.getattr(intern!(py, "NO_RET"))?.extract::<bool>()
            && let Ok(name) = hook
                .getattr(intern!(py, "display_name"))?
                .extract::<String>()
        {
            return Ok(Some(Plan::Extern {
                cur,
                procedure: Procedure::Import { name, no_ret },
            }));
        }
        Ok(None)
    }

    // ------------------------------------------------------------------------------------------------------------
    // Committing a job
    // ------------------------------------------------------------------------------------------------------------

    fn seg_occupy(ctx: &Ctx<'_>, addr: u64, size: u64, sort: &str) -> PyResult<()> {
        ctx.seg_list
            .shared_mut()?
            .occupy_borrowed(addr, size, Some(sort));
        Ok(())
    }

    /// The rest of `_generate_cfgnode` after the lift: returns the new node, or None.
    fn create_node(
        &mut self,
        ctx: &Ctx<'_>,
        rec: &JobRec,
        cur: u64,
        summary: &mut LiftSummary,
        next_func_addr: Option<u64>,
        next_func_adj: u64,
    ) -> PyResult<Option<(ScanNode, Option<Option<bool>>)>> {
        let py = ctx.cfg.py();
        let addr = rec.addr;
        let is_arm = self.conf.arch == ArchKind::Arm;
        let is_thumb = is_arm && addr % 2 == 1;
        let real_addr = if is_arm { addr & !1 } else { addr };
        if let Some(arm) = &ctx.arm {
            // track the decoding assumption of the block
            let src_realaddr = match &rec.src() {
                Some(src) => {
                    let a = src.addr & 0xFFFF_FFFE;
                    Self::py_set_contains(&arm.assumptions, a)?.then_some(Some(a))
                }
                None => matches!(
                    rec.job_type,
                    JobType::FunctionPrologue | JobType::CompleteScanning
                )
                .then_some(None),
            };
            if let Some(src_realaddr) = src_realaddr {
                let size = summary.size.max(1);
                self.call_cfg(ctx, |cfg| {
                    cfg.call_method1(
                        intern!(py, "_rust_decoding_assumption"),
                        (
                            src_realaddr,
                            real_addr,
                            size,
                            is_thumb,
                            jk_name(rec.jumpkind),
                        ),
                    )
                    .map(drop)
                })?;
            }
        }
        let is_nodecode = summary.size == 0 || summary.jumpkind == IJK_NODECODE;
        if is_nodecode {
            let occupied = ctx.seg_list.shared()?.occupied_by_sort(real_addr);
            if let Some(s) = &occupied
                && !s.is_empty()
                && s != SORT_CODE
            {
                return Ok(None);
            }
            let irsb_size = summary.size as u64;
            let mut valid_ins = false;
            let mut nodecode_size = 1u64;
            // ud2 is decoded by VEX and counted towards the block size
            let snap = &self.snapshot.bind(py).get().inner;
            if let Some(b) = snap.window(real_addr, irsb_size as usize)
                && b.len() >= 2
                && b[b.len() - 2..] == [0x0f, 0x0b]
            {
                valid_ins = true;
                nodecode_size = 0;
            }
            if !valid_ins {
                Self::seg_occupy(ctx, real_addr, irsb_size, SORT_CODE)?;
                Self::seg_occupy(ctx, real_addr + irsb_size, nodecode_size, SORT_NODECODE)?;
                if irsb_size == 0 {
                    return Ok(None);
                }
            }
            Self::seg_occupy(ctx, real_addr, irsb_size, SORT_CODE)?;
            if nodecode_size > 0 {
                Self::seg_occupy(ctx, real_addr + irsb_size, nodecode_size, SORT_NODECODE)?;
            }
        }

        // the CFB gets the block as lifted, before the shrink below
        let lifted_size = summary.size;
        if let Some(nfa) = next_func_addr
            && next_func_adj > 0
            && summary.addr + summary.size as u64 >= nfa
            && summary.instruction_addresses.contains(&nfa)
        {
            summary.size = ((if is_arm { nfa & !1 } else { nfa }) - real_addr) as u32;
            summary.instruction_addresses.retain(|a| *a < nfa);
            summary.data_refs.retain(|d| d.ins_addr < nfa);
            summary.exits.retain(|e| e.ins_addr < nfa);
            summary.next = NextExpr::Const(nfa);
        }

        if rec.job_type == JobType::CompleteScanning
            && addr == cur
            && summary.jumpkind == IJK_NODECODE
        {
            Self::seg_occupy(ctx, real_addr, (summary.size as u64).max(1), SORT_NODECODE)?;
            return Ok(None);
        }

        if summary.size > 0 {
            Self::seg_occupy(ctx, real_addr, summary.size as u64, SORT_CODE)?;
        }

        // CFGNode(addr, size, ..., function_address=cur, irsb=summary, byte_string=<loader bytes>) + model.add_node
        self.scan_fields(summary, cur, is_thumb, None)?;
        let fields = &self.scan_node;
        let size = summary.size as i64;
        let graph = self.graph.bind(py);
        let node = |id| ScanNode {
            id,
            size: summary.size,
            thumb: is_thumb,
            ordinary: true,
            x87: fields.uses_x87_stack,
        };
        let result = if self.conf.arch != ArchKind::X86
            && ctx.progress.is_none()
            && let Some(edge) = self.deferred(ctx, rec, cur)?
        {
            graph.get().with_scan_updates(py, |s| {
                let target = node(s.add_node_rec(addr, size, fields)?.0);
                s.set_block_id_node(target.id)?;
                let status = edge.commit(py, s, target, self.conf.tracks_x87)?;
                Ok((target, status))
            })?
        } else {
            let target = node(graph.get().add_model_node(addr, size, fields)?);
            (target, None)
        };
        self.new_node_addrs.push(addr);
        if let Some(blocks) = &mut self.cfb_blocks {
            blocks.push((addr, lifted_size));
        }
        Ok(Some(result))
    }

    /// A packed lift has already written the instruction sizes. All
    /// other lifts derive them from the actual instruction addresses.
    fn scan_fields(
        &mut self,
        summary: &LiftSummary,
        cur: u64,
        is_thumb: bool,
        packed_base: Option<u64>,
    ) -> PyResult<()> {
        let fields = &mut self.scan_node;
        fields.func = Some(cur);
        fields.thumb = is_thumb;
        fields.uses_x87_stack = Some(summary.uses_x87_stack);
        if let Some(base) = packed_base {
            fields.ins_base = base;
            return Ok(());
        }
        let ia = &summary.instruction_addresses;
        fields.ins_base = ia.first().copied().unwrap_or(0);
        let ins_sizes = &mut fields.ins_sizes;
        ins_sizes.clear();
        for w in ia.windows(2) {
            let d = w[1].wrapping_sub(w[0]);
            if d > 255 {
                return Err(PyTypeError::new_err(
                    "instruction size does not fit in a byte",
                ));
            }
            ins_sizes.push(d as u8);
        }
        if !ia.is_empty() {
            ins_sizes.push(0);
        }
        Ok(())
    }

    /// The node spec and the flags of a node.
    fn node_spec(&mut self, ctx: &Ctx<'_>, id: u64) -> PyResult<(NodeSpec, u16)> {
        let py = ctx.cfg.py();
        let g = self.graph.bind(py).get();
        let (addr, size, flags, has_simprocedure_name) = g.node_spec_fields(id)?;
        if let Some(length) = self.hooks.length(py, addr)? {
            return Ok(((NodeKind::Hook, addr, length, false), flags));
        }
        if !has_simprocedure_name && flags & FLAG_SYSCALL == 0 {
            let spec = (NodeKind::Block, addr, size as u32, flags & FLAG_THUMB != 0);
            return Ok((spec, flags));
        }
        let spec = self.call_py(ctx, |me| {
            let kwargs = PyDict::new(py);
            kwargs.set_item(intern!(py, "cfg_node"), me.resolver.bind(py).call1((id,))?)?;
            ctx.cfg
                .call_method(intern!(py, "_snippet_spec"), (), Some(&kwargs))?
                .extract()
        })?;
        Ok((spec, flags))
    }

    /// Runs a function store operation that creates missing functions. Creating one may run Python code.
    fn with_functions<R>(
        &mut self,
        ctx: &Ctx<'_>,
        f: impl FnOnce(&Self) -> PyResult<R>,
    ) -> PyResult<R> {
        let py = ctx.cfg.py();
        let before = self.store.bind(py).shared()?.python_calls();
        let r = f(self)?;
        if self.store.bind(py).shared()?.python_calls() != before {
            self.leave_python(ctx)?;
        }
        Ok(r)
    }

    fn set_returning_true(&self, py: Python<'_>, func: u64) -> PyResult<()> {
        let mut store = self.store.bind(py).shared_mut()?;
        if store.returning(func)? != Some(true) {
            store.set_returning(func, Some(true))?;
        }
        Ok(())
    }

    fn deferred<'a>(
        &self,
        ctx: &'a Ctx<'_>,
        rec: &'a JobRec,
        owner: u64,
    ) -> PyResult<Option<crate::cfg::jobs::Deferred<'a>>> {
        let py = ctx.cfg.py();
        if !self.fn_ours || self.hooks.contains(py, rec.addr)? {
            return Ok(None);
        }
        ctx.edge_refs
            .deferred(py, self.graph.bind(py), rec, owner, |d, a| {
                if d.is(&ctx.sim_procedures) {
                    self.hooks.contains(py, a)
                } else {
                    d.contains(a)
                }
            })
    }

    /// `cfg_job.apply_function_edges`
    fn apply_edges(&mut self, ctx: &Ctx<'_>, edges: &[FuncEdge]) -> PyResult<()> {
        if edges.is_empty() {
            return Ok(());
        }
        let py = ctx.cfg.py();
        // an edge may create functions and node specs through Python
        let before = self.store.bind(py).shared()?.python_calls();
        let current;
        let refs = if self.fn_ours {
            &ctx.edge_refs
        } else {
            current = self.scan.bind(py).borrow().edge_refs(py)?;
            &current
        };
        ScanState::apply_edges(self.scan.bind(py), &ctx.cfg, edges, refs)?;
        if !self.fn_ours || self.store.bind(py).shared()?.python_calls() != before {
            self.leave_python(ctx)?;
        }
        Ok(())
    }

    /// One job, already planned; returns the jobs `_scan_block` returns.
    fn commit(
        &mut self,
        ctx: &Ctx<'_>,
        rec: &JobRec,
        plan: Plan,
        entries: &mut Vec<JobRec>,
    ) -> PyResult<()> {
        let py = ctx.cfg.py();
        match plan {
            Plan::Escape(_) => unreachable!(),
            Plan::NoNode { occupy } => {
                if let Some((a, s, sort)) = occupy {
                    Self::seg_occupy(ctx, a, s, sort)?;
                }
                Ok(())
            }
            Plan::Existing { cur, node, func } => {
                let func = self.cxx_frame_handler3(ctx, rec.addr, node.id, func)?;
                let py = ctx.cfg.py();
                let graph = self.graph.bind(py);
                let status = if self.conf.arch != ArchKind::X86
                    && ctx.progress.is_none()
                    && node.ordinary
                    && let Some(edge) = self.deferred(ctx, rec, func)?
                {
                    graph
                        .get()
                        .with_scan_updates(py, |s| edge.commit(py, s, node, self.conf.tracks_x87))?
                } else {
                    None
                };
                self.scan_tail(ctx, rec, cur, node, func, status, None, entries)
            }
            Plan::Extern { cur, procedure } => {
                let (id, first) = match procedure {
                    Procedure::Existing(id) => (id, None),
                    Procedure::Import { name, no_ret } => {
                        let fields = NodeFields {
                            func: Some(cur),
                            name: Some(name.clone()),
                            simprocedure_name: Some(name),
                            no_ret: Some(no_ret),
                            uses_x87_stack: Some(false),
                            ..Default::default()
                        };
                        let id = self
                            .graph
                            .bind(py)
                            .get()
                            .add_model_node(rec.addr, 0, &fields)?;
                        self.new_node_addrs.push(rec.addr);
                        (id, Some((no_ret, fields.name)))
                    }
                };
                // _scan_procedure up to its traced check: CFG edge, function node, then the function edges
                if let Some(SrcNode {
                    node: NodeRef::Id(src_id, _),
                    ..
                }) = rec.src()
                {
                    self.graph.bind(py).get()._record_edge(
                        py,
                        src_id,
                        id,
                        7,
                        Some(jk_name(rec.jumpkind)),
                        rec.src_ins_addr(),
                        rec.src_stmt_idx(),
                    )?;
                }
                let (spec, flags) = self.node_spec(ctx, id)?;
                let x87 = self.conf.tracks_x87.then(|| uses_x87_stack_of(flags));
                self.with_functions(ctx, |me| {
                    RecoveryFunctions::add_scanned_node(me.store.bind(py), cur, spec, x87)
                })?;
                rec.with_edges(|edges| self.apply_edges(ctx, edges))?;
                if let Some((no_ret, name)) = first {
                    self.scan.bind(py).shared_mut()?.traced.insert(rec.addr);
                    if rec.jumpkind == JK_BORING
                        && let Some(src) = rec.src()
                    {
                        self.flush(ctx)?;
                        let src = self.scan.bind(py).shared()?.resolve(py, src.node)?;
                        self.call_cfg(ctx, |cfg| {
                            cfg.call_method1(intern!(py, "_check_plt_stub"), (src, name))
                                .map(drop)
                        })?;
                        self.count("hook:jump");
                    }
                    if no_ret {
                        ctx.updated_nonreturning.as_ref().unwrap().add(cur)?;
                        self.store
                            .bind(py)
                            .shared_mut()?
                            .set_returning(cur, Some(false))?;
                    } else {
                        ctx.block_addrs_with_return.add(rec.addr)?;
                        self.with_functions(ctx, |me| {
                            RecoveryFunctions::add_return_from(me.store.bind(py), cur, spec)
                        })?;
                    }
                    self.count("hook:import");
                }
                Ok(())
            }
            Plan::Lifted {
                cur,
                mut summary,
                next_func_addr,
                next_func_adj,
            } => {
                let Some((node, status)) =
                    self.create_node(ctx, rec, cur, &mut summary, next_func_addr, next_func_adj)?
                else {
                    return Ok(());
                };
                let func = self.cxx_frame_handler3(ctx, rec.addr, node.id, cur)?;
                self.scan_tail(
                    ctx,
                    rec,
                    cur,
                    node,
                    func,
                    status,
                    Some(&mut summary),
                    entries,
                )
            }
        }
    }

    /// Whether a job follows a return site whose callee is not known to return.
    fn behind_undecided_call(&self, py: Python<'_>, rec: &JobRec) -> PyResult<bool> {
        if rec.jumpkind != JK_FAKERET {
            return Ok(false);
        }
        let Some(callee) = rec.returning_source() else {
            return Ok(true);
        };
        let store = self.store.bind(py).shared()?;
        Ok(!store.contains(callee) || store.returning(callee)? != Some(true))
    }

    /// `_scan_irsb` after `_generate_cfgnode`.
    #[expect(clippy::too_many_arguments)]
    fn scan_tail(
        &mut self,
        ctx: &Ctx<'_>,
        rec: &JobRec,
        current_func_addr: u64,
        node: ScanNode,
        function_addr: u64,
        local: Option<Option<bool>>,
        summary: Option<&mut LiftSummary>,
        entries: &mut Vec<JobRec>,
    ) -> PyResult<()> {
        let py = ctx.cfg.py();
        let addr = rec.addr;
        let scan = self.scan.bind(py).clone();
        let scan = &scan;
        let id = node.id;

        // cfg_job.apply_function_edges
        if local.is_none() {
            rec.with_edges(|edges| self.apply_edges(ctx, edges))?;
            if let Some(src) = &rec.src() {
                let NodeRef::Id(src_id, _) = src.node else {
                    unreachable!()
                };
                self.graph.bind(py).get()._record_edge(
                    py,
                    src_id,
                    id,
                    7,
                    Some(jk_name(rec.jumpkind)),
                    rec.src_ins_addr(),
                    rec.src_stmt_idx(),
                )?;
            }
        }

        let returning = if let Some(known) = local {
            known
        } else {
            // The plan already read this block, including the x87 flag.
            // Re-check hooks after edge callbacks and defer special nodes.
            let (spec, x87) = if node.ordinary
                && self.conf.arch != ArchKind::X86
                && ctx.progress.is_none()
                && !self.is_hooked(ctx, addr)?
            {
                ((NodeKind::Block, addr, node.size, node.thumb), node.x87)
            } else {
                let (spec, flags) = self.node_spec(ctx, id)?;
                (spec, uses_x87_stack_of(flags))
            };
            RecoveryFunctions::add_scanned_node(
                self.store.bind(py),
                function_addr,
                spec,
                self.conf.tracks_x87.then_some(x87),
            )?
        };
        if returning != Some(true)
            && let Some(set) = &ctx.updated_nonreturning
            && self.nonret_added.insert(function_addr)
        {
            set.add(function_addr)?;
        }

        // tail-call hack
        if current_func_addr != function_addr
            && returning.is_some()
            && !self.behind_undecided_call(py, rec)?
        {
            let mut store = self.store.bind(py).shared_mut()?;
            if store.contains(current_func_addr) {
                if store.returning(current_func_addr)? != returning {
                    store.set_returning(current_func_addr, returning)?;
                }
                drop(store);
                if returning == Some(true) {
                    scan.borrow_mut()
                        .pending
                        .add_returning_function(Some(current_func_addr));
                }
            }
        }

        // traced
        let is_arm = self.conf.arch == ArchKind::Arm;
        let real_addr = if is_arm { addr & !1 } else { addr };
        let traced = !scan.borrow_mut().traced.insert(real_addr);
        if traced {
            if rec.jumpkind == JK_BORING {
                entries.extend(self.resolve_call_again(ctx, addr, id, function_addr)?);
            }
            return Ok(());
        }
        let Some(summary) = summary else {
            return Ok(());
        };

        self.block_arch_specific(ctx, addr, id, function_addr, rec.gp(), summary)?;
        let block = Block::new(addr, id, function_addr, summary);

        if self.conf.collect_data_ref && !summary.data_refs.is_empty() {
            self.process_data_refs(ctx, summary)?;
        }

        self.create_successors(ctx, block, entries)
    }

    fn create_successors(
        &mut self,
        ctx: &Ctx<'_>,
        block: Block<'_>,
        entries: &mut Vec<JobRec>,
    ) -> PyResult<()> {
        let py = ctx.cfg.py();
        let addr = block.addr;
        let summary = block.summary;
        let is_arm = self.conf.arch == ArchKind::Arm;
        let real_addr = if is_arm { addr & !1 } else { addr };

        // Most ordinary blocks have only the default successor. Let the
        // same job creator consume that edge directly from the stack.
        let default_ins = summary.block_branch_ins_addr(self.conf.branch_delay_slot);
        let default = Succ {
            stmt_idx: DEFAULT_STATEMENT,
            ins_addr: default_ins,
            target: match summary.next {
                NextExpr::Const(v) => Some(v),
                _ => None,
            },
            jk: jk_from_vex(summary.jumpkind),
        };
        let exception = addr
            .checked_add(summary.size as u64)
            .and_then(|end| self.conf.exc_by_end.get(&end));
        if !is_arm && summary.exits.is_empty() && exception.is_none() {
            return self.create_jobs(ctx, &block, std::slice::from_ref(&default), 0, entries);
        }
        let mut succs: Successors = summary
            .conditional_successors(self.conf.branch_delay_slot, is_arm)
            .map(|s| Succ {
                stmt_idx: s.stmt_idx as i64,
                ins_addr: Some(s.ins_addr),
                target: Some(s.dst),
                jk: jk_from_vex(s.jumpkind),
            })
            .collect();
        succs.push(default);
        if let Some(handler) = exception {
            succs.push(Succ {
                stmt_idx: DEFAULT_STATEMENT,
                ins_addr: default_ins,
                target: *handler,
                jk: JK_EXCEPTION,
            });
        }

        if is_arm {
            succs = self.arm_post_process_successors(ctx, &block, succs)?;
        }

        for i in 0..succs.len() {
            let n = entries.len();
            self.create_jobs(ctx, &block, &succs, i, entries)?;
            if let Some(arm) = &ctx.arm {
                for e in &entries[n..] {
                    if e.jumpkind == JK_BORING || e.jumpkind == JK_FAKERET {
                        let dst = e.addr & 0xFFFF_FFFE;
                        self.call_py(ctx, |_| {
                            arm.relations
                                .call_method1(intern!(py, "add_edge"), (real_addr, dst))
                                .map(drop)
                        })?;
                    }
                }
            }
        }
        Ok(())
    }

    /// `CFGFast._mips_determine_function_gp` from the lift-time scan; None when Python must decide.
    fn mips_gp_from_scan(
        &self,
        py: Python<'_>,
        func: u64,
        summary: &LiftSummary,
    ) -> Option<Option<u64>> {
        let scan = summary.mips_gp.as_ref()?;
        // a block cut short at a function start is re-lifted at its new size in Python
        if scan.func_addr != func || scan.insns != summary.instruction_addresses.len() {
            return None;
        }
        let Some((_, last_addr)) = scan.last_gp else {
            return Some(None);
        };
        let word = self
            .snapshot
            .bind(py)
            .get()
            .inner
            .load_bytes(last_addr, 4)?;
        let word: [u8; 4] = word.try_into().ok()?;
        let word = if self.conf.big_endian {
            u32::from_be_bytes(word)
        } else {
            u32::from_le_bytes(word)
        };
        // lui (opcode 0x0f with rs = 0): the block only yields the upper half of $gp
        if word & 0xFFE0_0000 == 0x3C00_0000 {
            return Some(None);
        }
        scan.value
    }

    /// The bytes of a node (`CFGNode.byte_string`).
    fn node_bytes(
        &self,
        py: Python<'_>,
        id: u64,
        addr: u64,
        size: u64,
    ) -> PyResult<Option<Vec<u8>>> {
        let (mode, manual) = self.graph.bind(py).get().node_bytes_rec(id)?;
        Ok(match mode {
            BYTES_LOADER => self
                .snapshot
                .bind(py)
                .get()
                .inner
                .load_bytes(addr, size as usize),
            BYTES_MANUAL => manual,
            _ => None,
        })
    }

    /// The X86 `___CxxFrameHandler3` check of `_scan_irsb`; returns the (possibly updated) function address.
    fn cxx_frame_handler3(
        &mut self,
        ctx: &Ctx<'_>,
        addr: u64,
        id: u64,
        func: u64,
    ) -> PyResult<u64> {
        if self.conf.arch != ArchKind::X86 {
            return Ok(func);
        }
        let py = ctx.cfg.py();
        let size = self.graph.bind(py).get().node_view(id)?.1;
        if size < 13 {
            return Ok(func);
        }
        let Some(bytes) = self.node_bytes(py, id, addr, size as u64)? else {
            return Ok(func);
        };
        if bytes.len() < 13
            || bytes[..13] != *b"\x55\x8b\xec\x83\xec\x08\x53\x56\x57\xfc\x89\x45\xfc"
        {
            return Ok(func);
        }
        self.count("callback:cxx_frame_handler3");
        self.call_cfg(ctx, |cfg| {
            cfg.call_method1(intern!(py, "_mark_cxx_frame_handler3"), (addr,))
                .map(drop)
        })?;
        Ok(addr)
    }

    fn frame_test(
        &self,
        py: Python<'_>,
        addr: u64,
        size: u32,
        addresses: impl Iterator<Item = u64>,
    ) -> (bool, Option<bool>) {
        // capstone finds `mov ebp/rbp, esp/rsp` or `lea ebp/rbp, [esp/rsp ...]` only where these opcode/ModRM
        // pairs occur; without one, the answer is True without disassembling. Otherwise the Rust decoder
        // decides, and capstone where the decoder is unsure.
        // decided: None when only capstone can tell

        let snap = &self.snapshot.bind(py).get().inner;
        match snap.window(addr, size as usize) {
            Some(bytes) => {
                let candidate = x86_frame::has_frame_pair(&bytes);
                let decided = if candidate {
                    x86_frame::check_frame(
                        &bytes,
                        addr,
                        addresses,
                        self.conf.arch == ArchKind::Amd64,
                    )
                } else {
                    Some(true)
                };
                (candidate, decided)
            }
            None => (true, None),
        }
    }

    /// `_process_block_arch_specific`
    fn block_arch_specific(
        &mut self,
        ctx: &Ctx<'_>,
        addr: u64,
        id: u64,
        func: u64,
        job_gp: Option<u64>,
        summary: &mut LiftSummary,
    ) -> PyResult<()> {
        let size = summary.size as u64;
        let py = ctx.cfg.py();
        if self.conf.arch == ArchKind::X86
            && addr == func
            && self.node_bytes(py, id, addr, size)?.as_deref()
                == Some(b"\x8b\x1c\x24\xc3".as_slice())
        {
            // __x86.get_pc_thunk.bx: mov ebx, dword ptr [esp]; ret
            let ebx = pyo3::types::PyString::new(py, "ebx");
            self.store
                .bind(py)
                .shared_mut()?
                .info_set(func, "get_pc".to_owned(), ebx.as_any())?;
        }
        match self.conf.arch {
            ArchKind::Amd64 | ArchKind::X86 => {
                let delta = addr as i128 - func as i128;
                if !(delta == 0 || (0 < delta && delta <= 0x20)) {
                    return Ok(());
                }
                if self
                    .store
                    .bind(py)
                    .shared()?
                    .info_contains(func, "bp_as_gpr")?
                {
                    return Ok(());
                }
                // capstone finds `mov ebp/rbp, esp/rsp` or `lea ebp/rbp, [esp/rsp ...]` only where these opcode/ModRM
                // pairs occur; without one, the answer is True without disassembling. Otherwise the Rust decoder
                // decides, and capstone where the decoder is unsure.
                // decided: None when only capstone can tell
                let (candidate, decided) = self.frame_test(
                    py,
                    addr,
                    summary.size,
                    summary.instruction_addresses.iter().copied(),
                );
                let bp_as_gpr = match decided {
                    Some(v) => {
                        if candidate {
                            self.count("bp_as_gpr:rust");
                        }
                        v
                    }
                    None => {
                        self.count("callback:bp_as_gpr");
                        self.call_cfg(ctx, |cfg| {
                            cfg.call_method1(intern!(py, "_bp_as_gpr_by_capstone"), (addr, size))?
                                .is_truthy()
                        })?
                    }
                };
                self.store
                    .bind(py)
                    .shared_mut()?
                    .rec_mut(func)?
                    .set_bp_as_gpr(bp_as_gpr);
                Ok(())
            }
            ArchKind::Mips => {
                let delta = addr as i128 - func as i128;
                if !(0..15 * 4).contains(&delta)
                    || self.store.bind(py).shared()?.info_contains(func, "gp")?
                {
                    return Ok(());
                }
                if let Some(found) = self.mips_gp_from_scan(py, func, summary) {
                    // the rest of the MIPS branch of _process_block_arch_specific
                    self.count("mips_gp:rust");
                    let cfg = &ctx.cfg;
                    let gp = match found {
                        Some(v) => {
                            if cfg.getattr(intern!(py, "_gp_value"))?.is_none() {
                                cfg.setattr(intern!(py, "_gp_value"), v)?;
                            }
                            Some(v)
                        }
                        None => match job_gp {
                            Some(v) => Some(v),
                            None => cfg.getattr(intern!(py, "_gp_value"))?.extract()?,
                        },
                    };
                    if let Some(v) = gp {
                        let v = v.into_pyobject(py)?;
                        self.store.bind(py).shared_mut()?.info_set(
                            func,
                            "gp".to_owned(),
                            v.as_any(),
                        )?;
                    }
                    return Ok(());
                }
                // symbolic stepping in Python
                self.count("callback:mips_gp");
                self.enter_python(ctx, true)?;
                let irsb = self.callback_summary(py, summary)?;
                let cfg_node = self.resolver.bind(py).call1((id,))?;
                let kwargs = PyDict::new(py);
                kwargs.set_item(intern!(py, "caller_gp"), job_gp)?;
                ctx.cfg.call_method(
                    intern!(py, "_process_block_arch_specific"),
                    (addr, cfg_node, irsb, func),
                    Some(&kwargs),
                )?;
                self.leave_python(ctx)
            }
            ArchKind::Arm => {
                // the heuristics that need statements or capstone run in Python, for the whole block
                let store = self.store.bind(py).shared()?;
                let thumb = addr % 2 == 1;
                let read_lr = self.conf.arm_ret_heuristics
                    && addr != func
                    && store.info_contains(func, "lr_saved_on_stack")?
                    && store.info_bool(func, "lr_saved_on_stack")? != Some(false)
                    && summary.jumpkind == IJK_BORING
                    && matches!(summary.next, NextExpr::Tmp(_));
                let ifunc = self.conf.arm_pattern_match_ifuncs
                    && thumb
                    && size == 26
                    && summary.instructions == 8
                    && jk_from_vex(summary.jumpkind) == JK_RET;
                let constant_r4 = !thumb && addr == func && size > 0;
                drop(store);
                if !(read_lr || ifunc || constant_r4) {
                    return Ok(());
                }
                self.count("callback:arm_arch_specific");
                self.enter_python(ctx, true)?;
                let irsb = self.callback_summary(py, summary)?;
                let cfg_node = self.resolver.bind(py).call1((id,))?;
                ctx.cfg.call_method1(
                    intern!(py, "_process_block_arch_specific"),
                    (addr, cfg_node, irsb.clone_ref(py), func),
                )?;
                // _arm_track_read_lr_from_stack may turn the exit into a return
                summary.jumpkind = irsb.borrow(py).jumpkind;
                self.leave_python(ctx)
            }
            ArchKind::Other => Ok(()),
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // Data references
    // ------------------------------------------------------------------------------------------------------------

    fn process_data_refs(&mut self, ctx: &Ctx<'_>, s: &LiftSummary) -> PyResult<()> {
        let py = ctx.cfg.py();
        let assumption = match &ctx.arm {
            Some(arm) => Some(
                arm.assumptions
                    .call_method1(intern!(py, "get"), (s.addr & !1,))?,
            )
            .filter(|a| !a.is_none()),
            None => None,
        };
        self.record_refs(ctx, s, ctx.seg_list.shared_mut()?, assumption)
            .map(drop)
    }

    /// Keep a single, exclusive segment view through the ordered scan.
    /// Only the ARM handlers can call back while recording references.
    fn record_refs<'py>(
        &mut self,
        ctx: &Ctx<'py>,
        s: &LiftSummary,
        mut segments: PyRefMut<'py, SegmentList>,
        assumption: Option<Bound<'py, PyAny>>,
    ) -> PyResult<PyRefMut<'py, SegmentList>> {
        let py = ctx.cfg.py();
        let max_addr: i128 = if self.conf.bits == 32 {
            0xFFFF_FFFF
        } else {
            0xFFFF_FFFF_FFFF_FFFF
        };
        for r in &s.data_refs {
            if r.data_addr as i128 + r.data_size as i128 > max_addr {
                continue;
            }
            let ts = data_ref_type_str(r.data_type);
            let (dt, is_store) = if ts == "integer(store)" {
                (SORT_INTEGER, true)
            } else {
                (ts, false)
            };
            self.add_data_reference(
                py,
                &segments,
                s.addr,
                r.stmt_idx as i64,
                r.ins_addr,
                r.data_addr,
                Some(r.data_size as i64),
                dt,
            )?;
            if r.data_size != 0 && !segments.is_occupied(r.data_addr) {
                let exec = is_store && addr_in_regions(&self.regions.exec_regions, r.data_addr);
                if !exec {
                    if r.data_size < 0 {
                        return Err(PyTypeError::new_err("negative data reference size"));
                    }
                    segments.occupy_borrowed(r.data_addr, r.data_size as u64, Some(SORT_UNKNOWN));
                    if let Some(assumption) = &assumption {
                        drop(segments);
                        self.call_py(ctx, |_| {
                            assumption
                                .call_method1(
                                    intern!(py, "add_data_seg"),
                                    (r.data_addr, r.data_size),
                                )
                                .map(drop)
                        })?;
                        segments = ctx.seg_list.shared_mut()?;
                    }
                }
            }
            if self.conf.arch == ArchKind::Arm && r.data_size as i64 == self.conf.arch_bytes {
                drop(segments);
                self.arm_inlined_data(ctx, s.addr, r)?;
                segments = ctx.seg_list.shared_mut()?;
            }
        }
        Ok(segments)
    }

    /// `_process_irsb_data_ref_inlined_data`: ARM literal-pool pointers.
    fn arm_inlined_data(
        &mut self,
        ctx: &Ctx<'_>,
        irsb_addr: u64,
        r: &crate::vexlift::DataRef,
    ) -> PyResult<()> {
        let py = ctx.cfg.py();
        let snap = self.snapshot.bind(py).get().inner.clone();
        let readable_section = |a: u64| -> Option<&crate::cfg::scan::RegionInfo> {
            let (oi, si) = snap.find_section_containing(a)?;
            Some(&snap.objects[oi].sections[si])
        };
        let Some(sec) = readable_section(r.data_addr) else {
            return Ok(());
        };
        if !sec.is_readable || sec.is_writable {
            return Ok(());
        }
        let Some(mut v) = snap.load_word(r.data_addr, r.data_size as usize) else {
            return Ok(());
        };
        // a direct pointer
        if let Some(sec2) = readable_section(v)
            && sec2.is_readable
        {
            self.add_data_reference(
                py,
                &*ctx.seg_list.shared()?,
                irsb_addr,
                r.stmt_idx as i64,
                r.ins_addr,
                v,
                None,
                SORT_UNKNOWN,
            )?;
            let align = self.conf.instruction_alignment.max(1);
            if sec2.is_executable && !ctx.seg_list.shared()?.is_occupied(v) && v % align == 0 {
                if !self.conf.arm_has_arm_code && v % 2 != 1 {
                    return Ok(());
                }
                let mut job = JobRec::new(v, v, JK_BORING);
                job.job_type = JobType::DatarefHints;
                let mut st = self.scan.bind(py).borrow_mut();
                st.register_job(v, &job);
                st.pending.add(job);
            }
            return Ok(());
        }
        // pc + offset
        let actual_ref_ins_addr;
        if irsb_addr & 1 == 1 {
            actual_ref_ins_addr = r.ins_addr + 2;
            v = v.wrapping_add(4 + actual_ref_ins_addr) & 0xFFFF_FFFF_FFFF_FFFE;
        } else {
            actual_ref_ins_addr = r.ins_addr + 4;
            v = v.wrapping_add(8 + actual_ref_ins_addr);
        }
        if let Some(sec3) = readable_section(v)
            && sec3.is_readable
        {
            self.add_data_reference(
                py,
                &*ctx.seg_list.shared()?,
                irsb_addr,
                r.stmt_idx as i64,
                actual_ref_ins_addr,
                v,
                None,
                SORT_UNKNOWN,
            )?;
        }
        Ok(())
    }

    /// `_post_process_successors` (ARM): THUMB IT-block filtering, then no jumps into a function of the other mode.
    fn arm_post_process_successors(
        &mut self,
        ctx: &Ctx<'_>,
        b: &Block<'_>,
        succs: Successors,
    ) -> PyResult<Successors> {
        let py = ctx.cfg.py();
        let mut succs = succs;
        if b.addr % 2 == 1 {
            // _arm_thumb_filter_jump_successors without capstone where it returns early
            let mut done = succs.len() == 1 && succs[0].stmt_idx == DEFAULT_STATEMENT;
            if !done
                && let Some(last) = b.last_ins
                && succs.iter().all(|t| t.ins_addr == Some(last))
            {
                let filtered: Successors = succs
                    .iter()
                    .copied()
                    .filter(|t| {
                        let n = jk_name(t.jk);
                        matches!(n, "Ijk_Boring" | "Ijk_FakeRet" | "Ijk_Call" | "Ijk_Ret")
                            || n.starts_with("Ijk_Sys")
                    })
                    .collect();
                if filtered.len() == 1 {
                    succs = filtered;
                    done = true;
                }
            }
            if !done {
                self.count("callback:thumb_filter");
                self.enter_python(ctx, true)?;
                let all = PyList::empty(py);
                for (i, t) in succs.iter().enumerate() {
                    all.append((t.stmt_idx, t.ins_addr, t.target, jk_name(t.jk), i))?;
                }
                let irsb = self.callback_summary(py, b.summary)?;
                let kept: Vec<usize> = ctx
                    .cfg
                    .call_method1(intern!(py, "_rust_post_process_successors"), (irsb, all))?
                    .extract()?;
                self.leave_python(ctx)?;
                return Ok(kept.into_iter().map(|i| succs[i]).collect());
            }
        }
        let store = self.store.bind(py).shared()?;
        Ok(succs
            .into_iter()
            .filter(|t| match t.target {
                Some(a) if t.stmt_idx == DEFAULT_STATEMENT => {
                    let other = if a % 2 == 1 { a - 1 } else { a + 1 };
                    !store.contains(other)
                }
                _ => true,
            })
            .collect())
    }

    /// Build both ordered batches directly in their worker format.
    fn buffer_xref(&mut self, x: XRec, memory: bool) {
        // All scanner records are Offset references. XRefManager keeps
        // the first record for an instruction/destination pair.
        if !self
            .data_refs
            .last()
            .is_some_and(|prev| prev.ins_addr == x.ins_addr && prev.dst == x.dst)
        {
            self.data_refs.push(x);
        }
        // An ARM literal pool load does not reference the data itself.
        let pool_load = self.conf.arch == ArchKind::Arm
            && ((x.block_addr & 1 == 1 && x.dst == (x.ins_addr & !1).wrapping_add(4))
                || x.dst == x.ins_addr.wrapping_add(8));
        if memory && !pool_load {
            // The instruction map keeps just the final
            // destination. Fold consecutive assignments before dispatch.
            if let Some((addr, dst)) = self.insn_refs.last_mut()
                && *addr == x.ins_addr
            {
                *dst = x.dst;
                return;
            }
            self.insn_refs.push((x.ins_addr, x.dst));
        }
    }

    /// `_add_data_reference`, minus the stores that `flush` writes.
    #[expect(clippy::too_many_arguments)]
    fn add_data_reference(
        &mut self,
        py: Python<'_>,
        segments: &SegmentList,
        irsb_addr: u64,
        stmt_idx: i64,
        ins_addr: u64,
        data_addr: u64,
        data_size: Option<i64>,
        data_type: &'static str,
    ) -> PyResult<()> {
        let snap = &self.snapshot.bind(py).get().inner;
        let xref = XRec::offset(ins_addr, irsb_addr, stmt_idx as i32, data_addr);
        // Loadability comes from an immutable snapshot. The first sort
        // wins within a batch, even if the segment is reclassified later.
        let slot =
            (data_addr ^ (data_addr >> 7) ^ (data_addr >> 13)) as usize % RECENT_DESTINATIONS;
        if self.recent_memory[slot] == Some(data_addr) {
            self.buffer_xref(xref, true);
            return Ok(());
        }
        let entry = match self.destinations.entry(data_addr) {
            indexmap::map::Entry::Occupied(e) => {
                let memory = matches!(e.get(), Destination::Memory(..));
                if memory {
                    self.recent_memory[slot] = Some(data_addr);
                }
                self.buffer_xref(xref, memory);
                return Ok(());
            }
            indexmap::map::Entry::Vacant(e) => e,
        };
        // loader.find_loadable_containing
        let loadable = match snap.find_object_containing(data_addr, false) {
            None => false,
            Some(oi) => {
                let obj = &snap.objects[oi];
                if obj.kind == BackendKind::Pseudo {
                    false
                } else if !obj.segments.is_empty() {
                    obj.find_segment_containing(data_addr).is_some()
                } else {
                    obj.find_section_containing(data_addr).is_some()
                }
            }
        };
        if !loadable {
            if let Some(main) = snap.objects.iter().find(|o| o.is_main) {
                for seg in &main.segments {
                    if seg.vaddr.wrapping_add(seg.memsize) == data_addr {
                        entry.insert(Destination::SegmentBoundary);
                        self.buffer_xref(xref, false);
                        break;
                    }
                }
            }
            return Ok(());
        }
        let mut sort = Cow::Borrowed(data_type);
        if matches!(data_type, SORT_INTEGER | SORT_UNKNOWN)
            && let Some(existing) = segments.sort_at(data_addr)
            && existing != SORT_UNKNOWN
            && self.conf.memory_data_sorts.contains(existing)
        {
            sort = Cow::Owned(existing.to_owned());
        }
        entry.insert(Destination::Memory(data_size, sort));
        self.recent_memory[slot] = Some(data_addr);
        self.buffer_xref(xref, true);
        Ok(())
    }

    // ------------------------------------------------------------------------------------------------------------
    // Jobs
    // ------------------------------------------------------------------------------------------------------------

    fn callback_summary(&self, py: Python<'_>, s: &LiftSummary) -> PyResult<Py<LiftSummary>> {
        if !s.projected {
            return Py::new(py, s.clone());
        }
        let lifter = self.lifter.borrow(py);
        let lock = lifter.lock.bind(py);
        lock.call_method0(intern!(py, "acquire"))?;
        let result = lifter.core.lift_block(
            s.addr,
            s.size as i64,
            &[],
            &LiftOptions::cfgfast_main(self.conf.fold_ro_const_loads),
        );
        lock.call_method0(intern!(py, "release"))?;
        Py::new(
            py,
            result.map_err(|e| {
                PyTypeError::new_err(format!("cannot restore block at {:#x}: {e:?}", s.addr))
            })?,
        )
    }

    /// Hands one successor to `CFGFast._create_jobs`.
    fn create_jobs_py(
        &mut self,
        ctx: &Ctx<'_>,
        b: &Block<'_>,
        succs: &[Succ],
        i: usize,
        reason: &str,
        out: &mut Vec<JobRec>,
    ) -> PyResult<()> {
        self.count(&format!("callback:{reason}"));
        self.enter_python(ctx, true)?;
        let t0 = Instant::now();
        let r = self.create_jobs_py_inner(ctx, b, succs, i, out);
        self.t_callback.fetch_add(
            t0.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        self.leave_python(ctx)?;
        r
    }

    fn create_jobs_py_inner(
        &mut self,
        ctx: &Ctx<'_>,
        b: &Block<'_>,
        succs: &[Succ],
        i: usize,
        out: &mut Vec<JobRec>,
    ) -> PyResult<()> {
        let py = ctx.cfg.py();
        let s = succs[i];
        let all = PyList::empty(py);
        for t in succs {
            all.append((t.stmt_idx, t.ins_addr, t.target, jk_name(t.jk)))?;
        }
        let irsb = self.callback_summary(py, b.summary)?;
        let cfg_node = self.resolver.bind(py).call1((b.id,))?;
        let jobs = ctx.cfg.call_method1(
            intern!(py, "_create_jobs"),
            PyTuple::new(
                py,
                [
                    s.target.into_pyobject(py)?.into_any(),
                    jk_name(s.jk).into_pyobject(py)?.into_any(),
                    b.func.into_pyobject(py)?.into_any(),
                    irsb.into_bound(py).into_any(),
                    b.addr.into_pyobject(py)?.into_any(),
                    cfg_node,
                    s.ins_addr.into_pyobject(py)?.into_any(),
                    s.stmt_idx.into_pyobject(py)?.into_any(),
                    all.into_any(),
                ],
            )?,
        )?;
        let scan = self.scan.bind(py);
        for j in jobs.try_iter()? {
            let j = j?;
            let rec = scan.borrow_mut().ingest(py, &j)?;
            out.push(rec);
        }
        Ok(())
    }

    /// `CFGFast._create_job_call` for one resolved target of an indirect call.
    #[expect(clippy::too_many_arguments)]
    fn create_job_call_py(
        &mut self,
        ctx: &Ctx<'_>,
        b: &Block<'_>,
        s: &Succ,
        target: u64,
        jk: u16,
        reason: &str,
        out: &mut Vec<JobRec>,
    ) -> PyResult<()> {
        self.count(&format!("callback:indirect_call:{reason}"));
        self.enter_python(ctx, true)?;
        let t0 = Instant::now();
        let py = ctx.cfg.py();
        let irsb = self.callback_summary(py, b.summary)?;
        let cfg_node = self.resolver.bind(py).call1((b.id,))?;
        let jobs = ctx.cfg.call_method1(
            intern!(py, "_create_job_call"),
            (
                b.addr,
                irsb,
                cfg_node,
                s.stmt_idx,
                s.ins_addr,
                b.func,
                target,
                jk_name(jk),
            ),
        );
        self.t_callback.fetch_add(
            t0.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        let scan = self.scan.bind(py);
        for j in jobs?.try_iter()? {
            let rec = scan.borrow_mut().ingest(py, &j?)?;
            out.push(rec);
        }
        self.leave_python(ctx)
    }

    /// `CFGFast._predecessor_dependent_call_resolve_again` for a call block that has a new predecessor. Python
    /// creates the jobs of new call targets.
    fn resolve_call_again(
        &mut self,
        ctx: &Ctx<'_>,
        addr: u64,
        id: u64,
        function_addr: u64,
    ) -> PyResult<Vec<JobRec>> {
        let py = ctx.cfg.py();
        let calls = &ctx.predecessor_dependent_calls;
        if calls.is_empty() {
            return Ok(Vec::new());
        }
        let Some(known_targets) = calls.get_item(addr)? else {
            return Ok(Vec::new());
        };
        self.count("ijr:call_again");
        if let Some(h) = &self.ijr {
            let chain = h.chain.clone_ref(py);
            let (_, size, _, _) = self.graph.bind(py).get().node_spec_fields(id)?;
            let r = self.call_py(ctx, |_| {
                chain.bind(py).borrow_mut().scan_timeless(
                    py,
                    &ctx.cfg,
                    addr,
                    function_addr,
                    jumpkind_from_name(jk_name(JK_CALL)).unwrap(),
                    size as u32,
                    None,
                )
            })?;
            let has_new_target = match r {
                TimelessScan::Unresolved { .. } => false,
                TimelessScan::Resolved { targets, .. } => {
                    let mut new = false;
                    for t in targets {
                        new |= !known_targets.contains(t)?;
                    }
                    new
                }
                TimelessScan::Escape(_) => true,
            };
            if !has_new_target {
                return Ok(Vec::new());
            }
        }
        self.count("callback:call_again");
        self.enter_python(ctx, true)?;
        let cfg_node = self.resolver.bind(py).call1((id,))?;
        let jobs = ctx.cfg.call_method1(
            intern!(py, "_predecessor_dependent_call_resolve_again"),
            (cfg_node, function_addr),
        )?;
        let mut out = Vec::new();
        let scan = self.scan.bind(py);
        for j in jobs.try_iter()? {
            let rec = scan.borrow_mut().ingest(py, &j?)?;
            out.push(rec);
        }
        self.leave_python(ctx)?;
        Ok(out)
    }

    /// The indirect branch of `_create_jobs` (`_indirect_jump_encountered` and what follows) without the statement
    /// re-lift and the Python resolver loop, through the Rust resolver chain. Returns false when the successor must
    /// go to `_create_jobs` instead (nothing has happened yet then).
    fn scan_indirect(
        &mut self,
        ctx: &Ctx<'_>,
        b: &Block<'_>,
        succs: &[Succ],
        i: usize,
        jk: u16,
        out: &mut Vec<JobRec>,
    ) -> PyResult<bool> {
        let py = ctx.cfg.py();
        let Some(h) = &self.ijr else {
            return Ok(false);
        };
        let (chain, plt) = (
            h.chain.clone_ref(py),
            h.plt_all || h.reverse_plt.contains(&b.addr),
        );
        let known = h.indirect_jumps.bind(py).contains(b.addr)?;
        let escape = |me: &mut Self, reason: &str| -> PyResult<bool> {
            me.count(&format!("ijr:escape:{reason}"));
            Ok(false)
        };
        // InvalICache stays in Python
        if jk != JK_BORING && jk != JK_CALL {
            return escape(self, "kind");
        }
        if known {
            return escape(self, "known");
        }
        if jk == JK_BORING {
            // _resolve_plt (symbolic) or _indirect_jump_unresolved for a PLT stub
            if plt {
                return escape(self, "plt");
            }
            let plt_function = {
                let store = self.store.bind(py).shared()?;
                store.contains(b.addr) && store.is_plt(b.addr)?
            };
            if plt_function {
                return escape(self, "plt_function");
            }
        }
        let Some(vex_jk) = jumpkind_from_name(jk_name(jk)) else {
            return escape(self, "jumpkind");
        };
        // the chain may run Python resolvers
        let r = self.call_py(ctx, |_| {
            chain.bind(py).borrow_mut().scan_timeless(
                py,
                &ctx.cfg,
                b.addr,
                b.func,
                vex_jk,
                b.size as u32,
                Some(&b.summary.instruction_addresses),
            )
        })?;
        let s = succs[i];
        match r {
            TimelessScan::Escape(reason) => escape(self, reason),
            TimelessScan::Resolved {
                targets,
                predecessor_dependent,
                through_t9,
            } => {
                self.count("ijr:resolved");
                if predecessor_dependent {
                    ctx.predecessor_dependent_calls
                        .set_item(b.addr, PySet::new(py, &targets)?)?;
                }
                // for resolved_target in set(resolved_targets)
                let mut uniq: Vec<u64> = Vec::with_capacity(targets.len());
                for t in targets {
                    if !uniq.contains(&t) {
                        uniq.push(t);
                    }
                }
                let hashes: Vec<i64> = uniq.iter().map(|&t| py_hash_u64(t)).collect();
                for idx in cpython_set_order(&hashes) {
                    let t = uniq[idx];
                    if jk == JK_CALL {
                        self.direct_call(ctx, b, succs, i, t, jk, true, out)?;
                        continue;
                    }
                    let (to_outside, mut target_func_addr) =
                        self.branching_to_outside(ctx, b, t, jk, succs.len(), through_t9)?;
                    if jk == JK_BORING && target_func_addr == b.func && b.addr == b.func {
                        // a function thunk is at the start of its function
                        target_func_addr = t;
                    }
                    let edge = DeferredEdges::transition(b.func, to_outside, false, None);
                    let mut job = JobRec::new(t, target_func_addr, jk);
                    job.set_last_addr(Some(t));
                    job.set_src(Some(b.src()));
                    job.set_src_stmt_idx(Some(s.stmt_idx));
                    job.set_src_ins_addr(s.ins_addr);
                    job.func_edges = edge;
                    out.push(job);
                }
                Ok(true)
            }
            TimelessScan::Unresolved {
                predecessor_dependent,
            } => {
                self.count("ijr:unresolved");
                self.enter_python(ctx, true)?;
                let irsb = self.callback_summary(py, b.summary)?;
                let cfg_node = self.resolver.bind(py).call1((b.id,))?;
                let jobs = ctx.cfg.call_method1(
                    intern!(py, "_ijr_unresolved_jump"),
                    (
                        b.addr,
                        irsb,
                        cfg_node,
                        s.stmt_idx,
                        s.ins_addr,
                        b.func,
                        jk_name(jk),
                        predecessor_dependent,
                    ),
                )?;
                let scan = self.scan.bind(py);
                for j in jobs.try_iter()? {
                    let rec = scan.borrow_mut().ingest(py, &j?)?;
                    out.push(rec);
                }
                self.leave_python(ctx)?;
                Ok(true)
            }
        }
    }

    /// `_create_jobs` for successor `i`.
    fn create_jobs(
        &mut self,
        ctx: &Ctx<'_>,
        b: &Block<'_>,
        succs: &[Succ],
        i: usize,
        out: &mut Vec<JobRec>,
    ) -> PyResult<()> {
        let s = succs[i];
        let mut target = s.target;
        let mut jk = s.jk;

        if jk == JK_BORING
            && let Some(t) = target
            && let Some(kind) = self.thunks.kind(ctx.cfg.py(), t)?
        {
            match kind {
                ThunkKind::Ret => {
                    jk = JK_RET;
                    target = None;
                }
                ThunkKind::Jmp => {}
                ThunkKind::Other => return self.create_jobs_py(ctx, b, succs, i, "thunk", out),
            }
        }

        let jk_str = jk_name(jk);
        let is_syscall = jk_str.starts_with("Ijk_Sys");

        if jk == JK_CALL
            && !self.conf.call_pushes_ret
            && !self.conf.branch_delay_slot
            && b.ins_count > 0
            && s.ins_addr == b.last_ins
            && target == Some(b.summary.addr + b.summary.size as u64)
        {
            jk = JK_BORING;
        }

        // VEX ends a block at a spin-wait hint with Ijk_Yield and execution continues at the next instruction
        if jk_str == "Ijk_Yield" {
            jk = JK_BORING;
        }

        match target {
            None => {
                if jk == JK_RET {
                    self.ret_site(ctx, b)?;
                } else if self.conf.resolve_indirect_jumps
                    && (jk == JK_BORING
                        || jk == JK_CALL
                        || jk_str == "Ijk_InvalICache"
                        || is_syscall)
                {
                    let folded = if jk == JK_BORING || jk == JK_CALL {
                        self.const_folded_next(ctx, b)?
                    } else {
                        None
                    };
                    let Some(t) = folded else {
                        if self.scan_indirect(ctx, b, succs, i, jk, out)? {
                            return Ok(());
                        }
                        return self.create_jobs_py(ctx, b, succs, i, "indirect", out);
                    };
                    if jk == JK_CALL {
                        return self.direct_call(ctx, b, succs, i, t, jk, false, out);
                    }
                    let (to_outside, mut target_func_addr) =
                        self.branching_to_outside(ctx, b, t, jk, succs.len(), false)?;
                    if jk == JK_BORING && target_func_addr == b.func && b.addr == b.func {
                        // a function thunk is at the start of its function
                        target_func_addr = t;
                    }
                    let edge = DeferredEdges::transition(b.func, to_outside, false, None);
                    let mut job = JobRec::new(t, target_func_addr, jk);
                    job.set_last_addr(Some(t));
                    job.set_src(Some(b.src()));
                    job.set_src_stmt_idx(Some(s.stmt_idx));
                    job.set_src_ins_addr(s.ins_addr);
                    job.func_edges = edge;
                    out.push(job);
                }
            }
            Some(t) => {
                if jk == JK_BORING
                    || jk == JK_EXCEPTION
                    || jk_str == "Ijk_InvalICache"
                    || jk_str == "Ijk_Privileged"
                {
                    let (to_outside, target_func_addr) =
                        self.branching_to_outside(ctx, b, t, jk, succs.len(), false)?;
                    let edge =
                        DeferredEdges::transition(b.func, to_outside, jk == JK_EXCEPTION, None);
                    let mut job = JobRec::new(t, target_func_addr, jk);
                    job.set_last_addr(Some(b.addr));
                    job.set_src(Some(b.src()));
                    job.set_src_ins_addr(s.ins_addr);
                    job.set_src_stmt_idx(Some(s.stmt_idx));
                    job.func_edges = edge;
                    out.push(job);
                } else if jk == JK_CALL || is_syscall {
                    if is_syscall {
                        if let Some(job) = self.nonreturning_interrupt(ctx, b, &s)? {
                            self.count("ijr:nonreturning_interrupt");
                            out.push(job);
                            return Ok(());
                        }
                        return self.create_jobs_py(ctx, b, succs, i, "syscall", out);
                    }
                    return self.direct_call(ctx, b, succs, i, t, jk, false, out);
                }
            }
        }
        Ok(())
    }

    /// SimWindows exposes its interrupt handler through a live dictionary.
    /// Once its factory has run and the handler is known not to return,
    /// the normal call builder only emits a single syscall edge. Resolve
    /// the site with the configured chain, including the full IR checks.
    fn nonreturning_interrupt(
        &mut self,
        ctx: &Ctx<'_>,
        b: &Block<'_>,
        s: &Succ,
    ) -> PyResult<Option<JobRec>> {
        let (SyscallCheck::Dict(handlers), Some(h)) = (&self.conf.syscall, &self.ijr) else {
            return Ok(None);
        };
        let py = ctx.cfg.py();
        let handlers = handlers.bind(py);
        if self.conf.arch != ArchKind::Amd64
            || !b.summary.exits.is_empty()
            || jk_name(s.jk) != "Ijk_Sys_int"
            || handlers.len() != 1
            || h.indirect_jumps.bind(py).contains(b.addr)?
            || !ctx
                .cfg
                .getattr(intern!(py, "_ijr_chain"))?
                .is(h.chain.bind(py))
        {
            return Ok(None);
        }
        let Some((key, _)) = handlers.iter().next() else {
            return Ok(None);
        };
        let Ok(target) = key.extract::<u64>() else {
            return Ok(None);
        };
        {
            let store = self.store.borrow(py);
            if !store
                .lookup(target)
                .is_some_and(|f| f.is_syscall && f.returning == Some(false))
                || !store.lookup(b.func).is_some_and(|f| !f.info_contains("gp"))
            {
                return Ok(None);
            }
        }
        let chain = h.chain.clone_ref(py);
        let r = self.call_py(ctx, |_| {
            chain.bind(py).try_borrow_mut()?.scan_timeless(
                py,
                &ctx.cfg,
                b.addr,
                b.func,
                b.summary.jumpkind,
                b.size as u32,
                Some(&b.summary.instruction_addresses),
            )
        })?;
        if !matches!(r, TimelessScan::Resolved {
            ref targets, predecessor_dependent: false, through_t9: false
        } if targets.as_slice() == [target])
        {
            return Ok(None);
        }
        let mut job = JobRec::new(target, target, s.jk);
        job.syscall = true;
        job.set_src(Some(b.src()));
        job.set_last_addr(Some(b.addr));
        job.set_src_ins_addr(s.ins_addr);
        job.set_src_stmt_idx(Some(s.stmt_idx));
        job.func_edges = DeferredEdges::Explicit(Box::new([crate::cfg::jobs::FuncEdge::Call {
            src: job.src(),
            dst_addr: target,
            ret_addr: Some(b.addr + b.size),
            src_func_addr: b.func,
            syscall: true,
            stmt_idx: Some(s.stmt_idx),
            ins_addr: s.ins_addr,
        }]));
        Ok(Some(job))
    }

    /// `_create_job_call` for a call with a known target, or Python when the callee needs it: `_create_jobs` for the
    /// successor, or (`call_py`, a resolved indirect call) `_create_job_call` for this target.
    #[expect(clippy::too_many_arguments)]
    fn direct_call(
        &mut self,
        ctx: &Ctx<'_>,
        b: &Block<'_>,
        succs: &[Succ],
        i: usize,
        t: u64,
        jk: u16,
        call_py: bool,
        out: &mut Vec<JobRec>,
    ) -> PyResult<()> {
        let py = ctx.cfg.py();
        let s = succs[i];
        let fallback = |this: &mut Self, reason: &str, out: &mut Vec<JobRec>| {
            if call_py {
                this.create_job_call_py(ctx, b, &s, t, jk, reason, out)
            } else {
                this.create_jobs_py(ctx, b, succs, i, reason, out)
            }
        };
        if self.is_hooked(ctx, t)? {
            if !self.conf.extern_jobs
                || !self.fn_ours
                || self.hooks.dynamic_ret(py, t)? != Some(false)
            {
                return fallback(self, "hooked_callee", out);
            }
            if !self.store.bind(py).shared()?.contains(t) {
                // As in _create_job_call, create the callee before deciding
                // whether its caller has a pending fake return.
                self.flush(ctx)?;
                self.with_functions(ctx, |me| {
                    RecoveryFunctions::ensure_function(me.store.bind(py), t, false)
                })?;
                self.count("hook:factory");
            }
        }
        let (is_plt, returning, gp) = {
            let store = self.store.bind(py).shared()?;
            // A missing callee and one with an undecided return status
            // both get the same pending fake return.
            let callee = store.lookup(t);
            let gp = match store.rec(b.func)?.info().get("gp") {
                None => Some(None),
                Some(InfoValue::Int(v)) if *v >= 0 => Some(Some(*v as u64)),
                Some(InfoValue::Bool(v)) => Some(Some(u64::from(*v))),
                _ => None,
            };
            (
                callee.is_some_and(|f| f.is_plt),
                callee.and_then(|f| f.returning),
                gp,
            )
        };
        if is_plt && self.plt_dynamic_ret_target(ctx, t)? {
            return fallback(self, "plt_dynamic_ret", out);
        }
        let Some(gp) = gp else {
            return fallback(self, "gp", out);
        };
        let job = Self::direct_job(b, &s, t, jk, gp, usize::MAX);
        Self::prepare_return(&mut self.scan.borrow_mut(ctx.cfg.py()), b, &job, returning);
        out.push(job);
        Ok(())
    }

    fn folded_target(summary: &LiftSummary) -> Option<u64> {
        let NextExpr::Tmp(next_tmp) = summary.next else {
            return None;
        };
        summary
            .const_vals
            .iter()
            .find(|cv| cv.tmp as i64 == next_tmp as i64)
            .map(|cv| cv.value)
    }

    /// `_resolve_const_folded_next`: the default-exit target constant-folded from a read-only region at lift time.
    fn const_folded_next(&self, ctx: &Ctx<'_>, b: &Block<'_>) -> PyResult<Option<u64>> {
        if !self.conf.fold_ro_const_loads {
            return Ok(None);
        }
        let NextExpr::Tmp(next_tmp) = b.summary.next else {
            return Ok(None);
        };
        let Some(cv) = b
            .summary
            .const_vals
            .iter()
            .find(|cv| cv.tmp as i64 == next_tmp as i64)
        else {
            return Ok(None);
        };
        let exec = addr_in_regions(&self.regions.exec_regions, cv.value);
        if exec || self.is_hooked(ctx, cv.value)? {
            Ok(Some(cv.value))
        } else {
            Ok(None)
        }
    }

    /// `_is_call_returning` of a PLT stub: does it consist of one transition to a hooked DYNAMIC_RET procedure (whose
    /// returning status Python computes)?
    fn plt_dynamic_ret_target(&self, ctx: &Ctx<'_>, plt_addr: u64) -> PyResult<bool> {
        let py = ctx.cfg.py();
        let target = {
            let store = self.store.bind(py).shared()?;
            let g = store.rec(plt_addr)?.graph.try_borrow(py)?;
            if g.number_of_edges() != 1 {
                return Ok(false);
            }
            let (_, dst) = g.edges()[0];
            let (kind, addr, _, _) = g.node(dst)?;
            if kind == NodeKind::Block {
                return Ok(false);
            }
            addr
        };
        Ok(self.hooks.dynamic_ret(py, target)? == Some(true))
    }

    fn direct_job(
        b: &Block<'_>,
        s: &Succ,
        target: u64,
        jk: u16,
        gp: Option<u64>,
        caller: usize,
    ) -> JobRec {
        let return_site = b.addr + b.summary.size as u64;
        let cur = b.func;
        let edge = DeferredEdges::Call {
            owner: cur,
            return_site,
            caller_row: u32::try_from(caller).unwrap_or(u32::MAX),
        };
        let mut job = JobRec::from_block(target, target, jk, b.src(), s.ins_addr, s.stmt_idx, edge);
        if gp.is_some() {
            job.set_gp(gp);
        }

        job
    }

    /// Register the pending continuation before scheduling the call.
    fn prepare_return(
        st: &mut ScanState,
        b: &Block<'_>,
        job: &JobRec,
        callee_returning: Option<bool>,
    ) {
        if callee_returning == Some(false) {
            return;
        }
        let target = job.addr;
        let return_site = b.addr + b.summary.size as u64;
        let cur = b.func;
        let confirmed = callee_returning == Some(true);
        let fr_job = job.return_job(confirmed);

        if !confirmed {
            st.function_returns
                .add((Some(target), cur, b.addr, Some(return_site)));
        }
        st.register_job(cur, &fr_job);
        st.pending.add(fr_job);
        if confirmed {
            st.pending.add_returning_function(Some(target));
        }
    }

    /// The `Ijk_Ret` branch of `_create_jobs`.
    fn ret_site(&mut self, ctx: &Ctx<'_>, b: &Block<'_>) -> PyResult<()> {
        let py = ctx.cfg.py();
        let cur = b.func;
        // _function_add_return_site
        let g = self.graph.bind(py).get();
        let Some((node, _)) = g.with_scan_nodes(|s| s.scan_node_at(b.addr))? else {
            return Err(PyTypeError::new_err("return site without a node"));
        };
        let spec = if node.ordinary && !self.is_hooked(ctx, b.addr)? {
            (NodeKind::Block, b.addr, node.size, node.thumb)
        } else {
            self.node_spec(ctx, node.id)?.0
        };
        RecoveryFunctions::add_return_from(self.store.bind(py), cur, spec)?;
        self.set_returning_true(py, cur)?;
        self.scan
            .bind(py)
            .borrow_mut()
            .pending
            .add_returning_function(Some(cur));
        ctx.block_addrs_with_return.add(b.addr)?;
        Ok(())
    }

    fn within_symbol(snap: &crate::cfg::scan::Snapshot, cur: u64, target: u64) -> bool {
        snap.symbol_at(cur).is_some_and(|s| {
            s.is_function
                && s.rebased_addr == cur
                && s.size > 0
                && cur <= target
                && (target as u128) < cur as u128 + s.size as u128
        })
    }

    /// `_is_branching_to_outside` (non-ARM).
    fn branching_to_outside(
        &mut self,
        ctx: &Ctx<'_>,
        b: &Block<'_>,
        target: u64,
        jk: u16,
        n_succs: usize,
        through_t9: bool,
    ) -> PyResult<(bool, u64)> {
        let py = ctx.cfg.py();
        let cur = b.func;
        let snap = &self.snapshot.bind(py).get().inner;
        if self.conf.skip_unmapped_addrs && !snap.addrs_belong_to_same_section(b.addr, target) {
            return Ok((true, target));
        }
        if self.eh_boundary.contains(py, target)? {
            return Ok((target != cur, target));
        }
        let is_arm = self.conf.arch == ArchKind::Arm;
        let real_target = if is_arm { target & !1 } else { target };
        let mut tfa: Option<u64> = None;
        let traced = self.scan.bind(py).borrow().traced.contains(&real_target);
        if traced {
            // model.get_any_node(target): on ARM an even target also finds the THUMB node at target + 1
            let g = self.graph.bind(py).get();
            tfa = g.with_scan_nodes(|s| {
                let mut n = s.scan_node_at(target)?;
                if n.is_none() && is_arm && target.is_multiple_of(2) {
                    n = s.scan_node_at(target + 1)?;
                }
                Ok(n.and_then(|(_, func)| func))
            })?;
        }
        // `CFGBase._is_single_jump_block`
        let single_jump = b.ins_count == 1
            || (self.conf.branch_delay_slot && b.ins_count == 2 && target != b.addr + b.size);
        if tfa.is_none() && single_jump && b.addr == cur && jk == JK_BORING && n_succs == 1 {
            let inside = snap.symbol_at(cur).is_some_and(|s| {
                s.is_function
                    && s.rebased_addr == cur
                    && s.size > 0
                    && cur <= target
                    && (target as u128) < cur as u128 + s.size as u128
            });
            if !inside {
                tfa = Some(target);
            }
        }
        if tfa.is_none()
            && let Some(marker) = &self.conf.ibt_marker
            && jk == JK_BORING
            && n_succs == 1
            && target != b.addr + b.size
            && !traced
            && snap.window(target, marker.len()).as_deref() == Some(marker.as_slice())
        {
            tfa = Some(target);
        }
        if tfa.is_none()
            && let Some(arm) = &ctx.arm
            && jk == JK_BORING
            && n_succs == 1
            && !traced
        {
            let tail_call = if Self::py_set_contains(&arm.prologue_addrs, target)? {
                true
            } else {
                self.count("callback:block_restores_lr");
                self.enter_python(ctx, true)?;
                let irsb = self.callback_summary(py, b.summary)?;
                let cfg_node = self.resolver.bind(py).call1((b.id,))?;
                let r = ctx
                    .cfg
                    .call_method1(intern!(py, "_block_restores_lr"), (cfg_node, irsb))?
                    .is_truthy()?;
                self.leave_python(ctx)?;
                r
            };
            if tail_call {
                tfa = Some(target);
            }
        }
        // A MIPS jump through t9 is a tail call. See `CFGBase._is_mips_jump_through_t9`.
        if tfa.is_none() && through_t9 && jk == JK_BORING && n_succs == 1 && !traced {
            tfa = Some(target);
        }
        let tfa = tfa.unwrap_or(cur);
        Ok((tfa != cur, tfa))
    }
}

/// The address ranges outside of which `BlockScanner::add_data_reference` drops every data reference. These are
/// the segments of each object, or the sections of an object without segments, and the end address of each segment
/// of the main object.
///
/// Returns None if an end address cannot be the start of a window.
fn data_ref_windows(snap: &Snapshot) -> Option<Vec<(u64, u64)>> {
    let mut windows: Vec<(u64, u64)> = Vec::new();
    for obj in &snap.objects {
        if obj.kind == BackendKind::Pseudo {
            continue;
        }
        let regions = if obj.segments.is_empty() {
            &obj.sections
        } else {
            &obj.segments
        };
        windows.extend(
            regions
                .iter()
                .filter(|r| r.vaddr < r.end())
                .map(|r| (r.vaddr, r.end())),
        );
        if obj.is_main {
            for seg in &obj.segments {
                windows.push((seg.end(), seg.end().checked_add(1)?));
            }
        }
    }
    windows.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(windows.len());
    for (start, end) in windows {
        match merged.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => merged.push((start, end)),
        }
    }
    Some(merged)
}

#[pymethods]
impl BlockScanner {
    /// :param cfg:         The CFGFast object (only read here; `run` takes it again).
    /// :param scan:        Its ScanState.
    /// :param resolver:    `resolver(node_id) -> CFGNode`, as the ScanState's.
    /// :param syscall:     How to test syscall addresses: ("never",), ("userland", kernel_base, align, max_number),
    ///                     ("dict", handlers) or ("callback", is_syscall_addr).
    /// :param exc_by_end:  `_exception_handling_by_endaddr` as (end, handler_addr) pairs.
    /// :param abort:       The flag behind `cfg._should_abort`.
    #[new]
    #[expect(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        cfg: &Bound<'_, PyAny>,
        scan: Py<ScanState>,
        graph: Py<CfgGraph>,
        store: Py<RecoveryFunctions>,
        lifter: Py<VexLifter>,
        snapshot: Py<LoaderSnapshot>,
        sweep: Py<LinearSweepState>,
        resolver: Py<PyAny>,
        syscall: &Bound<'_, PyTuple>,
        exc_by_end: Vec<(u64, Option<u64>)>,
        memory_data_sorts: Vec<String>,
        arch_registers: Py<PyAny>,
        arm_options: Option<(bool, bool, bool)>,
        abort: Py<AbortFlag>,
    ) -> PyResult<Self> {
        let arch_name: String = snapshot.bind(py).get().inner.arch.name.clone();
        let arch = match arch_name.as_str() {
            "AMD64" => ArchKind::Amd64,
            "X86" => ArchKind::X86,
            "MIPS32" | "MIPS64" => ArchKind::Mips,
            n if n.starts_with("ARM") => ArchKind::Arm,
            _ => ArchKind::Other,
        };
        let a = &snapshot.bind(py).get().inner.arch;
        let kind: String = syscall.get_item(0)?.extract()?;
        let syscall = match kind.as_str() {
            "never" => SyscallCheck::Never,
            "userland" => SyscallCheck::Userland {
                kernel_base: syscall.get_item(1)?.extract()?,
                align: syscall.get_item(2)?.extract()?,
                max_number: syscall.get_item(3)?.extract()?,
            },
            "dict" => SyscallCheck::Dict(syscall.get_item(1)?.cast_into::<PyDict>()?.unbind()),
            _ => SyscallCheck::Callback(syscall.get_item(1)?.unbind()),
        };
        let ibt: Option<Vec<u8>> = cfg.getattr("_ibt_marker")?.extract()?;
        let nop_byte = cfg.getattr("_nop_byte")?;
        let threshold = cfg.getattr("_repeating_byte_run_threshold")?;
        let mut padding: Vec<u8> = cfg
            .getattr("_padding_bytes")?
            .extract::<std::collections::HashSet<u8>>()?
            .into_iter()
            .collect();
        padding.sort_unstable();
        let image = &snapshot.bind(py).get().inner;
        let min_data_addr = image
            .objects
            .iter()
            .filter(|o| o.is_main)
            .flat_map(|o| &o.segments)
            .map(|s| s.vaddr.wrapping_add(s.memsize))
            .fold(image.loader_min_addr, u64::min);
        let conf = Config {
            arch,
            bits: a.bits as u32,
            arch_bytes: a.bytes as i64,
            instruction_alignment: a.instruction_alignment,
            branch_delay_slot: a.branch_delay_slot,
            call_pushes_ret: a.call_pushes_ret,
            skip_unmapped_addrs: cfg.getattr("_skip_unmapped_addrs")?.is_truthy()?,
            resolve_indirect_jumps: cfg.getattr("_resolve_indirect_jumps")?.is_truthy()?,
            collect_data_ref: cfg.getattr("_collect_data_ref")?.is_truthy()?,
            tracks_x87: arch_registers.bind(py).contains("ftop")?,
            fold_ro_const_loads: cfg.getattr("_fold_ro_const_loads")?.is_truthy()?,
            repeating_threshold: if threshold.is_truthy()? {
                threshold.extract()?
            } else {
                0
            },
            nop_byte: if nop_byte.is_none() {
                None
            } else {
                Some(nop_byte.extract()?)
            },
            padding_bytes: padding,
            ibt_marker: ibt,
            exc_by_end: exc_by_end.into_iter().collect(),
            memory_data_sorts: memory_data_sorts.into_iter().collect(),
            syscall,
            arm_ret_heuristics: arm_options.is_some_and(|o| o.0),
            arm_pattern_match_ifuncs: arm_options.is_some_and(|o| o.1),
            arm_has_arm_code: arm_options.is_none_or(|o| o.2),
            extern_jobs: false,
            mips32_gp: if arch == ArchKind::Mips && a.bits == 32 {
                let regs = arch_registers.bind(py);
                let (gp_off, _): (i32, u32) = regs.get_item("gp")?.extract()?;
                let (t9_off, _): (i32, u32) = regs.get_item("t9")?.extract()?;
                Some((gp_off, t9_off))
            } else {
                None
            },
            big_endian: a.big_endian,
        };
        let _ = conf.arch_bytes;
        if cfg.getattr("_force_smart_scan")?.is_truthy()?
            || cfg.getattr("_force_complete_scan")?.is_truthy()?
        {
            let segments = if conf.collect_data_ref {
                snapshot
                    .bind(py)
                    .get()
                    .inner
                    .objects
                    .iter()
                    .find(|o| o.is_main)
                    .map_or(&[][..], |o| o.segments.as_slice())
            } else {
                &[]
            };
            let dense = cfg
                .getattr("_seg_list")?
                .cast::<SegmentList>()?
                .borrow_mut()
                .enable_dense(&sweep.borrow(py).inner.regions, segments);
            if let Some((start, end)) = dense {
                scan.borrow_mut(py).enable_dense(start, end);
                store.borrow_mut(py).index_heads(start, end);
            }
        }
        let data_ref_windows = if conf.collect_data_ref {
            data_ref_windows(&snapshot.bind(py).get().inner)
        } else {
            None
        };
        let prefetch = if arch == ArchKind::Amd64
            && (cfg.getattr("_force_smart_scan")?.is_truthy()?
                || cfg.getattr("_force_complete_scan")?.is_truthy()?)
        {
            crate::vexlift::prefetch::Prefetch::start(
                py,
                &lifter.borrow(py).core,
                &sweep.borrow(py).inner.regions,
                data_ref_windows.as_deref().unwrap_or_default(),
                if conf.fold_ro_const_loads {
                    Some(cfg.getattr("_ro_region_cdata_cache")?)
                } else {
                    None
                },
                // An immediate can be either zero or sign extended. Neither
                // interpretation can reference a loadable location here.
                min_data_addr > u32::MAX as u64 && image.loader_max_addr <= i64::MAX as u64,
                scan.borrow(py).queue.iter().map(|r| r.addr),
                || {
                    // Mirror pop() order, without consuming or modifying any hints.
                    let Ok(hints) = cfg.getattr("_remaining_function_prologue_addrs") else {
                        return Vec::new();
                    };
                    let Ok(hints) = hints.cast_exact::<PyList>() else {
                        return Vec::new();
                    };
                    hints
                        .iter()
                        .rev()
                        .take(128 * 1024)
                        .filter_map(|a| a.extract().ok())
                        .collect()
                },
            )
        } else {
            None
        };
        let regions = sweep.borrow(py).inner.clone();
        Ok(BlockScanner {
            prefetch,
            consumed: Default::default(),
            scan,
            graph,
            store,
            lifter,
            snapshot,
            regions,
            sweep,
            resolver,
            arch_registers,
            conf,
            data_ref_windows,
            scan_node: NodeFields {
                bytes_mode: BYTES_LOADER,
                no_ret: Some(false),
                ..Default::default()
            },
            data_refs: Vec::new(),
            insn_refs: Vec::new(),
            destinations: IndexMap::default(),
            recent_memory: [None; RECENT_DESTINATIONS],
            new_memory_data_addrs: PyList::empty(py).unbind(),
            new_node_addrs: Vec::new(),
            cfb_blocks: None,
            stats: IndexMap::default(),
            hot: [0; 4],
            abort,
            symbols: IntSetMirror::default(),
            eh_boundary: IntSetMirror::default(),
            used_prologues: IntSetMirror::default(),
            thunks: ThunkMirror::default(),
            hooks: HookMirror::default(),
            syscall_addrs: IntSetMirror::default(),
            fn_ours: false,
            nonret_added: FxHashSet::default(),
            eh_sorted: Vec::new(),
            eh_list: None,
            ijr: None,
            queue_empty: None,
            qe: QueueEmptyStats::default(),
            dirty_views: Vec::new(),
            t_lift: Default::default(),
            t_callback: Default::default(),
            t_flush: Default::default(),
        })
    }

    /// Hand each new node to the CFBlanket at every flush, so that it gets the blocks the Python path would add:
    /// into the store returned by `cfg._cfb_scan_args()`, then `cfg._cfb_deliver_events()`.
    fn set_cfb(&mut self, enabled: bool) {
        self.cfb_blocks = enabled.then(Vec::new);
    }

    /// Process the jobs at hooked addresses whose node exists and is traced here instead of in
    /// `CFGFast._scan_procedure`.
    fn set_extern_jobs(&mut self, enabled: bool) {
        self.conf.extern_jobs = enabled;
    }

    /// Run the queue-empty stages here when `run` is told so. `completed_filter` is the `ScanState.take_completed`
    /// filter. `seed_stage` is `(_use_eh_frame, _use_function_prologues, _force_complete_scan, _force_smart_scan)`,
    /// or None when CFGFast runs `_queue_empty_seed_stage`.
    #[pyo3(signature = (analyzer, completed_filter, seed_stage=None))]
    fn set_queue_empty(
        &mut self,
        analyzer: Py<ReturningAnalyzer>,
        completed_filter: u8,
        seed_stage: Option<(bool, bool, bool, bool)>,
    ) {
        self.queue_empty = Some(QueueEmpty {
            analyzer,
            completed_filter,
            seed: seed_stage.map(|(eh, prologues, complete, smart)| SeedStage {
                use_eh_frame: eh,
                use_function_prologues: prologues,
                force_complete_scan: complete,
                force_smart_scan: smart,
            }),
        });
    }

    /// Resolve indirect jumps through `chain` without escaping to `_create_jobs` where possible. `plt_all` and
    /// `reverse_plt` say where `_resolve_plt` would run; `indirect_jumps` is `cfg.indirect_jumps`.
    fn set_ijr(
        &mut self,
        chain: Py<ResolverChain>,
        plt_all: bool,
        reverse_plt: Vec<u64>,
        indirect_jumps: Py<PyDict>,
    ) {
        self.ijr = Some(IjrHook {
            chain,
            plt_all,
            reverse_plt: reverse_plt.into_iter().collect(),
            indirect_jumps,
        });
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.scan)?;
        visit.call(&self.graph)?;
        visit.call(&self.store)?;
        visit.call(&self.lifter)?;
        visit.call(&self.snapshot)?;
        visit.call(&self.sweep)?;
        visit.call(&self.new_memory_data_addrs)?;
        visit.call(&self.resolver)?;
        visit.call(&self.arch_registers)?;
        visit.call(&self.abort)?;
        self.symbols.traverse(&visit)?;
        self.eh_boundary.traverse(&visit)?;
        self.used_prologues.traverse(&visit)?;
        self.thunks.traverse(&visit)?;
        self.hooks.traverse(&visit)?;
        self.syscall_addrs.traverse(&visit)?;
        if let Some(l) = &self.eh_list {
            visit.call(l)?;
        }
        if let Some(h) = &self.ijr {
            visit.call(&h.chain)?;
            visit.call(&h.indirect_jumps)?;
        }
        if let Some(q) = &self.queue_empty {
            visit.call(&q.analyzer)?;
        }
        match &self.conf.syscall {
            SyscallCheck::Dict(d) => visit.call(d)?,
            SyscallCheck::Callback(f) => visit.call(f)?,
            _ => {}
        }
        Ok(())
    }

    /// Processes jobs until `budget_ns` has elapsed, the analysis is aborted or Python has to continue. Returns one
    /// of the `RUN_*` codes of this module.
    ///
    /// :param queue_empty: Run the queue-empty stages here instead of returning `RUN_QUEUE_EMPTY`.
    /// :param resume: `RUN_IJR_STAGE` or `RUN_EH_PARSE_STAGE` to continue the queue-empty stages after CFGFast ran
    ///     this stage and the stage queued no job.
    #[pyo3(signature = (cfg, budget_ns=None, queue_empty=false, resume=0))]
    fn run(
        slf: &Bound<'_, Self>,
        cfg: &Bound<'_, PyAny>,
        budget_ns: Option<u64>,
        queue_empty: bool,
        resume: u8,
    ) -> PyResult<u8> {
        let mut this = slf.borrow_mut();
        let ctx = this.fetch(cfg)?;
        this.sync_mirrors(&ctx)?;
        let py = cfg.py();
        let deadline =
            budget_ns.map(|ns| std::time::Instant::now() + std::time::Duration::from_nanos(ns));
        let _windows = this
            .data_ref_windows
            .as_deref()
            .and_then(DataRefWindows::register);
        let queue_empty =
            queue_empty && this.queue_empty.is_some() && ctx.updated_nonreturning.is_some();
        let resume = if queue_empty { resume } else { 0 };
        if ctx.index_pool.is_some() && this.hot[Hot::Rust as usize] == 0 && deadline.is_none() {
            // code and the number of existing hints. These are reservations
            // only: all indexes grow normally as new addresses are found.
            let scan = this.scan.borrow(py);
            let mut entries = scan.queue.len();
            for attr in [
                "_remaining_function_prologue_addrs",
                "_remaining_eh_frame_addrs",
            ] {
                if let Ok(hints) = cfg.getattr(attr)
                    && let Ok(list) = hints.cast_exact::<PyList>()
                {
                    entries = entries.saturating_add(list.len());
                }
            }
            let code = &this.snapshot.bind(py).get().inner.hot_code;
            let size = code.end.saturating_sub(code.start) as usize;
            let count = entries.min(256 * 1024).min(size / 64);
            if count >= 4096 {
                this.store.borrow_mut(py).reserve_entries(py, count);
            }
        }
        let r = this.run_inner(&ctx, deadline, queue_empty, resume);
        let f = this.flush(&ctx);
        if this.has_worker_lifters() {
            ctx.xref_store.shared_mut()?.inner.finish();
            ctx.insn_to_data.shared_mut()?.inner.finish();
            this.graph
                .bind(ctx.cfg.py())
                .get()
                .sync_jumpkinds(ctx.cfg.py())?;
        }
        drop(this);
        let r = r?;
        f?;
        Ok(r)
    }

    /// The list that receives the addresses of the memory data that the scan records, in order.
    #[getter]
    fn new_memory_data_addrs(&self, py: Python<'_>) -> Py<PyList> {
        self.new_memory_data_addrs.clone_ref(py)
    }

    /// Filter single-block functions in input order. Exclude nodes already
    /// known to contain more than one instruction. Return direct targets and
    /// the unresolved addresses, which still need the Python path.
    fn thunk_candidates(
        &self,
        py: Python<'_>,
        mut addrs: Vec<u64>,
        hooks: std::collections::HashSet<u64>,
    ) -> PyResult<Vec<(u64, Option<u64>)>> {
        addrs = self.graph.bind(py).get().with_store(|s| {
            if s.all_resident() {
                return Ok(s.filter_entries(
                    addrs,
                    |&a| (a, None),
                    |node| node.instruction_count() < 2,
                ));
            }
            let mut n = 0;
            for i in 0..addrs.len() {
                let addr = addrs[i];
                if let Some(id) = s.first_node_at_addr(addr)?
                    && s.node_brief(id)?.3 >= 2
                {
                    continue;
                }
                addrs[n] = addr;
                n += 1;
            }
            addrs.truncate(n);
            Ok(addrs)
        })?;
        // A single call or return cannot be a boring jump thunk.
        addrs.retain(|&a| !matches!(self.decoded_boundary(a), Some((_, true))));
        // A direct JMP has the same destination with and without VEX
        // cross-instruction optimization. Resolve it from the live backer
        // and preserve the input order of the remaining requests.
        let lifter = self.lifter.borrow(py);
        let mut requests = Vec::new();
        let mut targets = Vec::with_capacity(addrs.len());
        for addr in addrs {
            if self.conf.arch == ArchKind::Amd64
                && let Some(bytes) = lifter.core.load(addr, 5)
            {
                if let Some((len, delta)) = crate::cfg::post::amd64_jump(bytes) {
                    let dst = addr.wrapping_add(len as u64).wrapping_add_signed(delta);
                    targets.push((addr, Some(dst)));
                    continue;
                }
                // A one-byte alignment NOP and a complete following
                // instruction cannot be a single-instruction thunk.
                // A hook at that boundary can end the factory block.
                if bytes.first() == Some(&0x90)
                    && let Some(next) = addr.checked_add(1)
                    && !hooks.contains(&next)
                    && self
                        .prefetch
                        .as_ref()
                        .is_some_and(|p| p.decoded_after_byte(addr))
                {
                    continue;
                }
                // As in _trivial_jump_target, two zero-filled ADDs rule
                // out a single instruction unless the second is hooked.
                if bytes.starts_with(&[0; 4]) && !hooks.contains(&addr.wrapping_add(2)) {
                    continue;
                }
            }
            targets.push((addr, None));
            requests.push((addr, VEX_IRSB_MAX_SIZE as u32));
        }
        drop(lifter);
        let verdicts = self.post_lifts(py, &requests, true, |s| {
            if s.instruction_addresses
                .iter()
                .skip(1)
                .any(|a| hooks.contains(a))
            {
                return None;
            }
            Some(
                if s.jumpkind == IJK_BORING && s.instruction_addresses.len() == 1 {
                    s.next()
                } else {
                    None
                },
            )
        });
        if let Some(verdicts) = verdicts {
            let mut results = verdicts.into_iter();
            targets.retain_mut(|(_, target)| {
                if target.is_some() {
                    return true;
                }
                match results.next().unwrap() {
                    Some(None) => false,
                    answer => {
                        *target = answer.flatten();
                        true
                    }
                }
            });
        }
        Ok(targets)
    }

    /// Counters of Rust-handled jobs and of escapes/callbacks by reason.
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in &self.stats {
            let hot = HOT_NAMES.iter().position(|n| n == k).map(|i| self.hot[i]);
            d.set_item(k, v + hot.unwrap_or(0))?;
        }
        if self.queue_empty.is_some() {
            for (k, v) in self.qe.items() {
                d.set_item(k, v)?;
            }
        }
        if let Some(prefetch) = &self.prefetch {
            d.set_item("gap:requests", prefetch.gap_requests)?;
            d.set_item("lift:padding", self.consumed.padding)?;
            d.set_item("lift:on_demand", self.consumed.on_demand)?;
            d.set_item("lift:predictions", prefetch.predictions())?;
            d.set_item("lift:peak_producers", prefetch.peak_producers())?;
            d.set_item("lift:peak_workers", prefetch.peak_workers())?;
            d.set_item(
                "lift:peak_prediction_bytes",
                prefetch.peak_prediction_bytes(),
            )?;
            d.set_item("lift:projected", self.consumed.projected)?;
            d.set_item("lift:outlined", self.consumed.outlined)?;
            d.set_item("lift:repeated", prefetch.repeated())?;
            d.set_item("gap:hits", self.consumed.gap_hits)?;
            d.set_item("lift:prefetched", self.consumed.hits)?;
        }
        d.set_item(
            "ns:lift",
            self.t_lift.load(std::sync::atomic::Ordering::Relaxed),
        )?;
        d.set_item(
            "ns:callback",
            self.t_callback.load(std::sync::atomic::Ordering::Relaxed),
        )?;
        d.set_item(
            "ns:flush",
            self.t_flush.load(std::sync::atomic::Ordering::Relaxed),
        )?;
        Ok(d)
    }
}

impl BlockScanner {
    /// `_pop_pending_job`
    fn pop_pending_job(&mut self, ctx: &Ctx<'_>, returning: bool) -> PyResult<Option<JobRec>> {
        let mut st = self.scan.bind(ctx.cfg.py()).borrow_mut();
        Self::take_pending(ctx, &mut st, returning)
    }

    fn take_pending(
        ctx: &Ctx<'_>,
        st: &mut ScanState,
        returning: bool,
    ) -> PyResult<Option<JobRec>> {
        loop {
            if st.pending.is_empty() {
                return Ok(None);
            }
            let job = st.pending.pop(returning);
            if let Some(j) = &job
                && j.job_type == JobType::DatarefHints
                && ctx.seg_list.shared()?.is_occupied(j.addr)
            {
                continue;
            }
            return Ok(job);
        }
    }

    fn pending_len(&self, py: Python<'_>) -> usize {
        self.scan.bind(py).borrow().pending.len()
    }

    /// `_clean_pending_exits`. Returns the number of removed jobs.
    fn clean_pending_exits(&self, py: Python<'_>) -> PyResult<u64> {
        let before = self.pending_len(py);
        ScanState::cleanup_pending(self.scan.bind(py), Some(self.fn_ours))?;
        Ok((before - self.pending_len(py)) as u64)
    }

    /// `CFGFast._make_completed_functions`
    fn make_completed_functions(&mut self, ctx: &Ctx<'_>) -> PyResult<()> {
        let py = ctx.cfg.py();
        let Some(filter) = self.queue_empty.as_ref().map(|q| q.completed_filter) else {
            return Ok(());
        };
        let completed =
            self.scan
                .bind(py)
                .borrow_mut()
                .take_completed(py, self.snapshot.bind(py), filter)?;
        let Some((candidates, newly_completed)) = completed else {
            // kb.functions is not the scan-time manager any more
            return self.call_cfg(ctx, |cfg| {
                cfg.call_method0(intern!(py, "_make_completed_functions"))
                    .map(drop)
            });
        };
        self.qe.b_newly_completed += newly_completed.len() as u64;
        self.qe.b_candidates += candidates.len() as u64;
        if !newly_completed.is_empty()
            && let (Some(cache), Some(hook)) = (&ctx.propagations, &self.ijr)
            && cache.is_empty()
            && ctx
                .cfg
                .getattr(intern!(py, "_ijr_chain"))?
                .is(hook.chain.bind(py))
        {
            hook.chain
                .bind(py)
                .try_borrow_mut()?
                .functions_completed(newly_completed);
        } else if !newly_completed.is_empty() {
            self.call_cfg(ctx, |cfg| {
                cfg.call_method1(
                    intern!(py, "_discard_constant_propagations"),
                    (newly_completed,),
                )
                .map(drop)
            })?;
        }
        for func_addr in candidates {
            self.call_cfg(ctx, |cfg| {
                cfg.call_method1(intern!(py, "_function_completed"), (func_addr,))
                    .map(drop)
            })?;
        }
        Ok(())
    }

    /// The node spec of the return site of a call, as `_analyze_all_function_features` builds it.
    fn return_to_spec(&mut self, ctx: &Ctx<'_>, return_to: Option<u64>) -> PyResult<NodeSpec> {
        let py = ctx.cfg.py();
        let node = match return_to {
            Some(addr) => self.graph.bind(py).get().first_node_at_addr(addr)?,
            None => None,
        };
        if let Some(id) = node {
            return Ok(self.node_spec(ctx, id)?.0);
        }
        // Reuse a verified boundary only. The main lift has a different
        // optimization policy from the factory, so never reuse its IR here.
        if let Some(addr) = return_to
            && self.fn_ours
            && self.prefetch.is_some()
            && !matches!(self.conf.syscall, SyscallCheck::Callback(_))
            && !self.is_syscall_addr(ctx, addr)?
            && ctx
                .cfg
                .call_method0(intern!(py, "_return_site_lifter"))?
                .is(self.lifter.bind(py))
            && let Some((size, insts)) = self
                .prefetch
                .as_ref()
                .and_then(|prefetch| prefetch.factory_boundary(py, addr))
        {
            let mut hooked = false;
            for a in insts {
                if self.is_hooked(ctx, a)? {
                    hooked = true;
                    break;
                }
            }
            if !hooked {
                return Ok((NodeKind::Block, addr, size, false));
            }
        }
        self.call_cfg(ctx, |cfg| {
            let kwargs = PyDict::new(py);
            kwargs.set_item(intern!(py, "addr"), return_to)?;
            kwargs.set_item(
                intern!(py, "base_state"),
                cfg.getattr(intern!(py, "_base_state"))?,
            )?;
            cfg.call_method(intern!(py, "_snippet_spec"), (), Some(&kwargs))?
                .extract()
        })
    }

    /// `CFGFast._analyze_all_function_features` during the scan.
    fn analyze_all_function_features(&mut self, ctx: &Ctx<'_>) -> PyResult<()> {
        let py = ctx.cfg.py();
        let (Some(q), Some(seeds)) = (&self.queue_empty, &ctx.updated_nonreturning) else {
            return Ok(());
        };
        let analyzer = q.analyzer.clone_ref(py);
        let scan = self.scan.bind(py).clone();
        let store = self.store.bind(py).clone();
        self.qe.c_seeds_total += seeds.len() as u64;
        let mut changed = false;
        loop {
            // _iteratively_analyze_function_features. The decisions are visited in the order of its two sets.
            let mut returning = PyIntSet::default();
            let mut nonreturning = PyIntSet::default();
            loop {
                let work = seeds
                    .iter()
                    .map(|a| a.extract())
                    .collect::<PyResult<Vec<u64>>>()?;
                let (ret, noret) = {
                    let analyzer = analyzer.borrow(py);
                    let before = analyzer.python_calls();
                    let r = analyzer.analyze(py, work, false)?;
                    if analyzer.python_calls() != before {
                        drop(analyzer);
                        self.leave_python(ctx)?;
                    }
                    r
                };
                self.qe.c_inner_passes += 1;
                self.qe.c_returning += ret.len() as u64;
                self.qe.c_nonreturning += noret.len() as u64;
                self.dirty_views.extend(ret.iter().chain(&noret));
                nonreturning.merge(&PyIntSet::from_keys(&noret));
                returning.merge(&PyIntSet::from_keys(&ret));
                if ret.is_empty() && noret.is_empty() {
                    break;
                }
            }
            if returning.is_empty() && nonreturning.is_empty() {
                break;
            }
            changed = true;

            for func_addr in returning.iter() {
                let frs = {
                    let mut st = scan.borrow_mut();
                    st.pending.add_returning_function(Some(func_addr));
                    st.function_returns.take(Some(func_addr))
                };
                for (_, caller, _, return_to) in frs.into_iter().flatten() {
                    if !store.shared()?.contains(caller) {
                        continue;
                    }
                    if store.shared()?.returning(caller)? != Some(true) {
                        seeds.add(caller)?;
                    }
                    let spec = self.return_to_spec(ctx, return_to)?;
                    self.with_functions(ctx, |_| {
                        RecoveryFunctions::add_return_from_call(
                            &store, caller, func_addr, spec, false,
                        )
                    })?;
                }
            }

            for func_addr in nonreturning.iter() {
                let frs = {
                    let mut st = scan.borrow_mut();
                    st.pending.add_nonreturning_function(Some(func_addr));
                    st.function_returns.take(Some(func_addr))
                };
                for (_, caller, _, _) in frs.into_iter().flatten() {
                    let st = store.shared()?;
                    if st.contains(caller) && st.returning(caller)? != Some(true) {
                        seeds.add(caller)?;
                    }
                }
            }
        }
        if changed {
            self.qe.c_calls_with_change += 1;
        }
        Ok(())
    }

    /// `CFGFast._job_queue_empty` up to the stage that Python has to run. `resume` is 0, or the stage that CFGFast
    /// ran and behind which we continue.
    fn queue_empty_step(&mut self, ctx: &Ctx<'_>, resume: u8) -> PyResult<Step> {
        let py = ctx.cfg.py();
        if resume == 0 {
            // run_inner already tried to promote a returning job.
            if self.pending_len(py) > 0 {
                self.qe.a_clean1 += 1;
                self.qe.a_clean1_removed_jobs += self.clean_pending_exits(py)?;
            }
            self.make_completed_functions(ctx)?;
            self.analyze_all_function_features(ctx)?;
            if let Some(seeds) = &ctx.updated_nonreturning {
                seeds.clear();
                self.forget_nonret_added();
            }
            if self.pending_len(py) > 0 {
                self.qe.d_pending_nonempty += 1;
                self.qe.d_clean2_removed_jobs += self.clean_pending_exits(py)?;
                if let Some(job) = self.pop_pending_job(ctx, true)? {
                    self.qe.d_pop_returning += 1;
                    self.scan.bind(py).borrow_mut().push_job(job);
                    return Ok(Step::Queued);
                }
            }

            // _queue_empty_ijr_stage
            if self.conf.resolve_indirect_jumps
                && ctx
                    .cfg
                    .getattr(intern!(py, "_indirect_jumps_to_resolve"))?
                    .len()?
                    > 0
            {
                self.qe.e_ijr += 1;
                return Ok(Step::Return(RUN_IJR_STAGE));
            }
        }

        // _queue_empty_seed_stage
        if resume != RUN_EH_PARSE_STAGE && self.pending_len(py) > 0 {
            self.qe.f_pending_nonempty += 1;
            if let Some(job) = self.pop_pending_job(ctx, false)? {
                self.qe.f_pop_undecided += 1;
                self.scan.bind(py).borrow_mut().push_job(job);
                return Ok(Step::Queued);
            }
        }
        let Some(seed) = self.queue_empty.as_ref().and_then(|q| q.seed) else {
            self.qe.seed_stage_in_python += 1;
            return Ok(Step::Return(RUN_SEED_STAGE));
        };
        if resume != RUN_EH_PARSE_STAGE && seed.use_eh_frame {
            self.qe.g_eh_enter += 1;
            // the parsers of _queue_empty_eh_parse_stage only work on X86 binaries
            if self.conf.arch == ArchKind::X86 {
                self.qe.g_eh_parse_in_python += 1;
                return Ok(Step::Return(RUN_EH_PARSE_STAGE));
            }
        }

        if seed.use_eh_frame
            && let Some(addrs) =
                self.remaining_addrs(ctx, intern!(py, "_remaining_eh_frame_addrs"))?
        {
            self.qe.h_enter += 1;
            if let Some(addr) = Self::next_hint(&ctx.seg_list, &addrs, &mut self.qe.h_skipped)? {
                self.qe.h_job += 1;
                self.queue_seed_job(py, addr, JobType::EhFrameHints);
                return Ok(Step::Queued);
            }
        }

        if seed.use_function_prologues
            && let Some(addrs) =
                self.remaining_addrs(ctx, intern!(py, "_remaining_function_prologue_addrs"))?
        {
            self.qe.i_enter += 1;
            if let Some(addr) = Self::next_hint(&ctx.seg_list, &addrs, &mut self.qe.i_skipped)? {
                self.qe.i_job += 1;
                self.used_prologues.add(&ctx.used_prologue_addrs, addr)?;
                self.queue_seed_job(py, addr, JobType::FunctionPrologue);
                return Ok(Step::Queued);
            }
        }

        if seed.force_complete_scan || seed.force_smart_scan {
            self.qe.j_enter += 1;
            match self.force_scan_addr(ctx, seed.force_smart_scan)? {
                None => self.qe.j_addr_none += 1,
                Some(addr) => {
                    self.qe.j_job += 1;
                    let addr = if self.conf.arch == ArchKind::Arm {
                        let addr: Option<u64> = self.call_cfg(ctx, |cfg| {
                            cfg.call_method1(intern!(py, "_force_scan_arm_addr"), (addr,))?
                                .extract()
                        })?;
                        match addr {
                            Some(addr) => addr,
                            None => return Ok(Step::Return(RUN_NO_JOB)),
                        }
                    } else {
                        addr
                    };
                    self.queue_seed_job(py, addr, JobType::CompleteScanning);
                    return Ok(Step::Queued);
                }
            }
        }

        Ok(Step::Return(RUN_DEFERRED_IJR_STAGE))
    }

    fn pop_plain_hint(segments: &SegmentList, list: &Bound<'_, PyList>) -> PyResult<Option<u64>> {
        let high = list.len();
        if high == 0 {
            return Ok(None);
        }
        let mut low = high;
        let mut found = None;
        while low != 0 {
            let value = list.get_item(low - 1)?;
            if value.cast_exact::<pyo3::types::PyInt>().is_err() {
                break;
            }
            let Ok(addr) = value.extract::<u64>() else {
                break;
            };
            low -= 1;
            if !segments.is_occupied(addr) {
                found = Some(addr);
                break;
            }
        }
        if low != high {
            list.del_slice(low, high)?;
        }
        Ok(found)
    }

    /// Consume the exact integer suffix with a single segment borrow
    /// and one list edit. For custom lists or non-integer entries, call
    /// pop before converting, preserving callbacks and exceptions.
    fn next_hint(
        segments: &Bound<'_, SegmentList>,
        list: &Bound<'_, PyList>,
        skipped: &mut u64,
    ) -> PyResult<Option<u64>> {
        if list.is_exact_instance_of::<PyList>()
            && let Ok(segments) = segments.shared()
        {
            let before = list.len();
            let found = Self::pop_plain_hint(&segments, list)?;
            *skipped += (before - list.len() - usize::from(found.is_some())) as u64;
            if found.is_some() {
                return Ok(found);
            }
        }
        let py = list.py();
        while !list.is_empty() {
            let addr: u64 = list.call_method0(intern!(py, "pop"))?.extract()?;
            if !segments.shared()?.is_occupied(addr) {
                return Ok(Some(addr));
            }
            *skipped += 1;
        }
        Ok(None)
    }

    /// The list of remaining addresses in an attribute of CFGFast, or None if the attribute is None or the list is
    /// empty.
    fn remaining_addrs<'py>(
        &self,
        ctx: &Ctx<'py>,
        name: &Bound<'py, pyo3::types::PyString>,
    ) -> PyResult<Option<Bound<'py, PyList>>> {
        let addrs = ctx.cfg.getattr(name)?;
        if addrs.is_none() {
            return Ok(None);
        }
        let addrs = addrs.cast_into::<PyList>()?;
        Ok((!addrs.is_empty()).then_some(addrs))
    }

    /// Queues and registers a job that starts a function at `addr`.
    fn queue_seed_job(&self, py: Python<'_>, addr: u64, job_type: JobType) {
        let mut job = JobRec::new(addr, addr, JK_BORING);
        job.job_type = job_type;
        let mut scan = self.scan.bind(py).borrow_mut();
        scan.register_job(addr, &job);
        scan.push_job(job);
    }

    /// The force scan of `_queue_empty_seed_stage` up to the address of the next job.
    fn force_scan_addr(&mut self, ctx: &Ctx<'_>, smart: bool) -> PyResult<Option<u64>> {
        let py = ctx.cfg.py();
        self.flush(ctx)?;
        let scanned = self.new_memory_data_addrs.bind(py);
        let attr = intern!(py, "_new_memory_data_addrs");
        let known = ctx.cfg.getattr(attr)?.cast_into::<PySet>()?;
        if !scanned.is_empty() || !known.is_empty() {
            let mut keys: Vec<u64> = scanned.extract()?;
            for addr in known.iter() {
                keys.push(addr.extract()?);
            }
            // The tidier works in address order. A target it discovers is
            // considered only at the next sweep, as in _tidy_new_memory_data.
            keys.sort_unstable();
            keys.dedup();
            let tidied = keys.len();
            let (_, extra) = crate::memory_data::tidy_data_references(
                &ctx.md_store,
                self.snapshot.bind(py),
                Some(keys),
                None,
                Some(&ctx.seg_list),
                false,
                None,
                None,
                None,
                false,
            )?;
            scanned.del_slice(0, scanned.len())?;
            ctx.cfg.setattr(attr, PySet::new(py, extra)?)?;
            self.qe.j_tidy_calls += 1;
            self.qe.j_tidy_addrs += tidied as u64;
        }

        if let Some(prefetch) = &mut self.prefetch {
            let seg = ctx.seg_list.shared()?;
            let store = self.store.bind(py).shared()?;
            prefetch.prepare_gaps(&seg, &store, || {
                ctx.used_prologue_addrs
                    .cast_exact::<PySet>()
                    .map(|s| s.iter().filter_map(|a| a.extract().ok()).collect())
                    .unwrap_or_default()
            });
        }
        let (addr, requests) = self.advance_sweep(py, smart, &mut *ctx.seg_list.shared_mut()?)?;
        self.apply_sweep_requests(ctx, requests)?;
        Ok(addr)
    }

    /// The sweep only reads the immutable loader image. Defer publishing
    /// memory data until after the graph, segments and functions are free.
    fn advance_sweep(
        &self,
        py: Python<'_>,
        smart: bool,
        seg_list: &mut SegmentList,
    ) -> PyResult<(Option<u64>, Vec<MemReq>)> {
        let mut requests = Vec::new();
        let addr = {
            let mut sweep = self.sweep.bind(py).borrow_mut();
            let snap = sweep.inner.snap.clone();
            let bytes = ByteSource::from_snapshot(&snap);
            if smart {
                sweep
                    .inner
                    .next_code_addr_smart(seg_list, &bytes, &mut requests)?
            } else {
                sweep
                    .inner
                    .next_code_addr(seg_list, &bytes, &mut requests)?
            }
        };
        Ok((addr, requests))
    }

    fn apply_sweep_requests(&mut self, ctx: &Ctx<'_>, requests: Vec<MemReq>) -> PyResult<()> {
        let py = ctx.cfg.py();
        if !requests.is_empty() {
            self.call_cfg(ctx, |cfg| {
                cfg.call_method1(intern!(py, "_apply_memory_data_requests"), (requests,))
                    .map(drop)
            })?;
        }
        Ok(())
    }

    fn run_inner(
        &mut self,
        ctx: &Ctx<'_>,
        deadline: Option<std::time::Instant>,
        queue_empty: bool,
        resume: u8,
    ) -> PyResult<u8> {
        let py = ctx.cfg.py();
        if resume != 0
            && let Step::Return(code) = self.queue_empty_step(ctx, resume)?
        {
            return Ok(code);
        }
        // Keep one staging buffer during the run. Register the full set of
        // successors before publishing any jobs, including after callbacks.
        let mut entries = Vec::new();
        let scan = self.scan.bind(py).clone();
        let mut scratch = LiftSummary::scratch();
        let mut processed: u64 = 0;
        let result = loop {
            if self.abort.get().0.load(Ordering::Relaxed) {
                break RUN_SLICE_END;
            }
            let planned =
                if deadline.is_none() && self.ready_enabled(ctx) && !scan.borrow().queue.is_empty()
                {
                    let before = self.hot[Hot::Rust as usize];
                    let action = self.run_ready(ctx, &mut entries, &mut scratch, queue_empty)?;
                    processed += self.hot[Hot::Rust as usize] - before;
                    match action {
                        std::ops::ControlFlow::Continue(Step::Queued) => continue,
                        std::ops::ControlFlow::Continue(Step::Return(code)) => break code,
                        std::ops::ControlFlow::Break(plan) => plan,
                    }
                } else {
                    None
                };
            // Leave the job visible in the queue until planning succeeds.
            // Release the scan-state borrow before callbacks and planning.
            let (input, saved_job) = {
                let mut state = scan.borrow_mut();
                if state.queue.is_empty() {
                    if queue_empty {
                        self.qe.calls += 1;
                        self.qe.a_pending_nonempty += u64::from(!state.pending.is_empty());
                    }
                    if let Some(job) = Self::take_pending(ctx, &mut state, true)? {
                        state.push_job(job);
                        self.count_hot(Hot::PendingReturning);
                        if deadline.is_some() || ctx.progress.is_some() {
                            continue;
                        }
                        (PlanInput::from(state.queue.front().unwrap()), None)
                    } else if queue_empty {
                        drop(state);
                        match self.queue_empty_step(ctx, 0)? {
                            Step::Queued => continue,
                            Step::Return(code) => break code,
                        }
                    } else {
                        break RUN_QUEUE_EMPTY;
                    }
                } else {
                    let rec = state.queue.front().unwrap();
                    (
                        PlanInput::from(rec),
                        ctx.progress.is_some().then(|| rec.clone()),
                    )
                }
            };
            if let Some(d) = deadline
                && processed.is_multiple_of(BUDGET_CHECK_JOBS)
                && processed > 0
                && std::time::Instant::now() >= d
            {
                break RUN_SLICE_END;
            }
            let plan = match planned {
                Some(p) => p,
                None => self.plan(ctx, &input)?,
            };
            if let Plan::Escape(reason) = plan {
                self.count(&format!("escape:{reason}"));
                break RUN_FRONT_JOB;
            }
            // _pre_job_handling
            let rec = if let Some((perf_counter, interval)) = &ctx.progress {
                let rec = saved_job.expect("retained job across progress callback");
                self.scan.borrow_mut(py).deregister_job(rec.func_addr, &rec);
                let now: f64 = perf_counter.call0()?.extract()?;
                let last: f64 = ctx
                    .cfg
                    .getattr(intern!(py, "_last_progress_notify"))?
                    .extract()?;
                if now - last >= *interval {
                    self.call_cfg(ctx, |cfg| {
                        cfg.call_method0(intern!(py, "_calculate_progress_and_notify"))
                            .map(drop)
                    })?;
                }
                self.scan.borrow_mut(py).pop_front(rec.addr);
                rec
            } else {
                let mut state = self.scan.borrow_mut(py);
                let rec = state
                    .pop_front(input.addr)
                    .expect("planned job is still queued");
                state.deregister_job(rec.func_addr, &rec);
                rec
            };
            processed += 1;
            self.count_hot(Hot::Rust);
            match plan {
                Plan::Lifted { .. } => self.count_hot(Hot::LiftRust),
                Plan::Extern {
                    procedure: Procedure::Existing(_),
                    ..
                } => self.count_hot(Hot::ExternKnown),
                _ => {}
            }

            self.commit(ctx, &rec, plan, &mut entries)?;
            if entries.is_empty() {
                continue;
            }
            let mut s = self.scan.bind(py).borrow_mut();
            for e in &entries {
                s.register_job(e.func_addr, e);
            }
            for e in entries.drain(..) {
                s.push_job(e);
            }
        };
        if processed > 0 {
            let ctr = ctx.cfg.getattr(intern!(py, "_job_ctr"))?.extract::<u64>()?;
            ctx.cfg.setattr(intern!(py, "_job_ctr"), ctr + processed)?;
        }
        Ok(result)
    }
}

pub fn import(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<BlockScanner>()?;
    m.add_class::<AbortFlag>()?;
    m.add("RUN_SLICE_END", RUN_SLICE_END)?;
    m.add("RUN_FRONT_JOB", RUN_FRONT_JOB)?;
    m.add("RUN_QUEUE_EMPTY", RUN_QUEUE_EMPTY)?;
    m.add("RUN_IJR_STAGE", RUN_IJR_STAGE)?;
    m.add("RUN_SEED_STAGE", RUN_SEED_STAGE)?;
    m.add("RUN_EH_PARSE_STAGE", RUN_EH_PARSE_STAGE)?;
    m.add("RUN_DEFERRED_IJR_STAGE", RUN_DEFERRED_IJR_STAGE)?;
    m.add("RUN_NO_JOB", RUN_NO_JOB)?;
    let _ = jk_intern;
    let _ = JK_CALL;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hint_suffix_leaves_unexamined_entries_and_stops_on_bad_values() {
        Python::initialize();
        Python::attach(|py| {
            let mut seg = SegmentList::new();
            seg.occupy_borrowed(10, 10, Some("code"));
            let segments = Bound::new(py, seg).unwrap();
            let list = PyList::new(py, [9, 12, -1, 14, 7, 10, 13]).unwrap();
            let mut skipped = 0;
            let mut next = || BlockScanner::next_hint(&segments, &list, &mut skipped);
            assert_eq!(next().unwrap(), Some(7));
            assert_eq!(list.extract::<Vec<i32>>().unwrap(), [9, 12, -1, 14]);
            assert!(next().is_err());
            assert_eq!(list.extract::<Vec<i32>>().unwrap(), [9, 12]);
            assert_eq!(next().unwrap(), Some(9));
            assert_eq!(next().unwrap(), None);
            assert_eq!(skipped, 4);
        });
    }
}
