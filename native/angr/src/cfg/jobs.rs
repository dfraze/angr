//! CFGFast scan state.
//!
//! Exposed as `angr.rustylib.cfg.jobs`. The state of CFGFast's scan loop lives here: job records (`CFGJob` and the
//! function-edge descriptors a job carries), the FIFO job queue, the pending return-site jobs (`PendingJobs`),
//! per-function job accounting, the traced-address set and the `FunctionReturn` records. The per-block logic still
//! runs in Python; it sees `CFGJob` and edge objects as views over records.
//!
//! Records reference CFG nodes by `CfgGraph` id. A node that is removed from the graph while records still reference
//! it becomes an "orphan": the detached Python `CFGNode` is kept and the records point at it instead, which is what
//! holding the node object did before.
//!
//! Iteration orders that came from Python sets (`PendingJobs._updated_functions`, the `FunctionReturn` sets) are
//! reproduced with `cpython_set_order`, so the scan visits them in the same order as before.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::hash::Hash;
use std::sync::{LazyLock, RwLock};

use fixedbitset::FixedBitSet;
use indexmap::IndexSet;
use pyo3::exceptions::{PyIndexError, PyStopIteration, PyTypeError};
use pyo3::prelude::*;
use pyo3::pyclass::CompareOp;
use pyo3::types::{PyDict, PyList, PySet, PyString, PyTuple};
use pyo3::{PyTraverseError, PyVisit, intern};
use rustc_hash::{FxHashMap, FxHashSet, FxHasher};

use crate::cfg::graph::{CfgGraph, FLAG_SYSCALL, FLAG_THUMB, ScanNode};
use crate::cfg::scan::{LoaderSnapshot, Snapshot};
use crate::function_graph::{FunctionGraph, NodeKind};
use crate::ordered_map::OrderedMap;
use crate::recovery_functions::{NodeSpec, RecoveryFunctions};
use crate::shared_borrow::SharedBorrow;
use crate::vexlift::{IJK_INVALID, JUMPKIND_NAMES};

// ---------------------------------------------------------------------------------------------------------------
// Jumpkinds
// ---------------------------------------------------------------------------------------------------------------

/// Interned jumpkinds: the VEX `IRJumpKind` names in enum order (so `irjk - IJK_INVALID` is the id), then the
/// pseudo-jumpkinds CFGFast uses, then anything else seen at runtime.
struct JkTable {
    names: Vec<&'static str>,
    index: FxHashMap<&'static str, u16>,
}

const PSEUDO_JUMP_KINDS: [&str; 3] = ["Ijk_FakeRet", "Ijk_Exception", "Ijk_NoHook"];

static JK_TABLE: LazyLock<RwLock<JkTable>> = LazyLock::new(|| {
    let mut names: Vec<&'static str> = JUMPKIND_NAMES.to_vec();
    names.extend(PSEUDO_JUMP_KINDS);
    let index = names
        .iter()
        .enumerate()
        .map(|(i, &n)| (n, i as u16))
        .collect();
    RwLock::new(JkTable { names, index })
});

pub const JK_BORING: u16 = 1;
pub const JK_CALL: u16 = 2;
pub const JK_RET: u16 = 3;
pub const JK_FAKERET: u16 = JUMPKIND_NAMES.len() as u16;
pub const JK_EXCEPTION: u16 = JK_FAKERET + 1;

pub fn jk_intern(name: &str) -> u16 {
    if let Some(&i) = JK_TABLE.read().unwrap().index.get(name) {
        return i;
    }
    let mut t = JK_TABLE.write().unwrap();
    if let Some(&i) = t.index.get(name) {
        return i;
    }
    let s: &'static str = Box::leak(name.to_owned().into_boxed_str());
    let i = u16::try_from(t.names.len()).expect("too many distinct jumpkinds");
    t.names.push(s);
    t.index.insert(s, i);
    i
}

#[inline]
pub fn jk_name(jk: u16) -> &'static str {
    // The immutable prefix is shared with JK_TABLE. Only extensions
    // registered at runtime need synchronization.
    let i = jk as usize;
    if i < JUMPKIND_NAMES.len() {
        JUMPKIND_NAMES[i]
    } else if let Some(name) = PSEUDO_JUMP_KINDS.get(i - JUMPKIND_NAMES.len()) {
        name
    } else {
        JK_TABLE.read().unwrap().names[i]
    }
}

/// The jumpkind id of a VEX `IRJumpKind` value (as in `LiftSummary.jumpkind`).
pub fn jk_from_vex(irjk: u32) -> u16 {
    match irjk.checked_sub(IJK_INVALID) {
        Some(i) if (i as usize) < JUMPKIND_NAMES.len() => i as u16,
        _ => 0,
    }
}

// ---------------------------------------------------------------------------------------------------------------
// CPython hash and set-iteration emulation
// ---------------------------------------------------------------------------------------------------------------

const PYHASH_MODULUS: u64 = (1u64 << 61) - 1;
/// `hash(None)` (a constant since Python 3.12).
pub const PY_HASH_NONE: i64 = 0xFCA8_6420;

/// `hash(v)` of a non-negative int.
pub fn py_hash_u64(v: u64) -> i64 {
    (v % PYHASH_MODULUS) as i64
}

pub fn py_hash_opt(v: Option<u64>) -> i64 {
    v.map_or(PY_HASH_NONE, py_hash_u64)
}

/// `hash(tuple)` given the hashes of its items (CPython's xxHash-based tuplehash, 64-bit).
pub fn py_hash_tuple(items: &[i64]) -> i64 {
    const P1: u64 = 11400714785074694791;
    const P2: u64 = 14029467366897019727;
    const P5: u64 = 2870177450012600261;
    let mut acc = P5;
    for &h in items {
        acc = acc.wrapping_add((h as u64).wrapping_mul(P2));
        acc = acc.rotate_left(31);
        acc = acc.wrapping_mul(P1);
    }
    acc = acc.wrapping_add((items.len() as u64) ^ (P5 ^ 3527539));
    if acc == u64::MAX {
        return 1546275796;
    }
    acc as i64
}

/// The iteration order of a CPython set built by `add`ing distinct elements with these hashes in this order and
/// never removing one (setobject.c: linear probing then perturbation, resize at 3/5 fill). Returns indices into
/// `hashes`.
pub fn cpython_set_order(hashes: &[i64]) -> Vec<usize> {
    // Hashes remain available during every resize. A slot only needs
    // the position, and no slice of i64 can have a usize::MAX index.
    const EMPTY: usize = usize::MAX;

    fn insert_clean(table: &mut [usize], mask: usize, idx: usize, hash: i64) {
        let mut perturb = hash as u64;
        let mut i = (hash as u64 as usize) & mask;
        loop {
            let probes = if i + SET_LINEAR_PROBES <= mask {
                SET_LINEAR_PROBES
            } else {
                0
            };
            for slot in &mut table[i..=i + probes] {
                if *slot == EMPTY {
                    *slot = idx;
                    return;
                }
            }
            perturb >>= SET_PERTURB_SHIFT;
            i = (i
                .wrapping_mul(5)
                .wrapping_add(1)
                .wrapping_add(perturb as usize))
                & mask;
        }
    }

    let mut table = vec![EMPTY; SET_MINSIZE];
    let mut used = 0usize;
    for (idx, &hash) in hashes.iter().enumerate() {
        let mask = table.len() - 1;
        insert_clean(&mut table, mask, idx, hash);
        used += 1;
        // no dummies, so fill == used
        if used * 5 >= mask * 3 {
            let minused = if used > 50000 { used * 2 } else { used * 4 };
            let mut newsize = SET_MINSIZE;
            while newsize <= minused {
                newsize <<= 1;
            }
            let mut newtable = vec![EMPTY; newsize];
            for &i in &table {
                if i != EMPTY {
                    insert_clean(&mut newtable, newsize - 1, i, hashes[i]);
                }
            }
            table = newtable;
        }
    }
    table.retain(|&i| i != EMPTY);
    table
}

// ---------------------------------------------------------------------------------------------------------------
const SET_LINEAR_PROBES: usize = 9;
const SET_PERTURB_SHIFT: u32 = 5;
const SET_MINSIZE: usize = 8;

/// A CPython `set` of non-negative ints that never loses an element, slot for slot (setobject.c of CPython 3.14).
/// Its iteration order is the order of the real set after the same `add` and `|=` operations.
pub struct PyIntSet {
    table: Vec<Option<u64>>,
    used: usize,
}

impl Default for PyIntSet {
    fn default() -> Self {
        PyIntSet {
            table: vec![None; SET_MINSIZE],
            used: 0,
        }
    }
}

impl PyIntSet {
    /// `set(keys)`
    pub fn from_keys(keys: &[u64]) -> Self {
        let mut s = Self::default();
        for &k in keys {
            s.add(k);
        }
        s
    }

    pub fn is_empty(&self) -> bool {
        self.used == 0
    }

    pub fn iter(&self) -> impl Iterator<Item = u64> + '_ {
        self.table.iter().flatten().copied()
    }

    /// `set_insert_clean`
    fn insert_clean(table: &mut [Option<u64>], key: u64) {
        let mask = table.len() - 1;
        let hash = py_hash_u64(key) as u64;
        let mut perturb = hash;
        let mut i = hash as usize & mask;
        loop {
            let probes = if i + SET_LINEAR_PROBES <= mask {
                SET_LINEAR_PROBES
            } else {
                0
            };
            if let Some(slot) = table[i..=i + probes].iter_mut().find(|s| s.is_none()) {
                *slot = Some(key);
                return;
            }
            perturb >>= SET_PERTURB_SHIFT;
            i = i
                .wrapping_mul(5)
                .wrapping_add(1)
                .wrapping_add(perturb as usize)
                & mask;
        }
    }

    /// `set_table_resize` of a set without dummy entries.
    fn resize(&mut self, minused: usize) {
        let mut newsize = SET_MINSIZE;
        while newsize <= minused {
            newsize <<= 1;
        }
        if newsize == SET_MINSIZE && self.table.len() == SET_MINSIZE {
            return;
        }
        let mut table = vec![None; newsize];
        for &key in self.table.iter().flatten() {
            Self::insert_clean(&mut table, key);
        }
        self.table = table;
    }

    /// `set_add_entry`
    pub fn add(&mut self, key: u64) {
        let mask = self.table.len() - 1;
        let hash = py_hash_u64(key) as u64;
        let mut perturb = hash;
        let mut i = hash as usize & mask;
        'probe: loop {
            let probes = if i + SET_LINEAR_PROBES <= mask {
                SET_LINEAR_PROBES
            } else {
                0
            };
            for slot in &mut self.table[i..=i + probes] {
                match slot {
                    None => {
                        *slot = Some(key);
                        break 'probe;
                    }
                    Some(k) if *k == key => return,
                    Some(_) => {}
                }
            }
            perturb >>= SET_PERTURB_SHIFT;
            i = i
                .wrapping_mul(5)
                .wrapping_add(1)
                .wrapping_add(perturb as usize)
                & mask;
        }
        self.used += 1;
        if self.used * 5 >= mask * 3 {
            self.resize(if self.used > 50000 {
                self.used * 2
            } else {
                self.used * 4
            });
        }
    }

    /// `self |= other` (`set_merge`)
    pub fn merge(&mut self, other: &PyIntSet) {
        if other.used == 0 {
            return;
        }
        if (self.used + other.used) * 5 >= (self.table.len() - 1) * 3 {
            self.resize((self.used + other.used) * 2);
        }
        if self.used == 0 {
            if self.table.len() == other.table.len() {
                self.table.copy_from_slice(&other.table);
            } else {
                for &key in other.table.iter().flatten() {
                    Self::insert_clean(&mut self.table, key);
                }
            }
            self.used = other.used;
            return;
        }
        for &key in other.table.iter().flatten() {
            self.add(key);
        }
    }
}

// Records follow.
// Records
// ---------------------------------------------------------------------------------------------------------------

#[pyclass(
    eq,
    eq_int,
    hash,
    frozen,
    from_py_object,
    module = "angr.rustylib.cfg.jobs",
    name = "CFGJobType"
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum JobType {
    #[pyo3(name = "NORMAL")]
    Normal = 0,
    #[pyo3(name = "FUNCTION_PROLOGUE")]
    FunctionPrologue = 1,
    #[pyo3(name = "COMPLETE_SCANNING")]
    CompleteScanning = 2,
    #[pyo3(name = "IFUNC_HINTS")]
    IfuncHints = 3,
    #[pyo3(name = "DATAREF_HINTS")]
    DatarefHints = 4,
    #[pyo3(name = "EH_FRAME_HINTS")]
    EhFrameHints = 5,
}

#[pymethods]
impl JobType {
    #[getter]
    fn name(&self) -> &'static str {
        match self {
            JobType::Normal => "NORMAL",
            JobType::FunctionPrologue => "FUNCTION_PROLOGUE",
            JobType::CompleteScanning => "COMPLETE_SCANNING",
            JobType::IfuncHints => "IFUNC_HINTS",
            JobType::DatarefHints => "DATAREF_HINTS",
            JobType::EhFrameHints => "EH_FRAME_HINTS",
        }
    }

    #[getter]
    fn value(&self) -> u8 {
        *self as u8
    }
}

/// Where a record's CFG node lives. Store its SimProcedure flag
/// alongside the discriminant to keep a source within 32 bytes. Both
/// node IDs and signed source sizes retain their entire value range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NodeRef {
    /// A node of the scan's `CfgGraph`.
    Id(u64, bool),
    /// A node removed from the graph; `ScanState.orphans[i]` is its detached `CFGNode`.
    Orphan(u32, bool),
    /// Not bound yet: a Python-side object that carries the node object itself.
    Unbound(bool),
}

impl NodeRef {
    fn simproc(self) -> bool {
        match self {
            Self::Id(_, flag) | Self::Orphan(_, flag) | Self::Unbound(flag) => flag,
        }
    }

    fn same_location(self, other: Self) -> bool {
        match (self, other) {
            (Self::Id(a, _), Self::Id(b, _)) => a == b,
            (Self::Orphan(a, _), Self::Orphan(b, _)) => a == b,
            (Self::Unbound(_), Self::Unbound(_)) => true,
            _ => false,
        }
    }
}

/// A source CFG node: its identity (`CFGNode.__eq__` compares addr, size and SimProcedure name) and where it lives.
#[derive(Clone, Copy, Debug)]
pub struct SrcNode {
    pub addr: u64,
    pub size: i64,
    pub node: NodeRef,
}

impl SrcNode {
    fn key(&self) -> (u64, i64, bool) {
        (self.addr, self.size, self.node.simproc())
    }
}

/// The `FunctionEdge` descriptors of cfg_fast.py, applied once the job's destination node exists.
#[derive(Clone, Debug)]
pub enum FuncEdge {
    Transition {
        src: Option<SrcNode>,
        dst_addr: u64,
        src_func_addr: u64,
        to_outside: bool,
        dst_func_addr: Option<u64>,
        stmt_idx: Option<i64>,
        ins_addr: Option<u64>,
        is_exception: bool,
    },
    Call {
        src: Option<SrcNode>,
        dst_addr: u64,
        ret_addr: Option<u64>,
        src_func_addr: u64,
        syscall: bool,
        stmt_idx: Option<i64>,
        ins_addr: Option<u64>,
    },
    FakeRet {
        src: Option<SrcNode>,
        dst_addr: u64,
        src_func_addr: u64,
        confirmed: Option<bool>,
    },
    Return {
        ret_from_addr: u64,
        ret_to_addr: u64,
        dst_func_addr: u64,
    },
}

impl FuncEdge {
    pub fn src(&self) -> Option<&SrcNode> {
        match self {
            FuncEdge::Transition { src, .. }
            | FuncEdge::Call { src, .. }
            | FuncEdge::FakeRet { src, .. } => src.as_ref(),
            FuncEdge::Return { .. } => None,
        }
    }

    fn src_mut(&mut self) -> Option<&mut SrcNode> {
        match self {
            FuncEdge::Transition { src, .. }
            | FuncEdge::Call { src, .. }
            | FuncEdge::FakeRet { src, .. } => src.as_mut(),
            FuncEdge::Return { .. } => None,
        }
    }
}

/// Ordinary scanner jobs already carry both endpoints and the source
/// statement. Store only the fields the job header cannot supply, then
/// expand on the stack at commit. Python jobs can have arbitrary edges.
#[derive(Clone, Debug, Default)]
pub enum DeferredEdges {
    #[default]
    None,
    Transition {
        owner: u64,
        outside: bool,
        exception: bool,
        // Only for an ordinary traced successor resolved in this drain.
        // The fields fit alongside the origin in an existing job slot.
        dst_id: u64,
        dst_size: u32,
        dst_x87: Option<bool>,
    },
    Call {
        owner: u64,
        return_site: u64,
        // The same caller is used twice. Keep the lookup hint in unused
        // bytes and recheck its address after any queue handoff.
        caller_row: u32,
    },
    FakeRet {
        callee: u64,
        caller_row: u32,
        confirmed: bool,
    },
    Explicit(Box<[FuncEdge]>),
}

impl DeferredEdges {
    pub(crate) fn transition(
        owner: u64,
        outside: bool,
        exception: bool,
        known: Option<ScanNode>,
    ) -> Self {
        let (dst_id, dst_size, dst_x87) = match known {
            Some(n) if n.ordinary && !n.thumb => (n.id, n.size, n.x87),
            _ => (0, 0, None),
        };
        Self::Transition {
            owner,
            outside,
            exception,
            dst_id,
            dst_size,
            dst_x87,
        }
    }

    pub(crate) fn traced_target(&self) -> Option<ScanNode> {
        let Self::Transition {
            dst_id,
            dst_size,
            dst_x87: Some(x87),
            ..
        } = *self
        else {
            return None;
        };
        Some(ScanNode {
            id: dst_id,
            size: dst_size,
            x87: Some(x87),
            thumb: false,
            ordinary: true,
        })
    }
}
const _: () = assert!(size_of::<DeferredEdges>() <= 24);

/// Ordinary scanner jobs refer to a live block. They repeat its start
/// as last_addr and have no GP or explicit return target. Keep that
/// case inline. A Python job or an unusual source keeps the full key.
/// A source node in one of the first 4096 segments. Neither the
/// segment size nor the number of aliases is limited by this hint.
#[derive(Clone, Copy, Debug)]
struct SourceId(u32);

impl SourceId {
    const LOCAL_BITS: u32 = 20;
    const LOCAL_MASK: u32 = (1 << Self::LOCAL_BITS) - 1;

    fn new(id: u64) -> Option<Self> {
        let (slot, local) = crate::cfg::graph::split_id(id);
        (slot <= (u32::MAX >> Self::LOCAL_BITS) && local <= Self::LOCAL_MASK)
            .then_some(Self((slot << Self::LOCAL_BITS) | local))
    }

    fn id(self) -> u64 {
        crate::cfg::graph::node_id(self.0 >> Self::LOCAL_BITS, self.0 & Self::LOCAL_MASK)
    }
}

#[derive(Clone, Debug, Default)]
enum JobSite {
    #[default]
    Empty,
    Block {
        addr: u64,
        id: SourceId,
        size: u8,
        offset: u8,
        stmt: i8,
    },
    Explicit(Box<Origin>),
}

#[derive(Clone, Debug, Default)]
struct Origin {
    src: Option<SrcNode>,
    // Python jobs may carry this independently of the edge list.
    returning_source: Option<u64>,
    ret_target: Option<u64>,
    last_addr: Option<u64>,
    ins_addr: Option<u64>,
    stmt: Option<i64>,
    gp: Option<u64>,
}

impl JobSite {
    fn source(&self) -> Option<SrcNode> {
        match self {
            Self::Empty => None,
            Self::Block { addr, id, size, .. } => Some(SrcNode {
                addr: *addr,
                size: i64::from(*size),
                node: NodeRef::Id(id.id(), false),
            }),
            Self::Explicit(s) => s.src,
        }
    }
    /// The compact identity is independent of the live node handle.
    /// A detached site must still produce the same registration key.
    fn edge_key(&self) -> Option<(u64, u32, u64, i32)> {
        match self {
            Self::Block {
                addr,
                size,
                offset,
                stmt,
                ..
            } => Some((
                *addr,
                u32::from(*size),
                addr.wrapping_add(u64::from(*offset)),
                i32::from(*stmt),
            )),
            Self::Explicit(s) => {
                let src = s.src?;
                if src.node.simproc()
                    || s.last_addr != Some(src.addr)
                    || s.ret_target.is_some()
                    || s.gp.is_some()
                {
                    return None;
                }
                Some((
                    src.addr,
                    u32::try_from(src.size).ok()?,
                    s.ins_addr?,
                    i32::try_from(s.stmt?).ok()?,
                ))
            }
            Self::Empty => None,
        }
    }

    fn is_empty(&self) -> bool {
        match self {
            Self::Empty => true,
            Self::Block { .. } => false,
            Self::Explicit(s) => {
                s.src.is_none()
                    && s.last_addr.is_none()
                    && s.ins_addr.is_none()
                    && s.stmt.is_none()
                    && s.gp.is_none()
                    && s.ret_target.is_none()
            }
        }
    }

    #[cold]
    fn expand(&mut self) {
        let mut site = Origin::default();
        if let Self::Block {
            addr, offset, stmt, ..
        } = *self
        {
            site.src = self.source();
            site.last_addr = Some(addr);
            site.ins_addr = Some(addr.wrapping_add(u64::from(offset)));
            site.stmt = Some(i64::from(stmt));
        }
        *self = Self::Explicit(Box::new(site));
    }
    fn edit(&mut self) -> &mut Origin {
        if !matches!(self, Self::Explicit(_)) {
            self.expand();
        }
        let Self::Explicit(site) = self else {
            unreachable!()
        };
        site
    }
    // Only materialize a live source if this is the node being
    // detached. Other queued jobs are unaffected by the removal.
    fn source_mut(&mut self, id: u64) -> Option<&mut SrcNode> {
        if matches!(self, Self::Block {id:i,..} if i.id()==id) {
            self.expand();
        }
        match self {
            Self::Explicit(s) => s.src.as_mut(),
            _ => None,
        }
    }
}

/// A `CFGJob`.
#[derive(Clone, Debug)]
pub struct JobRec {
    pub addr: u64,
    pub func_addr: u64,
    pub jumpkind: u16,
    site: JobSite,
    pub syscall: bool,
    pub job_type: JobType,
    pub func_edges: DeferredEdges,
}

impl JobRec {
    pub fn new(addr: u64, func_addr: u64, jumpkind: u16) -> Self {
        JobRec {
            addr,
            func_addr,
            jumpkind,
            site: JobSite::Empty,
            syscall: false,
            job_type: JobType::Normal,
            func_edges: DeferredEdges::None,
        }
    }
    #[inline]
    pub(crate) fn from_block(
        addr: u64,
        owner: u64,
        jk: u16,
        src: SrcNode,
        ins_addr: Option<u64>,
        stmt: i64,
        func_edges: DeferredEdges,
    ) -> Self {
        let site = if let NodeRef::Id(id, false) = src.node
            && let Some(ins) = ins_addr
            && let Some(id) = SourceId::new(id)
            && let Ok(size) = u8::try_from(src.size)
            && let Ok(offset) = u8::try_from(ins.wrapping_sub(src.addr))
            && let Ok(stmt) = i8::try_from(stmt)
        {
            JobSite::Block {
                addr: src.addr,
                id,
                size,
                offset,
                stmt,
            }
        } else {
            JobSite::Explicit(Box::new(Origin {
                src: Some(src),
                last_addr: Some(src.addr),
                ins_addr,
                stmt: Some(stmt),
                ..Origin::default()
            }))
        };
        Self {
            addr,
            func_addr: owner,
            jumpkind: jk,
            site,
            syscall: false,
            job_type: JobType::Normal,
            func_edges,
        }
    }
    /// A fake return shares the call instruction and source, but
    /// the call's architecture-specific GP does not follow it.
    pub(crate) fn return_job(&self, confirmed: bool) -> Self {
        let DeferredEdges::Call {
            owner,
            return_site,
            caller_row,
        } = self.func_edges
        else {
            unreachable!()
        };
        let mut site = self.site.clone();
        if let JobSite::Explicit(origin) = &mut site {
            origin.gp = None;
        }
        Self {
            addr: return_site,
            func_addr: owner,
            jumpkind: JK_FAKERET,
            site,
            syscall: false,
            job_type: JobType::Normal,
            func_edges: DeferredEdges::FakeRet {
                caller_row,
                callee: self.addr,
                confirmed,
            },
        }
    }
    pub(crate) fn src(&self) -> Option<SrcNode> {
        self.site.source()
    }
    pub(crate) fn set_src(&mut self, src: Option<SrcNode>) {
        if src.is_some() || !matches!(self.site, JobSite::Empty) {
            self.site.edit().src = src;
        }
    }
    /// The native fake-return edge already has the full callee address.
    /// Only jobs with arbitrary Python edges need a separate field.
    pub(crate) fn returning_source(&self) -> Option<u64> {
        match (&self.func_edges, &self.site) {
            (DeferredEdges::FakeRet { callee, .. }, _) => Some(*callee),
            (_, JobSite::Explicit(site)) => site.returning_source,
            _ => None,
        }
    }

    #[cfg(test)]
    pub(crate) fn set_returning_source(&mut self, v: Option<u64>) {
        assert!(!matches!(self.func_edges, DeferredEdges::FakeRet { .. }));
        self.site.edit().returning_source = v;
    }
    pub(crate) fn last_addr(&self) -> Option<u64> {
        match &self.site {
            JobSite::Block { addr, .. } => Some(*addr),
            JobSite::Explicit(s) => s.last_addr,
            _ => None,
        }
    }
    pub(crate) fn src_ins_addr(&self) -> Option<u64> {
        match &self.site {
            JobSite::Block { addr, offset, .. } => Some(addr.wrapping_add(u64::from(*offset))),
            JobSite::Explicit(s) => s.ins_addr,
            _ => None,
        }
    }
    pub(crate) fn src_stmt_idx(&self) -> Option<i64> {
        match &self.site {
            JobSite::Block { stmt, .. } => Some(i64::from(*stmt)),
            JobSite::Explicit(s) => s.stmt,
            _ => None,
        }
    }
    pub(crate) fn gp(&self) -> Option<u64> {
        if let JobSite::Explicit(s) = &self.site {
            s.gp
        } else {
            None
        }
    }
    pub(crate) fn ret_target(&self) -> Option<u64> {
        if let JobSite::Explicit(s) = &self.site {
            s.ret_target
        } else {
            None
        }
    }
    pub(crate) fn set_gp(&mut self, value: Option<u64>) {
        if value.is_some() || matches!(self.site, JobSite::Explicit(_)) {
            self.site.edit().gp = value;
        }
    }
    #[cfg(test)]
    pub(crate) fn set_ret_target(&mut self, value: Option<u64>) {
        self.site.edit().ret_target = value;
    }
    pub(crate) fn set_last_addr(&mut self, value: Option<u64>) {
        self.site.edit().last_addr = value;
    }
    pub(crate) fn set_src_ins_addr(&mut self, value: Option<u64>) {
        self.site.edit().ins_addr = value;
    }
    pub(crate) fn set_src_stmt_idx(&mut self, value: Option<i64>) {
        self.site.edit().stmt = value;
    }

    /// `CFGJob.__eq__`/`__hash__` compare every field but the function edges.
    pub fn key(&self) -> JobKey {
        JobKey {
            addr: self.addr,
            func_addr: self.func_addr,
            jumpkind: self.jumpkind,
            ret_target: self.ret_target(),
            last_addr: self.last_addr(),
            src: self.src().map(|s| s.key()),
            src_ins_addr: self.src_ins_addr(),
            src_stmt_idx: self.src_stmt_idx(),
            returning_source: self.returning_source(),
            syscall: self.syscall,
            job_type: self.job_type,
            gp: self.gp(),
        }
    }

    pub(crate) fn with_edges<T>(&self, apply: impl FnOnce(&[FuncEdge]) -> T) -> T {
        match self.func_edges {
            DeferredEdges::None => apply(&[]),
            DeferredEdges::Explicit(ref edges) => apply(edges),
            DeferredEdges::Transition {
                owner,
                outside,
                exception,
                ..
            } => apply(&[FuncEdge::Transition {
                src: self.src(),
                dst_addr: self.addr,
                src_func_addr: owner,
                to_outside: outside,
                dst_func_addr: Some(self.func_addr),
                stmt_idx: self.src_stmt_idx(),
                ins_addr: self.src_ins_addr(),
                is_exception: exception,
            }]),
            DeferredEdges::Call {
                owner, return_site, ..
            } => apply(&[FuncEdge::Call {
                src: self.src(),
                dst_addr: self.addr,
                src_func_addr: owner,
                ret_addr: Some(return_site),
                stmt_idx: self.src_stmt_idx(),
                ins_addr: self.src_ins_addr(),
                syscall: false,
            }]),
            DeferredEdges::FakeRet {
                callee, confirmed, ..
            } => {
                let edge = FuncEdge::FakeRet {
                    src: self.src(),
                    dst_addr: self.addr,
                    src_func_addr: self.func_addr,
                    confirmed: confirmed.then_some(true),
                };
                if confirmed {
                    apply(&[
                        edge,
                        FuncEdge::Return {
                            ret_from_addr: callee,
                            ret_to_addr: self.addr,
                            dst_func_addr: self.func_addr,
                        },
                    ])
                } else {
                    apply(&[edge])
                }
            }
        }
    }

    fn node_refs_mut(&mut self, id: u64) -> impl Iterator<Item = &mut NodeRef> {
        // Implicit edges share the job's source, including when it becomes an orphan.
        let extra = match &mut self.func_edges {
            DeferredEdges::Explicit(edges) => edges.as_mut(),
            _ => &mut [],
        };
        self.site
            .source_mut(id)
            .into_iter()
            .chain(extra.iter_mut().filter_map(FuncEdge::src_mut))
            .map(|s| &mut s.node)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct JobKey {
    addr: u64,
    func_addr: u64,
    jumpkind: u16,
    ret_target: Option<u64>,
    last_addr: Option<u64>,
    src: Option<(u64, i64, bool)>,
    src_ins_addr: Option<u64>,
    src_stmt_idx: Option<i64>,
    returning_source: Option<u64>,
    syscall: bool,
    job_type: JobType,
    gp: Option<u64>,
}

/// An entry of a function's job set: a CFGJob (equal by value) or another object (an `IndirectJump`, equal by
/// identity).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JobItem {
    // A scanner-created edge almost always lies in one 4-GiB range.
    // Store the high bits once, in addr. Neither address zero nor any
    // statement index is a sentinel. Use the full key across ranges.
    Edge {
        addr: u64,
        func_addr: u32,
        jumpkind: u16,
        source: u32,
        size: u32,
        ins_addr: u32,
        stmt_idx: i32,
        returning_source: Option<u32>,
    },
    Start {
        addr: u64,
        func_addr: u64,
        jumpkind: u16,
        syscall: bool,
        job_type: JobType,
    },
    Other(Box<JobKey>),
    Token(usize),
}

impl JobItem {
    fn of(rec: &JobRec) -> Self {
        // Use only fields compared by JobKey. In particular, a node can
        // become detached between registration and deregistration.
        if rec.job_type == JobType::Normal
            && !rec.syscall
            && let Some((source, size, ins_addr, stmt_idx)) = rec.site.edge_key()
            && ((rec.addr ^ rec.func_addr)
                | (rec.addr ^ source)
                | (rec.addr ^ ins_addr)
                | (rec.addr ^ rec.returning_source().unwrap_or(rec.addr)))
                >> 32
                == 0
        {
            Self::Edge {
                addr: rec.addr,
                func_addr: rec.func_addr as u32,
                jumpkind: rec.jumpkind,
                source: source as u32,
                size,
                ins_addr: ins_addr as u32,
                stmt_idx,
                returning_source: rec.returning_source().map(|a| a as u32),
            }
        } else if rec.returning_source().is_none() && rec.site.is_empty() {
            Self::Start {
                addr: rec.addr,
                func_addr: rec.func_addr,
                jumpkind: rec.jumpkind,
                syscall: rec.syscall,
                job_type: rec.job_type,
            }
        } else {
            Self::Other(Box::new(rec.key()))
        }
    }
}

// Per-function job sets only need a bucket for each incoming edge. Equality
// still checks the entire key, and CFGJob's Python-visible hash is unchanged.
impl Hash for JobItem {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        match self {
            JobItem::Edge {
                addr,
                source,
                stmt_idx,
                returning_source,
                ..
            } => {
                state.write_u64(*addr);
                state.write_u32(*source);
                state.write_i32(*stmt_idx);
                state.write_u32(returning_source.unwrap_or_default());
            }
            JobItem::Start { addr, job_type, .. } => {
                state.write_u64(*addr);
                state.write_u8(*job_type as u8);
            }
            JobItem::Other(k) => {
                state.write_u64(k.addr);
                state.write_u64(k.last_addr.unwrap_or_default());
                state.write_i64(k.src_stmt_idx.unwrap_or_default());
                state.write_u64(k.returning_source.unwrap_or_default());
            }
            JobItem::Token(t) => state.write_usize(*t),
        }
    }
}

/// `(callee_func_addr, caller_func_addr, call_site_addr, return_to)`
pub type FunctionReturn = (Option<u64>, u64, u64, Option<u64>);

fn function_return_hash(fr: &FunctionReturn) -> i64 {
    py_hash_tuple(&[
        py_hash_opt(fr.0),
        py_hash_u64(fr.1),
        py_hash_u64(fr.2),
        py_hash_opt(fr.3),
    ])
}

// ---------------------------------------------------------------------------------------------------------------
// State containers
// ---------------------------------------------------------------------------------------------------------------

// Only outstanding jobs live in this map. When the final job leaves,
// transfer its address to the ordered completion list. Draining the
// list never needs to look up or free these buckets again.
enum Jobs {
    One(JobItem),
    // Most branches only have a handful of outstanding siblings. Do
    // not build a second hash table unless the frontier actually grows.
    Few(Vec<JobItem>),
    Many(FxHashSet<JobItem>),
}

impl Jobs {
    fn insert(&mut self, job: JobItem) {
        match self {
            Self::One(old) if *old == job => (),
            Self::One(_) => {
                let Self::One(first) = std::mem::replace(self, Self::Few(Vec::new())) else {
                    unreachable!()
                };
                *self = Self::Few(vec![first, job]);
            }
            Self::Few(jobs) => {
                if !jobs.contains(&job) {
                    if jobs.len() == 8 {
                        *self = Self::Many(jobs.drain(..).chain([job]).collect());
                    } else {
                        jobs.push(job);
                    }
                }
            }
            Self::Many(set) => {
                set.insert(job);
            }
        }
    }

    /// The caller must erase the entry immediately if this returns true.
    fn remove_last(&mut self, job: &JobItem) -> bool {
        match self {
            Self::One(item) => item == job,
            Self::Few(jobs) => {
                if let Some(i) = jobs.iter().position(|j| j == job) {
                    jobs.swap_remove(i);
                }
                jobs.is_empty()
            }
            Self::Many(set) => set.remove(job) && set.is_empty(),
        }
    }
}

/// `CFGBase._jobs_to_analyze_per_function` and `_functions_without_jobs`.
#[derive(Default)]
pub struct JobAccounting {
    jobs: FxHashMap<u64, Jobs>,
    without_jobs: OrderedMap<u64, ()>,
    // A call can finish the caller, finish the callee, then immediately
    // resume the caller. Keep a short ordered suffix in one allocation.
    // Move only the oldest completion to the ordered map when it fills.
    recent: Vec<u64>,
    // A continuation for a recent owner, or the first job after
    // draining the table. Keep it inline until it runs or another
    // registration needs the table.
    resumed: Option<(u64, JobItem)>,
}

impl JobAccounting {
    pub fn register(&mut self, func_addr: u64, item: JobItem) {
        if let Some((addr, old)) = self.resumed.take() {
            // A resumed singleton never shares a bucket with the map.
            let prior = self.jobs.insert(addr, Jobs::One(old));
            debug_assert!(prior.is_none());
        }
        // Discovery often issues a single job with no other work
        // outstanding. Avoid inserting and removing the same bucket.
        if self.remove_recent(func_addr) || (self.jobs.is_empty() && self.without_jobs.is_empty()) {
            self.resumed = Some((func_addr, item));
            return;
        }
        use std::collections::hash_map::Entry;
        match self.jobs.entry(func_addr) {
            Entry::Occupied(mut entry) => entry.get_mut().insert(item),
            Entry::Vacant(entry) => {
                self.without_jobs.shift_remove(&func_addr);
                entry.insert(Jobs::One(item));
            }
        }
    }

    pub fn deregister(&mut self, func_addr: u64, item: &JobItem) {
        if let Some((addr, old)) = &self.resumed
            && *addr == func_addr
        {
            if old == item {
                self.resumed = None;
                self.note_finish(func_addr);
            }
            return;
        }
        if !self.jobs.is_empty()
            && let std::collections::hash_map::Entry::Occupied(mut entry) =
                self.jobs.entry(func_addr)
        {
            if !entry.get_mut().remove_last(item) {
                return;
            }
            entry.remove();
        } else if self.recent.contains(&func_addr) || self.without_jobs.contains_key(&func_addr) {
            return;
        }
        self.note_finish(func_addr);
    }

    fn finish_transient(&mut self, rec: &JobRec) {
        let a = rec.func_addr;
        if self.resumed.as_ref().is_some_and(|(addr, _)| *addr == a) {
            self.deregister(a, &JobItem::of(rec));
        } else if self.recent.last() != Some(&a) {
            if self.remove_recent(a) {
                self.recent.push(a);
                return;
            }
            if !self.jobs.is_empty()
                && let std::collections::hash_map::Entry::Occupied(mut entry) = self.jobs.entry(a)
            {
                if !entry.get_mut().remove_last(&JobItem::of(rec)) {
                    return;
                }
                entry.remove();
            } else {
                self.without_jobs.shift_remove(&a);
            }
            self.note_finish(a);
        }
    }

    fn remove_recent(&mut self, addr: u64) -> bool {
        if let Some(index) = self.recent.iter().rposition(|&f| f == addr) {
            self.recent.remove(index);
            true
        } else {
            false
        }
    }

    fn note_finish(&mut self, func_addr: u64) {
        if self.recent.len() == 8 {
            let oldest = self.recent.remove(0);
            self.without_jobs.get_or_insert_with(oldest, || ());
        }
        self.recent.push(func_addr);
    }

    fn completions(&self) -> impl Iterator<Item = u64> + '_ {
        self.without_jobs
            .keys()
            .copied()
            .chain(self.recent.iter().copied())
    }

    /// The native scanner consumes the entire group without invoking
    /// Python. Clear the ordered map once instead of removing keys from
    /// it individually and repeatedly compacting the remainder.
    fn drain_finished(&mut self, mut visit: impl FnMut(u64)) {
        for addr in self
            .without_jobs
            .keys()
            .copied()
            .chain(self.recent.drain(..))
        {
            visit(addr);
        }
        self.without_jobs.clear();
    }

    /// `_get_finished_functions`
    pub fn finished(&self) -> Vec<u64> {
        self.completions().collect()
    }

    /// `_cleanup_analysis_jobs`
    pub fn cleanup(&mut self, func_addrs: &[u64]) {
        for f in func_addrs {
            if self.resumed.as_ref().is_some_and(|(addr, _)| addr == f) {
                self.resumed = None;
            }
            self.jobs.remove(f);
            if !self.remove_recent(*f) {
                self.without_jobs.shift_remove(f);
            }
        }
    }

    pub fn has_jobs(&self, func_addr: u64) -> bool {
        self.resumed
            .as_ref()
            .is_some_and(|(addr, _)| *addr == func_addr)
            || self.jobs.contains_key(&func_addr)
    }
}

/// `PendingJobs` of cfg_fast.py: return-site jobs bucketed by callee (`returning_source`), in insertion order.
#[derive(Default)]
pub struct PendingJobs {
    jobs: OrderedMap<Option<u64>, Vec<JobRec>>,
    // A short suffix of distinct callees often unwinds in reverse
    // order. Each has a single return, after all the indexed buckets.
    // An insertion into an older bucket does not affect this suffix.
    newest: Vec<JobRec>,
    // A confirmed call and its pending return test the same membership
    // bit. Keep the None bucket distinct from every possible address.
    returning: ScanAddresses,
    returning_none: bool,
    /// Exclusive upper bound on the last bucket eligible for a returning
    /// pop. Removing buckets or compacting tombstones only moves it left.
    returning_end: usize,
    /// The distinct `_updated_functions` additions since the last clear, in order.
    // No removals until a whole update round ends. Keep the first
    // occurrence of each address in insertion order for Python set
    // ordering, using the same dense membership test as returning.
    updated: Vec<Option<u64>>,
    update_set: ScanAddresses,
    updated_none: bool,
    count: usize,
}

impl PendingJobs {
    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    fn can_append(&self, key: Option<u64>) -> bool {
        key.is_some()
            && self.newest.len() < 8
            && !self.jobs.contains_key(&key)
            && !self.newest.iter().any(|j| j.returning_source() == key)
    }

    pub fn add(&mut self, rec: JobRec) {
        self.count += 1;
        let key = rec.returning_source();
        if let Some(bucket) = self.jobs.get_mut(&key) {
            // Adding a second caller keeps the callee in its original
            // position and cannot change the returning upper bound.
            bucket.push(rec);
        } else if key.is_none() {
            // Keep the priority bucket in the indexed part.
            self.materialize();
            self.append(rec);
        } else if let Some(i) = self.newest.iter().position(|j| j.returning_source() == key) {
            // Promote only up to the repeated key. All later keys are
            // distinct from it and remain eligible for single-job pops.
            self.promote_through(i);
            self.append(rec);
        } else {
            if self.newest.len() == 8 {
                self.promote_through(0);
            }
            self.newest.push(rec);
        }
    }

    fn promote_through(&mut self, index: usize) {
        let mut newest = std::mem::take(&mut self.newest);
        for job in newest.drain(..=index) {
            self.append(job);
        }
        self.newest = newest;
    }

    fn materialize(&mut self) {
        if !self.newest.is_empty() {
            self.promote_through(self.newest.len() - 1);
        }
    }

    fn is_returning(&self, addr: Option<u64>) -> bool {
        match addr {
            Some(addr) => self.returning.contains(&addr),
            None => self.returning_none,
        }
    }

    fn append(&mut self, rec: JobRec) {
        let key = rec.returning_source();
        // A pending site can stay alone until the next cleanup.
        // Don't allocate space for four full jobs for each new callee.
        let bucket = self.jobs.get_or_insert_with(key, || Vec::with_capacity(1));
        bucket.push(rec);
        if bucket.len() == 1 && self.is_returning(key) {
            self.returning_end = self.jobs.slot_count();
        }
    }

    fn pop_from(&mut self, pos: usize) -> JobRec {
        let (key, bucket) = self.jobs.at_mut(pos).expect("live pending bucket");
        let j = bucket.pop().unwrap();
        if bucket.is_empty() {
            self.jobs.shift_remove(&key);
        }
        self.count -= 1;
        j
    }

    /// `PendingJobs.pop_job`
    pub fn pop(&mut self, returning: bool) -> Option<JobRec> {
        if self.count == 0 {
            return None;
        }
        // Keep the position found by the priority checks. No removal
        // or insertion can intervene before pop_from uses the slot.
        if !returning && let Some(pos) = self.jobs.lookup(&None) {
            return Some(self.pop_from(pos));
        }
        if !self.newest.is_empty()
            && let Some(i) = self
                .newest
                .iter()
                .rposition(|j| !returning || self.is_returning(j.returning_source()))
        {
            self.count -= 1;
            return Some(self.newest.remove(i));
        }
        if !returning {
            return Some(self.pop_from(self.jobs.slot_count().checked_sub(1)?));
        }
        self.returning_end = self.returning_end.min(self.jobs.slot_count());
        while self.returning_end > 0 {
            let pos = self.returning_end - 1;
            if let Some(key) = self.jobs.key_at(pos)
                && self.is_returning(key)
            {
                return Some(self.pop_from(pos));
            }
            self.returning_end = pos;
        }
        None
    }

    pub fn add_returning_function(&mut self, func_addr: Option<u64>) {
        let fresh = match func_addr {
            Some(addr) => self.returning.insert(addr),
            None => !std::mem::replace(&mut self.returning_none, true),
        };
        if fresh && let Some(pos) = self.jobs.lookup(&func_addr) {
            self.returning_end = self.returning_end.max(pos + 1);
        }
        self.note_update(func_addr);
    }

    pub fn add_nonreturning_function(&mut self, func_addr: Option<u64>) {
        self.note_update(func_addr);
    }

    fn note_update(&mut self, addr: Option<u64>) {
        let first = match addr {
            Some(a) => self.update_set.insert(a),
            None => !std::mem::replace(&mut self.updated_none, true),
        };
        if first {
            self.updated.push(addr);
        }
    }

    pub fn clear_updated_functions(&mut self) {
        for addr in self.updated.drain(..).flatten() {
            self.update_set.remove(&addr);
        }
        self.updated_none = false;
    }

    /// `_updated_functions` in the order a Python set iterates it.
    pub fn updated_functions(&self) -> Vec<Option<u64>> {
        let keys = &self.updated;
        if keys.len() <= 1 {
            return keys.clone();
        }
        let hashes: Vec<i64> = keys.iter().map(|&k| py_hash_opt(k)).collect();
        cpython_set_order(&hashes)
            .into_iter()
            .map(|i| keys[i])
            .collect()
    }

    /// `PendingJobs.cleanup`: drops the jobs returning from functions now known not to return. `returning_of(addr)`
    /// gives `Some(func.returning)`, or None when the function does not exist (`warn` is then called per job).
    /// Removed jobs are handed to `removed` in the order they are deregistered.
    pub fn cleanup(
        &mut self,
        mut returning_of: impl FnMut(u64) -> PyResult<Option<Option<bool>>>,
        mut warn: impl FnMut(u64) -> PyResult<()>,
        mut removed: impl FnMut(&JobRec),
    ) -> PyResult<()> {
        self.materialize();
        let mut to_remove: Vec<(Option<u64>, Vec<usize>)> = Vec::new();
        for func_addr in self.updated_functions() {
            let Some(bucket) = self.jobs.get(&func_addr) else {
                continue;
            };
            for (i, pe) in bucket.iter().enumerate() {
                let Some(src) = pe.returning_source() else {
                    continue;
                };
                match returning_of(src)? {
                    None => warn(src)?,
                    Some(Some(false)) => {
                        match to_remove.iter_mut().find(|(k, _)| *k == Some(src)) {
                            Some((_, v)) => v.push(i),
                            None => to_remove.push((Some(src), vec![i])),
                        }
                    }
                    Some(_) => {}
                }
            }
        }
        for (key, indices) in to_remove {
            let bucket = self.jobs.get_mut(&key).unwrap();
            for &i in indices.iter().rev() {
                removed(&bucket[i]);
                bucket.remove(i);
                self.count -= 1;
            }
            if bucket.is_empty() {
                self.jobs.shift_remove(&key);
            }
        }
        self.clear_updated_functions();
        Ok(())
    }

    pub fn iter(&self) -> impl Iterator<Item = &JobRec> {
        self.jobs
            .iter()
            .flat_map(|(_, v)| v.iter())
            .chain(self.newest.iter())
    }

    fn records_mut(&mut self) -> impl Iterator<Item = &mut JobRec> {
        self.materialize();
        self.jobs.values_mut().flat_map(|v| v.iter_mut())
    }
}

/// `CFGFast._function_returns`: per callee, the distinct FunctionReturns in insertion order.
#[derive(Default)]
pub struct FunctionReturns {
    map: FxHashMap<Option<u64>, ReturnSites>,
}

// All sites in a bucket share the same callee. The common case
// only needs a short ordered list, often just the inline site.
type ReturnSite = (u64, u64, Option<u64>);
enum ReturnSites {
    One(ReturnSite),
    Few(Vec<ReturnSite>),
    Many(Box<IndexSet<ReturnSite, rustc_hash::FxBuildHasher>>),
}

impl ReturnSites {
    fn insert(&mut self, site: ReturnSite) {
        match self {
            Self::One(first) if *first == site => {}
            Self::One(first) => *self = Self::Few(vec![*first, site]),
            Self::Few(sites) if sites.len() < 16 => {
                if !sites.contains(&site) {
                    sites.push(site);
                }
            }
            Self::Few(sites) => {
                let indexed = sites.iter().copied().chain([site]).collect();
                *self = Self::Many(Box::new(indexed));
            }
            Self::Many(sites) => {
                sites.insert(site);
            }
        }
    }
}

impl FunctionReturns {
    pub fn add(&mut self, (callee, caller, src, dst): FunctionReturn) {
        let site = (caller, src, dst);
        self.map
            .entry(callee)
            .and_modify(|sites| sites.insert(site))
            .or_insert(ReturnSites::One(site));
    }

    pub fn contains(&self, callee: Option<u64>) -> bool {
        self.map.contains_key(&callee)
    }

    /// Remove the callee's sites and visit them in CPython set order.
    pub fn take(&mut self, callee: Option<u64>) -> Option<Vec<FunctionReturn>> {
        let sites = self.map.remove(&callee)?;
        let restore = |(caller, src, dst)| (callee, caller, src, dst);
        let sites: Vec<_> = match sites {
            ReturnSites::One(site) => return Some(vec![restore(site)]),
            ReturnSites::Few(sites) => sites,
            ReturnSites::Many(sites) => sites.into_iter().collect(),
        };
        let hashes: Vec<_> = sites
            .iter()
            .map(|&s| function_return_hash(&restore(s)))
            .collect();
        Some(
            cpython_set_order(&hashes)
                .into_iter()
                .map(|i| restore(sites[i]))
                .collect(),
        )
    }
}

// ---------------------------------------------------------------------------------------------------------------
// ScanState
// ---------------------------------------------------------------------------------------------------------------

/// Python objects the scan state reaches into: the CFG graph and the scan-time function store.
struct Ctx {
    graph: Py<CfgGraph>,
    store: Py<RecoveryFunctions>,
    /// The RecoveryFunctionManager over `store`; edges take the Rust path only while it is `kb.functions`.
    manager: Py<PyAny>,
    kb: Py<PyAny>,
    kb_class: Option<Py<PyAny>>,
    sim_procedures: Py<PyDict>,
    /// `(SimMemoryError, SimEngineError)`: what `_function_add_transition_edge`/`_function_add_call_edge` swallow.
    errors: Py<PyTuple>,
}

impl Ctx {
    /// Read the current binding on every completion wave. The standard
    /// KnowledgeBase resolves functions through __getattr__ and its plugin
    /// table. Missing entries must still invoke get_plugin for lazy creation.
    fn manager_is_current(&self, py: Python<'_>) -> PyResult<bool> {
        let kb = self.kb.bind(py);
        let key = intern!(py, "functions");
        if self
            .kb_class
            .as_ref()
            .is_some_and(|ty| kb.get_type().is(ty.bind(py)))
            && let Ok(plugins) = kb.getattr(intern!(py, "_plugins"))
            && let Ok(plugins) = plugins.cast_exact::<PyDict>()
            && let Some(manager) = plugins.get_item(key)?
        {
            return Ok(manager.is(self.manager.bind(py)));
        }
        Ok(kb.getattr(key)?.is(self.manager.bind(py)))
    }
}

/// Scan membership sets use one bit per byte in a dense code region.
/// Sparse regions and hooks still use full u64 keys.
#[derive(Clone, Default)]
pub(crate) struct ScanAddresses {
    pub(crate) covered: crate::cfg::graph::TracePrefix,
    base: u64,
    bits: FixedBitSet,
    population: usize,
    sparse: FxHashSet<u64>,
}

impl ScanAddresses {
    pub(crate) fn dense(&self) -> (u64, &FixedBitSet) {
        (self.base, &self.bits)
    }

    pub(crate) fn from_sparse(addrs: impl Iterator<Item = u64>) -> Self {
        Self {
            sparse: addrs.collect(),
            ..Self::default()
        }
    }

    pub(crate) fn enable_dense(&mut self, start: u64, end: u64) {
        if !self.bits.is_empty() {
            return;
        }
        self.base = start;
        self.bits = FixedBitSet::with_capacity((end - start) as usize);
        for addr in std::mem::take(&mut self.sparse) {
            self.insert(addr);
        }
    }

    fn offset(&self, addr: u64) -> Option<usize> {
        let offset = addr.wrapping_sub(self.base);
        (offset < self.bits.len() as u64).then_some(offset as usize)
    }

    fn len(&self) -> usize {
        self.population + self.sparse.len()
    }

    pub(crate) fn insert(&mut self, addr: u64) -> bool {
        if let Some(i) = self.offset(addr) {
            let new = !self.bits.put(i);
            self.population += usize::from(new);
            new
        } else {
            self.sparse.insert(addr)
        }
    }

    pub(crate) fn contains(&self, addr: &u64) -> bool {
        match self.offset(*addr) {
            Some(i) => self.bits.contains(i),
            None => self.sparse.contains(addr),
        }
    }

    pub(crate) fn remove(&mut self, addr: &u64) {
        {
            self.covered = Default::default();
        }
        if let Some(i) = self.offset(*addr) {
            self.population -= usize::from(self.bits.contains(i));
            self.bits.set(i, false);
        } else {
            self.sparse.remove(addr);
        }
    }

    fn iter(&self) -> impl Iterator<Item = u64> + '_ {
        self.bits
            .ones()
            .map(|i| self.base + i as u64)
            .chain(self.sparse.iter().copied())
    }
}

#[pyclass(module = "angr.rustylib.cfg.jobs")]
pub struct ScanState {
    pub queue: VecDeque<JobRec>,
    /// `ForwardAnalysis._job_map` keys.
    queued_addrs: ScanAddresses,
    pub pending: PendingJobs,
    pub accounting: JobAccounting,
    pub(crate) traced: ScanAddresses,
    /// `_completed_functions`
    pub(crate) completed: ScanAddresses,
    pub function_returns: FunctionReturns,
    /// Registered non-CFGJob objects, kept alive so their ids stay unique.
    tokens: FxHashMap<usize, Py<PyAny>>,
    orphans: Vec<Py<PyAny>>,
    orphan_index: FxHashMap<usize, u32>,
    /// `resolver(node_id) -> CFGNode`
    resolver: Option<Py<PyAny>>,
    ctx: Option<Ctx>,
}

/// Scanner-local front of the FIFO. A single successor or pending
/// return following an empty queue can be consumed without publishing
/// it to the deque and address index. The scanner holds an exclusive
/// borrow until restore, including when a plan falls back or fails.
/// A fork always stages all successors in the real queue.
pub(crate) struct ReadyDrain {
    // The front job may require source checks even when we can
    // defer registration of jobs appended behind it.
    pub(crate) registered: usize,
    distinct_sources: bool,
    next: Option<JobRec>,
    // These positions are valid only while the scanner holds both
    // stores. Never attach them to jobs crossing a queue handoff.
    next_owner: Option<usize>,
    newest_caller: Option<(u64, usize)>,
    // Caller row when both the call and its confirmed continuation
    // will run next. Reuse the call record after committing the edge.
    paired: Option<usize>,
    // A suffix of newest has distinct keys and confirmed return sites.
    // It will be popped before the next completion check, or registered
    // in order before handing the stores back to the general scanner.
    deferred_returns: usize,
}

impl ReadyDrain {
    pub(crate) fn new(st: &ScanState) -> Self {
        // The first job leaves before any successor is emitted. The
        // rest cannot alias a native successor if their source is absent
        // or already traced. Only a previously untraced block can emit
        // jobs here, and the source address is part of job equality.
        // Bound the work on repeated handoffs of a long queue.
        let distinct_sources = st.queue.len() <= 64
            && st
                .queue
                .iter()
                .skip(1)
                .all(|job| job.src().is_none_or(|src| st.traced.contains(&src.addr)));
        Self {
            registered: st.queue.len(),
            distinct_sources,
            next: None,
            next_owner: None,
            newest_caller: None,
            paired: None,
            deferred_returns: 0,
        }
    }
    pub(crate) fn defers_successors(&self) -> bool {
        self.registered == 0 || self.distinct_sources
    }
    pub(crate) fn front<'a>(&'a self, st: &'a ScanState) -> Option<&'a JobRec> {
        self.next.as_ref().or_else(|| st.queue.front())
    }
    /// A distinct last bucket wins both kinds of pop, except that an
    /// unfiltered pop gives priority to the None bucket. A previously
    /// buffered last job wins even if it has this key. An earlier
    /// matching bucket would leave later buckets ahead of this one.
    pub(crate) fn can_pair(st: &ScanState, target: u64, max_jobs: u64) -> bool {
        st.queue.is_empty()
            && st.traced.contains(&target)
            && !st.pending.jobs.contains_key(&Some(target))
            && !st
                .pending
                .newest
                .iter()
                .rev()
                .skip(1)
                .any(|j| j.returning_source() == Some(target))
            && ((st.pending.len() as u64) + 1 < max_jobs || !st.pending.jobs.contains_key(&None))
    }

    pub(crate) fn pair(
        &mut self,
        st: &mut ScanState,
        job: JobRec,
        callee: Option<usize>,
        caller: usize,
    ) {
        debug_assert!(
            self.next.is_none()
                && self.paired.is_none()
                && self.registered == 0
                && st.queue.is_empty()
        );
        st.pending.add_returning_function(Some(job.addr));
        self.next = Some(job);
        self.next_owner = callee;
        self.paired = Some(caller);
    }

    fn as_continuation(job: &mut JobRec) {
        let DeferredEdges::Call {
            owner,
            return_site,
            caller_row,
        } = job.func_edges
        else {
            unreachable!()
        };
        let target = job.addr;
        job.addr = return_site;
        job.func_addr = owner;
        job.jumpkind = JK_FAKERET;
        job.func_edges = DeferredEdges::FakeRet {
            caller_row,
            callee: target,
            confirmed: true,
        };
    }

    /// The return job is already visible in the correct pending bucket.
    /// Defer only its insert into the caller's outstanding job set. Its
    /// source is newly traced and the callee has no older pending site.
    pub(crate) fn defer_return(&mut self, st: &mut ScanState, call: &JobRec) -> bool {
        let p = &mut st.pending;
        if !self.defers_successors() || !p.can_append(Some(call.addr)) {
            return false;
        }
        p.count += 1;
        p.newest.push(call.return_job(true));
        p.add_returning_function(Some(call.addr));
        self.deferred_returns += 1;
        true
    }

    /// A second call can move a short bucket to the indexed table, or
    /// put an unconfirmed job behind this suffix. Publish before either.
    pub(crate) fn publish_returns(&mut self, st: &mut ScanState) {
        if self.deferred_returns != 0 {
            let pending = &st.pending.newest;
            for job in &pending[pending.len() - self.deferred_returns..] {
                st.accounting.register(job.func_addr, JobItem::of(job));
            }
            self.deferred_returns = 0;
        }
    }

    pub(crate) fn resume_confirmed(&mut self, st: &mut ScanState) -> bool {
        if self.deferred_returns == 0 {
            return false;
        }
        let job = st.pending.newest.pop().unwrap();
        debug_assert!(st.pending.is_returning(job.returning_source()));
        self.deferred_returns -= 1;
        st.pending.count -= 1;
        self.resume(job);
        self.registered = 0;
        true
    }

    /// Reuse a checked callee only when it runs immediately. A queued
    /// call may see an intervening job create its callee. A return job
    /// can keep its caller's row (an existing row cannot move here) while
    /// its callee is still the newest single-job pending bucket.
    pub(crate) fn call(
        &mut self,
        st: &mut ScanState,
        job: JobRec,
        unhooked: Option<usize>,
        caller_if_return: Option<usize>,
    ) {
        if let Some(caller) = caller_if_return {
            self.newest_caller = st
                .pending
                .newest
                .last()
                .filter(|j| j.returning_source() == Some(job.addr))
                .map(|_| (job.addr, caller));
        }
        if st.queue.is_empty() {
            self.next_owner = unhooked;
        }
        self.single(st, job);
    }

    pub(crate) fn checked_owner(&self) -> Option<usize> {
        self.next_owner
    }

    pub(crate) fn resume(&mut self, job: JobRec) {
        debug_assert!(self.next.is_none() && self.registered == 0);
        // A pop from an older bucket leaves newest untouched. Only
        // a pop of our own newest job can use its source and caller.
        if let Some((target, row)) = self.newest_caller
            && job.returning_source() == Some(target)
        {
            self.next_owner = Some(row);
            self.newest_caller = None;
        }
        // Fake returns were registered when their calls were scanned.
        self.registered = 1;
        self.next = Some(job);
    }
    pub(crate) fn single(&mut self, st: &mut ScanState, job: JobRec) {
        debug_assert!(self.next.is_none());
        if st.queue.is_empty() {
            debug_assert_eq!(self.registered, 0);
            self.next = Some(job);
        } else {
            if !self.defers_successors() {
                st.register_job(job.func_addr, &job);
            }
            st.push_job(job);
        }
    }
    #[inline]
    pub(crate) fn finish(&mut self, st: &mut ScanState) -> bool {
        if let Some(rec) = &self.next {
            self.next_owner = None;
            debug_assert!(st.queue.is_empty());
            if self.registered != 0 {
                st.deregister_job(rec.func_addr, rec);
            } else {
                st.accounting.finish_transient(rec);
            }
            if let Some(row) = self.paired.take() {
                Self::as_continuation(self.next.as_mut().unwrap());
                self.next_owner = Some(row);
                return true;
            }
            self.next = None;
        } else if self.registered != 0 {
            st.finish_front();
        } else {
            st.finish_transient();
        }
        self.registered = self.registered.saturating_sub(1);
        false
    }
    pub(crate) fn restore(mut self, st: &mut ScanState, interrupted: Option<u64>) {
        self.publish_returns(st);
        if let Some(job) = self.next.take() {
            debug_assert!(st.queue.is_empty());
            // A callback, changed owner, pager error or failed source
            // check can interrupt before the call completes. Publish
            // both jobs in the same order as ordinary call creation.
            if self.paired.is_some() {
                let mut fr = job.clone();
                Self::as_continuation(&mut fr);
                st.register_job(fr.func_addr, &fr);
                st.pending.add(fr);
            }
            st.push_job(job);
        }
        if self.registered < st.queue.len() {
            // Only an untraced address can still have a deferred insert:
            // its first completed visit removes it from the job map, even
            // if duplicates remain queued. All later inserts of a traced
            // address update the index immediately. Include errors between
            // popping the job and setting its traced bit in that rule.
            for rec in st.queue.range(self.registered..) {
                if Some(rec.addr) != interrupted && !st.traced.contains(&rec.addr) {
                    st.queued_addrs.insert(rec.addr);
                }
            }
            st.register_remaining(self.registered);
        }
    }
}

impl ScanState {
    pub(crate) fn enable_dense(&mut self, start: u64, end: u64) {
        self.traced.enable_dense(start, end);
        self.queued_addrs.enable_dense(start, end);
        self.pending.returning.enable_dense(start, end);
        self.pending.update_set.enable_dense(start, end);
        self.completed.enable_dense(start, end);
    }

    /// The scanner already has the recovery manager. Each pending bucket
    /// has one returning source, so clean up once per changed callee. Keep
    /// the Python path for the missing-function warning.
    pub(crate) fn clean_pending(&mut self, store: &RecoveryFunctions) -> bool {
        if self.pending.is_empty() || self.pending.updated.is_empty() {
            return true;
        }
        // Only a changed callee with waiting jobs can affect cleanup.
        // Probe the smaller side of that intersection. Deleting a single
        // bucket does not require simulating CPython's set traversal.
        let pending = &self.pending;
        let latest = || pending.newest.iter().filter_map(JobRec::returning_source);
        let mut one = None;
        let mut multiple = false;
        let mut check = |callee| {
            if !store.contains(callee) {
                return false;
            }
            if store.is_nonreturning(callee) && one.replace(callee).is_some() {
                multiple = true;
            }
            true
        };
        if pending.updated.len() <= pending.jobs.len() + pending.newest.len() {
            for addr in pending.updated.iter().copied().flatten() {
                if (latest().any(|a| a == addr) || pending.jobs.contains_key(&Some(addr)))
                    && !check(addr)
                {
                    return false;
                }
            }
        } else {
            for addr in pending.jobs.keys().copied().flatten().chain(latest()) {
                if pending.update_set.contains(&addr) && !check(addr) {
                    return false;
                }
            }
        }
        if multiple {
            // Different callers may become complete in this order.
            for callee in self.pending.updated_functions().into_iter().flatten() {
                if store.is_nonreturning(callee) {
                    self.remove_pending_callee(callee);
                }
            }
        } else if let Some(callee) = one {
            self.remove_pending_callee(callee);
        }
        self.pending.clear_updated_functions();
        true
    }

    fn remove_pending_callee(&mut self, callee: u64) {
        if let Some(i) = self
            .pending
            .newest
            .iter()
            .position(|j| j.returning_source() == Some(callee))
        {
            let job = self.pending.newest.remove(i);
            self.pending.count -= 1;
            self.accounting
                .deregister(job.func_addr, &JobItem::of(&job));
        } else if let Some(bucket) = self.pending.jobs.shift_remove(&Some(callee)) {
            self.pending.count -= bucket.len();
            for rec in bucket.iter().rev() {
                self.accounting.deregister(rec.func_addr, &JobItem::of(rec));
            }
        }
    }

    /// The native queue reuses the same list between completion
    /// rounds. Callback candidates are rare and usually stay empty.
    pub(crate) fn drain_completed(
        &mut self,
        py: Python<'_>,
        snapshot: &Bound<'_, LoaderSnapshot>,
        filter: u8,
        newly_completed: &mut Vec<u64>,
    ) -> PyResult<Option<Vec<u64>>> {
        newly_completed.clear();
        let ScanState {
            accounting,
            completed,
            ctx,
            ..
        } = self;
        let Some(ctx) = ctx.as_ref() else {
            return Ok(None);
        };
        if !ctx.manager_is_current(py)? {
            return Ok(None);
        }
        let store = ctx.store.bind(py).shared()?;
        let snap: &Snapshot = &snapshot.get().inner;
        let mut candidates = Vec::new();
        accounting.drain_finished(|f| {
            if completed.insert(f) {
                newly_completed.push(f);
                if let Some(rec) = store.lookup(f)
                    && let crate::recovery_functions::ScanGraph::Shared(graph) = &rec.graph
                    && let Ok(mut graph) = graph.bind(py).try_borrow_mut()
                {
                    graph.shrink();
                }
                if completed_candidate(py, &store, Some(ctx.graph.bind(py).get()), snap, f, filter)
                {
                    candidates.push(f);
                }
            }
        });
        Ok(Some(candidates))
    }

    /// A sweep can run several consecutive jobs under one graph
    /// borrow. Check the live manager before starting such a run.
    pub(crate) fn sweep_manager(&self, manager: &Bound<'_, PyAny>) -> bool {
        let py = manager.py();
        self.ctx.as_ref().is_some_and(|ctx| {
            ctx.manager.bind(py).is(manager) && ctx.manager_is_current(py).unwrap_or(false)
        })
    }

    /// A transition can also finish a previously visited destination.
    /// Validate the whole group before publishing any completions. If
    /// one needs a notification, the regular path sees the original list
    /// in discovery order.
    pub(crate) fn silent_completions(
        &self,
        py: Python<'_>,
        store: &RecoveryFunctions,
        snap: &Snapshot,
        limit: usize,
    ) -> Option<smallvec::SmallVec<[u64; 8]>> {
        let mut fresh = smallvec::SmallVec::new();
        for addr in self.accounting.completions() {
            if !self.completed.contains(&addr) {
                if fresh.len() == limit || completed_candidate(py, store, None, snap, addr, 1) {
                    return None;
                }
                fresh.push(addr);
            }
        }
        Some(fresh)
    }

    pub(crate) fn cleanup_finished(&mut self) {
        self.accounting.drain_finished(|_| {});
    }

    /// Binds a Python-side source node: a node of the scan graph becomes its id, anything else an orphan.
    fn bind_node(
        &mut self,
        py: Python<'_>,
        obj: &Bound<'_, PyAny>,
        simproc: bool,
    ) -> PyResult<NodeRef> {
        let store = obj.getattr(intern!(py, "_store"))?;
        let in_graph = match &self.ctx {
            Some(ctx) => store.is(ctx.graph.bind(py)),
            None => !store.is_none(),
        };
        if in_graph {
            return Ok(NodeRef::Id(
                obj.getattr(intern!(py, "_id"))?.extract()?,
                simproc,
            ));
        }
        Ok(NodeRef::Orphan(self.orphan_of(obj), simproc))
    }

    fn orphan_of(&mut self, obj: &Bound<'_, PyAny>) -> u32 {
        let ptr = obj.as_ptr() as usize;
        if let Some(&k) = self.orphan_index.get(&ptr) {
            return k;
        }
        let k = self.orphans.len() as u32;
        self.orphans.push(obj.clone().unbind());
        self.orphan_index.insert(ptr, k);
        k
    }

    fn bind_src(
        &mut self,
        py: Python<'_>,
        src: Option<SrcNode>,
        obj: Option<&Py<PyAny>>,
    ) -> PyResult<Option<SrcNode>> {
        let Some(mut s) = src else { return Ok(None) };
        if matches!(s.node, NodeRef::Unbound(_)) {
            let obj =
                obj.ok_or_else(|| PyTypeError::new_err("unbound source node without an object"))?;
            s.node = self.bind_node(py, obj.bind(py), s.node.simproc())?;
        }
        Ok(Some(s))
    }

    /// The bound source node of a `CFGNode` object, as a `CFGJob(src_node=node)` has it once queued.
    pub(crate) fn src_node(
        &mut self,
        py: Python<'_>,
        node: &Bound<'_, PyAny>,
    ) -> PyResult<SrcNode> {
        let mut s = src_of(py, node)?;
        s.node = self.bind_node(py, node, s.node.simproc())?;
        Ok(s)
    }

    /// `_deregister_analysis_job(func_addr, obj)` for an object that is not a CFGJob (an `IndirectJump`).
    pub(crate) fn deregister_object(
        &mut self,
        func_addr: u64,
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let item = self.item_of(obj)?;
        self.accounting.deregister(func_addr, &item);
        Ok(())
    }

    /// The record of a Python CFGJob, with its nodes bound.
    pub(crate) fn ingest(&mut self, py: Python<'_>, job: &Bound<'_, PyAny>) -> PyResult<JobRec> {
        let job = job.cast::<PyCFGJob>()?.borrow();
        let mut rec = job.rec.clone();
        rec.set_src(self.bind_src(py, rec.src(), job.src_obj.as_ref())?);
        rec.func_edges = match &job.edges {
            None => DeferredEdges::None,
            Some(JobEdges::Rec(v)) => {
                DeferredEdges::Explicit(v.iter().map(|(e, _)| e.clone()).collect())
            }
            Some(JobEdges::Py(v)) => {
                let mut out = Vec::with_capacity(v.len());
                for e in v {
                    let (mut edge, obj) = edge_of(e.bind(py))?;
                    if let Some(s) = edge.src_mut()
                        && matches!(s.node, NodeRef::Unbound(_))
                    {
                        let obj = obj.ok_or_else(|| {
                            PyTypeError::new_err("unbound source node without an object")
                        })?;
                        s.node = self.bind_node(py, obj.bind(py), s.node.simproc())?;
                    }
                    out.push(edge);
                }
                DeferredEdges::Explicit(out.into_boxed_slice())
            }
        };
        Ok(rec)
    }

    fn item_of(&mut self, job: &Bound<'_, PyAny>) -> PyResult<JobItem> {
        if let Ok(j) = job.cast::<PyCFGJob>() {
            return Ok(JobItem::of(&j.borrow().rec));
        }
        let token = job.as_ptr() as usize;
        self.tokens
            .entry(token)
            .or_insert_with(|| job.clone().unbind());
        Ok(JobItem::Token(token))
    }

    pub(crate) fn resolve(&self, py: Python<'_>, node: NodeRef) -> PyResult<Py<PyAny>> {
        match node {
            NodeRef::Orphan(k, _) => Ok(self.orphans[k as usize].clone_ref(py)),
            NodeRef::Id(id, _) => match &self.resolver {
                Some(r) => Ok(r.call1(py, (id,))?),
                None => Err(PyTypeError::new_err("the scan state has no node resolver")),
            },
            NodeRef::Unbound(_) => Err(PyTypeError::new_err("cannot resolve an unbound node")),
        }
    }

    fn refs(&self, py: Python<'_>) -> Refs {
        Refs {
            resolver: self.resolver.as_ref().map(|r| r.clone_ref(py)),
            ctx: self.ctx.as_ref().map(|c| CtxRefs {
                graph: c.graph.clone_ref(py),
                store: c.store.clone_ref(py),
                manager: c.manager.clone_ref(py),
                kb: c.kb.clone_ref(py),
                sim_procedures: c.sim_procedures.clone_ref(py),
                errors: c.errors.clone_ref(py),
            }),
        }
    }

    /// A Python view of a record. Its nodes are resolved now, so a node removed while the job is processed stays
    /// the object it was (as when jobs held CFGNode objects).
    pub fn emit(slf: &Bound<'_, Self>, mut rec: JobRec) -> PyResult<Py<PyCFGJob>> {
        let py = slf.py();
        let this = slf.borrow();
        let src_obj = match rec.src() {
            Some(s) => Some(this.resolve(py, s.node)?),
            None => None,
        };
        let job_node = rec.src().map(|s| s.node);
        let pending = match std::mem::take(&mut rec.func_edges) {
            DeferredEdges::Explicit(edges) => edges.into_vec(),
            plan => {
                rec.func_edges = plan;
                let edges = rec.with_edges(<[FuncEdge]>::to_vec);
                // The Python job can replace its edges independently.
                if let DeferredEdges::FakeRet { callee, .. } = rec.func_edges {
                    rec.site.edit().returning_source = Some(callee);
                }
                rec.func_edges = DeferredEdges::None;
                edges
            }
        };
        let mut edges = Vec::with_capacity(pending.len());
        for e in pending {
            let obj = match e.src() {
                None => None,
                Some(s) if job_node.is_some_and(|loc| loc.same_location(s.node)) => {
                    src_obj.as_ref().map(|o| o.clone_ref(py))
                }
                Some(s) => Some(this.resolve(py, s.node)?),
            };
            edges.push((e, obj));
        }
        drop(this);
        Py::new(
            py,
            PyCFGJob {
                rec,
                src_obj,
                edges: if edges.is_empty() {
                    None
                } else {
                    Some(JobEdges::Rec(edges))
                },
            },
        )
    }

    /// Consume a committed scanner job in place. The hot loop has
    /// already applied the edge and only needs the accounting key.
    pub(crate) fn finish_front(&mut self) {
        let rec = self.queue.front().expect("committed job");
        self.queued_addrs.remove(&rec.addr);
        self.accounting.deregister(rec.func_addr, &JobItem::of(rec));
        self.queue.pop_front();
    }

    /// Finish a native job that was emitted during this exclusive drain.
    /// Its insert/remove cancel out. If it would empty the set, move the
    /// completion to the end. A later insert may cancel it again.
    pub(crate) fn finish_transient(&mut self) {
        let rec = self.queue.front().expect("transient job");
        if self.queued_addrs.len() != 0 {
            self.queued_addrs.remove(&rec.addr);
        }
        self.accounting.finish_transient(rec);
        self.queue.pop_front();
    }

    pub(crate) fn register_remaining(&mut self, start: usize) {
        for job in self.queue.range(start..) {
            self.accounting.register(job.func_addr, JobItem::of(job));
        }
    }

    pub(crate) fn index_suffix(&mut self, start: usize) {
        for job in self.queue.range(start..) {
            self.queued_addrs.insert(job.addr);
        }
    }

    /// Under the scanner's exclusive borrow, a suffix of the queue
    /// can serve as the staging buffer. Publish only after all fallible
    /// destination lookups succeeded. As usual, all jobs are registered
    /// before any become visible in the address index.
    pub(crate) fn publish_suffix(&mut self, start: usize) {
        self.register_remaining(start);
        self.index_suffix(start);
    }

    /// ForwardAnalysis registers every successor before publishing the
    /// first job. Retain the staging buffer across calls.
    pub(crate) fn push_successors(&mut self, entries: &mut Vec<JobRec>) {
        for job in entries.iter() {
            self.register_job(job.func_addr, job);
        }
        for job in entries.drain(..) {
            self.push_job(job);
        }
    }

    /// Pushes a job record onto the queue (`ForwardAnalysis._insert_job`).
    pub fn push_job(&mut self, rec: JobRec) {
        self.queued_addrs.insert(rec.addr);
        self.queue.push_back(rec);
    }

    /// Pops the front job; `key_addr` is the address of the job the caller peeked (`_job_map` is popped by it).
    pub fn pop_front(&mut self, key_addr: u64) -> Option<JobRec> {
        self.queued_addrs.remove(&key_addr);
        self.queue.pop_front()
    }

    pub fn register_job(&mut self, func_addr: u64, rec: &JobRec) {
        self.accounting.register(func_addr, JobItem::of(rec));
    }

    pub fn deregister_job(&mut self, func_addr: u64, rec: &JobRec) {
        self.accounting.deregister(func_addr, &JobItem::of(rec));
    }

    /// `ForwardAnalysis._remove_job` with a predicate over records.
    pub fn remove_jobs(&mut self, mut pred: impl FnMut(&JobRec) -> bool) -> usize {
        let before = self.queue.len();
        let mut removed_addrs = Vec::new();
        self.queue.retain(|j| {
            if pred(j) {
                removed_addrs.push(j.addr);
                false
            } else {
                true
            }
        });
        for a in removed_addrs {
            self.queued_addrs.remove(&a);
        }
        before - self.queue.len()
    }

    /// Re-points every record that references node `id` at the node object, which is about to be removed.
    pub fn orphan_node(&mut self, id: u64, node: &Bound<'_, PyAny>) {
        let refers_to_id = |r: &NodeRef| matches!(r, NodeRef::Id(i, _) if *i == id);
        let referenced = self
            .queue
            .iter_mut()
            .chain(self.pending.records_mut())
            .any(|j| j.node_refs_mut(id).any(|r| refers_to_id(r)));
        if !referenced {
            return;
        }
        let k = self.orphan_of(node);
        for j in self.queue.iter_mut().chain(self.pending.records_mut()) {
            for r in j.node_refs_mut(id) {
                if refers_to_id(r) {
                    *r = NodeRef::Orphan(k, r.simproc());
                }
            }
        }
    }
}

/// Cloned references out of a ScanState, so no borrow is held while Python runs.
pub(crate) struct Refs {
    resolver: Option<Py<PyAny>>,
    ctx: Option<CtxRefs>,
}

struct CtxRefs {
    graph: Py<CfgGraph>,
    store: Py<RecoveryFunctions>,
    manager: Py<PyAny>,
    kb: Py<PyAny>,
    sim_procedures: Py<PyDict>,
    errors: Py<PyTuple>,
}

impl CtxRefs {
    fn functions_are_ours(&self, py: Python<'_>) -> PyResult<bool> {
        Ok(self
            .kb
            .bind(py)
            .getattr(intern!(py, "functions"))?
            .is(self.manager.bind(py)))
    }
}

#[pymethods]
impl ScanState {
    #[new]
    #[pyo3(signature = (resolver=None))]
    fn py_new(resolver: Option<Py<PyAny>>) -> Self {
        ScanState {
            queue: VecDeque::new(),
            queued_addrs: ScanAddresses::default(),
            pending: PendingJobs::default(),
            accounting: JobAccounting::default(),
            traced: ScanAddresses::default(),
            completed: ScanAddresses::default(),
            function_returns: FunctionReturns::default(),
            tokens: FxHashMap::default(),
            orphans: Vec::new(),
            orphan_index: FxHashMap::default(),
            resolver,
            ctx: None,
        }
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for t in self.tokens.values() {
            visit.call(t)?;
        }
        for o in &self.orphans {
            visit.call(o)?;
        }
        if let Some(r) = &self.resolver {
            visit.call(r)?;
        }
        if let Some(c) = &self.ctx {
            visit.call(&c.graph)?;
            visit.call(&c.store)?;
            visit.call(&c.manager)?;
            visit.call(&c.kb)?;
            if let Some(ty) = &c.kb_class {
                visit.call(ty)?;
            }
            visit.call(&c.sim_procedures)?;
            visit.call(&c.errors)?;
        }
        Ok(())
    }

    fn __clear__(&mut self) {
        self.tokens.clear();
        self.orphans.clear();
        self.orphan_index.clear();
        self.resolver = None;
        self.ctx = None;
    }

    /// Lets edges be applied in Rust: `graph` is the scan's CfgGraph, `manager` the RecoveryFunctionManager over
    /// `store`, `sim_procedures` the project's hook dict.
    fn bind(
        &mut self,
        graph: Py<CfgGraph>,
        store: Py<RecoveryFunctions>,
        manager: Py<PyAny>,
        kb: &Bound<'_, PyAny>,
        sim_procedures: Py<PyDict>,
        errors: Py<PyTuple>,
    ) {
        let py = kb.py();
        let kb_class = py
            .import(intern!(py, "angr.knowledge_base"))
            .ok()
            .and_then(|module| module.getattr(intern!(py, "KnowledgeBase")).ok())
            .filter(|ty| kb.get_type().is(ty))
            .map(Bound::unbind);
        self.ctx = Some(Ctx {
            graph,
            store,
            manager,
            kb: kb.clone().unbind(),
            kb_class,
            sim_procedures,
            errors,
        });
    }

    // --- job queue ------------------------------------------------------------------------------------------

    /// `_insert_job`
    fn push(slf: &Bound<'_, Self>, job: &Bound<'_, PyAny>) -> PyResult<()> {
        let py = slf.py();
        let mut this = slf.borrow_mut();
        let rec = this.ingest(py, job)?;
        this.push_job(rec);
        Ok(())
    }

    fn queue_len(&self) -> usize {
        self.queue.len()
    }

    /// The front job, still queued.
    fn peek(slf: &Bound<'_, Self>) -> PyResult<Option<Py<PyCFGJob>>> {
        let rec = slf.borrow().queue.front().cloned();
        rec.map(|r| Self::emit(slf, r)).transpose()
    }

    /// `_peek_job`
    fn peek_at(slf: &Bound<'_, Self>, pos: usize) -> PyResult<Py<PyCFGJob>> {
        let rec = slf.borrow().queue.get(pos).cloned();
        match rec {
            Some(r) => Self::emit(slf, r),
            None => Err(PyIndexError::new_err(pos)),
        }
    }

    /// Drops the front job; `key_addr` is the address of the job peeked before `_pre_job_handling`.
    #[pyo3(name = "pop_front")]
    fn py_pop_front(&mut self, key_addr: u64) -> PyResult<()> {
        match self.pop_front(key_addr) {
            Some(_) => Ok(()),
            None => Err(PyIndexError::new_err("pop from an empty deque")),
        }
    }

    fn has_job_addr(&self, addr: u64) -> bool {
        self.queued_addrs.contains(&addr)
    }

    fn queued_jobs(slf: &Bound<'_, Self>) -> PyResult<Vec<Py<PyCFGJob>>> {
        let recs: Vec<JobRec> = slf.borrow().queue.iter().cloned().collect();
        recs.into_iter().map(|r| Self::emit(slf, r)).collect()
    }

    /// `_remove_jobs_by_source_node_addr`
    fn remove_jobs_by_src_addr(&mut self, addr: u64) -> usize {
        self.remove_jobs(|j| j.src().is_some_and(|s| s.addr == addr))
    }

    /// Removes the queued jobs whose `mask` entry is true (`_remove_job` with a Python predicate).
    fn remove_jobs_by_mask(&mut self, mask: Vec<bool>) -> usize {
        let mut it = mask.into_iter();
        self.remove_jobs(|_| it.next().unwrap_or(false))
    }

    /// Call before removing node `id` from the graph: queued and pending records keep `node` instead.
    #[pyo3(name = "orphan_node")]
    fn py_orphan_node(&mut self, id: u64, node: &Bound<'_, PyAny>) {
        self.orphan_node(id, node);
    }

    // --- per-function job accounting -------------------------------------------------------------------------

    #[pyo3(name = "register_job")]
    fn py_register_job(&mut self, func_addr: u64, job: &Bound<'_, PyAny>) -> PyResult<()> {
        let item = self.item_of(job)?;
        self.accounting.register(func_addr, item);
        Ok(())
    }

    #[pyo3(name = "deregister_job")]
    fn py_deregister_job(&mut self, func_addr: u64, job: &Bound<'_, PyAny>) -> PyResult<()> {
        let item = self.item_of(job)?;
        self.accounting.deregister(func_addr, &item);
        Ok(())
    }

    fn finished_functions(&self) -> Vec<u64> {
        self.accounting.finished()
    }

    fn cleanup_analysis_jobs(&mut self, func_addrs: Vec<u64>) {
        self.accounting.cleanup(&func_addrs);
    }

    fn function_has_jobs(&self, func_addr: u64) -> bool {
        self.accounting.has_jobs(func_addr)
    }

    /// `_make_completed_functions` without the `_function_completed` calls: marks the finished functions completed
    /// and cleans up their jobs. Returns the newly completed ones whose `_function_completed` can have an effect,
    /// and all newly completed ones, both in finished order. `filter`: 0 none, 1 AMD64, 2 X86. None (nothing done)
    /// while kb.functions is not the store's.
    pub(crate) fn take_completed(
        &mut self,
        py: Python<'_>,
        snapshot: &Bound<'_, LoaderSnapshot>,
        filter: u8,
    ) -> PyResult<Option<(Vec<u64>, Vec<u64>)>> {
        let mut all = Vec::new();
        Ok(self
            .drain_completed(py, snapshot, filter, &mut all)?
            .map(|callbacks| (callbacks, all)))
    }

    // --- FunctionReturns -------------------------------------------------------------------------------------

    fn add_function_return(
        &mut self,
        callee_func_addr: Option<u64>,
        caller_func_addr: u64,
        call_site_addr: u64,
        return_to: Option<u64>,
    ) {
        self.function_returns.add((
            callee_func_addr,
            caller_func_addr,
            call_site_addr,
            return_to,
        ));
    }

    fn has_function_returns(&self, callee_func_addr: Option<u64>) -> bool {
        self.function_returns.contains(callee_func_addr)
    }

    /// Drops what only the scan loop uses: the job queue, the job accounting, the traced addresses and the references
    /// to the graph and the scan-time functions. The pending jobs, the FunctionReturns and the completed functions
    /// stay.
    fn release_scan_tables(&mut self) {
        self.queue = VecDeque::new();
        self.queued_addrs = ScanAddresses::default();
        self.accounting = JobAccounting::default();
        self.traced = ScanAddresses::default();
        self.ctx = None;
    }

    /// Removes and returns the callee's `(callee, caller, call_site, return_to)` tuples, or None.
    fn take_function_returns(
        &mut self,
        callee_func_addr: Option<u64>,
    ) -> Option<Vec<FunctionReturn>> {
        self.function_returns.take(callee_func_addr)
    }

    // --- views -----------------------------------------------------------------------------------------------

    #[getter]
    fn pending(slf: &Bound<'_, Self>) -> PendingJobsView {
        PendingJobsView {
            scan: slf.clone().unbind(),
        }
    }

    #[getter]
    fn traced(slf: &Bound<'_, Self>) -> TracedAddresses {
        TracedAddresses {
            scan: slf.clone().unbind(),
        }
    }

    #[getter]
    fn completed(slf: &Bound<'_, Self>) -> CompletedFunctions {
        CompletedFunctions {
            scan: slf.clone().unbind(),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "<ScanState: {} queued, {} pending, {} traced>",
            self.queue.len(),
            self.pending.len(),
            self.traced.len()
        )
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Applying function edges
// ---------------------------------------------------------------------------------------------------------------

enum Src<'py> {
    Id(u64),
    Obj(Bound<'py, PyAny>),
}

/// A deferred edge already carries its source address. Only these
/// fields of the checked plain block need to survive the target lookup.
pub(crate) struct SourceLayout {
    size: u32,
    thumb: bool,
}

/// A scanner-generated edge with all Python hook checks completed.
pub(crate) struct Deferred<'a> {
    ctx: &'a CtxRefs,
    rec: &'a JobRec,
    owner: u64,
    src_addr: u64,
    src_id: u64,
}

impl Deferred<'_> {
    pub(crate) fn commit(
        self,
        py: Python<'_>,
        s: &mut crate::cfg::graph::Store,
        node: ScanNode,
        x87: bool,
    ) -> PyResult<Option<Option<bool>>> {
        let mut store = self.ctx.store.bind(py).shared_mut()?;
        let Some(from) = self.source(s)? else {
            return Ok(None);
        };
        // Jobs that left the native queue can refer to removed functions
        // or a tail-call target whose owner has changed.
        let Some(row) = store.head_index(self.owner) else {
            return Ok(None);
        };
        match self.rec.func_edges {
            DeferredEdges::Call { owner, .. } if !store.contains(owner) => return Ok(None),
            DeferredEdges::Transition { owner, outside, .. }
                if (owner != self.owner || outside)
                    && (!store.contains(owner)
                        || (!outside && s.node_func(node.id)? == Some(owner))) =>
            {
                return Ok(None);
            }
            _ => (),
        }
        self.commit_into(py, s, &mut store, row, node, from, x87, false)
            .map(Some)
    }

    /// Even a freshly emitted job must touch its source window in
    /// scan order. Propagate pager errors before looking up the target.
    #[inline]
    pub(crate) fn pin_source(&self, graph: &mut crate::cfg::graph::Store) -> PyResult<()> {
        Ok(graph.pin_scan_node(self.src_id)?)
    }

    /// Re-read the source in case it was updated on the queue.
    pub(crate) fn source(
        &self,
        s: &mut crate::cfg::graph::Store,
    ) -> PyResult<Option<SourceLayout>> {
        let from = s.node_brief(self.src_id)?;
        if from.0 != self.src_addr || from.4 || from.2 & FLAG_SYSCALL != 0 {
            return Ok(None);
        }
        Ok(Some(SourceLayout {
            size: from.1 as u32,
            thumb: from.2 & FLAG_THUMB != 0,
        }))
    }

    pub(crate) fn source_spec(&self, layout: SourceLayout) -> NodeSpec {
        (NodeKind::Block, self.src_addr, layout.size, layout.thumb)
    }

    /// Both function records and the live source have already been
    /// checked. The ready loop also verified the target's exact owner.
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn commit_into(
        self,
        py: Python<'_>,
        s: &mut crate::cfg::graph::Store,
        store: &mut RecoveryFunctions,
        row: usize,
        node: ScanNode,
        from: SourceLayout,
        x87: bool,
        new_target: bool,
    ) -> PyResult<Option<bool>> {
        let from = self.source_spec(from);
        let Self {
            rec, owner, src_id, ..
        } = self;
        let addr = rec.addr;
        let (ins, stmt) = match &rec.site {
            JobSite::Block {
                addr, offset, stmt, ..
            } => (
                Some(addr.wrapping_add(u64::from(*offset))),
                Some(i64::from(*stmt)),
            ),
            JobSite::Explicit(s) => (s.ins_addr, s.stmt),
            JobSite::Empty => (None, None),
        };
        let target = (NodeKind::Block, addr, node.size, node.thumb);
        debug_assert_eq!(store.head_index(owner), Some(row));
        use crate::recovery_functions::Step;
        // Select both edits in one dispatch. A local transition or
        // fake return already registers the destination. Other edges
        // edit their source first, then register the destination.
        match rec.func_edges {
            DeferredEdges::Transition {
                owner: source,
                outside: false,
                exception,
                ..
            } if source == owner => {
                store.funcs[row].step_with(py, || Step::Transition {
                    from,
                    to: target,
                    ins,
                    stmt,
                    exception,
                })?;
            }
            DeferredEdges::FakeRet {
                callee, confirmed, ..
            } => {
                let confirmed_by = confirmed.then_some(callee);
                store.funcs[row].step_with(py, || Step::Fake {
                    from,
                    to: target,
                    confirmed_by,
                })?;
            }
            _ => {
                match rec.func_edges {
                    DeferredEdges::Call {
                        owner: caller,
                        caller_row,
                        ..
                    } => store.link_direct_call(
                        py,
                        (caller, caller_row),
                        from,
                        (addr, row),
                        stmt,
                        ins,
                    )?,
                    DeferredEdges::Transition {
                        owner: source,
                        exception,
                        ..
                    } => store.link_outside(
                        py,
                        source,
                        from,
                        Some(target),
                        Some(rec.func_addr),
                        ins,
                        stmt,
                        exception,
                    )?,
                    _ => (),
                }
                store.funcs[row].step_with(py, || Step::Local(target))?;
            }
        }
        let record = &mut store.funcs[row];
        if x87 {
            record.add_x87_node(node.x87);
        }
        let returning = record.returning;
        s.add_live_edge(src_id, node.id, rec.jumpkind, ins, stmt, new_target)?;
        Ok(returning)
    }
}

impl Refs {
    pub(crate) fn same_store(
        &self,
        py: Python<'_>,
        graph: &Bound<'_, CfgGraph>,
        store: &Bound<'_, RecoveryFunctions>,
        hooks: &Bound<'_, PyDict>,
    ) -> bool {
        self.ctx.as_ref().is_some_and(|c| {
            c.graph.bind(py).is(graph)
                && c.store.bind(py).is(store)
                && c.sim_procedures.bind(py).is(hooks)
        })
    }

    /// A transition, call or fake return emitted by the current loop already
    /// came from an ordinary, unhooked block. This only holds while the
    /// scanner owns the graph, functions and queue together, before any
    /// callback. Jobs already pending or queued on entry use deferred().
    #[inline]
    pub(crate) fn fresh_edge<'a>(
        &'a self,
        rec: &'a JobRec,
    ) -> Option<(Deferred<'a>, SourceLayout)> {
        let ctx = self.ctx.as_ref()?;
        let src = rec.src()?;
        let NodeRef::Id(src_id, false) = src.node else {
            return None;
        };
        debug_assert!(matches!(
            rec.func_edges,
            DeferredEdges::Transition { .. }
                | DeferredEdges::Call { .. }
                | DeferredEdges::FakeRet { .. }
        ));
        let edge = Deferred {
            ctx,
            rec,
            owner: rec.func_addr,
            src_addr: src.addr,
            src_id,
        };
        Some((
            edge,
            SourceLayout {
                size: src.size as u32,
                thumb: false,
            },
        ))
    }

    /// Commit scanner-generated edges directly from their compact job
    /// header. A function factory or an arbitrary Python edge may run code
    /// that touches the CFG, so require all records before taking this path.
    pub(crate) fn deferred<'a>(
        &'a self,
        py: Python<'_>,
        cfg_graph: &Bound<'_, CfgGraph>,
        rec: &'a JobRec,
        owner: u64,
        contains: impl FnOnce(&Bound<'_, PyDict>, u64) -> PyResult<bool>,
    ) -> PyResult<Option<Deferred<'a>>> {
        let Some(ctx) = &self.ctx else {
            return Ok(None);
        };
        let addr = rec.addr;
        if !ctx.graph.bind(py).is(cfg_graph) {
            return Ok(None);
        }
        let Some(SrcNode {
            addr: src_addr,
            node: NodeRef::Id(src_id, _),
            ..
        }) = rec.src()
        else {
            return Ok(None);
        };
        let hooks = ctx.sim_procedures.bind(py);
        if !hooks.is_empty() && contains(hooks, src_addr)? {
            return Ok(None);
        }
        match rec.func_edges {
            DeferredEdges::Transition { .. } => {}
            DeferredEdges::FakeRet { .. } if rec.func_addr == owner => {}
            DeferredEdges::Call { .. } if addr == owner => {}
            _ => return Ok(None),
        }
        Ok(Some(Deferred {
            ctx,
            rec,
            owner,
            src_addr,
            src_id,
        }))
    }

    /// Edges take the Rust path only while `kb.functions` is the scan's RecoveryFunctionManager (make_functions
    /// replaces it); otherwise the context is dropped and the `_function_add_*` helpers run.
    fn for_apply(mut self, py: Python<'_>) -> PyResult<Self> {
        if let Some(ctx) = &self.ctx
            && !ctx.functions_are_ours(py)?
        {
            self.ctx = None;
        }
        Ok(self)
    }

    fn resolve<'py>(&self, py: Python<'py>, id: u64) -> PyResult<Bound<'py, PyAny>> {
        match &self.resolver {
            Some(r) => Ok(r.bind(py).call1((id,))?),
            None => Err(PyTypeError::new_err("the scan state has no node resolver")),
        }
    }

    fn src_obj<'py>(&self, py: Python<'py>, src: Option<Src<'py>>) -> PyResult<Bound<'py, PyAny>> {
        match src {
            None => Ok(py.None().into_bound(py)),
            Some(Src::Obj(o)) => Ok(o),
            Some(Src::Id(id)) => self.resolve(py, id),
        }
    }
}

fn first_node_at(ctx: &CtxRefs, py: Python<'_>, addr: u64) -> PyResult<Option<(u64, Option<u64>)>> {
    ctx.graph.bind(py).get().first_node_and_func_at_addr(addr)
}

fn py_spec(v: Bound<'_, PyAny>) -> PyResult<NodeSpec> {
    v.extract()
}

/// `CFGFast._snippet_spec(cfg_node=...)` for a node of the scan graph.
fn spec_of_id(
    ctx: &CtxRefs,
    refs: &Refs,
    py: Python<'_>,
    cfg: &Bound<'_, PyAny>,
    id: u64,
) -> PyResult<NodeSpec> {
    let g = ctx.graph.bind(py).get();
    let (addr, size, flags, _, has_sp) = g.with_scan_nodes(|s| s.node_brief(id))?;
    let hooks = ctx.sim_procedures.bind(py);
    if !hooks.is_empty()
        && let Some(hooker) = hooks.get_item(addr)?
    {
        let length = hooker
            .getattr(intern!(py, "kwargs"))?
            .call_method1(intern!(py, "get"), (intern!(py, "length"), 0))?;
        let length: u32 = if length.is_truthy()? {
            length.extract()?
        } else {
            0
        };
        return Ok((NodeKind::Hook, addr, length, false));
    }
    if !has_sp && flags & FLAG_SYSCALL == 0 {
        return Ok((NodeKind::Block, addr, size as u32, flags & FLAG_THUMB != 0));
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item(intern!(py, "cfg_node"), refs.resolve(py, id)?)?;
    py_spec(cfg.call_method(intern!(py, "_snippet_spec"), (), Some(&kwargs))?)
}

/// `CFGFast._snippet_spec(addr=..., base_state=self._base_state)`
pub(crate) fn spec_of_addr(
    py: Python<'_>,
    cfg: &Bound<'_, PyAny>,
    addr: u64,
) -> PyResult<NodeSpec> {
    let kwargs = PyDict::new(py);
    kwargs.set_item(intern!(py, "addr"), addr)?;
    kwargs.set_item(
        intern!(py, "base_state"),
        cfg.getattr(intern!(py, "_base_state"))?,
    )?;
    py_spec(cfg.call_method(intern!(py, "_snippet_spec"), (), Some(&kwargs))?)
}

fn swallow(py: Python<'_>, ctx: &CtxRefs, r: PyResult<()>) -> PyResult<()> {
    match r {
        Err(e) if e.is_instance(py, ctx.errors.bind(py).as_any()) => Ok(()),
        r => r,
    }
}

fn apply_edge<'py>(
    py: Python<'py>,
    refs: &Refs,
    cfg: &Bound<'py, PyAny>,
    e: &FuncEdge,
    src: Option<Src<'py>>,
) -> PyResult<()> {
    let fast_ctx = refs.ctx.as_ref();
    let fast = fast_ctx.is_some()
        && (matches!(src, Some(Src::Id(_))) || matches!(e, FuncEdge::Return { .. }));
    if !fast {
        return apply_edge_py(py, refs, cfg, e, src);
    }
    let ctx = fast_ctx.unwrap();
    let store = ctx.store.bind(py);
    let src_id = match src {
        Some(Src::Id(id)) => Some(id),
        _ => None,
    };
    match *e {
        FuncEdge::Transition {
            dst_addr,
            src_func_addr,
            to_outside,
            dst_func_addr,
            stmt_idx,
            ins_addr,
            is_exception,
            ..
        } => {
            let dst_node = first_node_at(ctx, py, dst_addr)?;
            let mut to_outside = to_outside;
            if !to_outside
                && let Some((_, func)) = dst_node
                && func != Some(src_func_addr)
            {
                to_outside = true;
            }
            // _function_add_transition_edge
            let r = (|| {
                let target = match dst_node {
                    None => spec_of_addr(py, cfg, dst_addr)?,
                    Some((n, _)) => spec_of_id(ctx, refs, py, cfg, n)?,
                };
                let from = spec_of_id(ctx, refs, py, cfg, src_id.unwrap())?;
                if to_outside {
                    RecoveryFunctions::add_outside_transition_to(
                        store,
                        src_func_addr,
                        from,
                        Some(target),
                        dst_func_addr,
                        ins_addr,
                        stmt_idx,
                        is_exception,
                    )
                } else {
                    RecoveryFunctions::add_transition_to(
                        store,
                        src_func_addr,
                        from,
                        target,
                        ins_addr,
                        stmt_idx,
                        is_exception,
                    )
                }
            })();
            swallow(py, ctx, r)
        }
        FuncEdge::Call {
            dst_addr,
            src_func_addr,
            syscall,
            stmt_idx,
            ins_addr,
            ..
        } => {
            // _function_add_call_edge
            let r = (|| {
                let from = spec_of_id(ctx, refs, py, cfg, src_id.unwrap())?;
                RecoveryFunctions::add_call_to(
                    store,
                    src_func_addr,
                    from,
                    Some(dst_addr),
                    None,
                    syscall,
                    stmt_idx,
                    ins_addr,
                    false,
                )
            })();
            swallow(py, ctx, r)
        }
        FuncEdge::FakeRet {
            dst_addr,
            src_func_addr,
            confirmed,
            ..
        } => {
            // _function_add_fakeret_edge: next(nodes_by_addr(addr)) without a default
            let Some((n, _)) = first_node_at(ctx, py, dst_addr)? else {
                return Err(PyStopIteration::new_err(()));
            };
            let target = spec_of_id(ctx, refs, py, cfg, n)?;
            let from = spec_of_id(ctx, refs, py, cfg, src_id.unwrap())?;
            RecoveryFunctions::add_fakeret_to(
                store,
                src_func_addr,
                from,
                target,
                confirmed,
                None,
                false,
                None,
            )
        }
        FuncEdge::Return {
            ret_from_addr,
            ret_to_addr,
            dst_func_addr,
        } => {
            // _function_add_return_edge
            let (target, to_outside) = match first_node_at(ctx, py, ret_to_addr)? {
                None => (spec_of_addr(py, cfg, ret_to_addr)?, false),
                Some((n, func)) => (
                    spec_of_id(ctx, refs, py, cfg, n)?,
                    func != Some(dst_func_addr),
                ),
            };
            RecoveryFunctions::add_return_from_call(
                store,
                dst_func_addr,
                ret_from_addr,
                target,
                to_outside,
            )
        }
    }
}

/// The edge `apply` methods of cfg_fast.py, through the CFGFast `_function_add_*` helpers.
fn apply_edge_py<'py>(
    py: Python<'py>,
    refs: &Refs,
    cfg: &Bound<'py, PyAny>,
    e: &FuncEdge,
    src: Option<Src<'py>>,
) -> PyResult<()> {
    match *e {
        FuncEdge::Transition {
            dst_addr,
            src_func_addr,
            to_outside,
            dst_func_addr,
            stmt_idx,
            ins_addr,
            is_exception,
            ..
        } => {
            let mut to_outside = to_outside;
            if !to_outside {
                let kwargs = PyDict::new(py);
                kwargs.set_item(intern!(py, "force_fastpath"), true)?;
                let dst_node = cfg.getattr(intern!(py, "model"))?.call_method(
                    intern!(py, "get_any_node"),
                    (dst_addr,),
                    Some(&kwargs),
                )?;
                if !dst_node.is_none()
                    && dst_node
                        .getattr(intern!(py, "function_address"))?
                        .ne(src_func_addr)?
                {
                    to_outside = true;
                }
            }
            let kwargs = PyDict::new(py);
            kwargs.set_item(intern!(py, "to_outside"), to_outside)?;
            kwargs.set_item(intern!(py, "dst_func_addr"), dst_func_addr)?;
            kwargs.set_item(intern!(py, "stmt_idx"), stmt_idx)?;
            kwargs.set_item(intern!(py, "ins_addr"), ins_addr)?;
            kwargs.set_item(intern!(py, "is_exception"), is_exception)?;
            let src = refs.src_obj(py, src)?;
            cfg.call_method(
                intern!(py, "_function_add_transition_edge"),
                (dst_addr, src, src_func_addr),
                Some(&kwargs),
            )?;
        }
        FuncEdge::Call {
            dst_addr,
            src_func_addr,
            syscall,
            stmt_idx,
            ins_addr,
            ..
        } => {
            let kwargs = PyDict::new(py);
            kwargs.set_item(intern!(py, "syscall"), syscall)?;
            kwargs.set_item(intern!(py, "stmt_idx"), stmt_idx)?;
            kwargs.set_item(intern!(py, "ins_addr"), ins_addr)?;
            let src = refs.src_obj(py, src)?;
            cfg.call_method(
                intern!(py, "_function_add_call_edge"),
                (dst_addr, src, src_func_addr),
                Some(&kwargs),
            )?;
        }
        FuncEdge::FakeRet {
            dst_addr,
            src_func_addr,
            confirmed,
            ..
        } => {
            let kwargs = PyDict::new(py);
            kwargs.set_item(intern!(py, "confirmed"), confirmed)?;
            let src = refs.src_obj(py, src)?;
            cfg.call_method(
                intern!(py, "_function_add_fakeret_edge"),
                (dst_addr, src, src_func_addr),
                Some(&kwargs),
            )?;
        }
        FuncEdge::Return {
            ret_from_addr,
            ret_to_addr,
            dst_func_addr,
        } => {
            cfg.call_method1(
                intern!(py, "_function_add_return_edge"),
                (ret_from_addr, ret_to_addr, dst_func_addr),
            )?;
        }
    }
    Ok(())
}

/// The scan state of a CFGFast object, if it has one.
fn scan_of<'py>(
    py: Python<'py>,
    cfg: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, ScanState>>> {
    let scan = cfg.getattr(intern!(py, "_scan_state"))?;
    if scan.is_none() {
        return Ok(None);
    }
    Ok(Some(scan.cast_into::<ScanState>()?))
}

impl ScanState {
    pub(crate) fn cleanup_pending(slf: &Bound<'_, Self>, ours: Option<bool>) -> PyResult<()> {
        let py = slf.py();
        let refs = slf.borrow().refs(py);
        let ctx = refs
            .ctx
            .as_ref()
            .ok_or_else(|| PyTypeError::new_err("the scan state is not bound"))?;
        // Some(true): the caller knows that kb.functions is the scan's manager
        let functions = match ours {
            Some(true) => None,
            _ => Some(ctx.kb.bind(py).getattr(intern!(py, "functions"))?),
        };
        let functions = functions.filter(|f| !f.is(ctx.manager.bind(py)));
        let store = ctx.store.bind(py);
        let returning_of = |addr: u64| -> PyResult<Option<Option<bool>>> {
            let Some(functions) = &functions else {
                return Ok(store.shared()?.lookup(addr).map(|r| r.returning));
            };
            let f = functions.call_method1(intern!(py, "function"), (addr,))?;
            if f.is_none() {
                return Ok(None);
            }
            let r = f.getattr(intern!(py, "returning"))?;
            Ok(Some(if r.is_none() {
                None
            } else {
                Some(r.is_truthy()?)
            }))
        };
        let warn = |addr: u64| -> PyResult<()> {
            let logger = py
                .import(intern!(py, "logging"))?
                .call_method1(intern!(py, "getLogger"), ("angr.analyses.cfg.cfg_fast",))?;
            logger.call_method1(
                intern!(py, "warning"),
                (
                    "An expected function at %s is not found. Please report it to Fish.",
                    addr,
                ),
            )?;
            Ok(())
        };
        let mut scan = slf.borrow_mut();
        let ScanState {
            pending,
            accounting,
            ..
        } = &mut *scan;
        pending.cleanup(returning_of, warn, |job| {
            accounting.deregister(job.func_addr, &JobItem::of(job));
        })
    }

    /// Whether `kb.functions` is the scan's RecoveryFunctionManager.
    pub(crate) fn functions_are_ours(&self, py: Python<'_>) -> PyResult<bool> {
        let Some(ctx) = &self.ctx else {
            return Ok(false);
        };
        let kb = ctx.kb.bind(py);
        // a registered plugin is found without running KnowledgeBase.__getattr__
        if let Ok(plugins) = kb.getattr(intern!(py, "_plugins"))
            && let Ok(plugins) = plugins.cast::<PyDict>()
            && let Some(functions) = plugins.get_item(intern!(py, "functions"))?
        {
            return Ok(functions.is(ctx.manager.bind(py)));
        }
        Ok(kb
            .getattr(intern!(py, "functions"))?
            .is(ctx.manager.bind(py)))
    }

    /// The scanner owns a stable function manager for the duration of a
    /// native run. Refresh these references on each re-entry from Python.
    pub(crate) fn edge_refs(&self, py: Python<'_>) -> PyResult<Refs> {
        self.refs(py).for_apply(py)
    }

    /// Applies function edges of a stored record (nodes bound) in order.
    pub(crate) fn apply_edges(
        slf: &Bound<'_, Self>,
        cfg: &Bound<'_, PyAny>,
        edges: &[FuncEdge],
        refs: &Refs,
    ) -> PyResult<()> {
        let py = slf.py();
        for e in edges {
            let src = match e.src() {
                None => None,
                Some(s) => Some(match s.node {
                    NodeRef::Id(id, _) => Src::Id(id),
                    NodeRef::Orphan(k, _) => {
                        Src::Obj(slf.borrow().orphans[k as usize].bind(py).clone())
                    }
                    NodeRef::Unbound(_) => {
                        return Err(PyTypeError::new_err("unbound source node in a stored edge"));
                    }
                }),
            };
            apply_edge(py, refs, cfg, e, src)?;
        }
        Ok(())
    }
}

fn refs_of(py: Python<'_>, cfg: &Bound<'_, PyAny>) -> PyResult<Refs> {
    match scan_of(py, cfg)? {
        Some(scan) => scan.borrow().refs(py).for_apply(py),
        None => Ok(Refs {
            resolver: None,
            ctx: None,
        }),
    }
}

/// The source of an edge held by a Python object: a node attached to the scan graph goes by id (the Rust path).
fn src_for<'py>(
    py: Python<'py>,
    refs: &Refs,
    e: &FuncEdge,
    obj: Option<Bound<'py, PyAny>>,
) -> PyResult<Option<Src<'py>>> {
    Ok(match (e.src(), obj) {
        (None, _) => None,
        (Some(_), Some(o)) => {
            let in_graph = match &refs.ctx {
                Some(ctx) => o.getattr(intern!(py, "_store"))?.is(ctx.graph.bind(py)),
                None => false,
            };
            if in_graph {
                Some(Src::Id(o.getattr(intern!(py, "_id"))?.extract()?))
            } else {
                Some(Src::Obj(o))
            }
        }
        (Some(s), None) => match s.node {
            NodeRef::Id(id, _) => Some(Src::Id(id)),
            _ => return Err(PyTypeError::new_err("edge source node is missing")),
        },
    })
}

/// Applies a Python-side edge object.
fn apply_edge_obj(py: Python<'_>, edge: &Bound<'_, PyAny>, cfg: &Bound<'_, PyAny>) -> PyResult<()> {
    let (e, obj) = edge_of(edge)?;
    let refs = refs_of(py, cfg)?;
    let src = src_for(py, &refs, &e, obj.map(|o| o.into_bound(py)))?;
    apply_edge(py, &refs, cfg, &e, src)
}

// ---------------------------------------------------------------------------------------------------------------
// Python job and edge objects
// ---------------------------------------------------------------------------------------------------------------

enum JobEdges {
    /// Edge objects passed in from Python.
    Py(Vec<Py<PyAny>>),
    /// Edges of a stored job with their source node objects, resolved when the job came out.
    Rec(Vec<(FuncEdge, Option<Py<PyAny>>)>),
}

/// `(addr, size, simprocedure_name is not None)` of a CFGNode; the node is bound to the graph when stored.
fn src_of(py: Python<'_>, node: &Bound<'_, PyAny>) -> PyResult<SrcNode> {
    Ok(SrcNode {
        addr: node.getattr(intern!(py, "_addr"))?.extract()?,
        size: node.getattr(intern!(py, "_size"))?.extract()?,
        node: NodeRef::Unbound(!node.getattr(intern!(py, "simprocedure_name"))?.is_none()),
    })
}

fn opt_src(
    py: Python<'_>,
    node: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Option<SrcNode>, Option<Py<PyAny>>)> {
    match node {
        Some(n) if !n.is_none() => Ok((Some(src_of(py, n)?), Some(n.clone().unbind()))),
        _ => Ok((None, None)),
    }
}

/// A CFG job: where to scan next, in which function, and the function edges to add once the block exists.
#[pyclass(module = "angr.rustylib.cfg.jobs", name = "CFGJob")]
pub struct PyCFGJob {
    pub rec: JobRec,
    src_obj: Option<Py<PyAny>>,
    edges: Option<JobEdges>,
}

impl PyCFGJob {
    pub fn record(&self) -> &JobRec {
        &self.rec
    }
}

#[pymethods]
impl PyCFGJob {
    #[new]
    #[expect(clippy::too_many_arguments)]
    #[pyo3(signature = (addr, func_addr, jumpkind, ret_target=None, last_addr=None, src_node=None, src_ins_addr=None, src_stmt_idx=None, returning_source=None, syscall=false, func_edges=None, job_type=JobType::Normal, gp=None))]
    fn py_new(
        py: Python<'_>,
        addr: u64,
        func_addr: u64,
        jumpkind: &str,
        ret_target: Option<u64>,
        last_addr: Option<u64>,
        src_node: Option<&Bound<'_, PyAny>>,
        src_ins_addr: Option<u64>,
        src_stmt_idx: Option<i64>,
        returning_source: Option<u64>,
        syscall: bool,
        func_edges: Option<Vec<Py<PyAny>>>,
        job_type: JobType,
        gp: Option<u64>,
    ) -> PyResult<Self> {
        let (src, src_obj) = opt_src(py, src_node)?;
        let mut rec = JobRec::new(addr, func_addr, jk_intern(jumpkind));
        rec.syscall = syscall;
        rec.job_type = job_type;
        if returning_source.is_some()
            || src.is_some()
            || ret_target.is_some()
            || last_addr.is_some()
            || src_ins_addr.is_some()
            || src_stmt_idx.is_some()
            || gp.is_some()
        {
            rec.site = JobSite::Explicit(Box::new(Origin {
                returning_source,
                src,
                ret_target,
                last_addr,
                ins_addr: src_ins_addr,
                stmt: src_stmt_idx,
                gp,
            }));
        }
        Ok(PyCFGJob {
            rec,
            src_obj,
            edges: func_edges.map(JobEdges::Py),
        })
    }

    #[getter]
    fn addr(&self) -> u64 {
        self.rec.addr
    }

    #[getter]
    fn func_addr(&self) -> u64 {
        self.rec.func_addr
    }

    #[getter]
    fn jumpkind<'py>(&self, py: Python<'py>) -> Bound<'py, PyString> {
        PyString::new(py, jk_name(self.rec.jumpkind))
    }

    #[getter]
    fn ret_target(&self) -> Option<u64> {
        self.rec.ret_target()
    }

    #[getter]
    fn last_addr(&self) -> Option<u64> {
        self.rec.last_addr()
    }

    #[getter]
    fn src_node(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.src_obj.as_ref().map(|o| o.clone_ref(py))
    }

    #[getter]
    fn src_ins_addr(&self) -> Option<u64> {
        self.rec.src_ins_addr()
    }

    #[getter]
    fn src_stmt_idx(&self) -> Option<i64> {
        self.rec.src_stmt_idx()
    }

    #[getter]
    fn returning_source(&self) -> Option<u64> {
        self.rec.returning_source()
    }

    #[getter]
    fn syscall(&self) -> bool {
        self.rec.syscall
    }

    #[getter]
    fn job_type(&self) -> JobType {
        self.rec.job_type
    }

    #[getter]
    fn gp(&self) -> Option<u64> {
        self.rec.gp()
    }

    /// The function edges as edge objects, or None.
    #[getter(_func_edges)]
    fn func_edges(&self, py: Python<'_>) -> PyResult<Option<Py<PyList>>> {
        match &self.edges {
            None => Ok(None),
            Some(JobEdges::Py(v)) => Ok(Some(PyList::new(py, v)?.unbind())),
            Some(JobEdges::Rec(v)) => {
                let mut out = Vec::with_capacity(v.len());
                for (e, obj) in v {
                    out.push(edge_object(
                        py,
                        e.clone(),
                        obj.as_ref().map(|o| o.clone_ref(py)),
                    )?);
                }
                Ok(Some(PyList::new(py, out)?.unbind()))
            }
        }
    }

    #[setter(_func_edges)]
    fn set_func_edges(&mut self, edges: Option<Vec<Py<PyAny>>>) {
        self.edges = edges.map(JobEdges::Py);
    }

    fn add_function_edge(&mut self, py: Python<'_>, edge: Py<PyAny>) -> PyResult<()> {
        let mut v = match self.edges.take() {
            None => Vec::new(),
            Some(JobEdges::Py(v)) => v,
            Some(JobEdges::Rec(_)) => {
                self.edges = self
                    .func_edges(py)?
                    .map(|l| JobEdges::Py(l.bind(py).extract().unwrap()));
                match self.edges.take() {
                    Some(JobEdges::Py(v)) => v,
                    _ => Vec::new(),
                }
            }
        };
        v.push(edge);
        self.edges = Some(JobEdges::Py(v));
        Ok(())
    }

    #[pyo3(signature = (cfg, clear=false))]
    fn apply_function_edges(
        slf: &Bound<'_, Self>,
        cfg: &Bound<'_, PyAny>,
        clear: bool,
    ) -> PyResult<()> {
        let py = slf.py();
        enum Work {
            Rec(Vec<(FuncEdge, Option<Py<PyAny>>)>),
            Py(Vec<Py<PyAny>>),
        }
        let work = {
            let this = slf.borrow();
            match &this.edges {
                None => return Ok(()),
                Some(JobEdges::Rec(v)) if v.is_empty() => return Ok(()),
                Some(JobEdges::Py(v)) if v.is_empty() => return Ok(()),
                Some(JobEdges::Rec(v)) => Work::Rec(
                    v.iter()
                        .map(|(e, o)| (e.clone(), o.as_ref().map(|o| o.clone_ref(py))))
                        .collect(),
                ),
                Some(JobEdges::Py(v)) => Work::Py(v.iter().map(|e| e.clone_ref(py)).collect()),
            }
        };
        match work {
            Work::Rec(edges) => {
                let refs = refs_of(py, cfg)?;
                for (e, obj) in edges {
                    let src = src_for(py, &refs, &e, obj.map(|o| o.into_bound(py)))?;
                    apply_edge(py, &refs, cfg, &e, src)?;
                }
            }
            Work::Py(edges) => {
                for e in edges {
                    apply_edge_obj(py, e.bind(py), cfg)?;
                }
            }
        }
        if clear {
            slf.borrow_mut().edges = None;
        }
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!(
            "<CFGJob{} {:#08x} @ func {:#08x}>",
            if self.rec.syscall { " syscall" } else { "" },
            self.rec.addr,
            self.rec.func_addr
        )
    }

    fn __richcmp__(&self, other: &Bound<'_, PyAny>, op: CompareOp) -> PyResult<Py<PyAny>> {
        let py = other.py();
        let Ok(other) = other.cast::<PyCFGJob>() else {
            return Ok(py.NotImplemented());
        };
        let eq = self.rec.key() == other.borrow().rec.key();
        match op {
            CompareOp::Eq => Ok(eq.into_pyobject(py)?.to_owned().into_any().unbind()),
            CompareOp::Ne => Ok((!eq).into_pyobject(py)?.to_owned().into_any().unbind()),
            _ => Ok(py.NotImplemented()),
        }
    }

    fn __hash__(&self) -> isize {
        let mut h = FxHasher::default();
        self.rec.key().hash(&mut h);
        std::hash::Hasher::finish(&h) as isize
    }
}

/// Builds the Python object of an edge record.
fn edge_object(py: Python<'_>, e: FuncEdge, src_obj: Option<Py<PyAny>>) -> PyResult<Py<PyAny>> {
    let inner = EdgeInner { e, src_obj };
    Ok(match inner.e {
        FuncEdge::Transition { .. } => Py::new(py, PyTransitionEdge(inner))?.into_any(),
        FuncEdge::Call { .. } => Py::new(py, PyCallEdge(inner))?.into_any(),
        FuncEdge::FakeRet { .. } => Py::new(py, PyFakeRetEdge(inner))?.into_any(),
        FuncEdge::Return { .. } => Py::new(py, PyReturnEdge(inner))?.into_any(),
    })
}

/// The record and source object of a Python edge object.
fn edge_of(obj: &Bound<'_, PyAny>) -> PyResult<(FuncEdge, Option<Py<PyAny>>)> {
    let py = obj.py();
    let inner = |i: &EdgeInner| (i.e.clone(), i.src_obj.as_ref().map(|o| o.clone_ref(py)));
    if let Ok(e) = obj.cast::<PyTransitionEdge>() {
        return Ok(inner(&e.borrow().0));
    }
    if let Ok(e) = obj.cast::<PyCallEdge>() {
        return Ok(inner(&e.borrow().0));
    }
    if let Ok(e) = obj.cast::<PyFakeRetEdge>() {
        return Ok(inner(&e.borrow().0));
    }
    if let Ok(e) = obj.cast::<PyReturnEdge>() {
        return Ok(inner(&e.borrow().0));
    }
    Err(PyTypeError::new_err(format!(
        "{} is not a function edge",
        obj.get_type().name()?
    )))
}

pub struct EdgeInner {
    e: FuncEdge,
    src_obj: Option<Py<PyAny>>,
}

macro_rules! edge_field {
    ($self:ident, $variant:ident, $field:ident) => {
        match &$self.0.e {
            FuncEdge::$variant { $field, .. } => *$field,
            _ => unreachable!(),
        }
    };
}

/// A transition edge in a function's transition graph.
#[pyclass(module = "angr.rustylib.cfg.jobs", name = "FunctionTransitionEdge")]
pub struct PyTransitionEdge(EdgeInner);

#[pymethods]
impl PyTransitionEdge {
    #[new]
    #[expect(clippy::too_many_arguments)]
    #[pyo3(signature = (src_node, dst_addr, src_func_addr, to_outside=false, dst_func_addr=None, stmt_idx=None, ins_addr=None, is_exception=false))]
    fn py_new(
        py: Python<'_>,
        src_node: Option<&Bound<'_, PyAny>>,
        dst_addr: u64,
        src_func_addr: u64,
        to_outside: bool,
        dst_func_addr: Option<u64>,
        stmt_idx: Option<i64>,
        ins_addr: Option<u64>,
        is_exception: bool,
    ) -> PyResult<Self> {
        let (src, src_obj) = opt_src(py, src_node)?;
        Ok(PyTransitionEdge(EdgeInner {
            e: FuncEdge::Transition {
                src,
                dst_addr,
                src_func_addr,
                to_outside,
                dst_func_addr,
                stmt_idx,
                ins_addr,
                is_exception,
            },
            src_obj,
        }))
    }

    #[getter]
    fn src_node(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.0.src_obj.as_ref().map(|o| o.clone_ref(py))
    }
    #[getter]
    fn dst_addr(&self) -> u64 {
        edge_field!(self, Transition, dst_addr)
    }
    #[getter]
    fn src_func_addr(&self) -> u64 {
        edge_field!(self, Transition, src_func_addr)
    }
    #[getter]
    fn to_outside(&self) -> bool {
        edge_field!(self, Transition, to_outside)
    }
    #[getter]
    fn dst_func_addr(&self) -> Option<u64> {
        edge_field!(self, Transition, dst_func_addr)
    }
    #[getter]
    fn stmt_idx(&self) -> Option<i64> {
        edge_field!(self, Transition, stmt_idx)
    }
    #[getter]
    fn ins_addr(&self) -> Option<u64> {
        edge_field!(self, Transition, ins_addr)
    }
    #[getter]
    fn is_exception(&self) -> bool {
        edge_field!(self, Transition, is_exception)
    }

    fn apply(slf: &Bound<'_, Self>, cfg: &Bound<'_, PyAny>) -> PyResult<()> {
        apply_edge_obj(slf.py(), slf.as_any(), cfg)
    }
}

/// A call edge in a function's transition graph.
#[pyclass(module = "angr.rustylib.cfg.jobs", name = "FunctionCallEdge")]
pub struct PyCallEdge(EdgeInner);

#[pymethods]
impl PyCallEdge {
    #[new]
    #[expect(clippy::too_many_arguments)]
    #[pyo3(signature = (src_node, dst_addr, ret_addr, src_func_addr, syscall=false, stmt_idx=None, ins_addr=None))]
    fn py_new(
        py: Python<'_>,
        src_node: Option<&Bound<'_, PyAny>>,
        dst_addr: u64,
        ret_addr: Option<u64>,
        src_func_addr: u64,
        syscall: bool,
        stmt_idx: Option<i64>,
        ins_addr: Option<u64>,
    ) -> PyResult<Self> {
        let (src, src_obj) = opt_src(py, src_node)?;
        Ok(PyCallEdge(EdgeInner {
            e: FuncEdge::Call {
                src,
                dst_addr,
                ret_addr,
                src_func_addr,
                syscall,
                stmt_idx,
                ins_addr,
            },
            src_obj,
        }))
    }

    #[getter]
    fn src_node(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.0.src_obj.as_ref().map(|o| o.clone_ref(py))
    }
    #[getter]
    fn dst_addr(&self) -> u64 {
        edge_field!(self, Call, dst_addr)
    }
    #[getter]
    fn ret_addr(&self) -> Option<u64> {
        edge_field!(self, Call, ret_addr)
    }
    #[getter]
    fn src_func_addr(&self) -> u64 {
        edge_field!(self, Call, src_func_addr)
    }
    #[getter]
    fn syscall(&self) -> bool {
        edge_field!(self, Call, syscall)
    }
    #[getter]
    fn stmt_idx(&self) -> Option<i64> {
        edge_field!(self, Call, stmt_idx)
    }
    #[getter]
    fn ins_addr(&self) -> Option<u64> {
        edge_field!(self, Call, ins_addr)
    }

    fn apply(slf: &Bound<'_, Self>, cfg: &Bound<'_, PyAny>) -> PyResult<()> {
        apply_edge_obj(slf.py(), slf.as_any(), cfg)
    }
}

/// A FakeReturn (fall-through) edge in a function's transition graph.
#[pyclass(module = "angr.rustylib.cfg.jobs", name = "FunctionFakeRetEdge")]
pub struct PyFakeRetEdge(EdgeInner);

#[pymethods]
impl PyFakeRetEdge {
    #[new]
    #[pyo3(signature = (src_node, dst_addr, src_func_addr, confirmed=None))]
    fn py_new(
        py: Python<'_>,
        src_node: Option<&Bound<'_, PyAny>>,
        dst_addr: u64,
        src_func_addr: u64,
        confirmed: Option<bool>,
    ) -> PyResult<Self> {
        let (src, src_obj) = opt_src(py, src_node)?;
        Ok(PyFakeRetEdge(EdgeInner {
            e: FuncEdge::FakeRet {
                src,
                dst_addr,
                src_func_addr,
                confirmed,
            },
            src_obj,
        }))
    }

    #[getter]
    fn src_node(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.0.src_obj.as_ref().map(|o| o.clone_ref(py))
    }
    #[getter]
    fn dst_addr(&self) -> u64 {
        edge_field!(self, FakeRet, dst_addr)
    }
    #[getter]
    fn src_func_addr(&self) -> u64 {
        edge_field!(self, FakeRet, src_func_addr)
    }
    #[getter]
    fn confirmed(&self) -> Option<bool> {
        edge_field!(self, FakeRet, confirmed)
    }

    fn apply(slf: &Bound<'_, Self>, cfg: &Bound<'_, PyAny>) -> PyResult<()> {
        apply_edge_obj(slf.py(), slf.as_any(), cfg)
    }
}

/// A return edge (from a call or syscall) in a function's transition graph.
#[pyclass(module = "angr.rustylib.cfg.jobs", name = "FunctionReturnEdge")]
pub struct PyReturnEdge(EdgeInner);

#[pymethods]
impl PyReturnEdge {
    #[new]
    fn py_new(ret_from_addr: u64, ret_to_addr: u64, dst_func_addr: u64) -> Self {
        PyReturnEdge(EdgeInner {
            e: FuncEdge::Return {
                ret_from_addr,
                ret_to_addr,
                dst_func_addr,
            },
            src_obj: None,
        })
    }

    #[getter]
    fn ret_from_addr(&self) -> u64 {
        edge_field!(self, Return, ret_from_addr)
    }
    #[getter]
    fn ret_to_addr(&self) -> u64 {
        edge_field!(self, Return, ret_to_addr)
    }
    #[getter]
    fn dst_func_addr(&self) -> u64 {
        edge_field!(self, Return, dst_func_addr)
    }

    fn apply(slf: &Bound<'_, Self>, cfg: &Bound<'_, PyAny>) -> PyResult<()> {
        apply_edge_obj(slf.py(), slf.as_any(), cfg)
    }
}

// ---------------------------------------------------------------------------------------------------------------
// PendingJobs and traced-address views
// ---------------------------------------------------------------------------------------------------------------

/// The `PendingJobs` interface over a ScanState.
#[pyclass(module = "angr.rustylib.cfg.jobs", name = "PendingJobs")]
pub struct PendingJobsView {
    scan: Py<ScanState>,
}

#[pymethods]
impl PendingJobsView {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.scan)
    }

    fn __len__(&self, py: Python<'_>) -> usize {
        self.scan.borrow(py).pending.len()
    }

    fn __bool__(&self, py: Python<'_>) -> bool {
        !self.scan.borrow(py).pending.is_empty()
    }

    fn add_job(&self, py: Python<'_>, job: &Bound<'_, PyAny>) -> PyResult<()> {
        let mut scan = self.scan.borrow_mut(py);
        let rec = scan.ingest(py, job)?;
        scan.pending.add(rec);
        Ok(())
    }

    #[pyo3(signature = (returning=true))]
    fn pop_job(&self, py: Python<'_>, returning: bool) -> PyResult<Option<Py<PyCFGJob>>> {
        let rec = self.scan.borrow_mut(py).pending.pop(returning);
        rec.map(|r| ScanState::emit(self.scan.bind(py), r))
            .transpose()
    }

    fn all_jobs(&self, py: Python<'_>) -> PyResult<Vec<Py<PyCFGJob>>> {
        let recs: Vec<JobRec> = self.scan.borrow(py).pending.iter().cloned().collect();
        recs.into_iter()
            .map(|r| ScanState::emit(self.scan.bind(py), r))
            .collect()
    }

    /// Apply a whole pass only if there are no return sites to process.
    /// A site needs the Python handler at precisely its place in the
    /// iteration, so do all checks before the first pending-state edit.
    fn try_update_statuses(
        &self,
        scan: &Bound<'_, ScanState>,
        returning: &Bound<'_, PySet>,
        nonreturning: &Bound<'_, PySet>,
    ) -> PyResult<bool> {
        if !self.scan.bind(scan.py()).is(scan) {
            return Ok(false);
        }
        let mut state = scan.try_borrow_mut()?;
        let mut addrs = Vec::with_capacity(returning.len() + nonreturning.len());
        for item in returning.iter().chain(nonreturning.iter()) {
            let addr = item.extract::<u64>()?;
            if state.function_returns.contains(Some(addr)) {
                return Ok(false);
            }
            addrs.push(addr);
        }
        let (yes, no) = addrs.split_at(returning.len());
        for &addr in yes {
            state.pending.add_returning_function(Some(addr));
        }
        for &addr in no {
            state.pending.add_nonreturning_function(Some(addr));
        }
        Ok(true)
    }

    fn add_returning_function(&self, py: Python<'_>, func_addr: Option<u64>) {
        self.scan
            .borrow_mut(py)
            .pending
            .add_returning_function(func_addr);
    }

    fn add_nonreturning_function(&self, py: Python<'_>, func_addr: Option<u64>) {
        self.scan
            .borrow_mut(py)
            .pending
            .add_nonreturning_function(func_addr);
    }

    fn clear_updated_functions(&self, py: Python<'_>) {
        self.scan.borrow_mut(py).pending.clear_updated_functions();
    }

    /// `_updated_functions` in Python set order.
    fn updated_functions(&self, py: Python<'_>) -> Vec<Option<u64>> {
        self.scan.borrow(py).pending.updated_functions()
    }

    /// Drops the pending jobs of callees now known not to return and deregisters them.
    fn cleanup(&self, py: Python<'_>) -> PyResult<()> {
        ScanState::cleanup_pending(self.scan.bind(py), None)
    }
}

/// `CFGFast._traced_addresses` over a ScanState.
#[pyclass(module = "angr.rustylib.cfg.jobs", name = "TracedAddresses")]
pub struct TracedAddresses {
    scan: Py<ScanState>,
}

#[pymethods]
impl TracedAddresses {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.scan)
    }

    fn __contains__(&self, py: Python<'_>, addr: &Bound<'_, PyAny>) -> bool {
        match addr.extract::<u64>() {
            Ok(a) => self.scan.borrow(py).traced.contains(&a),
            Err(_) => false,
        }
    }

    fn __len__(&self, py: Python<'_>) -> usize {
        self.scan.borrow(py).traced.len()
    }

    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let mut v: Vec<u64> = self.scan.borrow(py).traced.iter().collect();
        v.sort_unstable();
        Ok(PyList::new(py, v)?.call_method0("__iter__")?.unbind())
    }

    fn add(&self, py: Python<'_>, addr: u64) {
        self.scan.borrow_mut(py).traced.insert(addr);
    }

    fn update(&self, py: Python<'_>, addrs: Vec<u64>) {
        let mut scan = self.scan.borrow_mut(py);
        for addr in addrs {
            scan.traced.insert(addr);
        }
    }

    fn discard(&self, py: Python<'_>, addr: u64) {
        self.scan.borrow_mut(py).traced.remove(&addr);
    }
}

/// `CFGBase._completed_functions` over a ScanState.
#[pyclass(module = "angr.rustylib.cfg.jobs", name = "CompletedFunctions")]
pub struct CompletedFunctions {
    scan: Py<ScanState>,
}

#[pymethods]
impl CompletedFunctions {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.scan)
    }

    fn __contains__(&self, py: Python<'_>, addr: &Bound<'_, PyAny>) -> bool {
        match addr.extract::<u64>() {
            Ok(a) => self.scan.borrow(py).completed.contains(&a),
            Err(_) => false,
        }
    }

    fn __len__(&self, py: Python<'_>) -> usize {
        self.scan.borrow(py).completed.len()
    }

    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let mut v: Vec<u64> = self.scan.borrow(py).completed.iter().collect();
        v.sort_unstable();
        Ok(PyList::new(py, v)?.call_method0("__iter__")?.unbind())
    }

    fn add(&self, py: Python<'_>, addr: u64) {
        self.scan.borrow_mut(py).completed.insert(addr);
    }

    fn discard(&self, py: Python<'_>, addr: u64) {
        self.scan.borrow_mut(py).completed.remove(&addr);
    }
}

const EH_PROLOG3_PREFIX: &[u8; 23] =
    b"\x50\x64\xff\x35\x00\x00\x00\x00\x8d\x44\x24\x0c\x2b\x64\x24\x0c\x53\x56\x57\x89\x28\x8b\xe8";
const SEH_PROLOG4_BODY: &[u8; 24] =
    b"\x64\xff\x35\x00\x00\x00\x00\x8b\x44\x24\x10\x89\x6c\x24\x10\x8d\x6c\x24\x10\x2b\xe0\x53\x56\x57";

/// What `func.get_block(func.addr).bytes` reads, or None when Python has to run it (the size is unknown, so
/// get_block lifts and records it, or the bytes are unmapped).
fn head_block_bytes<'a>(g: &FunctionGraph, snap: &'a Snapshot, addr: u64) -> Option<Cow<'a, [u8]>> {
    if !g.is_local(addr) {
        return None;
    }
    let size = g.block_size(addr)?;
    snap.window(addr, size as usize)
}

/// The AMD64 guard check needs a single RIP-relative jump. A matching
/// opcode after a different instruction (or in its immediate) cannot count.
fn possible_rip_jump(mut block: &[u8]) -> bool {
    while let Some((&prefix, rest)) = block.split_first() {
        if !matches!(prefix, 0x40..=0x4f) && !crate::cfg::post::is_legacy_prefix(prefix) {
            break;
        }
        block = rest;
    }
    match block {
        // Leave possible extended prefixes to the disassembler.
        [0xd5, ..] => block.windows(2).any(|w| w == b"\xff\x25"),
        [0xff, 0x25, ..] => true,
        _ => false,
    }
}

/// Whether CFGFast._function_completed(addr) can change anything; it mirrors each byte test of the Python code.
fn completed_candidate(
    py: Python<'_>,
    store: &RecoveryFunctions,
    graph: Option<&CfgGraph>,
    snap: &Snapshot,
    addr: u64,
    filter: u8,
) -> bool {
    let Ok(rec) = store.rec(addr) else {
        return false;
    };
    if filter == 0 {
        return false;
    }
    let summary = rec.graph.short_summary();
    // No graph reference means the scanner owns the graph lock.
    // Never inspect Python graphs or follow indirect edges in that case.
    if graph.is_none() && summary.is_none() {
        return true;
    }
    if filter == 1
        && let Some((n, _)) = summary
        && (n == 0 || n > 4)
    {
        return false;
    }
    let head = || {
        if let Some((_, size)) = summary {
            return snap.window(addr, size? as usize);
        }
        head_block_bytes(&rec.graph.borrow(py), snap, addr)
    };
    match filter {
        1 => match summary.map_or_else(|| rec.graph.borrow(py).local_count(), |r| r.0) {
            // Any of the local blocks may be the entry. Compare the first
            // four bytes against every block in the signatures before asking
            // Python to materialize a function and check the complete sets.
            n @ (3 | 4) => match head() {
                None => true,
                Some(b) if n == 3 => matches!(
                    b.get(..4),
                    Some(b"UH\x89\xe5" | b"H\x81\xec\x00" | b"L)\xdcH")
                ),
                Some(b) => matches!(
                    b.get(..4),
                    Some(b"H\x83\xec\x10" | b"fA\x81\xe2" | b"M\x8d\x9b\x00" | b"L\x8b\x14$")
                ),
            },
            // _guard_xfg_dispatch_icall: `jmp rax` or `jmp [rip+disp]` (always FF 25 in 64-bit mode)
            1 | 2 if !rec.is_simprocedure => match head() {
                // The entry may no longer be local to this function.
                // Even then a leading NOP rules out the single JMP.
                None => snap.load_byte(addr) != Some(0x90),
                Some(b) if b.first() == Some(&0x90) => false,
                Some(b) if b.as_ref() == b"\xff\xe0" => true,
                Some(b) if !possible_rip_jump(&b) => false,
                Some(_) => {
                    // The indirect form also requires a unique successor
                    // whose bytes are exactly FF E0. Most such jumps merely
                    // forward to an import. Leave ambiguous lookups to Python.
                    let Some(graph) = graph else {
                        return true;
                    };
                    graph
                        .with_store(|s| {
                            let nodes = s.nodes_at_addr(addr)?;
                            let [id] = nodes.as_slice() else {
                                return Ok(true);
                            };
                            let successors = s.successors(*id)?;
                            let [dst] = successors.as_slice() else {
                                return Ok(false);
                            };
                            let target = s.node_key(*dst)?.0;
                            Ok(snap
                                .window(target, 2)
                                .is_none_or(|b| b.as_ref() == b"\xff\xe0"))
                        })
                        .unwrap_or(true)
                }
            },
            _ => false,
        },
        2 => {
            let g = rec.graph.borrow(py);
            if g.local_count() == 4 {
                return true;
            }
            match head_block_bytes(&g, snap, addr) {
                None => true,
                Some(b) => {
                    (b.len() >= 34 && b[..23] == EH_PROLOG3_PREFIX[..])
                        || (b.len() >= 40 && b[0] == 0x68 && b[5..29] == SEH_PROLOG4_BODY[..])
                }
            }
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Module
// ---------------------------------------------------------------------------------------------------------------

/// Test hook: the iteration order of a Python set built from distinct elements with these hashes.
#[pyfunction]
fn set_iteration_order(hashes: Vec<i64>) -> Vec<usize> {
    cpython_set_order(&hashes)
}

/// Test hook: `hash((callee, caller, call_site, return_to))`.
#[pyfunction]
fn set_union_order(batches: Vec<Vec<u64>>) -> Vec<u64> {
    let mut s = PyIntSet::default();
    for batch in &batches {
        s.merge(&PyIntSet::from_keys(batch));
    }
    s.iter().collect()
}

/// Test hook: `hash((callee, caller, call_site, return_to))`.
#[pyfunction]
fn function_return_hash_of(fr: FunctionReturn) -> i64 {
    function_return_hash(&fr)
}

pub fn import(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<JobType>()?;
    m.add_class::<PyCFGJob>()?;
    m.add_class::<PyTransitionEdge>()?;
    m.add_class::<PyCallEdge>()?;
    m.add_class::<PyFakeRetEdge>()?;
    m.add_class::<PyReturnEdge>()?;
    m.add_class::<ScanState>()?;
    m.add_class::<PendingJobsView>()?;
    m.add_class::<TracedAddresses>()?;
    m.add_class::<CompletedFunctions>()?;
    m.add_function(wrap_pyfunction!(set_iteration_order, m)?)?;
    m.add_function(wrap_pyfunction!(set_union_order, m)?)?;
    m.add_function(wrap_pyfunction!(function_return_hash_of, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confirmed_suffix_matches_registered_returns_across_handoffs() {
        for callers in [1u64, 3, 8] {
            for popped in 0..=8 {
                for interrupt in [false, true] {
                    let mut st = ScanState::py_new(None);
                    let mut eager = ScanState::py_new(None);
                    let mut drain = ReadyDrain::new(&st);
                    for i in 0..8 {
                        let caller = i % callers;
                        let callee = 16 + i;
                        let mut call = JobRec::new(callee, callee, JK_CALL);
                        call.set_src(Some(SrcNode {
                            addr: 32 + i,
                            size: 1,
                            node: NodeRef::Id(i, false),
                        }));
                        call.func_edges = DeferredEdges::Call {
                            owner: caller,
                            return_site: 33 + i,
                            caller_row: caller as u32,
                        };
                        let ret = call.return_job(true);
                        eager.register_job(caller, &ret);
                        eager.pending.add(ret);
                        eager.pending.add_returning_function(Some(callee));
                        assert!(drain.defer_return(&mut st, &call));
                        assert!(!drain.defer_return(&mut st, &call));

                        // An intervening local job could otherwise finish the
                        // caller before the pending site reaches the queue.
                        let local = JobRec::new(72 + i, caller, JK_BORING);
                        eager.register_job(caller, &local);
                        eager.deregister_job(caller, &local);
                        st.accounting.finish_transient(&local);
                    }
                    for i in 0..popped {
                        let ret = eager.pending.pop(true).unwrap();
                        eager.push_job(ret);
                        assert!(drain.resume_confirmed(&mut st));
                        if interrupt && i + 1 == popped {
                            break;
                        }
                        eager.finish_front();
                        drain.finish(&mut st);
                    }
                    drain.restore(&mut st, None);
                    assert!(
                        eager
                            .queue
                            .iter()
                            .map(JobRec::key)
                            .eq(st.queue.iter().map(JobRec::key))
                    );
                    assert!(
                        eager
                            .pending
                            .iter()
                            .map(JobRec::key)
                            .eq(st.pending.iter().map(JobRec::key))
                    );
                    assert_eq!(eager.pending.len(), st.pending.len());
                    assert_eq!(
                        eager.pending.updated_functions(),
                        st.pending.updated_functions()
                    );
                    assert!(
                        eager
                            .accounting
                            .completions()
                            .eq(st.accounting.completions())
                    );
                    for addr in 0..callers {
                        assert_eq!(
                            st.accounting.has_jobs(addr),
                            eager.accounting.has_jobs(addr)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn paired_continuation_matches_eager_jobs_at_every_handoff() {
        for caller in [1, 2] {
            let callee = 2;
            for advance in 0..=2 {
                for other in [None, Some(3), Some(2)] {
                    let mut st = ScanState::py_new(None);
                    let mut eager = ScanState::py_new(None);
                    for state in [&mut st, &mut eager] {
                        state.traced.insert(callee);
                        let mut old = JobRec::new(10, caller, JK_FAKERET);
                        old.set_returning_source(other);
                        state.register_job(caller, &old);
                        state.pending.add(old);
                    }
                    let mut call = JobRec::new(callee, callee, JK_CALL);
                    call.set_last_addr(Some(8));
                    call.set_src(Some(SrcNode {
                        addr: 8,
                        size: 5,
                        node: NodeRef::Id(42, false),
                    }));
                    call.set_src_stmt_idx(Some(-2));
                    call.set_src_ins_addr(Some(8));
                    call.func_edges = DeferredEdges::Call {
                        owner: caller,
                        return_site: 13,
                        caller_row: 12,
                    };
                    let mut ret = JobRec::new(13, caller, JK_FAKERET);
                    ret.set_src(call.src());
                    ret.set_last_addr(Some(8));
                    ret.set_src_stmt_idx(Some(-2));
                    ret.set_src_ins_addr(Some(8));
                    ret.func_edges = DeferredEdges::FakeRet {
                        caller_row: u32::MAX,
                        callee,
                        confirmed: true,
                    };
                    eager.register_job(caller, &ret);
                    eager.pending.add(ret);
                    eager.pending.add_returning_function(Some(callee));
                    eager.register_job(callee, &call);
                    eager.push_job(call.clone());

                    let mut drain = ReadyDrain::new(&st);
                    assert_eq!(ReadyDrain::can_pair(&st, callee, 2), other.is_some());
                    assert!(ReadyDrain::can_pair(&st, callee, 3));
                    drain.pair(&mut st, call, Some(11), 12);
                    if advance >= 1 {
                        eager.finish_front();
                        let job = eager.pending.pop(true).unwrap();
                        eager.push_job(job);
                        assert!(drain.finish(&mut st));
                        assert_eq!(drain.checked_owner(), Some(12));
                        let fr = drain.front(&st).unwrap();
                        assert_eq!(fr.key(), eager.queue.front().unwrap().key());
                        assert!(matches!(
                            fr.func_edges,
                            DeferredEdges::FakeRet {
                                callee: 2,
                                confirmed: true,
                                caller_row: 12,
                            }
                        ));
                    }
                    if advance >= 2 {
                        eager.finish_front();
                        assert!(!drain.finish(&mut st));
                    }
                    drain.restore(&mut st, None);
                    assert!(
                        eager
                            .queue
                            .iter()
                            .map(JobRec::key)
                            .eq(st.queue.iter().map(JobRec::key))
                    );
                    assert!(
                        eager
                            .pending
                            .iter()
                            .map(JobRec::key)
                            .eq(st.pending.iter().map(JobRec::key))
                    );
                    assert_eq!(
                        eager.pending.updated_functions(),
                        st.pending.updated_functions()
                    );
                    assert!(
                        eager
                            .accounting
                            .completions()
                            .eq(st.accounting.completions())
                    );
                    for a in [caller, callee, 13] {
                        assert_eq!(st.has_job_addr(a), eager.has_job_addr(a));
                        assert_eq!(st.accounting.has_jobs(a), eager.accounting.has_jobs(a));
                    }
                    // Another bucket can leave an older return ahead of us.
                    if advance == 2 && other == Some(callee) {
                        st.pending.add(JobRec::new(17, 18, JK_FAKERET));
                        assert!(!ReadyDrain::can_pair(&st, callee, 100));
                    }
                }
            }
        }
    }

    #[test]
    fn ready_suffix_and_front_match_staged_jobs() {
        let mut staged = ScanState::py_new(None);
        let mut ready = ScanState::py_new(None);
        for batch in 0..32 {
            let mut entries = vec![
                JobRec::new(batch, 1, JK_BORING),
                JobRec::new(batch + 1, 2, JK_BORING),
                JobRec::new(batch + 1, 2, JK_BORING),
            ];
            let start = ready.queue.len();
            ready.queue.extend(entries.iter().cloned());
            ready.publish_suffix(start);
            staged.push_successors(&mut entries);
            for _ in 0..if batch == 0 { 2 } else { 3 } {
                let addr = staged.queue.front().unwrap().addr;
                let job = staged.pop_front(addr).unwrap();
                staged.deregister_job(job.func_addr, &job);
                ready.finish_front();
                assert_eq!(staged.queue.len(), ready.queue.len());
                assert_eq!(
                    staged.queue.front().unwrap().key(),
                    ready.queue.front().unwrap().key()
                );
                assert_eq!(staged.has_job_addr(addr), ready.has_job_addr(addr));
                assert_eq!(staged.accounting.has_jobs(1), ready.accounting.has_jobs(1));
                assert_eq!(staged.accounting.has_jobs(2), ready.accounting.has_jobs(2));
                assert!(
                    staged
                        .accounting
                        .completions()
                        .eq(ready.accounting.completions())
                );
            }
        }
    }

    #[test]
    fn ready_positions_survive_only_immediate_calls_and_their_newest_return() {
        let mut st = ScanState::py_new(None);
        let mut drain = ReadyDrain::new(&st);
        for i in 0..2 {
            let mut ret = JobRec::new(0x105 + i, 0x100, JK_FAKERET);
            ret.set_returning_source(Some(0x200 + i));
            st.register_job(0x100, &ret);
            st.pending.add(ret);
            let call = JobRec::new(0x200 + i, 0x200 + i, JK_CALL);
            drain.call(&mut st, call, Some(20 + i as usize), Some(10));
            assert_eq!(drain.checked_owner(), Some(20 + i as usize));
            drain.finish(&mut st);
            assert_eq!(drain.checked_owner(), None);
        }
        // Before the newest callee is known to return, the previous
        // bucket can run. It must never receive the newer position.
        st.pending.add_returning_function(Some(0x200));
        let older = st.pending.pop(true).unwrap();
        assert_eq!(older.addr, 0x105);
        drain.resume(older);
        assert_eq!(drain.checked_owner(), None);
        drain.finish(&mut st);
        st.pending.add_returning_function(Some(0x201));
        let newest = st.pending.pop(true).unwrap();
        assert_eq!(newest.addr, 0x106);
        drain.resume(newest);
        assert_eq!(drain.checked_owner(), Some(10));
        drain.finish(&mut st);
        assert_eq!(drain.checked_owner(), None);
        assert!(!st.accounting.has_jobs(0x100));

        // A call behind a sibling needs a fresh lookup at dequeue.
        st.push_job(JobRec::new(0x101, 0x100, JK_BORING));
        let mut drain = ReadyDrain::new(&st);
        drain.call(&mut st, JobRec::new(0x200, 0x200, JK_CALL), Some(20), None);
        drain.finish(&mut st);
        assert_eq!(drain.checked_owner(), None);
        assert_eq!(drain.front(&st).unwrap().addr, 0x200);
    }

    #[test]
    fn paired_calls_may_only_bypass_the_last_buffered_bucket() {
        let mut st = ScanState::py_new(None);
        for callee in [2, 3, 4] {
            let mut ret = JobRec::new(100 + callee, 1, JK_FAKERET);
            ret.set_returning_source(Some(callee));
            st.pending.add(ret);
            st.traced.insert(callee);
            st.pending.add_returning_function(Some(callee));
        }
        assert!(!ReadyDrain::can_pair(&st, 2, 100));
        assert!(!ReadyDrain::can_pair(&st, 3, 100));
        assert!(ReadyDrain::can_pair(&st, 4, 100));
        let mut dup = JobRec::new(200, 1, JK_FAKERET);
        dup.set_returning_source(Some(2));
        st.pending.add(dup);
        for expected in [104, 103, 200, 102] {
            assert_eq!(st.pending.pop(true).unwrap().addr, expected);
        }
        assert!(st.pending.is_empty());
    }

    #[test]
    fn single_ready_job_rejoins_queue_only_on_fallback() {
        let mut st = ScanState::py_new(None);
        st.enable_dense(0x1000, 0x2000);
        for resumed in [false, true] {
            for fallback in [false, true] {
                let mut drain = ReadyDrain::new(&st);
                let a = 0x1010;
                let rec = JobRec::new(a, a, if resumed { JK_FAKERET } else { JK_BORING });
                if resumed {
                    st.register_job(a, &rec);
                    drain.resume(rec);
                } else {
                    drain.single(&mut st, rec);
                }
                assert_eq!(drain.front(&st).unwrap().addr, a);
                assert!(st.queue.is_empty() && !st.queued_addrs.contains(&a));
                if !fallback {
                    drain.finish(&mut st);
                }
                drain.restore(&mut st, None);
                if fallback {
                    assert_eq!(st.queue.len(), 1);
                    assert!(st.queued_addrs.contains(&a) && st.accounting.has_jobs(a));
                    st.finish_front();
                }
                assert!(st.queue.is_empty() && !st.queued_addrs.contains(&a));
                assert!(!st.accounting.has_jobs(a));
                assert!(st.accounting.completions().eq([a]));
            }
        }
    }

    #[test]
    fn deferred_queue_addresses_match_every_handoff() {
        // Exercise repeated destinations on both sides of the first
        // visit. Popping an older job also removes a newer duplicate.
        for take in 0..64 {
            for interrupt in [false, true] {
                let mut st = ScanState::py_new(None);
                let mut reference = ScanState::py_new(None);
                st.enable_dense(2, 8);
                let mut drain = ReadyDrain::new(&st);
                let mut last = None;
                for i in 0..=take {
                    let start = st.queue.len();
                    let mut traced = false;
                    for addr in [i % 13, (i * 3 + 1) % 13] {
                        let job = JobRec::new(addr, addr, JK_BORING);
                        reference.push_job(job.clone());
                        st.queue.push_back(job);
                        traced |= st.traced.contains(&addr);
                    }
                    if traced {
                        st.index_suffix(start);
                    }
                    if i == take && !interrupt {
                        break;
                    }
                    let addr = drain.front(&st).unwrap().addr;
                    drain.finish(&mut st);
                    reference.pop_front(addr);
                    if i == take {
                        last = Some(addr);
                    } else {
                        st.traced.insert(addr);
                    }
                }
                drain.restore(&mut st, last);
                for addr in 0..13 {
                    assert_eq!(
                        st.queued_addrs.contains(&addr),
                        reference.queued_addrs.contains(&addr)
                    );
                }
            }
        }
    }

    #[test]
    fn deferred_successors_can_follow_registered_jobs() {
        let branch = |src: u64, dst: u64, stmt: i64| {
            let mut job = JobRec::new(dst, dst % 5, JK_BORING);
            job.set_src(Some(SrcNode {
                addr: src,
                size: 1,
                node: NodeRef::Id(src, false),
            }));
            job.set_last_addr(Some(src));
            job.set_src_ins_addr(Some(src));
            job.set_src_stmt_idx(Some(stmt));
            job
        };
        for take in 0..=18 {
            let mut eager = ScanState::py_new(None);
            let mut deferred = ScanState::py_new(None);
            for st in [&mut eager, &mut deferred] {
                for a in 0..9 {
                    let j = branch(a + 100, a, -1);
                    st.register_job(j.func_addr, &j);
                    st.push_job(j);
                }
                assert!(!ReadyDrain::new(st).defers_successors());
                for a in 100..109 {
                    st.traced.insert(a);
                }
            }
            let mut drain = ReadyDrain::new(&deferred);
            assert!(drain.defers_successors());
            for _ in 0..take {
                let a = eager.queue[0].addr;
                assert_eq!(drain.front(&deferred).unwrap().addr, a);
                drain.finish(&mut deferred);
                eager.finish_front();
                if eager.traced.contains(&a) {
                    continue;
                }
                deferred.traced.insert(a);
                eager.traced.insert(a);
                // Some destinations also occur in the registered prefix.
                // Others are revisits. The statement numbers are distinct.
                let start = deferred.queue.len();
                let mut revisit = false;
                for (dst, stmt) in [((a + 4) % 13, 2), ((a + 7) % 13, -1)] {
                    let job = branch(a, dst, stmt);
                    eager.register_job(job.func_addr, &job);
                    eager.push_job(job.clone());
                    deferred.queue.push_back(job);
                    revisit |= deferred.traced.contains(&dst);
                }
                if revisit {
                    deferred.index_suffix(start);
                }
                if a.is_multiple_of(3) {
                    let pending = JobRec::new(25 + a, a % 5, JK_FAKERET);
                    eager.register_job(pending.func_addr, &pending);
                    deferred.register_job(pending.func_addr, &pending);
                }
            }
            drain.restore(&mut deferred, None);
            assert_eq!(eager.queue.len(), deferred.queue.len());
            for a in 0..13 {
                assert_eq!(
                    eager.queued_addrs.contains(&a),
                    deferred.queued_addrs.contains(&a)
                );
            }
            loop {
                assert_eq!(eager.accounting.finished(), deferred.accounting.finished());
                for a in 0..5 {
                    assert_eq!(
                        eager.accounting.has_jobs(a),
                        deferred.accounting.has_jobs(a)
                    );
                }
                if eager.queue.is_empty() {
                    break;
                }
                eager.finish_front();
                deferred.finish_front();
            }
        }
    }

    #[test]
    fn rip_jump_must_be_the_first_instruction() {
        for prefix in [
            b"".as_slice(),
            b"\xf2",
            b"\x3e\x48",
            b"\x66\x67",
            b"\xd5\x00",
        ] {
            assert!(possible_rip_jump(
                &[prefix, b"\xff\x25\x01\x00\x00\x00"].concat()
            ));
        }
        for unrelated in [
            b"".as_slice(),
            b"\x40",
            b"\x2e\xff",
            b"\xff\x15\xff\x25\x00\x00",
            b"\x55\xff\x25\x01\x00\x00\x00",
        ] {
            assert!(!possible_rip_jump(unrelated));
        }
    }

    #[test]
    fn transient_completions_need_no_empty_buckets() {
        let mut state = ScanState::py_new(None);
        for i in 1..=1000 {
            state.push_job(JobRec::new(i, i, JK_BORING));
            state.finish_transient();
        }
        assert!(state.accounting.jobs.is_empty());
        assert!(state.accounting.completions().eq(1..=1000));
        let job = JobRec::new(1, 1, JK_BORING);
        state.deregister_job(1, &job);
        assert!(state.accounting.completions().eq(1..=1000));
        state.register_job(1, &job);
        assert!(state.accounting.completions().eq(2..=1000));
        state.deregister_job(1, &job);
        assert!(state.accounting.completions().eq((2..=1000).chain([1])));
    }

    #[test]
    fn transient_replays_preserve_every_prefix_and_completion_order() {
        for stop in 0..40 {
            let mut full = ScanState::py_new(None);
            let mut folded = ScanState::py_new(None);
            for s in [&mut full, &mut folded] {
                for f in 1..=9 {
                    let r = JobRec::new(f, f, JK_BORING);
                    s.register_job(f, &r);
                    if f != 3 {
                        s.deregister_job(f, &r);
                    }
                }
            }
            for i in 0..stop {
                if i % 6 == 0 {
                    let r = JobRec::new(99 + i, 7, JK_FAKERET);
                    full.register_job(7, &r);
                    folded.register_job(7, &r);
                }
                for delta in 0..if i % 4 == 0 { 3 } else { 1 } {
                    let owner = 1 + ((i * 31 + delta * 3) % 11);
                    let j = JobRec::new(0x1000 + 4 * i + delta, owner, JK_BORING);
                    full.register_job(owner, &j);
                    full.push_job(j.clone());
                    folded.push_job(j);
                }
                full.finish_front();
                folded.finish_transient();
            }
            folded.register_remaining(0);
            loop {
                assert!(
                    full.accounting
                        .completions()
                        .eq(folded.accounting.completions())
                );
                for f in 1..=11 {
                    assert_eq!(full.accounting.has_jobs(f), folded.accounting.has_jobs(f));
                }
                if full.queue.is_empty() {
                    break;
                }
                full.finish_front();
                folded.finish_front();
            }
        }
    }

    #[test]
    fn job_fields_keep_the_full_address_and_statement_range() {
        let mut job = JobRec::new(0, u64::MAX, JK_FAKERET);
        let empty = job.key();
        job.set_ret_target(Some(0));
        job.set_last_addr(Some(u64::MAX));
        job.set_src_ins_addr(Some(0));
        job.set_src_stmt_idx(Some(i64::MIN));
        job.set_returning_source(Some(u64::MAX));
        job.set_gp(Some(0));
        job.set_src_ins_addr(None);
        assert_eq!(job.ret_target(), Some(0));
        assert_eq!(job.last_addr(), Some(u64::MAX));
        assert_eq!(job.src_ins_addr(), None);
        assert_eq!(job.src_stmt_idx(), Some(i64::MIN));
        assert_eq!(job.returning_source(), Some(u64::MAX));
        assert_eq!(job.gp(), Some(0));
        job.set_ret_target(None);
        job.set_last_addr(None);
        job.set_src_stmt_idx(None);
        job.set_returning_source(None);
        job.set_gp(None);
        assert_eq!(job.key(), empty);
    }

    #[test]
    fn returning_sources_do_not_alias_none_or_image_boundaries() {
        let mut pending = PendingJobs::default();
        pending.add_returning_function(Some(0));
        pending.add_returning_function(Some(u64::MAX));
        pending.returning.enable_dense(0, 8);
        assert!(pending.is_returning(Some(0)));
        assert!(pending.is_returning(Some(u64::MAX)));
        assert!(!pending.is_returning(None));
        pending.add_returning_function(None);
        assert!(pending.is_returning(None));
        assert!(!pending.is_returning(Some(7)));
        assert!(!pending.is_returning(Some(8)));
        pending.add_returning_function(Some(7));
        assert!(!pending.is_returning(Some(8)));
    }

    #[test]
    fn pending_intersection_matches_ordered_cleanup() {
        Python::initialize();
        Python::attach(|py| {
            let mut functions = RecoveryFunctions::new();
            for addr in 1..=32 {
                functions.create(py, addr).unwrap();
                functions.set_returning(addr, Some(addr % 2 == 0)).unwrap();
            }
            for count in [1, 2, 3, 9, 21, 42] {
                for changes in [1, 2, 4, 10, 32] {
                    let build = || {
                        let mut st = ScanState::py_new(None);
                        for i in 0..count {
                            let mut j = JobRec::new(100 + i, 300 + i, JK_FAKERET);
                            j.set_returning_source(Some(1 + ((i * 19) % 21)));
                            st.register_job(j.func_addr, &j);
                            st.pending.add(j);
                        }
                        for i in 0..changes {
                            st.pending
                                .add_nonreturning_function(Some(1 + ((i * 23) % 32)));
                        }
                        st
                    };
                    let mut expected = build();
                    expected
                        .pending
                        .cleanup(
                            |addr| Ok(Some(Some(addr % 2 == 0))),
                            |_| panic!("all callees exist"),
                            |job| {
                                expected
                                    .accounting
                                    .deregister(job.func_addr, &JobItem::of(job))
                            },
                        )
                        .unwrap();
                    let mut actual = build();
                    assert!(actual.clean_pending(&functions));
                    assert_eq!(actual.accounting.finished(), expected.accounting.finished());
                    assert_eq!(actual.pending.len(), expected.pending.len());
                    assert!(
                        actual
                            .pending
                            .iter()
                            .map(|j| j.addr)
                            .eq(expected.pending.iter().map(|j| j.addr))
                    );
                    let mut missing = build();
                    let mut j = JobRec::new(90, 80, JK_FAKERET);
                    j.set_returning_source(Some(999));
                    missing.pending.add(j);
                    missing.pending.add_nonreturning_function(Some(999));
                    assert!(!missing.clean_pending(&functions));
                    assert_eq!(missing.pending.len(), count as usize + 1);
                    assert!(missing.accounting.finished().is_empty());
                }
            }
        });
    }

    #[test]
    fn older_pending_insert_retains_the_distinct_tail() {
        let mut p = PendingJobs::default();
        let push = |p: &mut PendingJobs, key, addr| {
            let mut j = JobRec::new(addr, 55, JK_FAKERET);
            j.set_returning_source(key);
            p.add(j);
        };
        for k in 1..=9 {
            push(&mut p, Some(k), k);
        }
        assert_eq!((p.jobs.len(), p.newest.len()), (1, 8));
        push(&mut p, Some(1), 10);
        assert_eq!((p.jobs.len(), p.newest.len()), (1, 8));
        push(&mut p, Some(4), 11);
        assert_eq!((p.jobs.len(), p.newest.len()), (4, 5));
        p.add_returning_function(Some(4));
        p.add_returning_function(Some(7));
        for expected in [7, 11, 4] {
            assert_eq!(p.pop(true).unwrap().addr, expected);
        }
        assert!(p.pop(true).is_none());
        push(&mut p, None, 12);
        push(&mut p, Some(14), 13);
        push(&mut p, None, 14);
        for expected in [14, 12, 13, 9, 8, 6, 5, 3, 2, 10, 1] {
            assert_eq!(p.pop(false).unwrap().addr, expected);
        }
        assert!(p.is_empty());
    }

    #[test]
    fn returning_sites_keep_eager_bucket_priority_and_cleanup_order() {
        let mut eager = PendingJobs::default();
        let mut inline = PendingJobs::default();
        inline.returning.enable_dense(8, 53);
        let mut rng = 7u64;
        let push = |key, addr| {
            let mut j = JobRec::new(addr, 55, JK_FAKERET);
            j.set_returning_source(key);
            j
        };
        for n in 0..8000 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let slot = (rng >> 32) % 62;
            let key = (slot != 0).then_some(slot);
            match rng >> 60 {
                0..=5 => {
                    let j = push(key, n);
                    eager.add(j.clone());
                    eager.materialize();
                    inline.add(j);
                }
                6..=10 => {
                    let returning = rng & 2 != 0;
                    assert_eq!(
                        eager.pop(returning).map(|j| j.addr),
                        inline.pop(returning).map(|j| j.addr)
                    );
                }
                11..=12 => {
                    eager.add_returning_function(key);
                    inline.add_returning_function(key);
                }
                13..=14 => {
                    eager.add_nonreturning_function(key);
                    inline.add_nonreturning_function(key);
                }
                _ => {
                    let clean = |p: &mut PendingJobs| {
                        let mut removed = Vec::new();
                        p.cleanup(
                            |a| Ok(Some(Some(a % 5 != 1))),
                            |_| Ok(()),
                            |j| removed.push(j.addr),
                        )
                        .unwrap();
                        removed
                    };
                    assert_eq!(clean(&mut eager), clean(&mut inline));
                }
            }
            assert_eq!(eager.len(), inline.len());
            assert!(
                eager
                    .iter()
                    .map(|j| j.addr)
                    .eq(inline.iter().map(|j| j.addr))
            );
        }
    }

    #[test]
    fn returning_search_survives_bucket_compaction_and_reinsertion() {
        let mut pending = PendingJobs::default();
        let job = |addr| {
            let mut job = JobRec::new(addr, 0, JK_FAKERET);
            job.set_returning_source(Some(addr));
            job
        };
        for addr in 0..200 {
            pending.add(job(addr));
        }
        assert!(pending.pop(true).is_none());
        for addr in 0..150 {
            pending.add_returning_function(Some(addr));
        }
        for addr in (0..150).rev() {
            assert_eq!(pending.pop(true).unwrap().addr, addr);
        }
        assert!(pending.pop(true).is_none());
        pending.add_returning_function(Some(160));
        pending.add(job(12));
        pending.add(job(160));
        assert_eq!(pending.pop(true).unwrap().addr, 12);
        assert_eq!(pending.pop(true).unwrap().addr, 160);
        assert_eq!(pending.pop(true).unwrap().addr, 160);
        assert!(pending.pop(true).is_none());
        assert_eq!(pending.pop(false).unwrap().addr, 199);
    }

    #[test]
    fn builtin_and_extended_jumpkind_names() {
        for &name in JUMPKIND_NAMES.iter().chain(&PSEUDO_JUMP_KINDS) {
            assert_eq!(jk_name(jk_intern(name)), name);
        }
        let name = "Ijk_TestExtension";
        assert_eq!(jk_name(jk_intern(name)), name);
    }

    #[test]
    fn job_set_promotes_only_on_distinct_work() {
        let mut bucket = Jobs::One(JobItem::Token(0));
        for i in 0..8 {
            bucket.insert(JobItem::Token(i));
            bucket.insert(JobItem::Token(i));
        }
        assert!(matches!(&bucket, Jobs::Few(v) if v.len()==8));
        assert!(!bucket.remove_last(&JobItem::Token(10)));
        bucket.insert(JobItem::Token(8));
        assert!(matches!(&bucket, Jobs::Many(v) if v.len()==9));
        for i in 0..9 {
            assert_eq!(bucket.remove_last(&JobItem::Token(i)), i == 8);
        }
    }

    #[test]
    fn pending_updates_reuse_dense_membership_in_order() {
        let mut dense = PendingJobs::default();
        let mut sparse = PendingJobs::default();
        dense.update_set.enable_dense(8, 72);
        for n in 0..3 {
            let expected = [
                Some(16 + n),
                Some(8),
                None,
                Some(72),
                Some(u64::MAX),
                Some(71),
            ];
            for p in [&mut dense, &mut sparse] {
                for a in expected {
                    p.add_returning_function(a);
                    p.add_nonreturning_function(a);
                }
                assert_eq!(p.updated, expected);
            }
            assert_eq!(dense.updated_functions(), sparse.updated_functions());
            for p in [&mut dense, &mut sparse] {
                p.clear_updated_functions();
                assert!(p.updated.is_empty());
                assert_eq!(p.update_set.len(), 0);
            }
        }
    }

    #[test]
    fn final_job_retires_its_bucket_before_completion_delivery() {
        let mut active = JobAccounting::default();
        for i in 0..40 {
            active.register(i, JobItem::Token(0));
            active.register(i, JobItem::Token(1));
        }
        for i in 0..40 {
            active.deregister(i, &JobItem::Token(1));
            active.deregister(i, &JobItem::Token(1));
            assert!(active.has_jobs(i));
            active.deregister(i, &JobItem::Token(0));
        }
        assert!(active.jobs.is_empty());
        active.register(3, JobItem::Token(0));
        let mut done = Vec::new();
        active.drain_finished(|a| done.push(a));
        assert!(active.has_jobs(3));
        assert!(done.into_iter().eq((0..40).filter(|&a| a != 3)));
        active.deregister(3, &JobItem::Token(0));
        assert_eq!(active.finished(), [3]);
    }

    #[test]
    fn return_site_buckets_keep_missing_and_wide_fields_distinct() {
        for n in [1, 2, 15, 16, 17, 64] {
            let mut sites = FunctionReturns::default();
            let expected: Vec<_> = (0..n)
                .map(|i| (None, u64::MAX - i, 7, (i % 2 == 0).then_some(i)))
                .collect();
            for &fr in expected.iter().chain(expected.iter().rev()) {
                sites.add(fr);
            }
            let hashes: Vec<_> = expected.iter().map(function_return_hash).collect();
            let ordered: Vec<_> = cpython_set_order(&hashes)
                .into_iter()
                .map(|i| expected[i])
                .collect();
            assert_eq!(sites.take(None), Some(ordered));
            assert!(!sites.contains(None));
        }
    }

    #[test]
    fn pending_jobs_of_returning_functions_are_popped_first() {
        let mut pending = PendingJobs::default();
        let job = |addr, callee| {
            let mut job = JobRec::new(addr, 0x1000, JK_FAKERET);
            job.set_returning_source(Some(callee));
            job
        };
        for (addr, callee) in [(1, 0x100), (2, 0x200), (3, 0x300), (4, 0x200)] {
            pending.add(job(addr, callee));
        }
        pending.add_returning_function(Some(0x200));
        pending.add_returning_function(Some(0x100));

        let popped: Vec<Option<u64>> = (0..4).map(|_| pending.pop(true).map(|j| j.addr)).collect();
        assert_eq!(popped, [Some(4), Some(2), Some(1), None]);
        // A returning function may get new pending jobs after all of its pending jobs were popped
        pending.add(job(5, 0x200));
        assert_eq!(pending.pop(true).map(|j| j.addr), Some(5));
        assert_eq!(pending.pop(false).map(|j| j.addr), Some(3));
        assert!(pending.is_empty());
    }

    #[test]
    fn distinct_return_sites_remain_in_cpython_order() {
        let mut sites = FunctionReturns::default();
        let f = |x| (Some(8), 2, x, Some(3 + x));
        sites.add(f(5));
        sites.add(f(5));
        assert_eq!(sites.take(Some(8)), Some(vec![f(5)]));
        let mut hashes = Vec::new();
        for i in 0..64 {
            sites.add(f(i));
            sites.add(f(i));
            hashes.push(function_return_hash(&f(i)));
        }
        let expected: Vec<_> = cpython_set_order(&hashes)
            .into_iter()
            .map(|i| f(i as u64))
            .collect();
        assert_eq!(sites.take(Some(8)), Some(expected));
        assert!(!sites.contains(Some(8)));
    }

    #[test]
    fn completion_order_survives_immediate_successors_and_repeated_removal() {
        let mut state = JobAccounting::default();
        let item = JobItem::Token(4);
        state.register(1, JobItem::Token(4));
        state.deregister(1, &item);
        assert_eq!(state.finished(), [1]);
        state.register(1, JobItem::Token(4));
        assert!(state.finished().is_empty());
        state.deregister(2, &item);
        state.deregister(1, &item);
        state.deregister(2, &item);
        state.deregister(1, &item);
        assert_eq!(state.finished(), [2, 1]);
        state.register(2, JobItem::Token(4));
        state.deregister(2, &item);
        assert_eq!(state.finished(), [1, 2]);
        state.cleanup(&[2]);
        assert_eq!(state.finished(), [1]);
        state.register(3, JobItem::Token(4));
        state.deregister(2, &item);
        let mut drained = Vec::new();
        state.drain_finished(|addr| drained.push(addr));
        assert_eq!(drained, [1, 2]);
        assert!(state.finished().is_empty());
        assert_eq!(state.jobs.len() + usize::from(state.resumed.is_some()), 1);
        assert!(state.has_jobs(3));
    }

    #[test]
    fn isolated_jobs_need_no_bucket_until_another_job_arrives() {
        let mut jobs = JobAccounting::default();
        for i in 0..100 {
            jobs.register(i, JobItem::Token(1));
            assert!(jobs.jobs.is_empty());
            assert!(jobs.has_jobs(i));
            jobs.deregister(i, &JobItem::Token(1));
            assert_eq!(jobs.finished(), [i]);
            jobs.drain_finished(|a| assert_eq!(i, a));
        }
        // A second job must see the first, including when it has
        // exactly the same key.
        jobs.register(1, JobItem::Token(1));
        jobs.register(1, JobItem::Token(1));
        jobs.register(1, JobItem::Token(2));
        jobs.deregister(1, &JobItem::Token(1));
        assert!(jobs.has_jobs(1));
        jobs.deregister(1, &JobItem::Token(2));
        assert_eq!(jobs.finished(), [1]);
    }

    #[test]
    fn resumed_singletons_match_ordered_completion_sets() {
        let mut state = JobAccounting::default();
        let mut pending = [0u8; 16];
        let mut finished = Vec::new();
        let mut seed = 32u64;
        for i in 0..24_000 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let addr = if i % 5 == 0 {
                finished.last().copied().unwrap_or(0)
            } else {
                (seed >> 60) as usize
            };
            let next = 1 << ((seed >> 42) & 7);
            let item = JobItem::Token(next as usize);
            match (seed >> 30) & 31 {
                0 => {
                    state.cleanup(&[addr as u64]);
                    pending[addr] = 0;
                    finished.retain(|&a| a != addr);
                }
                1..=13 => {
                    state.register(addr as u64, item);
                    pending[addr] |= next;
                    finished.retain(|&a| a != addr);
                }
                _ => {
                    state.deregister(addr as u64, &item);
                    pending[addr] &= !next;
                    if pending[addr] == 0 && !finished.contains(&addr) {
                        finished.push(addr);
                    }
                }
            }
            assert!(state.completions().eq(finished.iter().map(|&a| a as u64)));
            for (a, &mask) in pending.iter().enumerate() {
                assert_eq!(state.has_jobs(a as u64), mask != 0);
            }
        }
    }

    #[test]
    fn accounting_preserves_high_bits_and_job_types() {
        let base = 0xffff_ffff_0000_0000;
        let mut job = JobRec::new(base + 3, base + 1, JK_FAKERET);
        let seed = JobItem::of(&job);
        assert!(matches!(seed, JobItem::Start { .. }));
        job.job_type = JobType::CompleteScanning;
        assert_ne!(seed, JobItem::of(&job));
        job.job_type = JobType::Normal;
        job.set_src(Some(SrcNode {
            addr: base,
            size: 3,
            node: NodeRef::Id(0, false),
        }));
        job.set_last_addr(Some(base));
        job.set_src_ins_addr(Some(base + 1));
        job.set_src_stmt_idx(Some(-2));
        let first = JobItem::of(&job);
        assert!(matches!(first, JobItem::Edge { .. }));
        job.set_returning_source(Some(base));
        let second = JobItem::of(&job);
        assert_ne!(first, second);
        assert!(matches!(second, JobItem::Edge { .. }));
        job.set_returning_source(Some(0));
        assert_ne!(second, JobItem::of(&job));
        assert!(matches!(JobItem::of(&job), JobItem::Other(_)));
        job.set_returning_source(None);
        job.addr = 3;
        assert_ne!(first, JobItem::of(&job));
        assert!(matches!(JobItem::of(&job), JobItem::Other(_)));
    }

    #[test]
    fn scanner_sites_preserve_job_keys_when_detached_or_expanded() {
        let addr = u64::MAX - 8;
        let id = crate::cfg::graph::node_id(4095, (1 << 20) - 1);
        for (size, ins, stmt, compact) in [
            (14, Some(3), -2, true),
            (255, Some(addr), i64::from(i8::MIN), true),
            (255, Some(addr.wrapping_add(255)), i64::from(i8::MAX), true),
            (255, Some(addr), i64::from(i8::MAX) + 1, false),
            (256, Some(addr), -2, false),
            (65535, Some(addr), i64::from(i16::MIN), false),
            (65536, Some(addr), 0, false),
            (-1, Some(0), 0, false),
            (8, None, 0, false),
            (8, Some(addr - 1), 0, false),
            (8, Some(addr), i64::MAX, false),
        ] {
            let node = SrcNode {
                addr,
                size,
                node: NodeRef::Id(id, false),
            };
            let mut job =
                JobRec::from_block(1, addr, JK_FAKERET, node, ins, stmt, DeferredEdges::None);
            let mut full = JobRec::new(1, addr, JK_FAKERET);
            full.set_src(Some(node));
            full.set_last_addr(Some(addr));
            full.set_src_ins_addr(ins);
            full.set_src_stmt_idx(Some(stmt));
            job.func_edges = DeferredEdges::FakeRet {
                caller_row: u32::MAX,
                callee: 0,
                confirmed: false,
            };
            full.set_returning_source(Some(0));
            assert_eq!(job.key(), full.key());
            assert_eq!(JobItem::of(&job), JobItem::of(&full));
            job.node_refs_mut(2).for_each(drop);
            assert_eq!(matches!(job.site, JobSite::Block { .. }), compact);
            *job.node_refs_mut(id).next().unwrap() = NodeRef::Orphan(42, false);
            assert_eq!(job.src().unwrap().node, NodeRef::Orphan(42, false));
            assert_eq!(job.key(), full.key());
            job.set_gp(Some(u64::MAX));
            full.set_gp(Some(u64::MAX));
            assert_eq!(job.key(), full.key());
        }
    }

    #[test]
    fn python_edge_changes_preserve_returning_source() {
        Python::initialize();
        Python::attach(|py| {
            let scan = Bound::new(py, ScanState::py_new(None)).unwrap();
            for confirmed in [true, false] {
                let mut rec = JobRec::new(10, 2, JK_FAKERET);
                rec.func_edges = DeferredEdges::FakeRet {
                    caller_row: u32::MAX,
                    callee: u64::MAX,
                    confirmed,
                };
                let job = ScanState::emit(&scan, rec).unwrap();
                let mut job = job.borrow_mut(py);
                let edges = job.func_edges(py).unwrap().unwrap();
                assert_eq!(edges.bind(py).len(), 1 + usize::from(confirmed));
                assert_eq!(job.returning_source(), Some(u64::MAX));
                job.set_func_edges(None);
                assert_eq!(job.returning_source(), Some(u64::MAX));
                job.set_func_edges(Some(edges.bind(py).extract().unwrap()));
                assert_eq!(job.returning_source(), Some(u64::MAX));
            }
        });
    }

    #[test]
    fn wide_source_ids_keep_the_full_location() {
        for id in [
            crate::cfg::graph::node_id(4096, 1),
            crate::cfg::graph::node_id(1, 1 << 20),
            u64::MAX,
        ] {
            let node = SrcNode {
                addr: 7,
                size: 6,
                node: NodeRef::Id(id, false),
            };
            let job = JobRec::from_block(5, 7, JK_BORING, node, Some(9), -2, DeferredEdges::None);
            assert!(matches!(job.site, JobSite::Explicit(_)));
            assert_eq!(job.src().unwrap().node, node.node);
            Python::initialize();
            Python::attach(|py| {
                let mut state = ScanState::py_new(None);
                let key = job.key();
                state.push_job(job);
                let orphan = py.None();
                state.orphan_node(id ^ 1, orphan.bind(py));
                assert_eq!(state.queue[0].src().unwrap().node, node.node);
                state.orphan_node(id, orphan.bind(py));
                assert_eq!(
                    state.queue[0].src().unwrap().node,
                    NodeRef::Orphan(0, false)
                );
                assert_eq!(state.queue[0].key(), key);
            });
        }
    }

    #[test]
    fn source_identity_preserves_extremes_and_ignores_location() {
        assert!(size_of::<Option<SrcNode>>() <= 32);
        assert!(size_of::<JobRec>() <= 64);
        for flag in [true, false] {
            let mut src = SrcNode {
                addr: u64::MAX,
                size: i64::MIN,
                node: NodeRef::Unbound(flag),
            };
            let identity = src.key();
            assert_eq!(identity, (u64::MAX, i64::MIN, flag));
            src.node = NodeRef::Id(u64::MAX, src.node.simproc());
            assert!(src.node.same_location(NodeRef::Id(u64::MAX, !flag)));
            assert_eq!(src.key(), identity);
            src.node = NodeRef::Orphan(u32::MAX, src.node.simproc());
            assert_eq!(src.key(), identity);
            assert!(!src.node.same_location(NodeRef::Id(u32::MAX as u64, flag)));
        }
    }

    #[test]
    fn edge_accounting_preserves_job_identity() {
        let mut job = JobRec::new(0x1234, 0x1000, JK_FAKERET);
        job.set_src(Some(SrcNode {
            addr: 0x1000,
            size: 5,
            node: NodeRef::Id(1, false),
        }));
        job.set_last_addr(Some(0x1000));
        job.set_src_ins_addr(Some(0x1003));
        job.set_src_stmt_idx(Some(-2));
        let first = JobItem::of(&job);
        assert!(matches!(first, JobItem::Edge { .. }));
        job.site.edit().src.as_mut().unwrap().node = NodeRef::Orphan(0, false);
        assert_eq!(first, JobItem::of(&job));
        job.set_returning_source(Some(0));
        assert_ne!(first, JobItem::of(&job));
        job.set_returning_source(None);
        job.set_src_stmt_idx(Some(i64::from(u32::MAX) - 1));
        assert_ne!(first, JobItem::of(&job));
        job.set_src_stmt_idx(Some(-2));
        job.set_gp(Some(0));
        assert_ne!(first, JobItem::of(&job));
        job.set_gp(None);
        job.set_last_addr(Some(0));
        assert_ne!(first, JobItem::of(&job));
    }

    #[test]
    fn queue_membership_keeps_sparse_and_high_addresses() {
        let base = 0xffff_ffff_8100_0000;
        let mut set = ScanAddresses::default();
        for addr in [base, base + 7, base - 1, 0] {
            assert!(set.insert(addr));
        }
        set.enable_dense(base, base + 8);
        assert!(set.insert(base + 8));
        for addr in [0, base - 1, base, base + 7, base + 8] {
            assert!(set.contains(&addr));
            assert!(!set.insert(addr));
        }
        set.remove(&base);
        set.remove(&base);
        set.remove(&0);
        let mut addresses: Vec<_> = set.iter().collect();
        addresses.sort_unstable();
        assert_eq!(set.len(), 3);
        assert_eq!(addresses, [base - 1, base + 7, base + 8]);
    }

    #[test]
    fn ordered_map_has_dict_semantics() {
        let mut m: OrderedMap<u64, ()> = OrderedMap::default();
        for k in 0..100 {
            m.get_or_insert_with(k, || ());
        }
        for k in (0..100).step_by(2) {
            m.shift_remove(&k);
        }
        m.get_or_insert_with(4, || ());
        m.get_or_insert_with(5, || ());
        let keys: Vec<u64> = m.keys().copied().collect();
        assert_eq!(keys.len(), 51);
        assert_eq!(keys[0], 1);
        assert_eq!(*keys.last().unwrap(), 4);
        assert_eq!(m.keys().next_back().copied(), Some(4));
        assert_eq!(m.shift_remove(&4), Some(()));
        assert_eq!(m.key_at(m.slot_count() - 1), Some(99));
        m.clear();
        assert_eq!(m.slot_count(), 0);
        assert!(m.is_empty());
    }

    #[test]
    fn small_int_set_order() {
        // a set of small ints iterates in slot order: by value modulo the table size
        assert_eq!(cpython_set_order(&[5, 1, 3]), vec![1, 2, 0]);
        // list(set) after adding 5, 13, 21, 2**40, 7, 1 on CPython 3.14
        let hashes: Vec<i64> = [5u64, 13, 21, 1 << 40, 7, 1]
            .iter()
            .map(|&v| py_hash_u64(v))
            .collect();
        assert_eq!(cpython_set_order(&hashes), vec![3, 5, 0, 4, 1, 2]);
        assert_eq!(py_hash_u64(u64::MAX), 7);
        assert_eq!(py_hash_u64((1 << 61) - 1), 0);
    }

    #[test]
    fn tuple_hash_matches_cpython() {
        // hash((1, None, 3, 4)) on CPython 3.14
        let h = py_hash_tuple(&[py_hash_u64(1), PY_HASH_NONE, py_hash_u64(3), py_hash_u64(4)]);
        assert_eq!(h, -5408450541753567386);
    }

    #[test]
    fn jumpkinds_follow_the_vex_enum() {
        assert_eq!(jk_intern("Ijk_Boring"), JK_BORING);
        assert_eq!(jk_intern("Ijk_Call"), JK_CALL);
        assert_eq!(jk_intern("Ijk_Ret"), JK_RET);
        assert_eq!(jk_intern("Ijk_FakeRet"), JK_FAKERET);
        assert_eq!(jk_intern("Ijk_Exception"), JK_EXCEPTION);
        assert_eq!(jk_from_vex(IJK_INVALID + 2), JK_CALL);
        let x = jk_intern("Ijk_Something");
        assert_eq!(jk_name(x), "Ijk_Something");
    }
}
