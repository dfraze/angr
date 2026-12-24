//! Packed, segmented storage for the whole-program CFG graph (`CFGModel.graph`).
//!
//! Exposed as `angr.rustylib.cfg.graph.CfgGraph`. Nodes are `(addr, size)` keys; the owning Python `SpillingCFG`
//! maps its block keys onto node ids. The graph is partitioned into address-window segments (`addr >> shift`);
//! a node id packs `(segment slot, local index)` into one u64. Each segment is a self-contained
//! `SegGraph`: an edge whose endpoints lie in two segments is stored in both, the foreign endpoint being
//! represented by a proxy node keyed by its id, so that every query needs only the node's own segment.
//!
//! Segments can be paged: with a backend attached, resident segments are kept under a byte budget (LRU), dirty
//! segments are written back as postcard blobs on eviction and reloaded on demand. Without a backend every
//! segment stays resident and the layout costs nothing beyond the slot indirection.
//!
//! Node and edge iteration order is global insertion order (nodes) x insertion order (successors), exactly what
//! networkx produced. Ids are stable while a node lives; a removed node's local index may be reused.
//!
//! A live node also carries the `CFGNode` fields (function address, instruction sizes, flags) in its record;
//! strings and manually supplied block bytes live in per-segment side tables. The Python `CFGNode` is a view over
//! the record.

use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyMemoryView, PyString, PyType};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, TryLockError};
use std::time::Instant;

mod resident;
pub(crate) use resident::{WalkBlock, WalkEdge, WalkRows, WalkView};
mod queued;
mod seg_graph;
mod storage;

use seg_graph::{Adjacency, IN, OUT, SegGraph};

const FORMAT_VERSION: u8 = 3;
/// Version 2 blobs (graph structure only, node fields kept elsewhere) are upgraded on load.
const OLDEST_READABLE_VERSION: u8 = 2;

pub const BYTES_NONE: u8 = 0;
pub const BYTES_LOADER: u8 = 1;
pub const BYTES_MANUAL: u8 = 2;

/// Address, size, flags, instruction count, and presence of a SimProcedure name.
pub(crate) type NodeBrief = (u64, i64, u16, usize, bool);

const FLAG_CALL_DST: u16 = 1;
pub const FLAG_THUMB: u16 = 1 << 1;
pub const FLAG_SYSCALL: u16 = 1 << 2;
/// The node that `CFGModel.get_node(addr)` returns: the one that owns the block ID of its address.
const FLAG_BLOCK_ID: u16 = 1 << 9;
const NORET_SHIFT: u16 = 3;
const BYTES_SHIFT: u16 = 5;
const X87_SHIFT: u16 = 7;
const TWO_BITS: u16 = 3;
const NO_FUNC: u64 = u64::MAX;

pub const PRESENT_JUMPKIND: u8 = 1;
pub const PRESENT_INS_ADDR: u8 = 2;
pub const PRESENT_STMT_IDX: u8 = 4;

const NO_JK: u16 = u16::MAX;
const NO_INS_ADDR: u64 = u64::MAX;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Endpoints {
    Validate,
    Live,
    NewTarget,
}

const NO_STMT_IDX: i32 = i32::MIN;
const NIL: u32 = u32::MAX;
const NIL_ID: u64 = u64::MAX;
pub const DEFAULT_WINDOW_SHIFT: u32 = 20;

// --- records -----------------------------------------------------------------------------------

/// Presence bits as a fieldless enum so that `Option<EdgeRec>` gets a niche.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Present {
    P0 = 0,
    P1,
    P2,
    P3,
    P4,
    P5,
    P6,
    P7,
}

impl Present {
    const ALL: [Present; 8] = [
        Present::P0,
        Present::P1,
        Present::P2,
        Present::P3,
        Present::P4,
        Present::P5,
        Present::P6,
        Present::P7,
    ];

    fn from_bits(bits: u8) -> Present {
        Present::ALL[(bits & 7) as usize]
    }

    fn bits(self) -> u8 {
        self as u8
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EdgeRec {
    ins_addr: u64,
    stmt_idx: i32,
    jk: u16,
    present: Present,
}

/// Most CFG nodes have at most two adjacent blocks in either direction.
/// Mutators need an owned snapshot, but rarely need an allocation.
pub(crate) type IncidentEdges = SmallVec<[(u64, EdgeRec); 2]>;

impl EdgeRec {
    /// networkx `add_edge` semantics: passed attributes overwrite, others are kept.
    fn merge(&mut self, other: &EdgeRec) {
        let o = other.present.bits();
        if o & PRESENT_JUMPKIND != 0 {
            self.jk = other.jk;
        }
        if o & PRESENT_INS_ADDR != 0 {
            self.ins_addr = other.ins_addr;
        }
        if o & PRESENT_STMT_IDX != 0 {
            self.stmt_idx = other.stmt_idx;
        }
        self.present = Present::from_bits(self.present.bits() | o);
    }

    fn has(&self, bit: u8) -> bool {
        self.present.bits() & bit != 0
    }

    /// The jumpkind code (`Store::jumpkind_str`), or None when the attribute is absent.
    pub fn jumpkind_code(&self) -> Option<u16> {
        self.has(PRESENT_JUMPKIND).then_some(self.jk)
    }

    /// The presence bits (`PRESENT_*`).
    pub fn present_bits(&self) -> u8 {
        self.present.bits()
    }

    /// `data.get("ins_addr")`
    pub fn ins_addr_opt(&self) -> Option<u64> {
        (self.has(PRESENT_INS_ADDR) && self.ins_addr != NO_INS_ADDR).then_some(self.ins_addr)
    }

    /// `data.get("stmt_idx")`
    pub fn stmt_idx_opt(&self) -> Option<i64> {
        (self.has(PRESENT_STMT_IDX) && self.stmt_idx != NO_STMT_IDX).then_some(self.stmt_idx as i64)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NodeRec {
    Live {
        addr_lo: u32,
        size: i32,
        /// Next live node with the same address (intrusive list headed by `Segment::by_addr`).
        next_at_addr: u32,
        /// Index into `Store::order`.
        seq: u32,
        /// Instruction-size bytes: a slice of `Segment::ins_pool`.
        ins_off: u32,
        ins_len: u32,
        /// Function address (`NO_FUNC`: None).
        func: u64,
        /// Base address of the instruction address list.
        ins_base: u64,
        /// `FLAG_*` bits, the no_ret tri-state and the bytes mode.
        flags: u16,
    },
    /// Stand-in for a node of another segment that an edge of this segment touches.
    Proxy { slot: u32, local: u32 },
}

/// Blob format 2 record.
#[derive(Clone, Copy, Deserialize)]
enum NodeRecV2 {
    Live {
        addr_lo: u32,
        size: i32,
        next_at_addr: u32,
        seq: u32,
        call_dst: bool,
    },
    Proxy {
        slot: u32,
        local: u32,
    },
}

impl NodeRecV2 {
    fn upgrade(self) -> NodeRec {
        match self {
            NodeRecV2::Live {
                addr_lo,
                size,
                next_at_addr,
                seq,
                call_dst,
            } => NodeRec::Live {
                addr_lo,
                size,
                next_at_addr,
                seq,
                ins_off: 0,
                ins_len: 0,
                func: NO_FUNC,
                ins_base: 0,
                flags: call_dst as u16,
            },
            NodeRecV2::Proxy { slot, local } => NodeRec::Proxy { slot, local },
        }
    }
}

const _: () = assert!(std::mem::size_of::<Option<EdgeRec>>() == 16);
// Only the resident graph uses these narrow records. NodeRec stays
// the self-contained wire representation for old and new snapshots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Vertex {
    Live {
        addr_lo: u32,
        size: i32,
        seq: u32,
        ins_off: u32,
        ins_len: u8,
        func: u32,
        flags: u16,
    },
    // Only used while restoring holes from the on-disk node array.
    Reserved,
}
const _: () = assert!(std::mem::size_of::<Option<Vertex>>() <= 24);

// Most functions and blocks share the high half of their address.
// Preserve both reserved low halves and every out-of-range owner in
// a sparse table. The public and serialized forms still use NO_FUNC.
const NO_OWNER: u32 = u32::MAX;
const WIDE_OWNER: u32 = u32::MAX - 1;
fn owner_code(base: u64, func: u64) -> u32 {
    if func == NO_FUNC {
        NO_OWNER
    } else if func >> 32 == base >> 32 {
        (func as u32).min(WIDE_OWNER)
    } else {
        WIDE_OWNER
    }
}

// Nonempty lists usually start at the block address. Empty lists
// normally have a zero base. Preserve every other (base, length)
// pair, including long blocks and mode-specific instruction addresses.
const WIDE_INS: u8 = u8::MAX;

fn instruction_code(addr: u64, base: u64, len: u32) -> u8 {
    match len {
        0 if base == 0 => 0,
        1..=254 if base == addr => len as u8,
        _ => WIDE_INS,
    }
}

/// The subset of a target node needed for a local scan edge. These values
/// are only valid until the scanner calls out to Python again.
#[derive(Clone, Copy)]
pub(crate) struct ScanNode {
    pub id: u64,
    pub size: u32,
    pub thumb: bool,
    pub ordinary: bool,
    pub x87: Option<bool>,
}

type ScanLookup = (Option<u32>, Option<(ScanNode, Option<u64>)>);

/// The ready scanner either revisits the first node at an address or
/// adds a new one. Hold the store borrow across the block checks so no
/// update can invalidate a negative lookup before insertion.
pub(crate) enum ScanEntry<'a> {
    Occupied(ScanNode, Option<u64>),
    Vacant(VacantScan<'a>),
}

pub(crate) struct VacantScan<'a> {
    store: &'a mut Store,
    addr: u64,
    slot: Option<u32>,
}

impl VacantScan<'_> {
    /// Insert the model node and assign its block ID under the same lock.
    pub(crate) fn insert(self, size: i64, fields: &NodeFields) -> SResult<u64> {
        // The successful lookup still pins this page. When nothing
        // grows, the add and block-ID claim are two consecutive touches
        // of the same resident segment with no intervening pager work.
        let id = if let Some(slot) = self.slot
            && self.store.active_walk.is_none()
            && self.store.resident_bytes <= self.store.budget
            && fields.compact()
            && let Ok(size) = i32::try_from(size)
        {
            let s = &mut *self.store;
            let (_, lo) = s.split_addr(self.addr);
            let seq = s.order.len() as u32;
            let seg = s.slots[slot as usize].edit(slot);
            let (local, unchanged) = seg
                .insert_compact(self.addr, lo, size, seq, fields, true)
                .expect("vacant address under exclusive store borrow");
            if unchanged {
                seg.update_flags(local, |flags| flags | FLAG_BLOCK_ID);
                s.tick += 2;
                seg.last_used = s.tick;
                return Ok(s.record_insertion(slot, local, lo, size));
            }
            // Growth can force a spill before the claim, even of the
            // page we just touched. Finish it with the original flags.
            s.tick += 1;
            seg.last_used = s.tick;
            let id = s.record_insertion(slot, local, lo, size);
            s.finish(&[slot])?;
            id
        } else {
            let (id, created) =
                self.store
                    .add_node_with(self.addr, size, Some(fields), self.slot)?;
            debug_assert!(created);
            id
        };
        // No other node at this address can own its block ID. Retain
        // set_block_id_node's second pager touch, including a possible
        // reload under a small budget, without probing the address map.
        let (slot, local) = split_id(id);
        self.store.ensure(&[slot])?;
        self.store
            .seg_mut(slot)
            .update_flags(local, |flags| flags | FLAG_BLOCK_ID);
        Ok(id)
    }
}

/// The `CFGNode` fields of a live node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeFields {
    pub func: Option<u64>,
    pub ins_base: u64,
    pub ins_sizes: Vec<u8>,
    pub thumb: bool,
    pub is_syscall: bool,
    pub no_ret: Option<bool>,
    /// `BYTES_NONE`, `BYTES_LOADER` (the loader's bytes, not stored) or `BYTES_MANUAL` (`manual_bytes`).
    pub bytes_mode: u8,
    pub manual_bytes: Option<Vec<u8>>,
    pub name: Option<String>,
    pub simprocedure_name: Option<String>,
    /// `CFGNode.uses_x87_stack`. None means unknown.
    pub uses_x87_stack: Option<bool>,
}

impl NodeFields {
    fn compact(&self) -> bool {
        self.name.is_none() && self.simprocedure_name.is_none() && self.manual_bytes.is_none()
    }
}

impl Default for NodeFields {
    /// What a bare `add_node` record reads as: `CFGNode`'s constructor defaults.
    fn default() -> Self {
        NodeFields {
            func: None,
            ins_base: 0,
            ins_sizes: Vec::new(),
            thumb: false,
            is_syscall: false,
            no_ret: Some(false),
            bytes_mode: BYTES_NONE,
            manual_bytes: None,
            name: None,
            simprocedure_name: None,
            uses_x87_stack: None,
        }
    }
}

/// The two bits of `uses_x87_stack`. Records written before the field existed have 0 there and read as unknown.
fn x87_bits(value: Option<bool>) -> u16 {
    match value {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    }
}

pub fn uses_x87_stack_of(flags: u16) -> Option<bool> {
    match (flags >> X87_SHIFT) & TWO_BITS {
        1 => Some(false),
        2 => Some(true),
        _ => None,
    }
}

fn pack_flags(f: &NodeFields) -> u16 {
    let no_ret: u16 = match f.no_ret {
        Some(false) => 0,
        Some(true) => 1,
        None => 2,
    };
    ((f.thumb as u16) << 1)
        | ((f.is_syscall as u16) << 2)
        | (no_ret << NORET_SHIFT)
        | ((f.bytes_mode as u16 & TWO_BITS) << BYTES_SHIFT)
        | (x87_bits(f.uses_x87_stack) << X87_SHIFT)
}

pub fn no_ret_of(flags: u16) -> Option<bool> {
    match (flags >> NORET_SHIFT) & TWO_BITS {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    }
}

pub fn bytes_mode_of(flags: u16) -> u8 {
    ((flags >> BYTES_SHIFT) & TWO_BITS) as u8
}

fn with_ins_off(rec: NodeRec, off: u32) -> NodeRec {
    match rec {
        NodeRec::Live {
            addr_lo,
            size,
            next_at_addr,
            seq,
            ins_len,
            func,
            ins_base,
            flags,
            ..
        } => NodeRec::Live {
            addr_lo,
            size,
            next_at_addr,
            seq,
            ins_off: off,
            ins_len,
            func,
            ins_base,
            flags,
        },
        p => p,
    }
}

#[inline]
pub(crate) fn node_id(slot: u32, local: u32) -> u64 {
    ((slot as u64) << 32) | local as u64
}

#[inline]
pub(crate) fn split_id(id: u64) -> (u32, u32) {
    ((id >> 32) as u32, id as u32)
}

// --- errors ------------------------------------------------------------------------------------

#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error("no node with id {0}")]
    NotLive(u64),
    #[error("CFG segment backend: {0}")]
    Backend(String),
    #[error("corrupt CfgGraph payload: {0}")]
    Corrupt(String),
    #[error("{0}")]
    Range(String),
}

impl From<StoreError> for PyErr {
    fn from(e: StoreError) -> PyErr {
        match e {
            StoreError::NotLive(_) => PyKeyError::new_err(e.to_string()),
            _ => PyValueError::new_err(e.to_string()),
        }
    }
}

type SResult<T> = Result<T, StoreError>;

/// `(id, addr, size, simprocedure_name)`
type NodeView = (u64, u64, i64, Option<String>);

// --- backends ----------------------------------------------------------------------------------

/// Where evicted segment blobs go. Keys are window numbers (`addr >> shift`).
pub trait SegmentBackend: Send + Sync {
    /// A backend that accepts shared byte buffers can consume a bounded batch
    /// without making another copy of every encoded segment.
    fn buffered_flush(&self) -> bool {
        false
    }

    /// Opt in only for opaque local storage. Export still uses the graph format.
    fn packed(&self) -> bool {
        false
    }
    fn get(&mut self, window: u64) -> SResult<Option<Vec<u8>>>;
    fn put(&mut self, window: u64, data: &[u8]) -> SResult<()>;
    /// Several puts as one unit: all of them or, on error, none.
    fn put_many(&mut self, items: &mut [(u64, Vec<u8>)]) -> SResult<()> {
        for (window, data) in items {
            self.put(*window, data)?;
        }
        Ok(())
    }
    fn delete(&mut self, window: u64) -> SResult<()>;
    fn delete_all(&mut self) -> SResult<()>;
}

#[derive(Default)]
pub struct MemoryBackend {
    blobs: FxHashMap<u64, Vec<u8>>,
}

impl MemoryBackend {
    pub fn len(&self) -> usize {
        self.blobs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.blobs.is_empty()
    }
}

impl SegmentBackend for MemoryBackend {
    fn get(&mut self, window: u64) -> SResult<Option<Vec<u8>>> {
        Ok(self.blobs.get(&window).cloned())
    }

    fn put(&mut self, window: u64, data: &[u8]) -> SResult<()> {
        self.blobs.insert(window, data.to_vec());
        Ok(())
    }

    fn delete(&mut self, window: u64) -> SResult<()> {
        self.blobs.remove(&window);
        Ok(())
    }

    fn delete_all(&mut self) -> SResult<()> {
        self.blobs.clear();
        Ok(())
    }
}

/// A Python object with `get(window) -> bytes | None`, `put(window, bytes)`, `put_many([(window, bytes), ...])`,
/// `delete(window)`, `delete_all()`.
struct PyBackend {
    obj: Py<PyAny>,
    use_buffers: bool,
    packed: bool,
}

/// Let LMDB consume the encoder's allocations directly. A view can outlive
/// the batch, so each allocation is owned by its Python buffer exporter.
#[pyclass(frozen, module = "angr.rustylib.cfg.graph")]
struct EncodedSegment(Vec<u8>);

#[pymethods]
impl EncodedSegment {
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut pyo3::ffi::Py_buffer,
        flags: std::ffi::c_int,
    ) -> PyResult<()> {
        let data = &slf.get().0;
        // SAFETY: CPython supplies the view. FillInfo owns a strong reference
        // to slf until PyBuffer_Release and rejects writable requests. The
        // frozen exporter never moves or mutates the backing allocation.
        let rc = unsafe {
            pyo3::ffi::PyBuffer_FillInfo(
                view,
                slf.as_ptr(),
                data.as_ptr().cast_mut().cast(),
                data.len() as isize,
                1,
                flags,
            )
        };
        if rc == -1 {
            return Err(PyErr::fetch(slf.py()));
        }
        Ok(())
    }
}

fn py_backend_err(e: PyErr) -> StoreError {
    StoreError::Backend(e.to_string())
}

impl SegmentBackend for PyBackend {
    fn buffered_flush(&self) -> bool {
        self.use_buffers
    }

    fn packed(&self) -> bool {
        self.packed
    }

    fn get(&mut self, window: u64) -> SResult<Option<Vec<u8>>> {
        Python::attach(|py| {
            let r = self
                .obj
                .bind(py)
                .call_method1(intern!(py, "get"), (window,))
                .map_err(py_backend_err)?;
            if r.is_none() {
                return Ok(None);
            }
            let b = r.cast::<PyBytes>().map_err(|e| py_backend_err(e.into()))?;
            Ok(Some(b.as_bytes().to_vec()))
        })
    }

    fn put(&mut self, window: u64, data: &[u8]) -> SResult<()> {
        Python::attach(|py| {
            self.obj
                .bind(py)
                .call_method1(intern!(py, "put"), (window, PyBytes::new(py, data)))
                .map_err(py_backend_err)?;
            Ok(())
        })
    }

    fn put_many(&mut self, items: &mut [(u64, Vec<u8>)]) -> SResult<()> {
        Python::attach(|py| {
            let list = PyList::empty(py);
            for (window, data) in items {
                let payload = if self.use_buffers {
                    let owner = Bound::new(py, EncodedSegment(std::mem::take(data)))
                        .map_err(py_backend_err)?;
                    PyMemoryView::from(owner.as_any())
                        .map_err(py_backend_err)?
                        .into_any()
                } else {
                    PyBytes::new(py, data).into_any()
                };
                list.append((*window, payload)).map_err(py_backend_err)?;
            }
            self.obj
                .bind(py)
                .call_method1(intern!(py, "put_many"), (list,))
                .map_err(py_backend_err)?;
            Ok(())
        })
    }

    fn delete(&mut self, window: u64) -> SResult<()> {
        Python::attach(|py| {
            self.obj
                .bind(py)
                .call_method1(intern!(py, "delete"), (window,))
                .map_err(py_backend_err)?;
            Ok(())
        })
    }

    fn delete_all(&mut self) -> SResult<()> {
        Python::attach(|py| {
            self.obj
                .bind(py)
                .call_method0(intern!(py, "delete_all"))
                .map_err(py_backend_err)?;
            Ok(())
        })
    }
}

// --- segments ----------------------------------------------------------------------------------

// Four lanes cover 32 code bytes, the same half byte of directory
// storage per code byte as one u32 per eight bytes. In an inline group
// the high five bits below ROW encode 31 - offset, so descending words
// give ascending addresses. The low 26 bits store value + 1. Empty
// lanes are zero and sort to the end, even after a start at offset 31.
//
// On a fifth start or a wide value, lane 0 points at a full-width row
// and lane 1 holds its occupancy mask. Sparse windows need no directory.
type HeadGroup = [u32; 4];
const GROUP: usize = 32;
#[derive(Clone, Default)]
pub(crate) struct AddressDirectory<const SORTED: bool> {
    sparse: FxHashMap<u32, u32>,
    direct: Box<[HeadGroup]>,
    rows: Vec<[u32; GROUP]>,
    occupied: usize,
}

type AddressHeads = AddressDirectory<true>;

impl<const SORTED: bool> AddressDirectory<SORTED> {
    const WIDTH: usize = 1 << DEFAULT_WINDOW_SHIFT;
    const BITS: u32 = GROUP.trailing_zeros();
    const MASK: u32 = GROUP as u32 - 1;
    const ROW: u32 = 1 << 31;
    const SHIFT: u32 = 31 - Self::BITS;
    const VALUE: u32 = (1 << Self::SHIFT) - 1;
    // Allocate at most 32 directory bytes per start on promotion.
    const PROMOTE: usize = Self::WIDTH / GROUP * size_of::<HeadGroup>() / 32;

    pub(crate) fn dense(width: usize) -> Self {
        // Keep the dense table bounded even for very large images.
        if width > 64 * 1024 * 1024 {
            return Self::default();
        }
        Self {
            direct: vec![[0; 4]; width.div_ceil(GROUP)].into_boxed_slice(),
            ..Default::default()
        }
    }

    fn len(&self) -> usize {
        self.sparse.len() + self.occupied
    }

    fn bytes(&self) -> usize {
        self.sparse.capacity() * 12
            + size_of_val(&*self.direct)
            + self.rows.capacity() * size_of::<[u32; GROUP]>()
    }

    fn tag(off: u32) -> u32 {
        (Self::MASK - off) << Self::SHIFT
    }

    fn unpack(word: u32) -> (u32, u32) {
        (Self::MASK - (word >> Self::SHIFT), (word & Self::VALUE) - 1)
    }

    #[inline]
    fn lookup(group: &HeadGroup, off: u32) -> Option<u32> {
        // Mask the payload in each lane before reduction. Masking after
        // the OR makes LLVM scalarize the inlined lookup on x86-64.
        // Only one matching lane can have a nonzero payload.
        let tag = Self::tag(off);
        let hits = group.map(|x| {
            if x & !Self::VALUE == tag {
                x & Self::VALUE
            } else {
                0
            }
        });
        let value = hits.into_iter().fold(0, |a, b| a | b);
        value.checked_sub(1)
    }

    fn entries(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.direct.iter().enumerate().flat_map(move |(i, group)| {
            let base = (i as u32) << Self::BITS;
            let mut lanes = group.iter();
            let mut mask = group[1];
            std::iter::from_fn(move || {
                if group[0] & Self::ROW == 0 {
                    let &word = lanes.next()?;
                    if word == 0 {
                        return None;
                    }
                    let (off, value) = Self::unpack(word);
                    return Some((base | off, value));
                }
                if mask == 0 {
                    return None;
                }
                let off = mask.trailing_zeros();
                mask &= mask - 1;
                let row = (group[0] & !Self::ROW) as usize;
                Some((base | off, self.rows[row][off as usize]))
            })
        })
    }

    /// Compact only when doing so can release space. A mostly full
    /// address window can cost more when expanded to a hash table.
    fn compact(&mut self) {
        self.sparse.shrink_to_fit();
        self.rows.shrink_to_fit();
        if self.direct.is_empty() || self.len() * 12 >= self.bytes() {
            return;
        }
        let mut sparse = FxHashMap::default();
        sparse.reserve(self.len());
        if sparse.capacity() * 12 >= self.bytes() {
            return;
        }
        sparse.extend(self.sparse.drain());
        sparse.extend(self.entries());
        self.rows = Vec::new();
        self.sparse = sparse;
        self.direct = Box::default();
        self.occupied = 0;
    }

    #[inline]
    pub(crate) fn get(&self, key: u32) -> Option<u32> {
        let Some(group) = self.direct.get((key >> Self::BITS) as usize) else {
            return self.sparse.get(&key).copied();
        };
        let off = key & Self::MASK;
        if group[0] & Self::ROW == 0 {
            return Self::lookup(group, off);
        }
        (group[1] & (1 << off) != 0).then(|| {
            let row = (group[0] & !Self::ROW) as usize;
            self.rows[row][off as usize]
        })
    }

    pub(crate) fn remove(&mut self, key: u32) {
        let Some(group) = self.direct.get_mut((key >> Self::BITS) as usize) else {
            self.sparse.remove(&key);
            return;
        };
        let off = key & Self::MASK;
        if group[0] & Self::ROW != 0 {
            let bit = 1 << off;
            self.occupied -= usize::from(group[1] & bit != 0);
            group[1] &= !bit;
        } else if let Some(i) = group
            .iter()
            .position(|&x| x != 0 && x & !Self::VALUE == Self::tag(off))
        {
            group[i..].rotate_left(1);
            group[group.len() - 1] = 0;
            self.occupied -= 1;
        }
    }

    #[cold]
    fn expand(group: &mut HeadGroup, rows: &mut Vec<[u32; GROUP]>) {
        let mut row = [0; GROUP];
        let mut mask = 0;
        for word in group.iter().copied().take_while(|&v| v != 0) {
            let (off, value) = Self::unpack(word);
            mask |= 1 << off;
            row[off as usize] = value;
        }
        *group = [Self::ROW | rows.len() as u32, mask, 0, 0];
        rows.push(row);
    }

    pub(crate) fn insert(&mut self, key: u32, value: u32) {
        self.put::<false>(key, value);
    }

    /// The caller already checked this address under the same exclusive borrow.
    pub(crate) fn insert_absent(&mut self, key: u32, value: u32) {
        debug_assert!(self.get(key).is_none());
        self.put::<true>(key, value);
    }

    fn put<const VACANT: bool>(&mut self, key: u32, value: u32) {
        let Some(group) = self.direct.get_mut((key >> Self::BITS) as usize) else {
            self.sparse.insert(key, value);
            return;
        };
        let off = key & Self::MASK;
        if group[0] & Self::ROW == 0 {
            if value < Self::VALUE {
                let tag = Self::tag(off);
                let incoming = tag | (value + 1);
                if !VACANT
                    && let Some(slot) = group
                        .iter_mut()
                        .find(|x| **x != 0 && **x & !Self::VALUE == tag)
                {
                    *slot = incoming;
                    return;
                }
                if group[3] == 0 {
                    if SORTED {
                        // The graph iterates addresses in order.
                        *group = crate::cfg::simd::insert_descending(*group, incoming);
                    } else {
                        // Owner lookups examine all lanes. The last one is
                        // empty, so a single shift leaves every entry visible.
                        *group = [incoming, group[0], group[1], group[2]];
                    }
                    self.occupied += 1;
                    return;
                }
            }
            Self::expand(group, &mut self.rows);
        }
        let bit = 1 << off;
        self.occupied += usize::from(group[1] & bit == 0);
        group[1] |= bit;
        let row = (group[0] & !Self::ROW) as usize;
        self.rows[row][off as usize] = value;
    }

    fn insert_new(&mut self, key: u32, create: impl FnOnce() -> u32) -> Option<u32> {
        if ((key >> Self::BITS) as usize) < self.direct.len() {
            if self.get(key).is_some() {
                return None;
            }
            let value = create();
            self.insert_absent(key, value);
            return Some(value);
        }
        let std::collections::hash_map::Entry::Vacant(at) = self.sparse.entry(key) else {
            return None;
        };
        let local = *at.insert(create());
        if self.direct.is_empty()
            && self.sparse.len() == Self::PROMOTE
            && self.sparse.keys().all(|&k| (k as usize) < Self::WIDTH)
        {
            self.promote();
        }
        Some(local)
    }

    #[cold]
    fn promote(&mut self) {
        self.direct = vec![[0; 4]; Self::WIDTH / GROUP].into_boxed_slice();
        for (k, local) in std::mem::take(&mut self.sparse) {
            self.insert_absent(k, local);
        }
    }

    fn keys(&self) -> impl Iterator<Item = u32> + '_ {
        self.sparse
            .keys()
            .copied()
            .chain(self.entries().map(|(k, _)| k))
    }
}

// Proxies already own the complete foreign ID. Index the local slot
// alone and compare the full ID in its page on a candidate match.
// A proxy must be unindexed before its slot can be recycled.
#[derive(Default, Clone)]
struct ProxyIndex {
    ids: hashbrown::HashTable<u32>,
    // Remote windows can only contain a proxy for a node that has
    // appeared in a cross-window edge. Track those endpoints with
    // their adjacency, so the worker never needs to touch a vertex.
    crossed: Vec<u64>,
    // Never infer the absence of a proxy after reloading a page.
    restored: usize,
}

impl ProxyIndex {
    #[inline]
    fn hash(id: u64) -> u64 {
        use std::hash::BuildHasher;
        rustc_hash::FxBuildHasher.hash_one(id)
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.ids.len()
    }

    fn bytes(&self) -> usize {
        self.ids.allocation_size() + self.crossed.capacity() * size_of::<u64>()
    }

    fn shrink_to_fit(&mut self, g: &Adjacency) {
        self.crossed.shrink_to_fit();
        self.ids
            .shrink_to_fit(|&i| Self::hash(g.foreign(i).expect("indexed proxy is live")));
    }
    fn get(&self, g: &Adjacency, id: u64) -> Option<u32> {
        self.ids
            .find(Self::hash(id), |&i| g.foreign(i) == Some(id))
            .copied()
    }
    fn remove(&mut self, g: &Adjacency, id: u64) -> Option<u32> {
        self.ids
            .find_entry(Self::hash(id), |&i| g.foreign(i) == Some(id))
            .ok()
            .map(|e| e.remove().0)
    }

    /// A newly allocated target cannot have an incoming proxy. Deleting
    /// a node also removes every remote proxy before reusing its slot.
    fn add_new(&mut self, g: &mut Adjacency, id: u64) -> u32 {
        debug_assert!(self.get(g, id).is_none());
        let local = g.add_proxy(id);
        self.ids.insert_unique(Self::hash(id), local, |&i| {
            Self::hash(g.foreign(i).expect("indexed proxy is live"))
        });
        local
    }

    fn resolve(&mut self, g: &mut Adjacency, id: u64) -> (u32, bool) {
        let entry = self.ids.entry(
            Self::hash(id),
            |&i| g.foreign(i) == Some(id),
            |&i| Self::hash(g.foreign(i).expect("indexed proxy is live")),
        );
        match entry {
            hashbrown::hash_table::Entry::Occupied(e) => (*e.get(), false),
            hashbrown::hash_table::Entry::Vacant(e) => {
                let local = g.add_proxy(id);
                e.insert(local);
                (local, true)
            }
        }
    }
}

impl ProxyIndex {
    /// Mark both ends, including the first edge into a newly
    /// allocated slot. A set bit can conservatively survive removals.
    #[inline]
    fn first_cross(&mut self, local: u32) -> bool {
        let Some(index) = (local as usize).checked_sub(self.restored) else {
            return false;
        };
        let i = index / 64;
        if i >= self.crossed.len() {
            self.crossed.resize(i + 1, 0);
        }
        let bit = 1u64 << (index % 64);
        let word = &mut self.crossed[i];
        let first = *word & bit == 0;
        *word |= bit;
        first
    }
    /// An edge to another window can grow three allocations. Check
    /// the actual allocation, which also accounts for the control bytes.
    #[inline]
    fn edge_proxy(
        &mut self,
        g: &mut Adjacency,
        foreign: u64,
        new_target: bool,
    ) -> (u32, bool, bool) {
        let fits = g.edge_fits() && g.proxy_fits();
        let (p, fresh) = if new_target {
            (self.add_new(g, foreign), true)
        } else {
            self.resolve(g, foreign)
        };
        (p, fresh, fits)
    }
}

impl Adjacency {
    /// The (src, dst) edge. Walks src's out-list and dst's in-list in lockstep; (src, dst) is unique, so
    /// this does not walk a hub's whole out-list.
    fn find(&self, src: u32, dst: u32) -> Option<u32> {
        let mut outs = self.edges(src, OUT);
        let mut ins = self.edges(dst, IN);
        // The heads share a compact row per node. A fresh source or destination
        // rules out the edge without fetching an unrelated edge page.
        if outs.is_empty() || ins.is_empty() {
            return None;
        }
        loop {
            let i = ins.next()?;
            let o = outs.next()?;
            if o.dst == dst {
                return Some(o.id);
            }
            if i.src == src {
                return Some(i.id);
            }
        }
    }

    /// Insert or merge. Returns true if the edge is new.
    fn put_edge(&mut self, src: u32, dst: u32, rec: EdgeRec) -> bool {
        match self.find(src, dst) {
            Some(e) => {
                let mut merged = self.rec(e).expect("live edge");
                merged.merge(&rec);
                self.set_rec(e, merged);
                false
            }
            None => {
                self.add_edge(src, dst, rec);
                true
            }
        }
    }

    #[inline]
    fn local_edge(&mut self, src: u32, dst: u32, rec: EdgeRec, fresh: bool) -> bool {
        if fresh {
            debug_assert!(self.find(src, dst).is_none());
            self.add_edge(src, dst, rec);
            true
        } else {
            self.put_edge(src, dst, rec)
        }
    }
}

// Both views borrow the same fields during ordinary insertion and
// while the adjacency pages belong to a scan worker.
struct EdgePage<'a> {
    g: &'a mut Adjacency,
    proxies: &'a mut ProxyIndex,
}

impl EdgePage<'_> {
    fn cross(
        self,
        mirror: EdgePage<'_>,
        src: u64,
        dst: u64,
        rec: EdgeRec,
        new_target: bool,
    ) -> (bool, bool) {
        let sl = split_id(src).1;
        let dl = split_id(dst).1;
        let out_bytes = self.proxies.bytes();
        let in_bytes = mirror.proxies.bytes();
        let first_src = self.proxies.first_cross(sl);
        let first_dst = mirror.proxies.first_cross(dl) || new_target;
        let (p, fresh, out_fits) = self.proxies.edge_proxy(self.g, dst, first_dst);
        let new = self.g.local_edge(sl, p, rec, fresh || first_src);
        let (p, _, in_fits) = mirror.proxies.edge_proxy(mirror.g, src, first_src);
        // New outgoing edges have no incoming mirror yet. Updates
        // still merge the supplied attributes on both pages.
        mirror.g.local_edge(p, dl, rec, new);
        (
            new,
            out_fits
                && in_fits
                && out_bytes == self.proxies.bytes()
                && in_bytes == mirror.proxies.bytes(),
        )
    }
}

#[derive(Clone, Default)]
struct Segment {
    g: resident::Topology,
    base: u64,
    /// addr_lo -> first live node at that address (chained through aliases).
    by_addr: AddressHeads,
    /// Foreign node id -> proxy local index.
    proxy_of: ProxyIndex,
    dirty: bool,
    last_used: u64,
    /// Cached `estimate_bytes()`; `Store::resident_bytes` is the sum over resident segments.
    bytes: usize,
    /// Instruction-size bytes of live nodes; stale slices are dropped when the segment is re-encoded.
    ins_pool: Vec<u8>,
    /// Pool slices are consecutive in node slot order since compaction.
    ordered_ins: bool,
    /// Side tables keyed by local index.
    wide_ins: FxHashMap<u32, (u64, u32)>,
    // Only earlier nodes of a same-address chain have a next link.
    aliases: hashbrown::HashMap<u32, u32, rustc_hash::FxBuildHasher>,
    wide_owners: hashbrown::HashMap<u32, u64, rustc_hash::FxBuildHasher>,
    names: FxHashMap<u32, String>,
    spnames: FxHashMap<u32, String>,
    manual: FxHashMap<u32, Vec<u8>>,
}

// Write sequences straight from the slot pages. The field layout matches
// SegPayload, including vacant node slots and both adjacency orders.
fn proxy_record(g: &SegGraph<Vertex>, i: usize) -> Option<NodeRec> {
    let (slot, local) = split_id(g.proxy_at(i)?);
    Some(NodeRec::Proxy { slot, local })
}

struct NodeRows<'a, const PACK: bool>(&'a Segment);

impl<const PACK: bool> Serialize for NodeRows<'_, PACK> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let g = &self.0.g;
        use serde::ser::SerializeSeq;
        let real = g.node_bound();
        let proxies = g.proxy_bound();
        let mut seq = serializer.serialize_seq(Some(real + proxies))?;
        let mut previous = storage::Nodes::default();
        for i in 0..real {
            let mut row = self.0.wire_node(i as u32);
            if PACK {
                previous.apply::<false>(self.0.base, &mut row);
                seq.serialize_element(&storage::Node::from(row))?;
            } else {
                seq.serialize_element(&row)?;
            }
        }
        for i in 0..proxies {
            let row = proxy_record(g, i);
            if PACK {
                seq.serialize_element(&storage::Node::from(row))?;
            } else {
                seq.serialize_element(&row)?;
            }
        }
        seq.end()
    }
}

struct EdgeRows<'a, const PACK: bool>(&'a SegGraph<Vertex>);

impl<const PACK: bool> Serialize for EdgeRows<'_, PACK> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(self.0.edge_count()))?;
        let real = self.0.node_bound();
        let mut previous = storage::Edges::default();
        self.0.visit_replay_order(|(a, b, r)| {
            let mut row = (self.0.wire_id(a, real), self.0.wire_id(b, real), r);
            if PACK {
                previous.apply::<false>(&mut row);
                seq.serialize_element(&storage::Edge::from(row))
            } else {
                seq.serialize_element(&row)
            }
        })?;
        seq.end()
    }
}

#[derive(Serialize, Deserialize)]
struct SegPayload<N = Option<NodeRec>, E = (u32, u32, EdgeRec)> {
    /// Node records in local-index order; `None` keeps a vacant slot so that ids stay stable.
    nodes: Vec<N>,
    /// `(src local, dst local, record)` in per-source insertion order.
    edges: Vec<E>,
    ins_pool: Vec<u8>,
    names: Vec<(u32, String)>,
    spnames: Vec<(u32, String)>,
    manual: Vec<(u32, Vec<u8>)>,
}

/// The leading field of `SegPayload`, for reading the node records of a blob without building its segment.
#[derive(Deserialize)]
struct SegNodesPrefix {
    nodes: Vec<Option<NodeRec>>,
}

/// How far the live nodes of a segment reach, measured from the base address of the segment's window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Reach {
    /// The largest `addr_lo + size` of a live node with a known size.
    end: u32,
    /// Largest known block size, used to bound searches for overlapping starts.
    max_size: u32,
    /// Whether a live node has an unknown size.
    unsized_node: bool,
}

impl Reach {
    fn add(&mut self, addr_lo: u32, size: i32) {
        match u32::try_from(size) {
            Ok(size) => {
                self.end = self.end.max(addr_lo.saturating_add(size));
                self.max_size = self.max_size.max(size);
            }
            Err(_) => self.unsized_node = true,
        }
    }

    fn of_recs<'a>(recs: impl Iterator<Item = &'a NodeRec>) -> Reach {
        let mut reach = Reach::default();
        for rec in recs {
            if let NodeRec::Live { addr_lo, size, .. } = rec {
                reach.add(*addr_lo, *size);
            }
        }
        reach
    }

    fn of_blob(data: &[u8]) -> SResult<Reach> {
        let (p, _) = postcard::take_from_bytes::<SegNodesPrefix>(data)
            .map_err(|e| StoreError::Corrupt(e.to_string()))?;
        Ok(Reach::of_recs(p.nodes.iter().flatten()))
    }
}

fn rec_has_func(rec: &NodeRec) -> bool {
    !matches!(rec, NodeRec::Live { func: NO_FUNC, .. })
}

fn blob_has_all_funcs(data: &[u8]) -> SResult<bool> {
    let (p, _) = postcard::take_from_bytes::<SegNodesPrefix>(data)
        .map_err(|e| StoreError::Corrupt(e.to_string()))?;
    Ok(p.nodes.iter().flatten().all(rec_has_func))
}

#[derive(Deserialize)]
struct SegPayloadV2 {
    nodes: Vec<Option<NodeRecV2>>,
    edges: Vec<(u32, u32, EdgeRec)>,
}

impl Segment {
    /// Insert a compact node, reporting whether all storage still fits
    /// in the page's existing allocation. A sparse index can grow even
    /// if both the node and instruction buffers have space.
    #[inline]
    fn insert_compact(
        &mut self,
        addr: u64,
        addr_lo: u32,
        size: i32,
        seq: u32,
        f: &NodeFields,
        vacant: bool,
    ) -> Option<(u32, bool)> {
        // An append inside a page usually leaves every allocation
        // unchanged. The address table may still promote or collide.
        let address_bytes = self.by_addr.bytes();
        let len = f.ins_sizes.len() as u32;
        let code = instruction_code(addr, f.ins_base, len);
        let func = owner_code(self.base, f.func.unwrap_or(NO_FUNC));
        let fits = code != WIDE_INS
            && func != WIDE_OWNER
            && self.g.node_fits()
            && f.ins_sizes.len() <= self.ins_pool.capacity() - self.ins_pool.len();
        let mut create = || {
            self.g.add_node(Vertex::Live {
                addr_lo,
                size,
                seq,
                ins_off: self.ins_pool.len() as u32,
                ins_len: code,
                func,
                flags: pack_flags(f),
            })
        };
        // The sparse path may need to promote the address table.
        let local =
            if vacant && ((addr_lo >> AddressHeads::BITS) as usize) < self.by_addr.direct.len() {
                let local = create();
                self.by_addr.insert_absent(addr_lo, local);
                Some(local)
            } else {
                self.by_addr.insert_new(addr_lo, create)
            };
        let local = local?;
        if func == WIDE_OWNER {
            self.wide_owners.insert(local, f.func.unwrap());
        }
        if code == WIDE_INS {
            self.wide_ins.insert(local, (f.ins_base, len));
        }
        self.ins_pool.extend_from_slice(&f.ins_sizes);
        let unchanged = fits && address_bytes == self.by_addr.bytes();
        Some((local, unchanged))
    }

    fn edge_page(&mut self) -> EdgePage<'_> {
        EdgePage {
            g: &mut self.g,
            proxies: &mut self.proxy_of,
        }
    }
    fn estimate_bytes(&self) -> usize {
        self.g.slot_bytes()
            + self.wide_ins.capacity() * 32
            + self.aliases.allocation_size()
            + self.wide_owners.allocation_size()
            + self.g.directory_bytes()
            + self.g.proxy_bytes()
            + self.g.attribute_bytes()
            + self.by_addr.bytes()
            + self.proxy_of.bytes()
            + self.ins_pool.capacity()
            + (self.names.len() + self.spnames.len()) * 64
            + self
                .manual
                .values()
                .map(|v| v.capacity() + 48)
                .sum::<usize>()
    }

    /// Visit the first live node at each start in [lo, hi]. Probe short ranges directly
    /// and scan the populated addresses for wide or sparse ranges.
    fn visit_starts(&self, lo: u32, hi: u32, mut visit: impl FnMut(u32, u32)) {
        if lo > hi {
            return;
        }
        if ((hi - lo) as usize) < self.by_addr.len() {
            for addr in lo..=hi {
                if let Some(local) = self.by_addr.get(addr) {
                    visit(addr, local);
                }
            }
        } else {
            for addr in self.by_addr.keys() {
                if (lo..=hi).contains(&addr)
                    && let Some(local) = self.by_addr.get(addr)
                {
                    visit(addr, local);
                }
            }
        }
    }

    fn reach(&self) -> Reach {
        let mut reach = Reach::default();
        for n in self.g.node_indices() {
            if let Some(Vertex::Live { addr_lo, size, .. }) = self.g.node(n) {
                reach.add(*addr_lo, *size);
            }
        }
        reach
    }

    fn flags(&self, local: u32) -> u16 {
        match self.g.node(local) {
            Some(Vertex::Live { flags, .. }) => *flags,
            _ => unreachable!("not a live node"),
        }
    }

    fn update_flags(&mut self, local: u32, f: impl FnOnce(u16) -> u16) {
        if let Some(Vertex::Live { flags, .. }) = self.g.node_mut(local) {
            *flags = f(*flags);
        }
    }

    #[inline]
    fn owner(&self, local: u32, code: u32) -> Option<u64> {
        match code {
            NO_OWNER => None,
            WIDE_OWNER => Some(self.wide_owners[&local]),
            lo => Some((self.base & !u64::from(u32::MAX)) | u64::from(lo)),
        }
    }
    fn func(&self, local: u32) -> Option<u64> {
        match self.g.node(local) {
            Some(Vertex::Live { func, .. }) => self.owner(local, *func),
            _ => None,
        }
    }

    fn set_func(&mut self, local: u32, value: Option<u64>) {
        let value = value.unwrap_or(NO_FUNC);
        let code = owner_code(self.base, value);
        if let Some(Vertex::Live { func, .. }) = self.g.node_mut(local) {
            if code == WIDE_OWNER {
                self.wide_owners.insert(local, value);
            } else if *func == WIDE_OWNER {
                self.wide_owners.remove(&local);
            }
            *func = code;
        }
    }

    fn ins_meta(&self, local: u32, addr_lo: u32, len: u8) -> (u64, u32) {
        match len {
            0 => (0, 0),
            WIDE_INS => self.wide_ins[&local],
            _ => (self.base | u64::from(addr_lo), u32::from(len)),
        }
    }

    fn wire_node(&self, local: u32) -> Option<NodeRec> {
        let &Vertex::Live {
            addr_lo,
            size,
            seq,
            ins_off,
            ins_len,
            func,
            flags,
            ..
        } = self.g.node(local)?
        else {
            return None;
        };
        let (ins_base, ins_len) = self.ins_meta(local, addr_lo, ins_len);
        Some(NodeRec::Live {
            addr_lo,
            size,
            next_at_addr: self.next_at_addr(local),
            seq,
            ins_off,
            ins_len,
            func: self.owner(local, func).unwrap_or(NO_FUNC),
            ins_base,
            flags,
        })
    }

    fn ins(&self, local: u32) -> (u64, &[u8]) {
        let Some(&Vertex::Live {
            addr_lo,
            ins_off,
            ins_len,
            ..
        }) = self.g.node(local)
        else {
            unreachable!("not a live node");
        };
        let (base, len) = self.ins_meta(local, addr_lo, ins_len);
        (
            base,
            &self.ins_pool[ins_off as usize..(ins_off + len) as usize],
        )
    }

    fn set_ins(&mut self, local: u32, base: u64, sizes: &[u8]) {
        let (cur_base, cur) = self.ins(local);
        if cur_base == base && cur == sizes {
            return;
        }
        let off = if cur.len() >= sizes.len() {
            // reuse the slice in place
            let off = match self.g.node(local) {
                Some(Vertex::Live { ins_off, .. }) => *ins_off,
                _ => unreachable!(),
            };
            self.ins_pool[off as usize..off as usize + sizes.len()].copy_from_slice(sizes);
            off
        } else {
            let off = self.ins_pool.len() as u32;
            self.ins_pool.extend_from_slice(sizes);
            off
        };
        if let Some(Vertex::Live {
            addr_lo,
            ins_off,
            ins_len,
            ..
        }) = self.g.node_mut(local)
        {
            *ins_off = off;
            let len = sizes.len() as u32;
            let code = instruction_code(self.base | u64::from(*addr_lo), base, len);
            if code == WIDE_INS {
                self.wide_ins.insert(local, (base, len));
            } else if *ins_len == WIDE_INS {
                self.wide_ins.remove(&local);
            }
            *ins_len = code;
        }
    }

    fn set_side(table: &mut FxHashMap<u32, String>, local: u32, value: Option<&str>) {
        match value {
            Some(v) => {
                table.insert(local, v.to_owned());
            }
            None => {
                table.remove(&local);
            }
        }
    }

    fn set_bytes(&mut self, local: u32, mode: u8, manual: Option<&[u8]>) {
        self.update_flags(local, |f| {
            (f & !(TWO_BITS << BYTES_SHIFT)) | ((mode as u16 & TWO_BITS) << BYTES_SHIFT)
        });
        match manual {
            Some(b) if mode == BYTES_MANUAL => {
                self.manual.insert(local, b.to_vec());
            }
            _ => {
                self.manual.remove(&local);
            }
        }
    }

    fn apply_fields(&mut self, local: u32, f: &NodeFields) {
        let kept = self.flags(local) & (FLAG_CALL_DST | FLAG_BLOCK_ID);
        let flags = pack_flags(f) | kept;
        self.set_func(local, f.func);
        self.update_flags(local, |_| flags);
        self.set_ins(local, f.ins_base, &f.ins_sizes);
        Self::set_side(&mut self.names, local, f.name.as_deref());
        Self::set_side(&mut self.spnames, local, f.simprocedure_name.as_deref());
        match &f.manual_bytes {
            Some(b) if f.bytes_mode == BYTES_MANUAL => {
                self.manual.insert(local, b.clone());
            }
            _ => {
                self.manual.remove(&local);
            }
        }
    }

    fn fields(&self, local: u32) -> NodeFields {
        let flags = self.flags(local);
        let (ins_base, sizes) = self.ins(local);
        NodeFields {
            func: self.func(local),
            ins_base,
            ins_sizes: sizes.to_vec(),
            thumb: flags & FLAG_THUMB != 0,
            is_syscall: flags & FLAG_SYSCALL != 0,
            no_ret: no_ret_of(flags),
            bytes_mode: bytes_mode_of(flags),
            manual_bytes: self.manual.get(&local).cloned(),
            name: self.names.get(&local).cloned(),
            simprocedure_name: self.spnames.get(&local).cloned(),
            uses_x87_stack: uses_x87_stack_of(flags),
        }
    }

    fn drop_side(&mut self, local: u32) {
        self.wide_owners.remove(&local);
        self.wide_ins.remove(&local);
        self.names.remove(&local);
        self.spnames.remove(&local);
        self.manual.remove(&local);
    }

    fn live(&self, local: u32) -> Option<&Vertex> {
        match self.g.node(local) {
            Some(n @ Vertex::Live { .. }) => Some(n),
            _ => None,
        }
    }

    fn is_live(&self, local: u32) -> bool {
        self.live(local).is_some()
    }

    fn live_fields(&self, local: u32) -> (u32, i32, u32, bool) {
        match self.g.node(local) {
            Some(Vertex::Live {
                addr_lo,
                size,
                seq,
                flags,
                ..
            }) => (*addr_lo, *size, *seq, *flags & FLAG_CALL_DST != 0),
            _ => unreachable!("not a live node"),
        }
    }

    fn set_call_dst(&mut self, local: u32, value: bool) {
        self.update_flags(local, |f| {
            if value {
                f | FLAG_CALL_DST
            } else {
                f & !FLAG_CALL_DST
            }
        });
    }

    fn next_at_addr(&self, local: u32) -> u32 {
        if self.aliases.is_empty() {
            NIL
        } else {
            self.aliases.get(&local).copied().unwrap_or(NIL)
        }
    }
    fn set_next_at_addr(&mut self, local: u32, value: u32) {
        if value == NIL {
            self.aliases.remove(&local);
        } else {
            self.aliases.insert(local, value);
        }
    }

    fn find_local(&self, addr_lo: u32, size: i32) -> Option<u32> {
        let mut cur = self.by_addr.get(addr_lo).unwrap_or(NIL);
        while cur != NIL {
            let (_, s, _, _) = self.live_fields(cur);
            if s == size {
                return Some(cur);
            }
            cur = self.next_at_addr(cur);
        }
        None
    }

    fn locals_at(&self, addr_lo: u32) -> Vec<u32> {
        let mut out = Vec::new();
        let mut cur = self.by_addr.get(addr_lo).unwrap_or(NIL);
        while cur != NIL {
            out.push(cur);
            cur = self.next_at_addr(cur);
        }
        out
    }

    /// The node at an address that owns the block ID.
    fn block_id_local(&self, addr_lo: u32) -> Option<u32> {
        let mut cur = self.by_addr.get(addr_lo).unwrap_or(NIL);
        while cur != NIL {
            if self.flags(cur) & FLAG_BLOCK_ID != 0 {
                return Some(cur);
            }
            cur = self.next_at_addr(cur);
        }
        None
    }

    /// Makes `owner` the only node at an address that owns the block ID; None leaves no owner.
    fn set_block_id_local(&mut self, addr_lo: u32, owner: Option<u32>) {
        let mut cur = self.by_addr.get(addr_lo).unwrap_or(NIL);
        while cur != NIL {
            let own = owner == Some(cur);
            self.update_flags(cur, |f| {
                if own {
                    f | FLAG_BLOCK_ID
                } else {
                    f & !FLAG_BLOCK_ID
                }
            });
            cur = self.next_at_addr(cur);
        }
    }

    fn link_addr(&mut self, local: u32, addr_lo: u32) {
        match self.by_addr.get(addr_lo) {
            None => {
                self.by_addr.insert(addr_lo, local);
            }
            Some(head) => {
                let mut cur = head;
                while self.next_at_addr(cur) != NIL {
                    cur = self.next_at_addr(cur);
                }
                self.set_next_at_addr(cur, local);
            }
        }
    }

    fn unlink_addr(&mut self, local: u32, addr_lo: u32) {
        let next = self.next_at_addr(local);
        let Some(head) = self.by_addr.get(addr_lo) else {
            return;
        };
        if head == local {
            if next == NIL {
                self.by_addr.remove(addr_lo);
            } else {
                self.by_addr.insert(addr_lo, next);
            }
        } else {
            let mut cur = head;
            while cur != NIL && self.next_at_addr(cur) != local {
                cur = self.next_at_addr(cur);
            }
            if cur != NIL {
                self.set_next_at_addr(cur, next);
            }
        }
        self.set_next_at_addr(local, NIL);
    }

    /// Local index standing for `foreign` (a node id of another segment), created on demand.
    fn proxy(&mut self, foreign: u64) -> (u32, bool) {
        self.proxy_of.resolve(&mut self.g, foreign)
    }

    /// Drop a proxy that no edge uses any more.
    fn gc_proxy(&mut self, p: u32) {
        if let Some(foreign) = self.g.foreign(p)
            && !self.g.has_edges(p)
        {
            let indexed = self.proxy_of.remove(&self.g, foreign);
            debug_assert_eq!(indexed, Some(p));
            self.g.remove_proxy(p);
        }
    }

    /// Resolve a neighbour local index to a node id, given this segment's slot.
    fn id_of_local(&self, slot: u32, local: u32) -> u64 {
        self.g
            .foreign(local)
            .unwrap_or_else(|| node_id(slot, local))
    }

    /// Successor locals in insertion order (the lists are newest-first).
    fn out_locals(&self, local: u32) -> Vec<u32> {
        let mut v: Vec<u32> = self.g.edges(local, OUT).map(|e| e.dst).collect();
        v.reverse();
        v
    }

    fn in_locals(&self, local: u32) -> Vec<u32> {
        let mut v: Vec<u32> = self.g.edges(local, IN).map(|e| e.src).collect();
        v.reverse();
        v
    }

    fn edge_rec(&self, e: u32) -> EdgeRec {
        self.g.rec(e).expect("live edge")
    }

    // SegGraph stores newest edges first. Reverse just the result,
    // keeping graph insertion order without an intermediate local-ID list.
    fn incident_edges(&self, slot: u32, local: u32, dir: usize) -> IncidentEdges {
        let mut edges: IncidentEdges = self
            .g
            .edges(local, dir)
            .map(|e| {
                let other = if dir == OUT { e.dst } else { e.src };
                (self.id_of_local(slot, other), self.g.record(e))
            })
            .collect();
        edges.reverse();
        edges
    }

    fn append_edges(&self, id: u64, slot: u32, local: u32, out: &mut Vec<(u64, u64, EdgeRec)>) {
        let start = out.len();
        out.extend(
            self.g
                .edges(local, OUT)
                .map(|e| (id, self.id_of_local(slot, e.dst), self.g.record(e))),
        );
        out[start..].reverse();
    }

    fn find(&self, src: u32, dst: u32) -> Option<u32> {
        self.g.find(src, dst)
    }

    fn rec(&self, src: u32, dst: u32) -> Option<EdgeRec> {
        self.find(src, dst).map(|e| self.edge_rec(e))
    }

    fn del_edge(&mut self, src: u32, dst: u32) -> Option<EdgeRec> {
        let e = self.find(src, dst)?;
        self.g.remove_edge(e)
    }

    fn to_payload(&self) -> SegPayload {
        let n = self.g.node_bound();
        // the pool is rewritten compactly, in local order
        let mut pool = Vec::with_capacity(self.ins_pool.len());
        let nodes = (0..n)
            .map(|i| {
                let rec = self.wire_node(i as u32)?;
                Some(match rec {
                    NodeRec::Live {
                        ins_off, ins_len, ..
                    } => {
                        let off = pool.len() as u32;
                        pool.extend_from_slice(
                            &self.ins_pool[ins_off as usize..(ins_off + ins_len) as usize],
                        );
                        with_ins_off(rec, off)
                    }
                    p => p,
                })
            })
            .chain((0..self.g.proxy_bound()).map(|i| proxy_record(&self.g, i)))
            .collect();
        fn sorted<V: Clone>(m: &FxHashMap<u32, V>) -> Vec<(u32, V)> {
            let mut v: Vec<(u32, V)> = m.iter().map(|(k, v)| (*k, v.clone())).collect();
            v.sort_by_key(|x| x.0);
            v
        }
        SegPayload {
            nodes,
            edges: self
                .g
                .edges_in_replay_order()
                .into_iter()
                .map(|(a, b, r)| (self.g.wire_id(a, n), self.g.wire_id(b, n), r))
                .collect(),
            ins_pool: pool,
            names: sorted(&self.names),
            spnames: sorted(&self.spnames),
            manual: sorted(&self.manual),
        }
    }

    fn from_payload(base: u64, p: SegPayload) -> SResult<Segment> {
        // Old blobs can interleave proxies with real nodes. Keep every
        // real node at its original index and reclaim any intervening
        // proxy positions as holes. Only live IDs escape the segment.
        let bound = p
            .nodes
            .iter()
            .rposition(|n| matches!(n, Some(NodeRec::Live { .. })))
            .map_or(0, |i| i + 1);
        let mut seg = Segment {
            base,
            g: resident::Topology::Local(SegGraph::with_capacity(bound, p.edges.len())),
            proxy_of: ProxyIndex {
                restored: bound,
                ..ProxyIndex::default()
            },
            ins_pool: p.ins_pool,
            names: p.names.into_iter().collect(),
            spnames: p.spnames.into_iter().collect(),
            manual: p.manual.into_iter().collect(),
            ..Segment::default()
        };
        let mut vacant = Vec::new();
        // per-address chains are kept verbatim (`next_at_addr`); a head is a live node nothing points to
        let mut pointed: Vec<bool> = vec![false; bound];
        for (i, &rec) in p.nodes.iter().enumerate() {
            if let Some(NodeRec::Live {
                addr_lo,
                size,
                seq,
                flags,
                func,
                next_at_addr,
                ins_off,
                ins_len,
                ins_base,
            }) = rec
            {
                if (ins_off as usize + ins_len as usize) > seg.ins_pool.len() {
                    return Err(StoreError::Corrupt("instruction sizes out of range".into()));
                }
                if next_at_addr != NIL {
                    let at = pointed
                        .get_mut(next_at_addr as usize)
                        .ok_or_else(|| StoreError::Corrupt("address chain out of range".into()))?;
                    *at = true;
                }
                let code = instruction_code(base | u64::from(addr_lo), ins_base, ins_len);
                let owner = owner_code(base, func);
                let id = seg.g.add_node(Vertex::Live {
                    addr_lo,
                    size,
                    seq,
                    flags,
                    func: owner,
                    ins_off,
                    ins_len: code,
                });
                debug_assert_eq!(id as usize, i);
                if next_at_addr != NIL {
                    seg.aliases.insert(id, next_at_addr);
                }
                if owner == WIDE_OWNER {
                    seg.wide_owners.insert(id, func);
                }
                if code == WIDE_INS {
                    seg.wide_ins.insert(id, (ins_base, ins_len));
                }
            } else {
                if i < bound {
                    vacant.push(seg.g.add_node(Vertex::Reserved));
                }
                if let Some(NodeRec::Proxy { slot, local }) = rec
                    && (slot == NIL || local == NIL || !seg.proxy(node_id(slot, local)).1)
                {
                    return Err(StoreError::Corrupt(
                        "invalid or duplicate segment proxy".into(),
                    ));
                }
            }
        }
        for (i, &is_pointed) in pointed.iter().enumerate() {
            if let Some(Vertex::Live { addr_lo, .. }) = seg.g.node(i as u32)
                && !is_pointed
            {
                seg.by_addr.insert(*addr_lo, i as u32);
            }
        }
        let endpoint =
            |g: &SegGraph<Vertex>, i: u32| match p.nodes.get(i as usize).copied().flatten() {
                Some(NodeRec::Live { .. }) => Some(i),
                Some(NodeRec::Proxy { slot, local }) => seg.proxy_of.get(g, node_id(slot, local)),
                None => None,
            };
        for (src, dst, rec) in p.edges {
            let (Some(src), Some(dst)) = (endpoint(&seg.g, src), endpoint(&seg.g, dst)) else {
                return Err(StoreError::Corrupt("edge endpoint is not a node".into()));
            };
            debug_assert!(seg.find(src, dst).is_none(), "duplicate edge");
            seg.g.add_edge(src, dst, rec);
        }
        for v in vacant.into_iter().rev() {
            seg.g.remove_node(v);
        }
        seg.bytes = seg.estimate_bytes();
        Ok(seg)
    }

    fn encode(&self) -> SResult<Vec<u8>> {
        self.encode_page(false)
    }

    fn encode_page(&self, packed: bool) -> SResult<Vec<u8>> {
        if !self.ordered_ins {
            return postcard::to_stdvec(&self.to_payload())
                .map_err(|e| StoreError::Corrupt(e.to_string()));
        }
        if packed {
            self.encode_rows::<true>()
        } else {
            self.encode_rows::<false>()
        }
    }

    fn encode_rows<const PACK: bool>(&self) -> SResult<Vec<u8>> {
        // After compaction no offsets need rebasing. Avoid constructing
        // second arrays of all graph records on every serialization worker.

        fn sorted<V>(m: &FxHashMap<u32, V>) -> Vec<(u32, &V)> {
            let mut items: Vec<_> = m.iter().map(|(&k, v)| (k, v)).collect();
            items.sort_unstable_by_key(|x| x.0);
            items
        }
        let fields = (
            NodeRows::<PACK>(self),
            EdgeRows::<PACK>(&self.g),
            &self.ins_pool,
            sorted(&self.names),
            sorted(&self.spnames),
            sorted(&self.manual),
        );
        let result = if PACK {
            postcard::to_stdvec(&(storage::PREFIX, fields))
        } else {
            postcard::to_stdvec(&fields)
        };
        result.map_err(|e| StoreError::Corrupt(e.to_string()))
    }

    fn decode(base: u64, data: &[u8]) -> SResult<Segment> {
        let p: SegPayload =
            postcard::from_bytes(data).map_err(|e| StoreError::Corrupt(e.to_string()))?;
        Segment::from_payload(base, p)
    }

    fn decode_v2(data: &[u8]) -> SResult<Segment> {
        let p: SegPayloadV2 =
            postcard::from_bytes(data).map_err(|e| StoreError::Corrupt(e.to_string()))?;
        Segment::from_payload(
            0,
            SegPayload {
                nodes: p
                    .nodes
                    .into_iter()
                    .map(|n| n.map(NodeRecV2::upgrade))
                    .collect(),
                edges: p.edges,
                ins_pool: Vec::new(),
                names: Vec::new(),
                spnames: Vec::new(),
                manual: Vec::new(),
            },
        )
    }
}

enum Slot {
    Resident(Box<Segment>),
    /// Undecoded blob not (yet) handed to a backend.
    Cold(Vec<u8>),
    /// Held by the backend.
    Evicted,
}

impl Slot {
    // The store must invalidate any outstanding walk before editing.
    fn edit(&mut self, slot: u32) -> &mut Segment {
        match self {
            Slot::Resident(s) => {
                s.dirty = true;
                s.ordered_ins = false;
                s
            }
            _ => panic!("segment {slot} is not resident"),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub loads: u64,
    pub evictions: u64,
    pub writebacks: u64,
    /// Backend `put`/`put_many` calls.
    pub put_batches: u64,
    /// Nanoseconds in segment encode, decode, backend get and backend put.
    pub encode_ns: u64,
    pub decode_ns: u64,
    pub get_ns: u64,
    pub put_ns: u64,
}

/// Encoded blobs per backend `put_many` call, at most.
const PUT_BATCH_BYTES: usize = 64 << 20;

#[derive(Serialize, Deserialize)]
struct Header {
    shift: u32,
    slot_windows: Vec<u64>,
    order: Vec<u64>,
    n_live: usize,
    n_edges: usize,
    jumpkinds: Vec<String>,
}

// --- store -------------------------------------------------------------------------------------

// Executable windows typically form one short consecutive run. Directly
// index the low bits of their page numbers, retaining the full tag. Far
// mappings that collide (including externs) use the ordinary sparse map.
// Slots are stable across evictions and never removed individually.
#[derive(Clone)]
struct WindowIndex {
    primary: [(u64, u32); 64],
    overflow: FxHashMap<u64, u32>,
}
impl Default for WindowIndex {
    fn default() -> Self {
        Self {
            primary: [(0, NIL); 64],
            overflow: FxHashMap::default(),
        }
    }
}
impl WindowIndex {
    fn get(&self, window: &u64) -> Option<&u32> {
        let (key, value) = &self.primary[*window as usize % self.primary.len()];
        if value == &NIL {
            None
        } else if key == window {
            Some(value)
        } else {
            self.overflow.get(window)
        }
    }
    fn insert(&mut self, window: u64, slot: u32) {
        let at = window as usize % self.primary.len();
        let (key, value) = self.primary[at];
        if value == NIL || key == window {
            self.primary[at] = (window, slot);
        } else {
            self.overflow.insert(window, slot);
        }
    }
}
pub struct Store {
    shift: u32,
    windows: WindowIndex,
    slot_windows: Vec<u64>,
    slots: Vec<Slot>,
    /// The reach of each slot. It stays resident when the segment is evicted. A removed node does not lower it
    /// until the segment is loaded again. None for a cold segment that was not read yet.
    reach: Vec<Option<Reach>>,
    /// Node ids in insertion order; `NIL_ID` marks a removed node.
    order: Vec<u64>,
    n_live: usize,
    n_edges: usize,
    jumpkinds: Vec<String>,
    jk_index: FxHashMap<String, u16>,
    // Codes remain in first-seen order, including when restoring a store.
    common_jk: [u16; 3],
    jk_is_call: Vec<bool>,
    backend: Option<Box<dyn SegmentBackend>>,
    budget: usize,
    resident_bytes: usize,
    /// Cold and evicted slots, including those of a deserialized store.
    nonresident: usize,
    tick: u64,
    stats: Stats,
    // A new graph, copy or reload cannot reuse a scanner's coverage proof.
    trace_id: std::sync::Arc<()>,
    active_walk: Option<std::sync::Arc<resident::WalkClock>>,
    writer: Option<Box<queued::Writer>>,
    synchronous: bool,
}

/// A checked prefix of the graph's insertion log. Deleting a node leaves
/// a hole and a recycled slot is appended under a new sequence number.
/// Removing a traced address discards the proof on the membership side.
#[derive(Default, Clone)]
pub(crate) struct TracePrefix {
    store: Option<std::sync::Arc<()>>,
    end: usize,
    // Untraced nodes created by callbacks are often in other objects.
    // Use the ordinary graph index throughout the interval they span.
    unknown: Option<(u64, u64)>,
}

impl TracePrefix {
    fn matches(&self, graph: &Store) -> bool {
        self.store
            .as_ref()
            .is_some_and(|id| std::sync::Arc::ptr_eq(id, &graph.trace_id))
    }

    fn covers(&self, graph: &Store, end: usize) -> bool {
        self.end == end && self.matches(graph)
    }
}

impl Store {
    /// Validate additions made outside the ready loop without touching
    /// pager order. A traced block can be missing from the graph, so this
    /// implication only works in the negative direction.
    pub(crate) fn check_trace(&self, traced: &mut crate::cfg::jobs::ScanAddresses) {
        if !self.all_resident() {
            return;
        }
        let prefix = &mut traced.covered;
        if !prefix.matches(self) {
            prefix.store = Some(self.trace_id.clone());
            prefix.end = 0;
            prefix.unknown = None;
        }
        let mut end = prefix.end;
        for &id in &self.order[end..] {
            if id != NIL_ID {
                let (slot, local) = split_id(id);
                let seg = self.seg(slot);
                let Some(&Vertex::Live { addr_lo, .. }) = seg.g.node(local) else {
                    break;
                };
                let addr = seg.base | u64::from(addr_lo);
                if !traced.contains(&addr) {
                    let (lo, hi) = traced.covered.unknown.get_or_insert((addr, addr));
                    *lo = (*lo).min(addr);
                    *hi = (*hi).max(addr);
                }
            }
            end += 1;
        }
        traced.covered.end = end;
    }

    /// Advance past one known insertion. If anything else was added since
    /// the last check, leave that tail for the next validation.
    pub(crate) fn trace_insertion(
        &self,
        traced: &mut crate::cfg::jobs::ScanAddresses,
        id: u64,
        addr: u64,
    ) {
        traced.insert(addr);
        let prefix = &mut traced.covered;
        if prefix.covers(self, self.order.len().wrapping_sub(1)) && self.order.last() == Some(&id) {
            prefix.end += 1;
        }
    }

    fn can_skip_probe(&self, prefix: &TracePrefix, addr: u64) -> bool {
        prefix.covers(self, self.order.len())
            && self.all_resident()
            && prefix.unknown.is_none_or(|(lo, hi)| addr < lo || addr > hi)
    }

    pub(crate) fn ready_entry(
        &mut self,
        addr: u64,
        hint: Option<u32>,
        traced: &crate::cfg::jobs::ScanAddresses,
    ) -> SResult<(ScanEntry<'_>, bool)> {
        let visited = traced.contains(&addr);
        if visited || !self.can_skip_probe(&traced.covered, addr) {
            return Ok((self.scan_entry(addr, hint)?, visited));
        }
        // Preserve the same pager touches as lookup_with_hint.
        let (window, lo) = self.split_addr(addr);
        let slot = self.windows.get(&window).copied();
        if let Some(slot) = slot {
            self.ensure(&[slot])?;
            debug_assert!(self.seg(slot).by_addr.get(lo).is_none());
        }
        Ok((
            ScanEntry::Vacant(VacantScan {
                store: self,
                addr,
                slot,
            }),
            false,
        ))
    }
}

impl Store {
    pub fn new(shift: u32) -> Store {
        Store {
            shift,
            windows: WindowIndex::default(),
            slot_windows: Vec::new(),
            slots: Vec::new(),
            reach: Vec::new(),
            order: Vec::new(),
            n_live: 0,
            n_edges: 0,
            jumpkinds: Vec::new(),
            jk_index: FxHashMap::default(),
            common_jk: [NO_JK; 3],
            jk_is_call: Vec::new(),
            backend: None,
            budget: usize::MAX,
            resident_bytes: 0,
            nonresident: 0,
            tick: 0,
            stats: Stats::default(),
            trace_id: Default::default(),
            active_walk: None,
            writer: None,
            synchronous: false,
        }
    }

    pub fn shift(&self) -> u32 {
        self.shift
    }

    pub fn stats(&self) -> Stats {
        self.stats
    }

    pub fn is_paged(&self) -> bool {
        self.backend.is_some()
    }

    pub fn budget(&self) -> usize {
        self.budget
    }

    pub fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }

    pub fn resident_segments(&self) -> usize {
        self.slots.len() - self.nonresident
    }

    pub fn segment_count(&self) -> usize {
        self.slots.len()
    }

    // --- jumpkinds -------------------------------------------------------------------------------

    fn intern_jk(&mut self, jk: Option<&str>) -> u16 {
        let Some(jk) = jk else { return NO_JK };
        let common = match jk {
            "Ijk_Boring" => Some(0),
            "Ijk_Call" => Some(1),
            "Ijk_FakeRet" => Some(2),
            _ => None,
        };
        if let Some(slot) = common {
            let i = self.common_jk[slot];
            if i != NO_JK {
                return i;
            }
        } else if let Some(&i) = self.jk_index.get(jk) {
            return i;
        }
        let i = self.jumpkinds.len() as u16;
        if let Some(slot) = common {
            self.common_jk[slot] = i;
        }
        self.jumpkinds.push(jk.to_owned());
        self.jk_index.insert(jk.to_owned(), i);
        self.jk_is_call
            .push(jk == "Ijk_Call" || jk.starts_with("Ijk_Sys"));
        i
    }

    fn rec_is_call(&self, e: &EdgeRec) -> bool {
        e.jk != NO_JK && self.jk_is_call[e.jk as usize]
    }

    /// `add_edge(src, dst, **data)` with the attributes of an existing edge record.
    pub fn add_edge_like(&mut self, src: u64, dst: u64, rec: &EdgeRec) -> SResult<bool> {
        // Edges being redirected within this store already have its jumpkind code.
        self.finish_edges();
        self.put_edge_rec(src, dst, *rec, None, Endpoints::Validate)
            .map(Option::unwrap)
    }

    pub fn jumpkind_str(&self, jk: u16) -> Option<&str> {
        (jk != NO_JK).then(|| self.jumpkinds[jk as usize].as_str())
    }

    /// Whether an in-edge of node `id` has the jumpkind `jk`.
    pub fn has_in_edge_with_jumpkind(&mut self, id: u64, jk: &str) -> SResult<bool> {
        let Some(&j) = self.jk_index.get(jk) else {
            return Ok(false);
        };
        let (slot, local) = self.check_live_loaded(id)?;
        let seg = self.seg(slot);
        Ok(seg.g.edges(local, IN).any(|e| seg.g.record(e).jk == j))
    }

    // --- residency -------------------------------------------------------------------------------

    fn slot_for(&mut self, window: u64) -> u32 {
        if let Some(&s) = self.windows.get(&window) {
            return s;
        }
        // A writer owns the heads of exactly the old segment set.
        self.finish_edges();
        self.finish_walk();
        let s = self.slots.len() as u32;
        self.windows.insert(window, s);
        self.slot_windows.push(window);
        let seg = Segment {
            base: window << self.shift,
            last_used: self.tick,
            ..Segment::default()
        };
        self.resident_bytes += seg.bytes;
        self.slots.push(Slot::Resident(Box::new(seg)));
        self.reach.push(Some(Reach::default()));
        s
    }

    fn base(&self, slot: u32) -> u64 {
        self.slot_windows[slot as usize] << self.shift
    }

    fn split_addr(&self, addr: u64) -> (u64, u32) {
        (
            addr >> self.shift,
            (addr & ((1u64 << self.shift) - 1)) as u32,
        )
    }

    fn seg(&self, slot: u32) -> &Segment {
        match &self.slots[slot as usize] {
            Slot::Resident(s) => s,
            _ => panic!("segment {slot} is not resident"),
        }
    }

    fn seg_mut(&mut self, slot: u32) -> &mut Segment {
        self.finish_walk();
        self.slots[slot as usize].edit(slot)
    }

    fn load(&mut self, slot: u32) -> SResult<()> {
        // a cold blob was never handed to the backend, so its segment must be written back on eviction
        let mut from_cold = false;
        let data = match &mut self.slots[slot as usize] {
            Slot::Resident(_) => return Ok(()),
            Slot::Cold(data) => {
                from_cold = true;
                std::mem::take(data)
            }
            Slot::Evicted => {
                let window = self.slot_windows[slot as usize];
                let backend = self.backend.as_mut().ok_or_else(|| {
                    StoreError::Backend("segment evicted without a backend".into())
                })?;
                let t0 = Instant::now();
                let data = backend.get(window)?;
                self.stats.get_ns += t0.elapsed().as_nanos() as u64;
                data.ok_or_else(|| StoreError::Backend(format!("segment {window:#x} missing")))?
            }
        };
        let t0 = Instant::now();
        let base = self.base(slot);
        let mut seg = if !from_cold
            && self.backend.as_ref().is_some_and(|b| b.packed())
            && let Some(bytes) = data.strip_prefix(&storage::PREFIX)
        {
            Segment::from_payload(base, storage::unpack(base, bytes)?)?
        } else {
            Segment::decode(base, &data)?
        };
        self.stats.decode_ns += t0.elapsed().as_nanos() as u64;
        seg.last_used = self.tick;
        seg.dirty = from_cold;
        self.reach[slot as usize] = Some(seg.reach());
        self.resident_bytes += seg.bytes;
        self.stats.loads += 1;
        {
            std::sync::Arc::make_mut(&mut self.trace_id);
        }
        self.slots[slot as usize] = Slot::Resident(Box::new(seg));
        self.nonresident -= 1;
        Ok(())
    }

    /// Make `pins` resident (touching them) and bring the resident set under budget without evicting a pin.
    // Reads and local edits pin one segment. Only cross-window edges
    // need two. Keep the count static on both paths through the scanner.
    #[inline]
    fn ensure<const N: usize>(&mut self, pins: &[u32; N]) -> SResult<()> {
        if self.active_walk.is_none() && self.resident_bytes <= self.budget && self.all_resident() {
            self.tick += 1;
            for &p in pins {
                let Slot::Resident(s) = &mut self.slots[p as usize] else {
                    unreachable!("all pages are resident");
                };
                s.last_used = self.tick;
            }
            return Ok(());
        }
        self.ensure_paged(pins)
    }

    fn ensure_paged<const N: usize>(&mut self, pins: &[u32; N]) -> SResult<()> {
        self.tick = self
            .active_walk
            .as_ref()
            .map_or_else(|| self.tick + 1, |clock| clock.tick());
        for &p in pins {
            if !self.all_resident() {
                self.load(p)?;
            }
            if let Slot::Resident(s) = &mut self.slots[p as usize] {
                s.last_used = self.tick;
            }
        }
        if self.resident_bytes > self.budget {
            self.evict_beyond_budget(pins)?;
        }
        Ok(())
    }

    /// Refresh the byte estimate of mutated segments, then enforce the budget.
    fn finish<const N: usize>(&mut self, touched: &[u32; N]) -> SResult<()> {
        for &t in touched {
            if let Slot::Resident(s) = &mut self.slots[t as usize] {
                let new = s.estimate_bytes();
                self.resident_bytes = self.resident_bytes + new - s.bytes;
                s.bytes = new;
            }
        }
        self.check_edge_budget();
        if self.resident_bytes > self.budget {
            self.evict_beyond_budget(&[])?;
        }
        Ok(())
    }

    /// Evict least recently used segments (ties: lowest slot) other than `pins` until the resident set is under
    /// budget. Dirty victims are written back in batches, one backend call each; a slot is marked evicted only once
    /// its blob is written.
    fn evict_beyond_budget(&mut self, pins: &[u32]) -> SResult<()> {
        if self.backend.is_none() || self.resident_bytes <= self.budget {
            return Ok(());
        }
        self.finish_walk();
        let mut cands: Vec<(u64, u32)> = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| match s {
                Slot::Resident(seg) if !pins.contains(&(i as u32)) => {
                    Some((seg.last_used, i as u32))
                }
                _ => None,
            })
            .collect();
        cands.sort_unstable();
        // A cold window can often give back its dense address table
        // without spilling any graph data. Do this in LRU order. Never
        // evict a pinned window or change the segment's dirty flag.
        for &(_, slot) in &cands {
            let Slot::Resident(seg) = &mut self.slots[slot as usize] else {
                unreachable!();
            };
            if seg.by_addr.direct.is_empty() || seg.bytes - seg.by_addr.bytes() > self.budget {
                continue;
            }
            seg.by_addr.compact();
            let bytes = seg.estimate_bytes();
            self.resident_bytes = self.resident_bytes - seg.bytes + bytes;
            seg.bytes = bytes;
            if self.resident_bytes <= self.budget {
                return Ok(());
            }
        }
        let mut remaining = self.resident_bytes;
        let mut victims = Vec::new();
        for (_, slot) in cands {
            if remaining <= self.budget {
                break;
            }
            if let Slot::Resident(seg) = &self.slots[slot as usize] {
                remaining -= seg.bytes;
            }
            victims.push(slot);
        }
        self.evict_many(&victims)
    }

    /// Write the dirty segments of `slots` back in batches and mark every one of them evicted.
    fn evict_many(&mut self, slots: &[u32]) -> SResult<()> {
        self.finish_walk();
        let mut start = 0;
        while start < slots.len() {
            let end = start + self.write_back_batch(&slots[start..], PUT_BATCH_BYTES)?;
            for &slot in &slots[start..end] {
                if let Slot::Resident(seg) = &self.slots[slot as usize] {
                    self.resident_bytes -= seg.bytes;
                    self.stats.evictions += 1;
                    self.slots[slot as usize] = Slot::Evicted;
                    self.nonresident += 1;
                }
            }
            start = end;
        }
        Ok(())
    }

    /// Write back the dirty ones of a prefix of `slots` (up to `batch_bytes` of blobs) in one backend call; the
    /// length of that prefix (at least one).
    fn write_back_batch(&mut self, slots: &[u32], batch_bytes: usize) -> SResult<usize> {
        let packed = self.backend.as_ref().is_some_and(|b| b.packed());
        let mut n = 0;
        let mut blobs: Vec<(u64, Vec<u8>)> = Vec::new();
        let mut blob_bytes = 0;
        // Serialize independent dirty segments in parallel. Only the caller
        // writes to the backend, preserving the order and transaction sizes.
        let pool = (slots.len() > 1 && self.resident_bytes >= 4 << 20)
            .then(crate::cfg::parallel::pool)
            .flatten();
        while n < slots.len() && blob_bytes < batch_bytes {
            let Some(pool) = pool else {
                let slot = slots[n] as usize;
                n += 1;
                if let Slot::Resident(seg) = &self.slots[slot]
                    && seg.dirty
                {
                    let t0 = Instant::now();
                    let data = seg.encode_page(packed)?;
                    self.stats.encode_ns += t0.elapsed().as_nanos() as u64;
                    blob_bytes += data.len();
                    blobs.push((self.slot_windows[slot], data));
                }
                continue;
            };
            let mut inputs = Vec::new();
            let mut estimate = 0;
            while n < slots.len() {
                let slot = slots[n] as usize;
                n += 1;
                if let Slot::Resident(seg) = &self.slots[slot]
                    && seg.dirty
                {
                    estimate += seg.bytes;
                    inputs.push((n, self.slot_windows[slot], seg.as_ref()));
                    // Bound temporary payloads by the resident size estimate.
                    if estimate >= batch_bytes - blob_bytes {
                        break;
                    }
                }
            }
            let t0 = Instant::now();
            let encode =
                |(i, window, seg): (usize, u64, &Segment)| (i, window, seg.encode_page(packed));
            let encoded: Vec<_> = if inputs.len() > 1 {
                pool.install(|| inputs.into_par_iter().map(encode).collect())
            } else {
                inputs.into_iter().map(encode).collect()
            };
            self.stats.encode_ns += t0.elapsed().as_nanos() as u64;
            for (i, window, data) in encoded {
                let data = data?;
                blob_bytes += data.len();
                blobs.push((window, data));
                if blob_bytes >= batch_bytes {
                    n = i;
                    break;
                }
            }
        }
        if !blobs.is_empty() {
            Self::put_blobs(
                self.backend.as_deref_mut().expect("put without backend"),
                &mut self.stats,
                &mut blobs,
            )?;
        }
        Ok(n)
    }

    fn put_blobs(
        backend: &mut dyn SegmentBackend,
        stats: &mut Stats,
        blobs: &mut [(u64, Vec<u8>)],
    ) -> SResult<()> {
        debug_assert!(!blobs.is_empty());
        let t0 = Instant::now();
        if let [(window, data)] = blobs {
            backend.put(*window, data)?;
        } else {
            backend.put_many(blobs)?;
        }
        stats.put_ns += t0.elapsed().as_nanos() as u64;
        stats.put_batches += 1;
        stats.writebacks += blobs.len() as u64;
        Ok(())
    }

    /// Attach a backend and a byte budget; the resident set is brought under budget. Cold blobs stay in memory
    /// until first touched, so the backend is not used (nor opened) by attaching.
    pub fn attach_backend(
        &mut self,
        backend: Box<dyn SegmentBackend>,
        budget: usize,
    ) -> SResult<()> {
        self.detach_backend()?;
        self.backend = Some(backend);
        self.budget = budget;
        for slot in &mut self.slots {
            if let Slot::Resident(seg) = slot {
                // A clean segment in a graph copy has no backing blob in this new backend yet.
                seg.dirty = true;
            }
        }
        self.evict_beyond_budget(&[])
    }

    /// Make everything resident again and drop the backend (deleting its blobs).
    pub fn detach_backend(&mut self) -> SResult<()> {
        if self.backend.is_none() {
            self.budget = usize::MAX;
            return Ok(());
        }
        self.budget = usize::MAX;
        for i in 0..self.slots.len() {
            self.load(i as u32)?;
            if let Slot::Resident(s) = &mut self.slots[i] {
                s.dirty = true;
            }
        }
        let mut backend = self.backend.take().unwrap();
        backend.delete_all()?;
        Ok(())
    }

    /// Write every dirty resident segment back (they stay resident). Only the buffer backend batches
    /// segments. Other backends hold one encoded segment at a time.
    pub fn flush(&mut self) -> SResult<()> {
        self.flush_with_view(None)
    }

    fn flush_with_view(&mut self, view: Option<&FlushView>) -> SResult<()> {
        if self.backend.is_none() {
            return Ok(());
        }
        let dirty: Vec<u32> = (0..self.slots.len())
            .filter(|&i| matches!(&self.slots[i], Slot::Resident(seg) if seg.dirty))
            .map(|i| i as u32)
            .collect();
        if dirty.len() >= 4
            && self.backend.as_ref().is_some_and(|b| b.buffered_flush())
            && self.resident_bytes > PUT_BATCH_BYTES
            && let Some(pool) = crate::cfg::parallel::pool()
            && pool.current_thread_index().is_none()
        {
            return self.flush_parallel(&dirty, pool, PUT_BATCH_BYTES, view);
        }
        let mut start = 0;
        let batch_bytes = if self.backend.as_ref().is_some_and(|b| b.buffered_flush()) {
            PUT_BATCH_BYTES
        } else {
            1
        };
        while start < dirty.len() {
            let end = start + self.write_back_batch(&dirty[start..], batch_bytes)?;
            for &slot in &dirty[start..end] {
                if let Slot::Resident(seg) = &mut self.slots[slot as usize] {
                    seg.dirty = false;
                }
            }
            start = end;
        }
        Ok(())
    }

    /// Keep a bounded queue of encoded segments across transaction
    /// boundaries. Only the writer touches the backend. It consumes
    /// windows in slot order and uses the actual wire sizes, so a
    /// worker never has to re-encode an overshoot in the next batch.
    fn flush_parallel(
        &mut self,
        dirty: &[u32],
        pool: &rayon::ThreadPool,
        limit: usize,
        view: Option<&FlushView>,
    ) -> SResult<()> {
        use std::collections::VecDeque;
        use std::sync::mpsc;
        let readers = view.filter(|_| {
            self.all_resident() && self.resident_bytes <= self.budget && self.active_walk.is_none()
        });
        let backend = self.backend.as_deref_mut().expect("put without backend");
        let packed = backend.packed();
        let windows = &self.slot_windows;
        let stats = &mut self.stats;
        let ahead = pool.current_num_threads().min(16);
        let mut committed = 0;
        let mut encode = |slots: &[Slot]| {
            pool.in_place_scope_fifo(|scope| -> SResult<()> {
                let mut pending = VecDeque::with_capacity(ahead);
                let mut next = dirty.iter().copied();
                let mut estimate = 0;
                let mut blobs = Vec::new();
                let mut size = 0;
                let mut start = Instant::now();
                loop {
                    // At most one further transaction's estimate in flight,
                    // plus the segment that takes us over the limit.
                    while pending.len() < ahead && estimate < limit {
                        let Some(i) = next.next() else { break };
                        let Slot::Resident(seg) = &slots[i as usize] else {
                            unreachable!()
                        };
                        let (send, receive) = mpsc::channel();
                        scope.spawn_fifo(move |_| {
                            let _ = send.send(seg.encode_page(packed));
                        });
                        pending.push_back((windows[i as usize], seg.bytes, receive));
                        estimate += seg.bytes;
                    }
                    let Some((window, bytes, receive)) = pending.pop_front() else {
                        break;
                    };
                    estimate -= bytes;
                    let blob = receive.recv().expect("segment encoder failed")?;
                    size += blob.len();
                    blobs.push((window, blob));
                    if size >= limit || committed + blobs.len() == dirty.len() {
                        stats.encode_ns += start.elapsed().as_nanos() as u64;
                        Self::put_blobs(backend, stats, &mut blobs)?;
                        committed += blobs.len();
                        blobs.clear();
                        size = 0;
                        start = Instant::now();
                    }
                }
                Ok(())
            })
        };
        let result = if let Some(view) = readers {
            let pages = Box::new(FlushPages {
                windows: self.windows.clone(),
                shift: self.shift,
                clock: Mutex::new((self.tick, vec![0; self.slots.len()])),
                slots: std::mem::take(&mut self.slots),
            });
            *view.write().unwrap() = Some(pages);
            let _published = Published {
                view,
                slots: &mut self.slots,
                tick: &mut self.tick,
            };
            let read = view.read().unwrap();
            encode(&read.as_ref().unwrap().slots)
        } else {
            encode(&self.slots)
        };
        for &slot in &dirty[..committed] {
            if let Slot::Resident(seg) = &mut self.slots[slot as usize] {
                seg.dirty = false;
            }
        }
        result
    }

    /// Drop allocation slack and obsolete instruction sizes. Preserve
    /// node IDs and both adjacency orders without replaying every edge.
    pub fn compact(&mut self) -> SResult<()> {
        let compact = |slot: &mut Slot| {
            if let Slot::Resident(seg) = slot {
                seg.g.compact();
                seg.by_addr.compact();
                // The scanner normally appends instruction sizes in node
                // order. Keep that buffer until a deletion or replacement
                // actually leaves a hole or an out-of-order live slice.
                let mut next = 0;
                let mut moved = None;
                for id in 0..seg.g.node_bound() as u32 {
                    if let Some(Vertex::Live {
                        ins_off, ins_len, ..
                    }) = seg.g.node_mut(id)
                    {
                        let start = *ins_off as usize;
                        let len = if *ins_len == WIDE_INS {
                            seg.wide_ins[&id].1 as usize
                        } else {
                            usize::from(*ins_len)
                        };
                        if moved.is_none() && len != 0 && start != next {
                            let mut pool = Vec::with_capacity(seg.ins_pool.len());
                            pool.extend_from_slice(&seg.ins_pool[..next]);
                            moved = Some(pool);
                        }
                        if let Some(pool) = &mut moved {
                            pool.extend_from_slice(&seg.ins_pool[start..start + len]);
                        }
                        *ins_off = next as u32;
                        next += len;
                    }
                }
                if let Some(pool) = moved {
                    seg.ins_pool = pool;
                }
                seg.ins_pool.truncate(next);
                seg.ins_pool.shrink_to_fit();
                seg.ordered_ins = true;
                seg.proxy_of.shrink_to_fit(&seg.g);
                seg.wide_ins.shrink_to_fit();
                seg.aliases.shrink_to_fit();
                seg.wide_owners.shrink_to_fit();
                seg.names.shrink_to_fit();
                seg.spnames.shrink_to_fit();
                seg.manual.shrink_to_fit();
                seg.bytes = seg.estimate_bytes();
            }
        };
        if self.slots.len() > 1
            && let Some(pool) = crate::cfg::parallel::node_pool(self.n_live)
        {
            pool.install(|| self.slots.par_iter_mut().for_each(compact));
        } else {
            self.slots.iter_mut().for_each(compact);
        }
        self.resident_bytes = self
            .slots
            .iter()
            .map(|s| match s {
                Slot::Resident(seg) => seg.bytes,
                _ => 0,
            })
            .sum();
        Ok(())
    }

    /// Evict every resident segment (test/measurement helper).
    pub fn evict_all(&mut self) -> SResult<()> {
        if self.backend.is_none() {
            return Err(StoreError::Backend("no backend attached".into()));
        }
        let all: Vec<u32> = (0..self.slots.len() as u32).collect();
        self.evict_many(&all)
    }

    pub(crate) fn all_resident(&self) -> bool {
        self.nonresident == 0
    }

    // --- nodes -----------------------------------------------------------------------------------

    pub fn number_of_nodes(&self) -> usize {
        self.n_live
    }

    pub fn number_of_edges(&self) -> usize {
        self.n_edges
    }

    fn check_live(&self, id: u64) -> SResult<(u32, u32)> {
        let (slot, local) = split_id(id);
        if (slot as usize) < self.slots.len() && self.seg(slot).is_live(local) {
            Ok((slot, local))
        } else {
            Err(StoreError::NotLive(id))
        }
    }

    pub fn add_node(&mut self, addr: u64, size: i64) -> SResult<(u64, bool)> {
        self.add_node_with(addr, size, None, None)
    }

    /// Insert a node with its fields; an existing `(addr, size)` node gets its fields overwritten.
    pub fn add_node_rec(
        &mut self,
        addr: u64,
        size: i64,
        fields: &NodeFields,
    ) -> SResult<(u64, bool)> {
        self.add_node_with(addr, size, Some(fields), None)
    }

    /// Both the plain scan and general insertion paths update the
    /// window's reach. A block can extend into the following window.
    #[inline]
    fn record_insertion(&mut self, slot: u32, local: u32, addr_lo: u32, size: i32) -> u64 {
        self.reach[slot as usize]
            .get_or_insert_default()
            .add(addr_lo, size);
        let id = node_id(slot, local);
        self.order.push(id);
        self.n_live += 1;
        id
    }

    fn add_node_with(
        &mut self,
        addr: u64,
        size: i64,
        fields: Option<&NodeFields>,
        vacant: Option<u32>,
    ) -> SResult<(u64, bool)> {
        let size = i32::try_from(size)
            .map_err(|_| StoreError::Range(format!("node size {size} does not fit in 32 bits")))?;
        let (window, addr_lo) = self.split_addr(addr);
        let slot = vacant.unwrap_or_else(|| self.slot_for(window));
        // Retain the second LRU touch even for an already resident slot.
        self.ensure(&[slot])?;
        // A freshly scanned block normally owns its address. Fill the
        // packed record and its address index together. Overwrites, aliases
        // and nodes with side tables still use the general path below.
        if let Some(f) = fields
            && f.compact()
        {
            let seq = self.order.len() as u32;
            let seg = self.seg_mut(slot);
            if let Some((local, unchanged)) =
                seg.insert_compact(addr, addr_lo, size, seq, f, vacant.is_some())
            {
                let id = self.record_insertion(slot, local, addr_lo, size);
                if !unchanged || self.resident_bytes > self.budget {
                    self.finish(&[slot])?;
                }
                return Ok((id, true));
            }
        }
        if let Some(local) = self.seg(slot).find_local(addr_lo, size) {
            if let Some(f) = fields {
                self.seg_mut(slot).apply_fields(local, f);
                self.finish(&[slot])?;
            }
            return Ok((node_id(slot, local), false));
        }
        let seq = self.order.len() as u32;
        let seg = self.seg_mut(slot);
        let local = seg.g.add_node(Vertex::Live {
            addr_lo,
            size,
            seq,
            ins_off: 0,
            ins_len: 0,
            func: NO_OWNER,
            flags: 0,
        });
        seg.link_addr(local, addr_lo);
        if let Some(f) = fields {
            seg.apply_fields(local, f);
        }
        let id = self.record_insertion(slot, local, addr_lo, size);
        self.finish(&[slot])?;
        Ok((id, true))
    }

    // --- node fields -----------------------------------------------------------------------------

    /// A padding split keeps only one part of the original instruction
    /// stream and never inherits names, manual bytes or return status.
    /// The caller can reuse the same fields across both split passes.
    pub(crate) fn split_fields(
        &mut self,
        id: u64,
        addr: u64,
        plain: bool,
        fields: &mut NodeFields,
        part: impl FnOnce(&[u8]) -> Option<&[u8]>,
    ) -> SResult<bool> {
        let (slot, local) = self.check_live_loaded(id)?;
        let seg = self.seg(slot);
        let flags = seg.flags(local);
        let (base, sizes) = seg.ins(local);
        if base != addr
            || bytes_mode_of(flags) == BYTES_MANUAL
            || (plain
                && (flags & (FLAG_SYSCALL | FLAG_THUMB) != 0 || seg.spnames.contains_key(&local)))
        {
            return Ok(false);
        }
        let Some(slice) = part(sizes) else {
            return Ok(false);
        };
        let mut ins_sizes = std::mem::take(&mut fields.ins_sizes);
        ins_sizes.clear();
        ins_sizes.extend_from_slice(slice);
        *fields = NodeFields {
            func: seg.func(local),
            ins_base: base,
            ins_sizes,
            thumb: flags & FLAG_THUMB != 0,
            bytes_mode: bytes_mode_of(flags),
            uses_x87_stack: uses_x87_stack_of(flags),
            ..NodeFields::default()
        };
        Ok(true)
    }

    pub fn node_fields(&mut self, id: u64) -> SResult<NodeFields> {
        let (slot, local) = self.check_live_loaded(id)?;
        Ok(self.seg(slot).fields(local))
    }

    pub fn set_node_fields(&mut self, id: u64, fields: &NodeFields) -> SResult<()> {
        let (slot, local) = self.check_live_loaded(id)?;
        self.seg_mut(slot).apply_fields(local, fields);
        self.finish(&[slot])
    }

    pub fn node_func(&mut self, id: u64) -> SResult<Option<u64>> {
        let (slot, local) = self.check_live_loaded(id)?;
        Ok(self.seg(slot).func(local))
    }

    pub fn set_node_func(&mut self, id: u64, value: Option<u64>) -> SResult<()> {
        let (slot, local) = self.check_live_loaded(id)?;
        let seg = self.seg_mut(slot);
        let bytes = seg.wide_owners.allocation_size();
        seg.set_func(local, value);
        if bytes != seg.wide_owners.allocation_size() {
            self.finish(&[slot])?;
        }
        Ok(())
    }

    pub fn node_ins(&mut self, id: u64) -> SResult<(u64, Vec<u8>)> {
        let (base, sizes) = self.node_ins_slice(id)?;
        Ok((base, sizes.to_vec()))
    }

    /// Borrow the instruction lengths only until the next page access.
    pub(crate) fn node_ins_slice(&mut self, id: u64) -> SResult<(u64, &[u8])> {
        let (slot, local) = self.check_live_loaded(id)?;
        Ok(self.seg(slot).ins(local))
    }

    pub(crate) fn find_node_ins(&mut self, addr: u64, size: u32) -> SResult<Option<(u64, &[u8])>> {
        let Some(id) = self.find_node(addr, i64::from(size))? else {
            return Ok(None);
        };
        // find_node already pins the page and validates the live key.
        let (slot, local) = split_id(id);
        Ok(Some(self.seg(slot).ins(local)))
    }

    /// The first block's instructions and the first instruction of the
    /// second block, if both keys are live. Most overlapping blocks share
    /// a page. Resolve the window and pin it once for the entire query.
    pub(crate) fn overlap_instructions(
        &mut self,
        a: (u64, i64),
        b: (u64, i64),
        require_incoming: bool,
    ) -> SResult<Option<(u64, &[u8], u64)>> {
        let (window, lo) = self.split_addr(a.0);
        let (other, hi) = self.split_addr(b.0);
        if window == other
            && let (Ok(left), Ok(right)) = (i32::try_from(a.1), i32::try_from(b.1))
        {
            let Some(&slot) = self.windows.get(&window) else {
                return Ok(None);
            };
            self.ensure(&[slot])?;
            let seg = self.seg(slot);
            let (Some(i), Some(j)) = (seg.find_local(lo, left), seg.find_local(hi, right)) else {
                return Ok(None);
            };
            if require_incoming && seg.g.edges(j, IN).next().is_none() {
                return Ok(None);
            }
            let (target, other_sizes) = seg.ins(j);
            let (start, sizes) = seg.ins(i);
            return Ok((!other_sizes.is_empty()).then_some((start, sizes, target)));
        }
        // A read across windows can evict the other page. Copy only the
        // target address before pinning the source for the final borrow.
        let (Some(i), Some(j)) = (self.find_node(a.0, a.1)?, self.find_node(b.0, b.1)?) else {
            return Ok(None);
        };
        if require_incoming && self.in_degree(j)? == 0 {
            return Ok(None);
        }
        let (target, other_sizes) = self.node_ins_slice(j)?;
        if other_sizes.is_empty() {
            return Ok(None);
        }
        let (start, sizes) = self.node_ins_slice(i)?;
        Ok(Some((start, sizes, target)))
    }

    pub fn set_node_ins(&mut self, id: u64, base: u64, sizes: &[u8]) -> SResult<()> {
        let (slot, local) = self.check_live_loaded(id)?;
        self.seg_mut(slot).set_ins(local, base, sizes);
        self.finish(&[slot])
    }

    /// `(addr, size, flags, instruction count, has a simprocedure name)` of a live node.
    pub fn node_brief(&mut self, id: u64) -> SResult<NodeBrief> {
        let (slot, local) = split_id(id);
        if slot as usize >= self.slots.len() {
            return Err(StoreError::NotLive(id));
        }
        self.ensure(&[slot])?;
        self.loaded_brief(slot, local)
    }

    /// Resolve the first matching alias and read it while the segment is
    /// resident. Keep the insertion order used by `nodes_at_addr`.
    pub(crate) fn first_node_brief(
        &mut self,
        addr: u64,
        syscall: Option<bool>,
    ) -> SResult<Option<NodeBrief>> {
        let (window, addr_lo) = self.split_addr(addr);
        let Some(&slot) = self.windows.get(&window) else {
            return Ok(None);
        };
        self.ensure(&[slot])?;
        let seg = self.seg(slot);
        let mut cur = seg.by_addr.get(addr_lo).unwrap_or(NIL);
        while cur != NIL {
            if syscall.is_none_or(|want| (seg.flags(cur) & FLAG_SYSCALL != 0) == want) {
                return self.loaded_brief(slot, cur).map(Some);
            }
            cur = seg.next_at_addr(cur);
        }
        Ok(None)
    }

    fn loaded_brief(&self, slot: u32, local: u32) -> SResult<NodeBrief> {
        let seg = self.seg(slot);
        let Some(&Vertex::Live {
            addr_lo,
            size,
            flags,
            ins_len,
            ..
        }) = seg.g.node(local)
        else {
            return Err(StoreError::NotLive(node_id(slot, local)));
        };
        Ok((
            self.base(slot) | addr_lo as u64,
            size as i64,
            flags,
            seg.ins_meta(local, addr_lo, ins_len).1 as usize,
            seg.spnames.contains_key(&local),
        ))
    }

    /// `(addr, size, flags)` of a node and whether the node has a SimProcedure name.
    pub fn node_spec_fields(&mut self, id: u64) -> SResult<(u64, i64, u16, bool)> {
        let (slot, local) = self.check_live_loaded(id)?;
        let seg = self.seg(slot);
        let (addr_lo, size, _, _) = seg.live_fields(local);
        Ok((
            self.base(slot) | addr_lo as u64,
            size as i64,
            seg.flags(local),
            seg.spnames.contains_key(&local),
        ))
    }

    /// The first node at an address with the function of the node.
    pub fn first_node_and_func_at_addr(
        &mut self,
        addr: u64,
    ) -> SResult<Option<(u64, Option<u64>)>> {
        let (window, addr_lo) = self.split_addr(addr);
        let Some(&slot) = self.windows.get(&window) else {
            return Ok(None);
        };
        self.ensure(&[slot])?;
        let seg = self.seg(slot);
        Ok(seg
            .by_addr
            .get(addr_lo)
            .map(|l| (node_id(slot, l), seg.func(l))))
    }

    pub fn node_flags(&mut self, id: u64) -> SResult<u16> {
        let (slot, local) = self.check_live_loaded(id)?;
        Ok(self.seg(slot).flags(local))
    }

    pub fn set_node_no_ret(&mut self, id: u64, value: Option<bool>) -> SResult<()> {
        let (slot, local) = self.check_live_loaded(id)?;
        let bits: u16 = match value {
            Some(false) => 0,
            Some(true) => 1,
            None => 2,
        };
        self.seg_mut(slot).update_flags(local, |f| {
            (f & !(TWO_BITS << NORET_SHIFT)) | (bits << NORET_SHIFT)
        });
        Ok(())
    }

    pub fn set_node_uses_x87_stack(&mut self, id: u64, value: Option<bool>) -> SResult<()> {
        let (slot, local) = self.check_live_loaded(id)?;
        self.seg_mut(slot).update_flags(local, |f| {
            (f & !(TWO_BITS << X87_SHIFT)) | (x87_bits(value) << X87_SHIFT)
        });
        Ok(())
    }

    pub fn node_name(&mut self, id: u64) -> SResult<Option<String>> {
        let (slot, local) = self.check_live_loaded(id)?;
        Ok(self.seg(slot).names.get(&local).cloned())
    }

    pub fn set_node_name(&mut self, id: u64, value: Option<&str>) -> SResult<()> {
        let (slot, local) = self.check_live_loaded(id)?;
        let seg = self.seg_mut(slot);
        Segment::set_side(&mut seg.names, local, value);
        self.finish(&[slot])
    }

    pub fn node_simprocedure_name(&mut self, id: u64) -> SResult<Option<String>> {
        let (slot, local) = self.check_live_loaded(id)?;
        Ok(self.seg(slot).spnames.get(&local).cloned())
    }

    /// `(bytes mode, manual bytes)`.
    pub fn node_bytes(&mut self, id: u64) -> SResult<(u8, Option<Vec<u8>>)> {
        let (slot, local) = self.check_live_loaded(id)?;
        let seg = self.seg(slot);
        Ok((
            bytes_mode_of(seg.flags(local)),
            seg.manual.get(&local).cloned(),
        ))
    }

    pub fn set_node_bytes(&mut self, id: u64, mode: u8, manual: Option<&[u8]>) -> SResult<()> {
        let (slot, local) = self.check_live_loaded(id)?;
        self.seg_mut(slot).set_bytes(local, mode, manual);
        self.finish(&[slot])
    }

    /// `(addr, size, simprocedure_name)`: what a Python view needs to be constructed.
    pub fn node_view(&mut self, id: u64) -> SResult<(u64, i64, Option<String>)> {
        let (slot, local) = self.check_live_loaded(id)?;
        let seg = self.seg(slot);
        let (addr_lo, size, _, _) = seg.live_fields(local);
        Ok((
            self.base(slot) | addr_lo as u64,
            size as i64,
            seg.spnames.get(&local).cloned(),
        ))
    }

    /// Project live nodes in insertion order. A resident graph can be read concurrently
    /// under the caller's lock. Only the caller may page in missing segments.
    fn map_nodes<T: Send>(
        &mut self,
        project: impl Fn(u64, u64, i64, &Segment, u32) -> T + Sync,
    ) -> SResult<Vec<T>> {
        let read = |store: &Store, slot, local| {
            let seg = store.seg(slot);
            let (lo, size, ..) = seg.live_fields(local);
            project(
                node_id(slot, local),
                store.base(slot) | lo as u64,
                size as i64,
                seg,
                local,
            )
        };
        if self.all_resident() {
            let by_id = |&id: &u64| {
                let (slot, local) = split_id(id);
                read(self, slot, local)
            };
            if let Some(pool) = crate::cfg::parallel::node_pool(self.n_live) {
                // Use an indexed iterator so Rayon writes directly to the final allocation.
                let live = (self.n_live != self.order.len()).then(|| self.nodes());
                let ids = live.as_deref().unwrap_or(&self.order);
                return Ok(pool.install(|| ids.par_iter().with_min_len(2048).map(by_id).collect()));
            }
            let mut out = Vec::with_capacity(self.n_live);
            out.extend(self.order.iter().filter(|&&id| id != NIL_ID).map(by_id));
            return Ok(out);
        }
        let mut out = Vec::with_capacity(self.n_live);
        for (_, slot, local) in self.live_by_seq()? {
            self.ensure(&[slot])?;
            out.push(read(self, slot, local));
        }
        Ok(out)
    }

    /// `(id, addr, size, simprocedure_name)` of every live node in insertion order.
    pub fn node_views(&mut self) -> SResult<Vec<NodeView>> {
        self.map_nodes(|id, addr, size, seg, local| {
            (id, addr, size, seg.spnames.get(&local).cloned())
        })
    }

    /// `(id, addr, size, fields)` of every live node in insertion order.
    pub fn node_records(&mut self) -> SResult<Vec<(u64, u64, i64, NodeFields)>> {
        self.map_node_records(|id, addr, size, fields| (id, addr, size, fields))
    }

    /// Construct the caller's records directly, without a second graph-sized allocation.
    pub(crate) fn map_node_records<T: Send>(
        &mut self,
        project: impl Fn(u64, u64, i64, NodeFields) -> T + Sync,
    ) -> SResult<Vec<T>> {
        self.map_nodes(|id, addr, size, seg, local| project(id, addr, size, seg.fields(local)))
    }

    /// `(seq, id, addr, size)` of every live node without a SimProcedure name, in insertion order. Segments are
    /// read one after the other.
    pub fn node_briefs(&mut self) -> SResult<Vec<(u32, u64, u64, i32)>> {
        let mut out = Vec::with_capacity(self.n_live);
        for slot in 0..self.slots.len() as u32 {
            self.ensure(&[slot])?;
            let base = self.base(slot);
            let seg = self.seg(slot);
            for n in seg.g.node_indices() {
                if let Some(Vertex::Live {
                    addr_lo, size, seq, ..
                }) = seg.g.node(n)
                    && !seg.spnames.contains_key(&n)
                {
                    out.push((*seq, node_id(slot, n), base | *addr_lo as u64, *size));
                }
            }
        }
        out.sort_unstable_by_key(|r| r.0);
        Ok(out)
    }

    /// The insertion number of a live node; numbers are never reused.
    pub fn node_seq(&mut self, id: u64) -> SResult<u32> {
        let (slot, local) = self.check_live_loaded(id)?;
        Ok(self.seg(slot).live_fields(local).2)
    }

    pub fn find_node(&mut self, addr: u64, size: i64) -> SResult<Option<u64>> {
        let Ok(size) = i32::try_from(size) else {
            return Ok(None);
        };
        let (window, addr_lo) = self.split_addr(addr);
        let Some(&slot) = self.windows.get(&window) else {
            return Ok(None);
        };
        self.ensure(&[slot])?;
        Ok(self
            .seg(slot)
            .find_local(addr_lo, size)
            .map(|l| node_id(slot, l)))
    }

    pub fn contains_node(&mut self, id: u64) -> SResult<bool> {
        let (slot, local) = split_id(id);
        if (slot as usize) >= self.slots.len() {
            return Ok(false);
        }
        self.ensure(&[slot])?;
        Ok(self.seg(slot).is_live(local))
    }

    pub fn node_key(&mut self, id: u64) -> SResult<(u64, i64)> {
        let (slot, local) = split_id(id);
        if (slot as usize) >= self.slots.len() {
            return Err(StoreError::NotLive(id));
        }
        self.ensure(&[slot])?;
        let seg = self.seg(slot);
        if !seg.is_live(local) {
            return Err(StoreError::NotLive(id));
        }
        let (addr_lo, size, _, _) = seg.live_fields(local);
        Ok((self.base(slot) | addr_lo as u64, size as i64))
    }

    /// Live node ids in insertion order (no segment access).
    pub fn nodes(&self) -> Vec<u64> {
        self.select_nodes(|_| true)
    }

    /// Filter insertion order before copying IDs. Paging and LRU touches
    /// remain in the same order after the list has been collected.
    pub(crate) fn select_nodes(&self, keep: impl Fn(u64) -> bool) -> Vec<u64> {
        self.order
            .iter()
            .copied()
            .filter(|&id| id != NIL_ID && keep(id))
            .collect()
    }

    /// `(seq, slot, local)` of every live node, segment by segment (paging-friendly), sorted into insertion order.
    fn live_by_seq(&mut self) -> SResult<Vec<(u32, u32, u32)>> {
        let mut out = Vec::with_capacity(self.n_live);
        for slot in 0..self.slots.len() as u32 {
            self.ensure(&[slot])?;
            let seg = self.seg(slot);
            for n in seg.g.node_indices() {
                if let Some(Vertex::Live { seq, .. }) = seg.g.node(n) {
                    out.push((*seq, slot, n));
                }
            }
        }
        out.sort_unstable();
        Ok(out)
    }

    pub fn node_keys(&mut self) -> SResult<Vec<(u64, i64)>> {
        self.map_nodes(|_, addr, size, _, _| (addr, size))
    }

    /// Only predecessor addresses matter to the prologue check. Equal
    /// addresses in the sorted list resolve to the same first node, so a
    /// resident graph can project live nodes instead of scanning empty
    /// slots in every address table.
    pub(crate) fn block_starts(&mut self) -> SResult<Vec<u64>> {
        if self.all_resident() {
            self.map_nodes(|_, addr, _, _, _| addr)
        } else {
            self.addrs()
        }
    }

    pub fn nodes_at_addr(&mut self, addr: u64) -> SResult<Vec<u64>> {
        let (window, addr_lo) = self.split_addr(addr);
        let Some(&slot) = self.windows.get(&window) else {
            return Ok(Vec::new());
        };
        self.ensure(&[slot])?;
        Ok(self
            .seg(slot)
            .locals_at(addr_lo)
            .into_iter()
            .map(|l| node_id(slot, l))
            .collect())
    }

    fn lookup_address(&mut self, addr: u64) -> SResult<(Option<u32>, Option<u64>)> {
        let (window, lo) = self.split_addr(addr);
        let Some(&slot) = self.windows.get(&window) else {
            return Ok((None, None));
        };
        self.ensure(&[slot])?;
        Ok((
            Some(slot),
            self.seg(slot).by_addr.get(lo).map(|i| node_id(slot, i)),
        ))
    }

    /// Reuse the vertex that verified a local hint. In a segment
    /// without aliases a live vertex with this address must be first.
    /// A stale or recycled hint can only cause an extra lookup.
    #[inline]
    fn lookup_with_hint(&mut self, addr: u64, hint: Option<u32>) -> SResult<ScanLookup> {
        let (window, lo) = self.split_addr(addr);
        let Some(&slot) = self.windows.get(&window) else {
            return Ok((None, None));
        };
        self.ensure(&[slot])?;
        let seg = self.seg(slot);
        let (local, vertex) = if let Some(local) = hint
            && seg.aliases.is_empty()
            && let Some(v @ Vertex::Live { addr_lo, .. }) = seg.g.node(local)
            && *addr_lo == lo
        {
            (local, v)
        } else {
            let Some(local) = seg.by_addr.get(lo) else {
                return Ok((Some(slot), None));
            };
            (local, seg.g.node(local).expect("live address index"))
        };
        let &Vertex::Live {
            size, flags, func, ..
        } = vertex
        else {
            unreachable!("address index points to a live node")
        };
        let node = ScanNode {
            id: node_id(slot, local),
            size: size as u32,
            thumb: flags & FLAG_THUMB != 0,
            ordinary: flags & FLAG_SYSCALL == 0 && !seg.spnames.contains_key(&local),
            x87: uses_x87_stack_of(flags),
        };
        Ok((Some(slot), Some((node, seg.owner(local, func)))))
    }

    pub fn first_node_at_addr(&mut self, addr: u64) -> SResult<Option<u64>> {
        Ok(self.lookup_address(addr)?.1)
    }

    pub(crate) fn scan_entry(&mut self, addr: u64, hint: Option<u32>) -> SResult<ScanEntry<'_>> {
        let (slot, node) = self.lookup_with_hint(addr, hint)?;
        Ok(if let Some((node, func)) = node {
            ScanEntry::Occupied(node, func)
        } else {
            ScanEntry::Vacant(VacantScan {
                store: self,
                addr,
                slot,
            })
        })
    }

    #[inline]
    pub(crate) fn pin_scan_node(&mut self, id: u64) -> SResult<()> {
        let (slot, _) = split_id(id);
        self.ensure(&[slot])
    }

    /// The reach of a slot. A cold segment is read from its blob and stays cold.
    fn reach_of(&mut self, slot: u32) -> SResult<Reach> {
        if let Some(reach) = self.reach[slot as usize] {
            return Ok(reach);
        }
        let reach = match &self.slots[slot as usize] {
            Slot::Resident(s) => s.reach(),
            Slot::Cold(d) => Reach::of_blob(d)?,
            Slot::Evicted => Reach::of_blob(&self.blob_of(slot)?)?,
        };
        self.reach[slot as usize] = Some(reach);
        Ok(reach)
    }

    /// Ids of the live nodes that intersect `[addr, end)`. Only the segments that can hold such a node are loaded.
    /// None if one of these segments has a node of unknown size.
    pub fn nodes_intersecting(&mut self, addr: u64, end: u64) -> SResult<Option<Vec<u64>>> {
        self.query_nodes(addr, Some(end))
    }

    /// A point lookup includes every exact start, even for blocks of zero or unknown size.
    fn nodes_containing(&mut self, addr: u64) -> SResult<Vec<u64>> {
        Ok(self
            .query_nodes(addr, None)?
            .expect("point queries always have a result"))
    }

    /// For a region, keep the half-open comparisons and the fallback for unknown sizes.
    /// Return matches in graph order regardless of segment paging.
    fn query_nodes(&mut self, addr: u64, end: Option<u64>) -> SResult<Option<Vec<u64>>> {
        let mut hits = Vec::new();
        let window_mask = (1u64 << self.shift) - 1;
        for slot in 0..self.slots.len() as u32 {
            let base = self.base(slot);
            if end.map_or(base > addr, |end| base >= end) {
                continue;
            }
            let reach = self.reach_of(slot)?;
            if end.is_some() && reach.unsized_node {
                return Ok(None);
            }
            let exact = end.is_none() && addr - base <= window_mask;
            if !exact && base as u128 + reach.end as u128 <= addr as u128 {
                continue;
            }
            let lo = addr
                .saturating_sub(reach.max_size.saturating_sub(1) as u64)
                .saturating_sub(base);
            let hi = (end.map_or(addr, |end| end - 1) - base).min(window_mask);
            if lo > hi {
                continue;
            }
            self.ensure(&[slot])?;
            let seg = self.seg(slot);
            seg.visit_starts(lo as u32, hi as u32, |addr_lo, mut local| {
                let start = base | addr_lo as u64;
                while local != NIL {
                    let (_, size, seq, _) = seg.live_fields(local);
                    if (end.is_none() && start == addr)
                        || start as i128 + size as i128 > addr as i128
                    {
                        hits.push(seq);
                    }
                    local = seg.next_at_addr(local);
                }
            });
        }
        hits.sort_unstable();
        Ok(Some(
            hits.into_iter()
                .map(|seq| self.order[seq as usize])
                .collect(),
        ))
    }

    /// The caller already checked exact starts. Only the first node at each address is eligible.
    fn first_containing_node(&mut self, addr: u64, limit: u64) -> SResult<Option<u64>> {
        let lo = addr.saturating_sub(limit);
        let window_mask = (1u64 << self.shift) - 1;
        for window in (lo >> self.shift)..=(addr >> self.shift) {
            let Some(&slot) = self.windows.get(&window) else {
                continue;
            };
            let base = self.base(slot);
            if window != addr >> self.shift
                && base.saturating_add(self.reach_of(slot)?.end as u64) <= addr
            {
                continue;
            }
            self.ensure(&[slot])?;
            let seg = self.seg(slot);
            let mut best = None;
            seg.visit_starts(
                lo.saturating_sub(base) as u32,
                (addr - base).min(window_mask) as u32,
                |offset, local| {
                    let start = base | offset as u64;
                    let (_, size, _, _) = seg.live_fields(local);
                    if (start == addr || addr - start < size.max(0) as u64)
                        && best.is_none_or(|(prev, _)| start < prev)
                    {
                        best = Some((start, local));
                    }
                },
            );
            if let Some((_, local)) = best {
                return Ok(Some(node_id(slot, local)));
            }
        }
        Ok(None)
    }

    /// Function addresses of the nodes whose last instruction is at one of `ins_addrs`. We only check the nodes at
    /// the addresses in `[ins_addr - max_span, ins_addr]` where a node contains `ins_addr`. None if
    /// `nodes_intersecting` returns None for one of the addresses.
    pub fn funcs_with_last_ins_at(
        &mut self,
        ins_addrs: &[u64],
        max_span: u64,
    ) -> SResult<Option<Vec<u64>>> {
        let Some(&max_addr) = ins_addrs.iter().max() else {
            return Ok(Some(Vec::new()));
        };
        if max_addr == u64::MAX {
            return Ok(None);
        }
        for slot in 0..self.slots.len() as u32 {
            if self.base(slot) <= max_addr && self.reach_of(slot)?.unsized_node {
                return Ok(None);
            }
        }
        let window_mask = (1u64 << self.shift) - 1;
        let mut out = Vec::new();
        for &addr in ins_addrs {
            let min_start = addr.saturating_sub(max_span);
            for window in (min_start >> self.shift)..=(addr >> self.shift) {
                let Some(&slot) = self.windows.get(&window) else {
                    continue;
                };
                let base = window << self.shift;
                if base.saturating_add(self.reach_of(slot)?.end as u64) <= addr {
                    continue;
                }
                self.ensure(&[slot])?;
                let seg = self.seg(slot);
                let lo = (min_start.max(base) & window_mask) as u32;
                let hi = (addr.min(base | window_mask) & window_mask) as u32;
                for addr_lo in lo..=hi {
                    let locals = seg.locals_at(addr_lo);
                    let start = base | addr_lo as u64;
                    let contains = |&l: &u32| {
                        let size = seg.live_fields(l).1;
                        addr < start.saturating_add(size as u64)
                    };
                    if !locals.iter().any(contains) {
                        continue;
                    }
                    for l in locals {
                        let (ins_base, sizes) = seg.ins(l);
                        let Some((_, before_last)) = sizes.split_last() else {
                            continue;
                        };
                        let last = before_last
                            .iter()
                            .fold(ins_base, |a, &size| a.wrapping_add(size as u64));
                        if last == addr
                            && let Some(func) = seg.func(l)
                        {
                            out.push(func);
                        }
                    }
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        Ok(Some(out))
    }

    /// Keys of the first node at each address in `[min_start, addr]` whose block starts at or contains `addr`, in
    /// address order. A node that does not start at `addr` only counts with `anyaddr` and a known size. With `arm`,
    /// the Thumb bit is not part of the start of a block. Only the segments that can hold such a node are loaded.
    pub fn first_keys_containing(
        &mut self,
        addr: u64,
        min_start: u64,
        arm: bool,
        anyaddr: bool,
    ) -> SResult<Vec<(u64, i64)>> {
        let max_start = if arm { addr | 1 } else { addr };
        let window_mask = (1u64 << self.shift) - 1;
        let mut out = Vec::new();
        for window in (min_start >> self.shift)..=(max_start >> self.shift) {
            let Some(&slot) = self.windows.get(&window) else {
                continue;
            };
            let base = window << self.shift;
            let exact = window == addr >> self.shift || window == max_start >> self.shift;
            if !exact && base.saturating_add(self.reach_of(slot)?.end as u64) <= addr {
                continue;
            }
            self.ensure(&[slot])?;
            let seg = self.seg(slot);
            let lo = (min_start.max(base) & window_mask) as u32;
            let hi = (max_start.min(base | window_mask) & window_mask) as u32;
            let mut heads = Vec::new();
            seg.visit_starts(lo, hi, |a, local| heads.push((a, local)));
            heads.sort_unstable();
            for (addr_lo, local) in heads {
                let start = base | addr_lo as u64;
                let actual = if arm { start & 0xFFFF_FFFE } else { start };
                if actual > addr {
                    continue;
                }
                let (_, size, _, _) = seg.live_fields(local);
                let contains = anyaddr && size >= 0 && addr < actual.saturating_add(size as u64);
                if actual == addr || contains {
                    out.push((start, size as i64));
                }
            }
        }
        Ok(out)
    }

    /// The node that owns the block ID `addr`.
    pub fn block_id_node(&mut self, addr: u64) -> SResult<Option<u64>> {
        let (window, addr_lo) = self.split_addr(addr);
        let Some(&slot) = self.windows.get(&window) else {
            return Ok(None);
        };
        self.ensure(&[slot])?;
        Ok(self
            .seg(slot)
            .block_id_local(addr_lo)
            .map(|l| node_id(slot, l)))
    }

    /// Makes a node the owner of the block ID of its address.
    pub fn set_block_id_node(&mut self, id: u64) -> SResult<()> {
        let (slot, local) = self.check_live_loaded(id)?;
        let addr_lo = self.seg(slot).live_fields(local).0;
        if self.seg(slot).block_id_local(addr_lo) != Some(local) {
            self.seg_mut(slot).set_block_id_local(addr_lo, Some(local));
        }
        Ok(())
    }

    /// Leaves the block ID `addr` without an owner.
    pub fn clear_block_id(&mut self, addr: u64) -> SResult<()> {
        let (window, addr_lo) = self.split_addr(addr);
        let Some(&slot) = self.windows.get(&window) else {
            return Ok(());
        };
        self.ensure(&[slot])?;
        if self.seg(slot).block_id_local(addr_lo).is_some() {
            self.seg_mut(slot).set_block_id_local(addr_lo, None);
        }
        Ok(())
    }

    /// The largest node address that is not above `addr` (`floor`), or the smallest one that is not below it.
    pub fn nearest_addr(&mut self, addr: u64, floor: bool) -> SResult<Option<u64>> {
        let (window, _) = self.split_addr(addr);
        let mut slots: Vec<(u64, u32)> = self
            .slot_windows
            .iter()
            .enumerate()
            .filter(|(_, w)| if floor { **w <= window } else { **w >= window })
            .map(|(slot, &w)| (w, slot as u32))
            .collect();
        slots.sort_unstable();
        if floor {
            slots.reverse();
        }
        for (_, slot) in slots {
            self.ensure(&[slot])?;
            let base = self.base(slot);
            let addrs = self.seg(slot).by_addr.keys().map(|lo| base | lo as u64);
            let found = if floor {
                addrs.filter(|&a| a <= addr).max()
            } else {
                addrs.filter(|&a| a >= addr).min()
            };
            if found.is_some() {
                return Ok(found);
            }
        }
        Ok(None)
    }

    /// Read the first node while its address lookup still pins the segment.
    pub(crate) fn scan_node_at(&mut self, addr: u64) -> SResult<Option<(ScanNode, Option<u64>)>> {
        Ok(self.lookup_with_hint(addr, None)?.1)
    }

    pub fn has_addr(&mut self, addr: u64) -> SResult<bool> {
        let (window, addr_lo) = self.split_addr(addr);
        let Some(&slot) = self.windows.get(&window) else {
            return Ok(false);
        };
        self.ensure(&[slot])?;
        Ok(self.seg(slot).by_addr.get(addr_lo).is_some())
    }

    pub fn addrs(&mut self) -> SResult<Vec<u64>> {
        let mut out = Vec::new();
        for slot in 0..self.slots.len() as u32 {
            self.ensure(&[slot])?;
            let base = self.base(slot);
            out.extend(self.seg(slot).by_addr.keys().map(|lo| base | lo as u64));
        }
        Ok(out)
    }

    pub fn remove_node(&mut self, id: u64) -> SResult<bool> {
        self.remove_split_node(id, false)
    }

    /// When a padding split has already copied all the outgoing calls
    /// to a different live source, every surviving call destination
    /// still has a witness. Do not walk its incoming edges again.
    pub(crate) fn remove_split_node(&mut self, id: u64, calls_copied: bool) -> SResult<bool> {
        let (slot, local) = split_id(id);
        if (slot as usize) >= self.slots.len() {
            return Ok(false);
        }
        self.ensure(&[slot])?;
        if !self.seg(slot).is_live(local) {
            return Ok(false);
        }
        let (addr_lo, _, seq, _) = self.seg(slot).live_fields(local);

        // phase 1: this segment. Record cross-segment endpoints to mirror afterwards.
        let seg = self.seg(slot);
        let mut foreign = SmallVec::<[(u64, bool); 2]>::new(); // (foreign id, this node called it)
        let mut proxies = SmallVec::<[u32; 2]>::new();
        let mut local_call_dsts = SmallVec::<[u32; 1]>::new();
        let mut removed = 0usize;
        for dir in [OUT, IN] {
            let start = proxies.len();
            for e in seg.g.edges(local, dir) {
                if dir == IN && e.src == local {
                    continue; // self-loop counted once
                }
                removed += 1;
                let other = if dir == OUT { e.dst } else { e.src };
                let called = !calls_copied && dir == OUT && self.rec_is_call(&seg.g.record(e));
                if let Some(remote) = seg.g.foreign(other) {
                    foreign.push((remote, called));
                    proxies.push(other);
                } else if called && other != local {
                    local_call_dsts.push(other);
                }
            }
            // Proxy removal order determines which IDs get reused next.
            proxies[start..].reverse();
        }
        {
            let seg = self.seg_mut(slot);
            seg.unlink_addr(local, addr_lo);
            seg.drop_side(local);
            seg.g.remove_node(local);
            for p in proxies {
                seg.gc_proxy(p);
            }
        }
        for d in local_call_dsts {
            self.recheck_call_dst(slot, d);
        }
        self.order[seq as usize] = NIL_ID;
        self.n_live -= 1;
        self.n_edges -= removed;
        self.finish(&[slot])?;

        // phase 2: mirrors in the other segments.
        foreign.sort_unstable();
        foreign.dedup_by_key(|f| f.0);
        for (fid, called) in foreign {
            let (fslot, flocal) = split_id(fid);
            self.ensure(&[fslot])?;
            let seg = self.seg_mut(fslot);
            if let Some(p) = seg.proxy_of.remove(&seg.g, id) {
                seg.g.remove_proxy(p);
            }
            if called {
                self.recheck_call_dst(fslot, flocal);
            }
            self.finish(&[fslot])?;
        }
        Ok(true)
    }

    // --- edges -----------------------------------------------------------------------------------

    /// Clear `dst`'s sticky flag if no call edge into it remains.
    fn recheck_call_dst(&mut self, slot: u32, local: u32) {
        let seg = self.seg(slot);
        let (_, _, _, call_dst) = seg.live_fields(local);
        if !call_dst {
            return;
        }
        let other = seg
            .g
            .edges(local, IN)
            .any(|e| self.rec_is_call(&seg.g.record(e)));
        if !other {
            self.seg_mut(slot).set_call_dst(local, false);
        }
    }

    pub fn add_edge(
        &mut self,
        src: u64,
        dst: u64,
        present: u8,
        jumpkind: Option<&str>,
        ins_addr: Option<u64>,
        stmt_idx: Option<i64>,
    ) -> SResult<bool> {
        self.finish_edges();
        self.edge_with_fields(
            src,
            dst,
            (present, jumpkind),
            ins_addr,
            stmt_idx,
            Endpoints::Validate,
        )
        .map(Option::unwrap)
    }

    /// Only for scanner jobs whose two endpoints were verified under
    /// this exclusive borrow. A newly inserted target cannot have any
    /// incoming edges yet, even when it reuses a vacant slot.
    pub(crate) fn add_live_edge(
        &mut self,
        src: u64,
        dst: u64,
        jumpkind: u16,
        ins_addr: Option<u64>,
        stmt_idx: Option<i64>,
        new_target: bool,
    ) -> SResult<Option<bool>> {
        let targets = if new_target {
            Endpoints::NewTarget
        } else {
            Endpoints::Live
        };
        // A scan job already has a numeric VEX kind. Once its name has
        // been interned in this store, use that local ID directly. Let
        // the normal insertion path assign IDs in first successful use
        // order and validate uncommon fields before interning.
        use crate::cfg::jobs::{JK_BORING, JK_CALL, JK_FAKERET, jk_name};
        let jk = match jumpkind {
            JK_BORING => self.common_jk[0],
            JK_CALL => self.common_jk[1],
            JK_FAKERET => self.common_jk[2],
            _ => NO_JK,
        };
        if jk != NO_JK
            && let Some(stmt) = stmt_idx.and_then(|s| i32::try_from(s).ok())
        {
            let rec = EdgeRec {
                ins_addr: ins_addr.unwrap_or(NO_INS_ADDR),
                stmt_idx: stmt,
                jk,
                present: Present::from_bits(7),
            };
            if self.writer.is_some() {
                self.queue_edge(src, dst, rec, jumpkind == JK_CALL, targets);
                return Ok(None);
            }
            return self.put_edge_rec(src, dst, rec, None, targets);
        }
        self.edge_with_fields(
            src,
            dst,
            (7, Some(jk_name(jumpkind))),
            ins_addr,
            stmt_idx,
            targets,
        )
    }

    fn edge_with_fields(
        &mut self,
        src: u64,
        dst: u64,
        (present, jumpkind): (u8, Option<&str>),
        ins_addr: Option<u64>,
        stmt_idx: Option<i64>,
        endpoints: Endpoints,
    ) -> SResult<Option<bool>> {
        let stmt_idx = match stmt_idx {
            None => NO_STMT_IDX,
            Some(v) => i32::try_from(v)
                .map_err(|_| StoreError::Range(format!("stmt_idx {v} does not fit in 32 bits")))?,
        };
        let rec = EdgeRec {
            ins_addr: ins_addr.unwrap_or(NO_INS_ADDR),
            stmt_idx,
            jk: NO_JK,
            present: Present::from_bits(present),
        };
        self.put_edge_rec(src, dst, rec, jumpkind, endpoints)
    }

    /// The writer owns all adjacency. Pin and dirty each resident
    /// window once. Only the target of a call needs a vertex update.
    /// A validating insertion already touched both slots before
    /// checking its endpoints, even if that check failed.
    #[inline]
    fn queue_edge(
        &mut self,
        src: u64,
        dst: u64,
        rec: EdgeRec,
        is_call: bool,
        endpoints: Endpoints,
    ) {
        debug_assert!(self.all_resident() && self.active_walk.is_none());
        let (a, _sl) = split_id(src);
        let (b, dl) = split_id(dst);
        debug_assert!(self.seg(a).is_live(_sl) && self.seg(b).is_live(dl));
        if endpoints != Endpoints::Validate {
            self.tick += 1;
        }
        if a != b {
            self.slots[a as usize].edit(a).last_used = self.tick;
        }
        let target = self.slots[b as usize].edit(b);
        target.last_used = self.tick;
        if is_call {
            target.set_call_dst(dl, true);
        }
        if self
            .writer
            .as_mut()
            .unwrap()
            .push(src, dst, rec, endpoints == Endpoints::NewTarget)
        {
            self.check_edge_budget();
        }
    }

    fn put_edge_rec(
        &mut self,
        src: u64,
        dst: u64,
        mut rec: EdgeRec,
        jumpkind: Option<&str>,
        endpoints: Endpoints,
    ) -> SResult<Option<bool>> {
        let (a, sl) = split_id(src);
        let (b, dl) = split_id(dst);
        if (a as usize) >= self.slots.len() {
            return Err(StoreError::NotLive(src));
        }
        if (b as usize) >= self.slots.len() {
            return Err(StoreError::NotLive(dst));
        }
        if self.writer.is_none() || endpoints == Endpoints::Validate {
            if a == b {
                self.ensure(&[a])?;
            } else {
                self.ensure(&[a, b])?;
            }
        }
        if endpoints == Endpoints::Validate {
            if !self.seg(a).is_live(sl) {
                return Err(StoreError::NotLive(src));
            }
            if !self.seg(b).is_live(dl) {
                return Err(StoreError::NotLive(dst));
            }
        } else {
            debug_assert!(self.seg(a).is_live(sl) && self.seg(b).is_live(dl));
        }
        if jumpkind.is_some() {
            rec.jk = self.intern_jk(jumpkind);
        }
        let is_call = rec.has(PRESENT_JUMPKIND) && self.rec_is_call(&rec);
        if self.writer.is_some() {
            self.queue_edge(src, dst, rec, is_call, endpoints);
            return Ok(None);
        }
        // Marking a call destination only updates a flag. The graph
        // allocations on both sides and the proxy indexes determine
        // whether the byte estimate needs to be refreshed.
        let fresh = endpoints == Endpoints::NewTarget;
        self.finish_walk();
        let (new, unchanged) = if a == b {
            let seg = self.slots[a as usize].edit(a);
            if is_call {
                seg.set_call_dst(dl, true);
            }
            let fits = seg.g.edge_fits();
            (seg.g.local_edge(sl, dl, rec, fresh), fits)
        } else {
            let [outgoing, incoming] = self
                .slots
                .get_disjoint_mut([a as usize, b as usize])
                .expect("two distinct pinned segments");
            let seg = outgoing.edit(a);
            let mirror = incoming.edit(b);
            if is_call {
                mirror.set_call_dst(dl, true);
            }
            seg.edge_page()
                .cross(mirror.edge_page(), src, dst, rec, fresh)
        };
        if new {
            self.n_edges += 1;
        }
        // Pinned segments can still leave the graph over budget.
        // Enforce eviction after unpinning even when nothing grew.
        if !unchanged || self.resident_bytes > self.budget {
            if a == b {
                self.finish(&[a])?;
            } else {
                self.finish(&[a, b])?;
            }
        }
        Ok(Some(new))
    }

    /// Local index of `dst` as seen from `src`'s segment (itself, or its proxy), if any.
    fn local_in(&self, slot: u32, other: u64) -> Option<u32> {
        let (s, l) = split_id(other);
        if s == slot {
            Some(l)
        } else {
            let seg = self.seg(slot);
            seg.proxy_of.get(&seg.g, other)
        }
    }

    pub fn has_edge(&mut self, src: u64, dst: u64) -> SResult<bool> {
        let (a, sl) = split_id(src);
        if (a as usize) >= self.slots.len() {
            return Ok(false);
        }
        self.ensure(&[a])?;
        if !self.seg(a).is_live(sl) {
            return Ok(false);
        }
        Ok(match self.local_in(a, dst) {
            Some(dl) => self.seg(a).find(sl, dl).is_some(),
            None => false,
        })
    }

    pub fn edge_rec(&mut self, src: u64, dst: u64) -> SResult<Option<EdgeRec>> {
        let (a, sl) = split_id(src);
        if (a as usize) >= self.slots.len() {
            return Ok(None);
        }
        self.ensure(&[a])?;
        if !self.seg(a).is_live(sl) {
            return Ok(None);
        }
        Ok(match self.local_in(a, dst) {
            Some(dl) => self.seg(a).rec(sl, dl),
            None => None,
        })
    }

    pub fn remove_edge(&mut self, src: u64, dst: u64) -> SResult<bool> {
        let (a, sl) = split_id(src);
        let (b, dl) = split_id(dst);
        if (a as usize) >= self.slots.len() || (b as usize) >= self.slots.len() {
            return Ok(false);
        }
        self.ensure(&[a, b])?;
        if !self.seg(a).is_live(sl) || !self.seg(b).is_live(dl) {
            return Ok(false);
        }
        let Some(dl_in_a) = self.local_in(a, dst) else {
            return Ok(false);
        };
        let Some(rec) = self.seg_mut(a).del_edge(sl, dl_in_a) else {
            return Ok(false);
        };
        if a != b {
            self.seg_mut(a).gc_proxy(dl_in_a);
            let sl_in_b = self.local_in(b, src).expect("mirror proxy missing");
            let seg = self.seg_mut(b);
            seg.del_edge(sl_in_b, dl);
            seg.gc_proxy(sl_in_b);
        }
        if self.rec_is_call(&rec) {
            self.recheck_call_dst(b, dl);
        }
        self.n_edges -= 1;
        self.finish(&[a, b])?;
        Ok(true)
    }

    /// Pick the first non-placeholder successor in insertion order.
    /// Keep the common one- and two-edge lists on the stack. Even when
    /// resolving the first address pages out the source segment, the
    /// remaining node IDs are independent of its local proxy indices.
    pub(crate) fn has_resolved_successor(
        &mut self,
        id: u64,
        unresolved: (u64, u64),
    ) -> SResult<bool> {
        let (slot, local) = self.check_live_loaded(id)?;
        let seg = self.seg(slot);
        let targets: SmallVec<[u64; 2]> = seg
            .g
            .edges(local, OUT)
            .map(|edge| seg.id_of_local(slot, edge.dst))
            .collect();
        for dst in targets.into_iter().rev() {
            let addr = self.node_key(dst)?.0;
            if addr != unresolved.0 && addr != unresolved.1 {
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub fn successors(&mut self, id: u64) -> SResult<Vec<u64>> {
        let (slot, local) = self.check_live_loaded(id)?;
        let seg = self.seg(slot);
        Ok(seg
            .out_locals(local)
            .into_iter()
            .map(|l| seg.id_of_local(slot, l))
            .collect())
    }

    pub fn predecessors(&mut self, id: u64) -> SResult<Vec<u64>> {
        let (slot, local) = self.check_live_loaded(id)?;
        let seg = self.seg(slot);
        Ok(seg
            .in_locals(local)
            .into_iter()
            .map(|l| seg.id_of_local(slot, l))
            .collect())
    }

    pub fn out_edges_rec(&mut self, id: u64) -> SResult<IncidentEdges> {
        let (slot, local) = self.check_live_loaded(id)?;
        Ok(self.seg(slot).incident_edges(slot, local, OUT))
    }

    pub fn in_edges_rec(&mut self, id: u64) -> SResult<IncidentEdges> {
        let (slot, local) = self.check_live_loaded(id)?;
        Ok(self.seg(slot).incident_edges(slot, local, IN))
    }

    pub fn out_degree(&mut self, id: u64) -> SResult<usize> {
        let (slot, local) = self.check_live_loaded(id)?;
        Ok(self.seg(slot).g.edges(local, OUT).count())
    }

    pub fn in_degree(&mut self, id: u64) -> SResult<usize> {
        let (slot, local) = self.check_live_loaded(id)?;
        Ok(self.seg(slot).g.edges(local, IN).count())
    }

    fn check_live_loaded(&mut self, id: u64) -> SResult<(u32, u32)> {
        let (slot, _) = split_id(id);
        if (slot as usize) >= self.slots.len() {
            return Err(StoreError::NotLive(id));
        }
        self.ensure(&[slot])?;
        self.check_live(id)
    }

    /// `(src, dst, rec)` for every edge: nodes in insertion order, successors in insertion order.
    pub fn edges_rec(&mut self) -> SResult<Vec<(u64, u64, EdgeRec)>> {
        let mut out = Vec::with_capacity(self.n_edges);
        if self.all_resident() {
            for &id in &self.order {
                if id == NIL_ID {
                    continue;
                }
                let (slot, local) = split_id(id);
                let seg = self.seg(slot);
                seg.append_edges(id, slot, local, &mut out);
            }
            return Ok(out);
        }
        for (_, slot, local) in self.live_by_seq()? {
            self.ensure(&[slot])?;
            let seg = self.seg(slot);
            let id = node_id(slot, local);
            seg.append_edges(id, slot, local, &mut out);
        }
        Ok(out)
    }

    pub fn is_call_destination(&mut self, id: u64) -> SResult<bool> {
        let (slot, local) = split_id(id);
        if (slot as usize) >= self.slots.len() {
            return Ok(false);
        }
        self.ensure(&[slot])?;
        let seg = self.seg(slot);
        Ok(seg.is_live(local) && seg.live_fields(local).3)
    }

    pub fn call_destinations(&mut self) -> SResult<Vec<u64>> {
        let mut out: Vec<(u32, u64)> = Vec::new();
        for slot in 0..self.slots.len() as u32 {
            self.ensure(&[slot])?;
            let seg = self.seg(slot);
            for n in seg.g.node_indices() {
                if let Some(Vertex::Live { seq, flags, .. }) = seg.g.node(n)
                    && *flags & FLAG_CALL_DST != 0
                {
                    out.push((*seq, node_id(slot, n)));
                }
            }
        }
        out.sort_unstable();
        Ok(out.into_iter().map(|(_, id)| id).collect())
    }

    // --- whole-store operations ------------------------------------------------------------------

    pub fn clear(&mut self) -> SResult<()> {
        if let Some(b) = self.backend.as_mut() {
            b.delete_all()?;
        }
        let shift = self.shift;
        let backend = self.backend.take();
        let budget = self.budget;
        *self = Store::new(shift);
        self.backend = backend;
        self.budget = budget;
        Ok(())
    }

    /// A fully resident copy without a backend.
    pub fn copy(&mut self) -> SResult<Store> {
        let mut slots = Vec::with_capacity(self.slots.len());
        for i in 0..self.slots.len() {
            slots.push(match &self.slots[i] {
                Slot::Resident(s) => Slot::Resident(s.clone()),
                Slot::Cold(d) => Slot::Cold(d.clone()),
                Slot::Evicted => Slot::Cold(self.blob_of(i as u32)?),
            });
        }
        Ok(Store {
            shift: self.shift,
            windows: self.windows.clone(),
            slot_windows: self.slot_windows.clone(),
            slots,
            reach: self.reach.clone(),
            order: self.order.clone(),
            n_live: self.n_live,
            n_edges: self.n_edges,
            jumpkinds: self.jumpkinds.clone(),
            jk_index: self.jk_index.clone(),
            common_jk: self.common_jk,
            jk_is_call: self.jk_is_call.clone(),
            backend: None,
            budget: usize::MAX,
            resident_bytes: 0,
            nonresident: self.nonresident,
            tick: 0,
            stats: Stats::default(),
            trace_id: Default::default(),
            active_walk: None,
            writer: None,
            synchronous: false,
        }
        .with_resident_bytes())
    }

    fn with_resident_bytes(mut self) -> Store {
        self.resident_bytes = self
            .slots
            .iter()
            .map(|s| match s {
                Slot::Resident(seg) => seg.bytes,
                _ => 0,
            })
            .sum();
        self
    }

    /// True if every node record has a function address. No segment becomes resident.
    pub fn node_functions_complete(&mut self) -> SResult<bool> {
        for i in 0..self.slots.len() {
            let complete = match &self.slots[i] {
                Slot::Resident(s) => {
                    s.g.node_indices()
                        .filter_map(|n| s.g.node(n))
                        .all(|n| !matches!(n, Vertex::Live { func: NO_OWNER, .. }))
                }
                Slot::Cold(d) => blob_has_all_funcs(d)?,
                Slot::Evicted => blob_has_all_funcs(&self.blob_of(i as u32)?)?,
            };
            if !complete {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The postcard blob of one segment (encoded, cloned or fetched; never decoded).
    fn blob_of(&mut self, slot: u32) -> SResult<Vec<u8>> {
        match &self.slots[slot as usize] {
            Slot::Resident(s) => s.encode(),
            Slot::Cold(d) => Ok(d.clone()),
            Slot::Evicted => {
                let window = self.slot_windows[slot as usize];
                let backend = self.backend.as_mut().expect("evicted without backend");
                let data = backend
                    .get(window)?
                    .ok_or_else(|| StoreError::Backend(format!("segment {window:#x} missing")))?;
                if backend.packed()
                    && let Some(bytes) = data.strip_prefix(&storage::PREFIX)
                {
                    postcard::to_stdvec(&storage::unpack(self.base(slot), bytes)?)
                        .map_err(|e| StoreError::Corrupt(e.to_string()))
                } else {
                    Ok(data)
                }
            }
        }
    }

    pub fn header_bytes(&self) -> SResult<Vec<u8>> {
        let h = Header {
            shift: self.shift,
            slot_windows: self.slot_windows.clone(),
            order: self.order.clone(),
            n_live: self.n_live,
            n_edges: self.n_edges,
            jumpkinds: self.jumpkinds.clone(),
        };
        let mut out = vec![FORMAT_VERSION];
        postcard::to_io(&h, &mut out).map_err(|e| StoreError::Corrupt(e.to_string()))?;
        Ok(out)
    }

    pub fn segment_blobs(&mut self) -> SResult<Vec<Vec<u8>>> {
        (0..self.slots.len() as u32)
            .map(|s| self.blob_of(s))
            .collect()
    }

    pub fn header_version(header: &[u8]) -> SResult<u8> {
        match header.first() {
            Some(&v) if (OLDEST_READABLE_VERSION..=FORMAT_VERSION).contains(&v) => Ok(v),
            Some(v) => Err(StoreError::Corrupt(format!(
                "unsupported blob format version {v}; versions {OLDEST_READABLE_VERSION}..={FORMAT_VERSION} are readable"
            ))),
            None => Err(StoreError::Corrupt("empty header".into())),
        }
    }

    /// Rebuild from a header and one blob per segment; segments stay cold until first touched. Version 2 blobs
    /// are upgraded right away (their node fields are empty until set).
    pub fn from_blobs(header: &[u8], blobs: Vec<Vec<u8>>) -> SResult<Store> {
        let version = Self::header_version(header)?;
        let h: Header =
            postcard::from_bytes(&header[1..]).map_err(|e| StoreError::Corrupt(e.to_string()))?;
        if h.slot_windows.len() != blobs.len() {
            return Err(StoreError::Corrupt("segment count mismatch".into()));
        }
        let mut s = Store::new(h.shift);
        for jk in &h.jumpkinds {
            s.intern_jk(Some(jk));
        }
        for (i, &w) in h.slot_windows.iter().enumerate() {
            s.windows.insert(w, i as u32);
        }
        s.slot_windows = h.slot_windows;
        s.reach = vec![None; blobs.len()];
        s.slots = if version == FORMAT_VERSION {
            blobs.into_iter().map(Slot::Cold).collect()
        } else {
            // re-encoded as current blobs, so that segments stay cold (attaching a backend must not write)
            blobs
                .into_iter()
                .map(|b| Ok(Slot::Cold(Segment::decode_v2(&b)?.encode()?)))
                .collect::<SResult<Vec<Slot>>>()?
        };
        s.nonresident = s.slots.len();
        s.order = h.order;
        s.n_live = h.n_live;
        s.n_edges = h.n_edges;
        Ok(s.with_resident_bytes())
    }

    pub fn to_bytes(&mut self) -> SResult<Vec<u8>> {
        let blobs = self.segment_blobs()?;
        let header = self.header_bytes()?;
        postcard::to_stdvec(&(header, blobs)).map_err(|e| StoreError::Corrupt(e.to_string()))
    }

    pub fn from_bytes(data: &[u8]) -> SResult<Store> {
        let (header, blobs): (Vec<u8>, Vec<Vec<u8>>) =
            postcard::from_bytes(data).map_err(|e| StoreError::Corrupt(e.to_string()))?;
        Store::from_blobs(&header, blobs)
    }
}

// --- Python class ------------------------------------------------------------------------------

/// Temporary immutable store for the final CFG writer. The pages move
/// here, not their contents. Only complete resident stores can publish a
/// view. Readers never need to fetch, evict or change a graph page.
struct FlushPages {
    slots: Vec<Slot>,
    windows: WindowIndex,
    shift: u32,
    // The writer does not advance the clock. Keep just the last touch
    // for each page, including failed lookups in a resident window.
    clock: Mutex<(u64, Vec<u64>)>,
}

type FlushView = std::sync::RwLock<Option<Box<FlushPages>>>;

impl FlushPages {
    fn lookup(&self, addr: u64) -> Option<(&Segment, u32)> {
        let &i = self.windows.get(&(addr >> self.shift))?;
        let Slot::Resident(seg) = &self.slots[i as usize] else {
            unreachable!()
        };
        let (tick, last) = &mut *self.clock.lock().unwrap();
        *tick += 1;
        last[i as usize] = *tick;
        Some((seg, (addr - seg.base) as u32))
    }

    fn block(&self, addr: u64) -> Option<(i64, bool)> {
        let (seg, offset) = self.lookup(addr)?;
        let local = seg.by_addr.get(offset)?;
        let flags = seg.flags(local);
        if flags & FLAG_SYSCALL != 0 || seg.spnames.contains_key(&local) {
            return None;
        }
        Some((i64::from(seg.live_fields(local).1), flags & FLAG_THUMB != 0))
    }

    fn instructions(&self, addr: u64, size: u32) -> Option<(u64, &[u8])> {
        let size = i32::try_from(size).ok()?;
        let (seg, offset) = self.lookup(addr)?;
        Some(seg.ins(seg.find_local(offset, size)?))
    }
}

/// Return the pages and their access order before marking any of them
/// clean, including on a write error or if an encoder unwinds.
struct Published<'a> {
    view: &'a FlushView,
    slots: &'a mut Vec<Slot>,
    tick: &'a mut u64,
}

impl Drop for Published<'_> {
    fn drop(&mut self) {
        let data = self.view.write().unwrap().take().unwrap();
        *self.slots = data.slots;
        let (tick, last) = data.clock.into_inner().unwrap();
        *self.tick = tick;
        for (slot, time) in self.slots.iter_mut().zip(last) {
            if let Slot::Resident(seg) = slot {
                seg.last_used = seg.last_used.max(time);
            }
        }
    }
}

#[pyclass(module = "angr.rustylib.cfg.graph", frozen)]
pub struct CfgGraph {
    /// Backend calls run Python (py-lmdb releases the GIL), so another thread may call in while an operation
    /// is in flight; a mutex (not pyo3's borrow checker) makes that wait instead of raising.
    inner: Mutex<Inner>,
    reads: FlushView,
    /// Token of the thread holding `inner` (0: none); see `lock`.
    owner: AtomicU64,
}

struct Inner {
    store: Store,
    /// Interned jumpkind strings, parallel to `Store::jumpkinds`.
    jk_py: Vec<Py<PyString>>,
}

static NEXT_THREAD_TOKEN: AtomicU64 = AtomicU64::new(1);
thread_local! {
    static THREAD_TOKEN: u64 = NEXT_THREAD_TOKEN.fetch_add(1, Ordering::Relaxed);
}

fn thread_token() -> u64 {
    THREAD_TOKEN.with(|t| *t)
}

/// A held `CfgGraph` lock; records the owning thread for re-entrancy detection.
struct Locked<'a> {
    guard: MutexGuard<'a, Inner>,
    owner: &'a AtomicU64,
}

impl<'a> Locked<'a> {
    fn new(guard: MutexGuard<'a, Inner>, owner: &'a AtomicU64, me: u64) -> Self {
        owner.store(me, Ordering::Release);
        Locked { guard, owner }
    }
}

impl Deref for Locked<'_> {
    type Target = Inner;
    fn deref(&self) -> &Inner {
        &self.guard
    }
}

impl DerefMut for Locked<'_> {
    fn deref_mut(&mut self) -> &mut Inner {
        &mut self.guard
    }
}

impl Drop for Locked<'_> {
    fn drop(&mut self) {
        self.owner.store(0, Ordering::Release);
    }
}

impl CfgGraph {
    /// `(addr, size, flags)` of a node and whether the node has a SimProcedure name.
    pub(crate) fn node_spec_fields(&self, id: u64) -> PyResult<(u64, i64, u16, bool)> {
        let mut g = self.lock_nodes()?;
        Ok(g.store.node_spec_fields(id)?)
    }

    /// The first node at an address with the function of the node.
    pub(crate) fn first_node_and_func_at_addr(
        &self,
        addr: u64,
    ) -> PyResult<Option<(u64, Option<u64>)>> {
        let mut g = self.lock_nodes()?;
        Ok(g.store.first_node_and_func_at_addr(addr)?)
    }

    /// Interns the Python strings of jumpkinds that Rust callers added through `with_store`.
    pub fn sync_jumpkinds(&self, py: Python<'_>) -> PyResult<()> {
        let mut g = self.lock()?;
        g.sync_jk(py);
        Ok(())
    }

    /// Like with_store, synchronizing names of newly interned jumpkinds before releasing the lock.
    pub(crate) fn with_edge_updates<R>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&mut Store) -> PyResult<R>,
    ) -> PyResult<R> {
        let mut g = self.lock()?;
        let result = f(&mut g.store)?;
        if g.jk_py.len() < g.store.jumpkinds.len() {
            g.sync_jk(py);
        }
        Ok(result)
    }

    /// The scanner may read node metadata and append edges in order.
    /// Use with_edge_updates for callers that observe adjacency or merge results.
    pub(crate) fn with_scan_updates<R>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&mut Store) -> PyResult<R>,
    ) -> PyResult<R> {
        let mut g = self.lock_nodes()?;
        let result = f(&mut g.store)?;
        if g.jk_py.len() < g.store.jumpkinds.len() {
            g.sync_jk(py);
        }
        Ok(result)
    }

    /// Node queries can proceed independently of adjacency construction.
    pub(crate) fn with_scan_nodes<R>(
        &self,
        f: impl FnOnce(&mut Store) -> SResult<R>,
    ) -> PyResult<R> {
        let mut g = self.lock_nodes()?;
        Ok(f(&mut g.store)?)
    }

    /// Runs `f` on the store under the graph lock, for Rust callers outside this module. `f` must not run Python code
    /// that uses this graph.
    pub fn with_store<R>(&self, f: impl FnOnce(&mut Store) -> SResult<R>) -> PyResult<R> {
        let mut g = self.lock()?;
        Ok(f(&mut g.store)?)
    }

    pub(crate) fn with_block_ins<T>(
        &self,
        addr: u64,
        size: u32,
        read: impl FnOnce(Option<(u64, &[u8])>) -> T,
    ) -> PyResult<T> {
        // Release the read guard before waiting on the store mutex.
        if let Some(pages) = self.reads.read().unwrap().as_ref() {
            return Ok(read(pages.instructions(addr, size)));
        }
        self.with_store(|s| Ok(read(s.find_node_ins(addr, size)?)))
    }

    /// `(bytes_mode, manual_bytes)` of a live node, from Rust.
    pub fn node_bytes_rec(&self, id: u64) -> PyResult<(u8, Option<Vec<u8>>)> {
        self.with_scan_nodes(|s| s.node_bytes(id))
    }

    /// `CFGModel.add_node` from Rust: inserts (or overwrites) a node record, makes it the owner of the block ID of
    /// its address, and returns its id.
    pub fn add_model_node(&self, addr: u64, size: i64, fields: &NodeFields) -> PyResult<u64> {
        self.with_scan_nodes(|s| {
            let id = s.add_node_rec(addr, size, fields)?.0;
            s.set_block_id_node(id)?;
            Ok(id)
        })
    }

    fn wrap(py: Python<'_>, store: Store) -> CfgGraph {
        let jk_py = store
            .jumpkinds
            .iter()
            .map(|s| PyString::new(py, s).unbind())
            .collect();
        CfgGraph {
            inner: Mutex::new(Inner { store, jk_py }),
            owner: AtomicU64::new(0),
            reads: FlushView::default(),
        }
    }

    /// Lock without holding the GIL while waiting, so a thread blocked inside a backend call can finish. The
    /// thread that holds the lock must not re-enter (e.g. from a finalizer run inside a backend call): that would
    /// deadlock, so it raises instead.
    fn lock(&self) -> PyResult<Locked<'_>> {
        let mut g = self.lock_nodes()?;
        g.store.finish_edges();
        Ok(g)
    }

    fn lock_nodes(&self) -> PyResult<Locked<'_>> {
        let me = thread_token();
        loop {
            match self.inner.try_lock() {
                Ok(g) => return Ok(Locked::new(g, &self.owner, me)),
                Err(TryLockError::Poisoned(p)) => {
                    return Ok(Locked::new(p.into_inner(), &self.owner, me));
                }
                Err(TryLockError::WouldBlock) => {
                    if self.owner.load(Ordering::Acquire) == me {
                        return Err(PyRuntimeError::new_err(
                            "re-entrant CfgGraph access: the graph is being modified by a call on this thread",
                        ));
                    }
                    // A graph flush can include several slow database writes.
                    // Sleep on the mutex instead of competing with the writer
                    // for the GIL. Retry with Python attached so no Python
                    // callbacks can run between acquiring and setting owner.
                    Python::attach(|py| py.detach(|| drop(self.inner.lock())));
                }
            }
        }
    }
}

impl Inner {
    fn sync_jk(&mut self, py: Python<'_>) {
        while self.jk_py.len() < self.store.jumpkinds.len() {
            let s = &self.store.jumpkinds[self.jk_py.len()];
            self.jk_py.push(PyString::new(py, s).unbind());
        }
    }

    fn budget_bytes(&self) -> Option<usize> {
        self.store.is_paged().then_some(self.store.budget())
    }

    fn blobs_out<'py>(&mut self, py: Python<'py>) -> PyResult<ReduceArgs<'py>> {
        let blobs = self.store.segment_blobs()?;
        let header = PyBytes::new(py, &self.store.header_bytes()?);
        let list = PyList::new(py, blobs.iter().map(|b| PyBytes::new(py, b)))?;
        Ok((header, list))
    }

    fn edge_dict<'py>(&self, py: Python<'py>, e: &EdgeRec) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        if e.has(PRESENT_JUMPKIND) {
            if e.jk == NO_JK {
                d.set_item(intern!(py, "jumpkind"), py.None())?;
            } else {
                d.set_item(intern!(py, "jumpkind"), self.jk_py[e.jk as usize].bind(py))?;
            }
        }
        if e.has(PRESENT_INS_ADDR) {
            d.set_item(
                intern!(py, "ins_addr"),
                (e.ins_addr != NO_INS_ADDR).then_some(e.ins_addr),
            )?;
        }
        if e.has(PRESENT_STMT_IDX) {
            d.set_item(
                intern!(py, "stmt_idx"),
                (e.stmt_idx != NO_STMT_IDX).then_some(e.stmt_idx),
            )?;
        }
        Ok(d)
    }

    /// `(jumpkind, ins_addr, stmt_idx)` with None for absent or None-valued attributes.
    fn rec_tuple<'py>(&self, py: Python<'py>, e: &EdgeRec) -> EdgeTuple<'py> {
        let jk = (e.has(PRESENT_JUMPKIND) && e.jk != NO_JK)
            .then(|| self.jk_py[e.jk as usize].bind(py).clone());
        let ins = (e.has(PRESENT_INS_ADDR) && e.ins_addr != NO_INS_ADDR).then_some(e.ins_addr);
        let si =
            (e.has(PRESENT_STMT_IDX) && e.stmt_idx != NO_STMT_IDX).then_some(e.stmt_idx as i64);
        (jk, ins, si)
    }
}

type EdgeTuple<'py> = (Option<Bound<'py, PyString>>, Option<u64>, Option<i64>);
/// `(func, ins_base, ins_sizes, thumb, is_syscall, no_ret, bytes_mode, manual_bytes, name, simprocedure_name,
/// uses_x87_stack)`.
type FieldsTuple<'py> = (
    Option<u64>,
    u64,
    Bound<'py, PyBytes>,
    bool,
    bool,
    Option<bool>,
    u8,
    Option<Bound<'py, PyBytes>>,
    Option<String>,
    Option<String>,
    Option<bool>,
);
type RecordRow<'py> = (u64, u64, i64, FieldsTuple<'py>);

fn fields_tuple<'py>(py: Python<'py>, f: NodeFields) -> FieldsTuple<'py> {
    (
        f.func,
        f.ins_base,
        PyBytes::new(py, &f.ins_sizes),
        f.thumb,
        f.is_syscall,
        f.no_ret,
        f.bytes_mode,
        f.manual_bytes.map(|b| PyBytes::new(py, &b)),
        f.name,
        f.simprocedure_name,
        f.uses_x87_stack,
    )
}

#[expect(clippy::too_many_arguments)]
fn fields_of(
    func: Option<u64>,
    ins_base: u64,
    ins_sizes: &[u8],
    thumb: bool,
    is_syscall: bool,
    no_ret: Option<bool>,
    bytes_mode: u8,
    manual_bytes: Option<&[u8]>,
    name: Option<&str>,
    simprocedure_name: Option<&str>,
    uses_x87_stack: Option<bool>,
) -> PyResult<NodeFields> {
    if bytes_mode > BYTES_MANUAL {
        return Err(PyValueError::new_err("invalid bytes mode"));
    }
    Ok(NodeFields {
        func,
        ins_base,
        ins_sizes: ins_sizes.to_vec(),
        thumb,
        is_syscall,
        no_ret,
        bytes_mode,
        manual_bytes: manual_bytes.map(|b| b.to_vec()),
        name: name.map(str::to_owned),
        simprocedure_name: simprocedure_name.map(str::to_owned),
        uses_x87_stack,
    })
}
type EdgeRow<'py> = (
    u64,
    u64,
    Option<Bound<'py, PyString>>,
    Option<u64>,
    Option<i64>,
);
type ReduceArgs<'py> = (Bound<'py, PyBytes>, Bound<'py, PyList>);

#[pymethods]
impl CfgGraph {
    #[new]
    #[pyo3(signature = (window_shift=DEFAULT_WINDOW_SHIFT))]
    pub fn new(window_shift: u32) -> PyResult<Self> {
        if !(1..=32).contains(&window_shift) {
            return Err(PyValueError::new_err("window_shift must be in 1..=32"));
        }
        Python::attach(|py| Ok(Self::wrap(py, Store::new(window_shift))))
    }

    /// A fully resident copy (no backend).
    pub fn copy(&self, py: Python<'_>) -> PyResult<Self> {
        let mut g = self.lock()?;
        Ok(Self::wrap(py, g.store.copy()?))
    }

    fn __repr__(&self) -> PyResult<String> {
        let g = self.lock()?;
        Ok(format!(
            "<CfgGraph: {} nodes, {} edges, {} segments{}>",
            g.store.n_live,
            g.store.n_edges,
            g.store.segment_count(),
            if g.store.is_paged() { ", paged" } else { "" }
        ))
    }

    pub fn clear(&self) -> PyResult<()> {
        let mut g = self.lock()?;
        Ok(g.store.clear()?)
    }

    #[getter]
    pub fn window_shift(&self) -> PyResult<u32> {
        let g = self.lock()?;
        Ok(g.store.shift())
    }

    // --- paging ----------------------------------------------------------------------------------

    /// Attach a segment backend (`get(window) -> bytes | None`, `put(window, bytes)`, `delete(window)`,
    /// `delete_all()`) and keep resident segments under `budget_bytes`.
    /// Set use_buffers only for backends accepting immutable memoryviews in put_many.
    /// With packed=True, pages may use a private transient encoding.
    #[pyo3(signature = (backend, budget_bytes, *, use_buffers=false, packed=false))]
    pub fn attach_backend(
        &self,
        backend: Py<PyAny>,
        budget_bytes: usize,
        use_buffers: bool,
        packed: bool,
    ) -> PyResult<()> {
        let mut g = self.lock()?;
        Ok(g.store.attach_backend(
            Box::new(PyBackend {
                obj: backend,
                use_buffers,
                packed,
            }),
            budget_bytes,
        )?)
    }

    /// Attach an in-process backend (tests).
    pub fn attach_memory_backend(&self, budget_bytes: usize) -> PyResult<()> {
        let mut g = self.lock()?;
        Ok(g.store
            .attach_backend(Box::new(MemoryBackend::default()), budget_bytes)?)
    }

    /// Load everything back and drop the backend.
    pub fn detach_backend(&self) -> PyResult<()> {
        let mut g = self.lock()?;
        Ok(g.store.detach_backend()?)
    }

    #[getter]
    pub fn paged(&self) -> PyResult<bool> {
        let g = self.lock()?;
        Ok(g.store.is_paged())
    }

    #[getter]
    pub fn budget_bytes(&self) -> PyResult<Option<usize>> {
        let g = self.lock()?;
        Ok(g.store.is_paged().then_some(g.store.budget()))
    }

    #[setter]
    pub fn set_budget_bytes(&self, value: usize) -> PyResult<()> {
        let mut g = self.lock()?;
        if !g.store.is_paged() {
            return Err(PyValueError::new_err("no backend attached"));
        }
        g.store.budget = value;
        Ok(g.store.evict_beyond_budget(&[])?)
    }

    /// The final data pass does not use the graph. While it runs, a
    /// writer can compact and encode the resident segments with Rayon.
    fn can_overlap_flush(&self) -> PyResult<bool> {
        let g = self.lock()?;
        Ok(g.store.is_paged()
            && g.store.all_resident()
            && crate::cfg::parallel::node_pool(g.store.n_live).is_some())
    }

    fn compact_and_flush(&self, py: Python<'_>) -> PyResult<()> {
        let mut g = self.lock()?;
        let store = &mut g.store;
        // Graph data is owned, unlike loader backers. The Python backend
        // reacquires the GIL only for the actual database transactions.
        Ok(py.detach(|| {
            store.compact()?;
            store.flush_with_view(Some(&self.reads))
        })?)
    }

    /// The ordinary first block is sufficient for a pending return.
    /// A missing view or an unusual node takes the normal locked path.
    fn _flushing_block(&self, addr: u64) -> Option<(i64, bool)> {
        self.reads.read().unwrap().as_ref()?.block(addr)
    }

    pub fn flush(&self) -> PyResult<()> {
        let mut g = self.lock()?;
        Ok(g.store.flush()?)
    }

    pub fn evict_all(&self) -> PyResult<()> {
        let mut g = self.lock()?;
        Ok(g.store.evict_all()?)
    }

    /// Drop allocation slack in every resident segment (call once a graph stops changing).
    pub fn compact(&self) -> PyResult<()> {
        let mut g = self.lock()?;
        Ok(g.store.compact()?)
    }

    pub fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let g = self.lock()?;
        let d = PyDict::new(py);
        let s = g.store.stats();
        d.set_item("loads", s.loads)?;
        d.set_item("evictions", s.evictions)?;
        d.set_item("writebacks", s.writebacks)?;
        d.set_item("put_batches", s.put_batches)?;
        d.set_item("encode_ns", s.encode_ns)?;
        d.set_item("decode_ns", s.decode_ns)?;
        d.set_item("get_ns", s.get_ns)?;
        d.set_item("put_ns", s.put_ns)?;
        d.set_item("segments", g.store.segment_count())?;
        d.set_item("resident_segments", g.store.resident_segments())?;
        d.set_item("resident_bytes", g.store.resident_bytes())?;
        d.set_item("paged", g.store.is_paged())?;
        d.set_item("budget_bytes", g.budget_bytes())?;
        Ok(d)
    }

    // --- nodes -----------------------------------------------------------------------------------

    pub fn number_of_nodes(&self) -> PyResult<usize> {
        let g = self.lock()?;
        Ok(g.store.number_of_nodes())
    }

    pub fn number_of_edges(&self) -> PyResult<usize> {
        let g = self.lock()?;
        Ok(g.store.number_of_edges())
    }

    /// Insert `(addr, size)` (networkx `add_node`). Returns `(id, created)`.
    pub fn add_node(&self, addr: u64, size: i64) -> PyResult<(u64, bool)> {
        let mut g = self.lock_nodes()?;
        Ok(g.store.add_node(addr, size)?)
    }

    pub fn find_node(&self, addr: u64, size: i64) -> PyResult<Option<u64>> {
        let mut g = self.lock_nodes()?;
        Ok(g.store.find_node(addr, size)?)
    }

    pub fn contains_node(&self, idx: u64) -> PyResult<bool> {
        let mut g = self.lock()?;
        Ok(g.store.contains_node(idx)?)
    }

    /// `(addr, size)` of a live node id.
    pub fn node_key(&self, idx: u64) -> PyResult<(u64, i64)> {
        let mut g = self.lock_nodes()?;
        Ok(g.store.node_key(idx)?)
    }

    pub fn node_addr(&self, idx: u64) -> PyResult<u64> {
        let mut g = self.lock_nodes()?;
        Ok(g.store.node_key(idx)?.0)
    }

    /// Live node ids in insertion order.
    pub fn nodes(&self) -> PyResult<Vec<u64>> {
        let g = self.lock()?;
        Ok(g.store.nodes())
    }

    /// `(addr, size)` keys of live nodes in insertion order.
    pub fn node_keys(&self) -> PyResult<Vec<(u64, i64)>> {
        let mut g = self.lock()?;
        Ok(g.store.node_keys()?)
    }

    /// Remove a node and its edges. Returns False if the id is not a live node.
    pub fn remove_node(&self, idx: u64) -> PyResult<bool> {
        let mut g = self.lock()?;
        Ok(g.store.remove_node(idx)?)
    }

    pub fn nodes_at_addr(&self, addr: u64) -> PyResult<Vec<u64>> {
        let mut g = self.lock_nodes()?;
        Ok(g.store.nodes_at_addr(addr)?)
    }

    #[pyo3(name = "first_node_and_func_at_addr")]
    fn py_first_node_and_func_at_addr(&self, addr: u64) -> PyResult<Option<(u64, Option<u64>)>> {
        self.first_node_and_func_at_addr(addr)
    }

    pub fn first_node_at_addr(&self, addr: u64) -> PyResult<Option<u64>> {
        let mut g = self.lock_nodes()?;
        Ok(g.store.first_node_at_addr(addr)?)
    }

    pub fn has_addr(&self, addr: u64) -> PyResult<bool> {
        let mut g = self.lock_nodes()?;
        Ok(g.store.has_addr(addr)?)
    }

    /// Ids of the live nodes that intersect `[addr, end)`, or None if a node of unknown size may intersect it.
    pub fn nodes_intersecting(&self, addr: u64, end: u64) -> PyResult<Option<Vec<u64>>> {
        let mut g = self.lock()?;
        Ok(g.store.nodes_intersecting(addr, end)?)
    }

    pub fn first_containing_node(&self, addr: u64, limit: u64) -> PyResult<Option<u64>> {
        Ok(self.lock()?.store.first_containing_node(addr, limit)?)
    }

    pub fn nodes_containing(&self, addr: u64) -> PyResult<Vec<u64>> {
        Ok(self.lock()?.store.nodes_containing(addr)?)
    }

    /// See `Store::funcs_with_last_ins_at`.
    pub fn funcs_with_last_ins_at(
        &self,
        ins_addrs: Vec<u64>,
        max_span: u64,
    ) -> PyResult<Option<Vec<u64>>> {
        let mut g = self.lock()?;
        Ok(g.store.funcs_with_last_ins_at(&ins_addrs, max_span)?)
    }

    /// Keys of the first node at each address in `[min_start, addr]` whose block starts at or contains `addr`.
    pub fn first_keys_containing(
        &self,
        addr: u64,
        min_start: u64,
        arm: bool,
        anyaddr: bool,
    ) -> PyResult<Vec<(u64, i64)>> {
        let mut g = self.lock()?;
        Ok(g.store
            .first_keys_containing(addr, min_start, arm, anyaddr)?)
    }

    /// Distinct addresses of live nodes.
    pub fn addrs(&self) -> PyResult<Vec<u64>> {
        let mut g = self.lock()?;
        Ok(g.store.addrs()?)
    }

    /// The largest node address that is not above `addr`.
    pub fn floor_addr(&self, addr: u64) -> PyResult<Option<u64>> {
        let mut g = self.lock()?;
        Ok(g.store.nearest_addr(addr, true)?)
    }

    /// The smallest node address that is not below `addr`.
    pub fn ceil_addr(&self, addr: u64) -> PyResult<Option<u64>> {
        let mut g = self.lock()?;
        Ok(g.store.nearest_addr(addr, false)?)
    }

    /// The node that owns the block ID `addr`: the one `CFGModel.get_node(addr)` returns.
    pub fn block_id_node(&self, addr: u64) -> PyResult<Option<u64>> {
        let mut g = self.lock()?;
        Ok(g.store.block_id_node(addr)?)
    }

    /// Makes a node the owner of the block ID of its address.
    pub fn set_block_id_node(&self, idx: u64) -> PyResult<()> {
        let mut g = self.lock()?;
        Ok(g.store.set_block_id_node(idx)?)
    }

    /// Leaves the block ID `addr` without an owner.
    pub fn clear_block_id(&self, addr: u64) -> PyResult<()> {
        let mut g = self.lock()?;
        Ok(g.store.clear_block_id(addr)?)
    }

    // --- node fields -----------------------------------------------------------------------------

    /// Insert `(addr, size)` with its CFGNode fields; an existing node's fields are overwritten (its edges and
    /// call-destination flag are kept). Returns `(id, created)`.
    #[expect(clippy::too_many_arguments)]
    #[pyo3(signature = (addr, size, func, ins_base, ins_sizes, thumb, is_syscall, no_ret, bytes_mode, manual_bytes,
                        name, simprocedure_name, uses_x87_stack=None))]
    pub fn add_node_rec(
        &self,
        addr: u64,
        size: i64,
        func: Option<u64>,
        ins_base: u64,
        ins_sizes: &[u8],
        thumb: bool,
        is_syscall: bool,
        no_ret: Option<bool>,
        bytes_mode: u8,
        manual_bytes: Option<&[u8]>,
        name: Option<&str>,
        simprocedure_name: Option<&str>,
        uses_x87_stack: Option<bool>,
    ) -> PyResult<(u64, bool)> {
        let f = fields_of(
            func,
            ins_base,
            ins_sizes,
            thumb,
            is_syscall,
            no_ret,
            bytes_mode,
            manual_bytes,
            name,
            simprocedure_name,
            uses_x87_stack,
        )?;
        let mut g = self.lock_nodes()?;
        Ok(g.store.add_node_rec(addr, size, &f)?)
    }

    /// Overwrite every field of a live node.
    #[expect(clippy::too_many_arguments)]
    #[pyo3(signature = (idx, func, ins_base, ins_sizes, thumb, is_syscall, no_ret, bytes_mode, manual_bytes, name,
                        simprocedure_name, uses_x87_stack=None))]
    pub fn set_node_fields(
        &self,
        idx: u64,
        func: Option<u64>,
        ins_base: u64,
        ins_sizes: &[u8],
        thumb: bool,
        is_syscall: bool,
        no_ret: Option<bool>,
        bytes_mode: u8,
        manual_bytes: Option<&[u8]>,
        name: Option<&str>,
        simprocedure_name: Option<&str>,
        uses_x87_stack: Option<bool>,
    ) -> PyResult<()> {
        let f = fields_of(
            func,
            ins_base,
            ins_sizes,
            thumb,
            is_syscall,
            no_ret,
            bytes_mode,
            manual_bytes,
            name,
            simprocedure_name,
            uses_x87_stack,
        )?;
        let mut g = self.lock()?;
        Ok(g.store.set_node_fields(idx, &f)?)
    }

    /// `(func, ins_base, ins_sizes, thumb, is_syscall, no_ret, bytes_mode, manual_bytes, name, simprocedure_name,
    /// uses_x87_stack)`.
    pub fn node_fields<'py>(&self, py: Python<'py>, idx: u64) -> PyResult<FieldsTuple<'py>> {
        let mut g = self.lock_nodes()?;
        let f = g.store.node_fields(idx)?;
        Ok(fields_tuple(py, f))
    }

    /// `(addr, size, simprocedure_name)` of a live node.
    pub fn node_view(&self, idx: u64) -> PyResult<(u64, i64, Option<String>)> {
        let mut g = self.lock_nodes()?;
        Ok(g.store.node_view(idx)?)
    }

    /// `(id, addr, size, simprocedure_name)` of every live node in insertion order.
    pub fn node_views(&self) -> PyResult<Vec<NodeView>> {
        let mut g = self.lock()?;
        Ok(g.store.node_views()?)
    }

    /// `(id, addr, size, fields)` of every live node in insertion order; see `node_fields` for `fields`.
    pub fn node_records<'py>(&self, py: Python<'py>) -> PyResult<Vec<RecordRow<'py>>> {
        let mut g = self.lock()?;
        Ok(g.store
            .node_records()?
            .into_iter()
            .map(|(id, addr, size, f)| (id, addr, size, fields_tuple(py, f)))
            .collect())
    }

    pub fn node_func(&self, idx: u64) -> PyResult<Option<u64>> {
        let mut g = self.lock_nodes()?;
        Ok(g.store.node_func(idx)?)
    }

    pub fn set_node_func(&self, idx: u64, value: Option<u64>) -> PyResult<()> {
        let mut g = self.lock()?;
        Ok(g.store.set_node_func(idx, value)?)
    }

    /// `(ins_base, ins_sizes)`.
    pub fn node_ins<'py>(&self, py: Python<'py>, idx: u64) -> PyResult<(u64, Bound<'py, PyBytes>)> {
        let mut g = self.lock_nodes()?;
        let (base, sizes) = g.store.node_ins(idx)?;
        Ok((base, PyBytes::new(py, &sizes)))
    }

    pub fn set_node_ins(&self, idx: u64, ins_base: u64, ins_sizes: &[u8]) -> PyResult<()> {
        let mut g = self.lock()?;
        Ok(g.store.set_node_ins(idx, ins_base, ins_sizes)?)
    }

    pub fn node_thumb(&self, idx: u64) -> PyResult<bool> {
        let mut g = self.lock_nodes()?;
        Ok(g.store.node_flags(idx)? & FLAG_THUMB != 0)
    }

    pub fn node_is_syscall(&self, idx: u64) -> PyResult<bool> {
        let mut g = self.lock_nodes()?;
        Ok(g.store.node_flags(idx)? & FLAG_SYSCALL != 0)
    }

    pub fn node_no_ret(&self, idx: u64) -> PyResult<Option<bool>> {
        let mut g = self.lock()?;
        Ok(no_ret_of(g.store.node_flags(idx)?))
    }

    pub fn set_node_no_ret(&self, idx: u64, value: Option<bool>) -> PyResult<()> {
        let mut g = self.lock_nodes()?;
        Ok(g.store.set_node_no_ret(idx, value)?)
    }

    pub fn node_uses_x87_stack(&self, idx: u64) -> PyResult<Option<bool>> {
        let mut g = self.lock_nodes()?;
        Ok(uses_x87_stack_of(g.store.node_flags(idx)?))
    }

    pub fn set_node_uses_x87_stack(&self, idx: u64, value: Option<bool>) -> PyResult<()> {
        let mut g = self.lock()?;
        Ok(g.store.set_node_uses_x87_stack(idx, value)?)
    }

    pub fn node_name(&self, idx: u64) -> PyResult<Option<String>> {
        let mut g = self.lock()?;
        Ok(g.store.node_name(idx)?)
    }

    pub fn set_node_name(&self, idx: u64, value: Option<&str>) -> PyResult<()> {
        let mut g = self.lock()?;
        Ok(g.store.set_node_name(idx, value)?)
    }

    pub fn node_simprocedure_name(&self, idx: u64) -> PyResult<Option<String>> {
        let mut g = self.lock()?;
        Ok(g.store.node_simprocedure_name(idx)?)
    }

    /// `(bytes_mode, manual_bytes)`.
    pub fn node_bytes<'py>(
        &self,
        py: Python<'py>,
        idx: u64,
    ) -> PyResult<(u8, Option<Bound<'py, PyBytes>>)> {
        let mut g = self.lock()?;
        let (mode, manual) = g.store.node_bytes(idx)?;
        Ok((mode, manual.map(|b| PyBytes::new(py, &b))))
    }

    pub fn set_node_bytes(&self, idx: u64, mode: u8, manual: Option<&[u8]>) -> PyResult<()> {
        if mode > BYTES_MANUAL {
            return Err(PyValueError::new_err("invalid bytes mode"));
        }
        let mut g = self.lock()?;
        Ok(g.store.set_node_bytes(idx, mode, manual)?)
    }

    // --- edges -----------------------------------------------------------------------------------

    /// networkx `add_edge`: attributes whose `present` bit is set overwrite, the others are kept.
    /// Both endpoints must be live nodes. Returns True if the edge is new.
    #[pyo3(signature = (src, dst, present=0, jumpkind=None, ins_addr=None, stmt_idx=None))]
    #[expect(clippy::too_many_arguments)]
    pub fn add_edge(
        &self,
        py: Python<'_>,
        src: u64,
        dst: u64,
        present: u8,
        jumpkind: Option<&str>,
        ins_addr: Option<u64>,
        stmt_idx: Option<i64>,
    ) -> PyResult<bool> {
        self.with_edge_updates(py, |s| {
            Ok(s.add_edge(src, dst, present, jumpkind, ins_addr, stmt_idx)?)
        })
    }

    /// The NetworkX wrapper ignores the insertion result. Retain its
    /// validation and full attribute semantics without observing topology.
    #[pyo3(signature = (src, dst, present, jumpkind, ins_addr, stmt_idx))]
    #[expect(clippy::too_many_arguments)]
    pub fn _record_edge(
        &self,
        py: Python<'_>,
        src: u64,
        dst: u64,
        present: u8,
        jumpkind: Option<&str>,
        ins_addr: Option<u64>,
        stmt_idx: Option<i64>,
    ) -> PyResult<()> {
        self.with_scan_updates(py, |s| {
            s.edge_with_fields(
                src,
                dst,
                (present, jumpkind),
                ins_addr,
                stmt_idx,
                Endpoints::Validate,
            )?;
            Ok(())
        })
    }

    pub fn remove_edge(&self, src: u64, dst: u64) -> PyResult<bool> {
        let mut g = self.lock()?;
        Ok(g.store.remove_edge(src, dst)?)
    }

    pub fn has_edge(&self, src: u64, dst: u64) -> PyResult<bool> {
        let mut g = self.lock()?;
        Ok(g.store.has_edge(src, dst)?)
    }

    /// The edge-data dict of an edge, or None.
    pub fn edge_data<'py>(
        &self,
        py: Python<'py>,
        src: u64,
        dst: u64,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let mut g = self.lock()?;
        match g.store.edge_rec(src, dst)? {
            Some(e) => Ok(Some(g.edge_dict(py, &e)?)),
            None => Ok(None),
        }
    }

    /// `(jumpkind, ins_addr, stmt_idx)` of an edge (None for absent attributes), or None.
    pub fn edge_tuple<'py>(
        &self,
        py: Python<'py>,
        src: u64,
        dst: u64,
    ) -> PyResult<Option<EdgeTuple<'py>>> {
        let mut g = self.lock()?;
        Ok(g.store.edge_rec(src, dst)?.map(|e| g.rec_tuple(py, &e)))
    }

    pub fn edge_jumpkind<'py>(
        &self,
        py: Python<'py>,
        src: u64,
        dst: u64,
    ) -> PyResult<Option<Bound<'py, PyString>>> {
        let mut g = self.lock()?;
        Ok(g.store
            .edge_rec(src, dst)?
            .and_then(|e| (e.jk != NO_JK).then(|| g.jk_py[e.jk as usize].bind(py).clone())))
    }

    /// `(src, dst)` pairs: nodes in insertion order, successors in insertion order.
    pub fn edges(&self) -> PyResult<Vec<(u64, u64)>> {
        let mut g = self.lock()?;
        Ok(g.store
            .edges_rec()?
            .into_iter()
            .map(|(s, d, _)| (s, d))
            .collect())
    }

    pub fn edges_with_data<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Vec<(u64, u64, Bound<'py, PyDict>)>> {
        let mut g = self.lock()?;
        g.store
            .edges_rec()?
            .into_iter()
            .map(|(s, d, e)| Ok((s, d, g.edge_dict(py, &e)?)))
            .collect()
    }

    /// `(src, dst, jumpkind, ins_addr, stmt_idx)` for every edge; cheaper than `edges_with_data`.
    pub fn edges_with_tuples<'py>(&self, py: Python<'py>) -> PyResult<Vec<EdgeRow<'py>>> {
        let mut g = self.lock()?;
        Ok(g.store
            .edges_rec()?
            .into_iter()
            .map(|(s, d, e)| {
                let (jk, ia, si) = g.rec_tuple(py, &e);
                (s, d, jk, ia, si)
            })
            .collect())
    }

    pub fn out_edges(&self, idx: u64) -> PyResult<Vec<(u64, u64)>> {
        let mut g = self.lock()?;
        Ok(g.store
            .out_edges_rec(idx)?
            .into_iter()
            .map(|(d, _)| (idx, d))
            .collect())
    }

    pub fn in_edges(&self, idx: u64) -> PyResult<Vec<(u64, u64)>> {
        let mut g = self.lock()?;
        Ok(g.store
            .in_edges_rec(idx)?
            .into_iter()
            .map(|(s, _)| (s, idx))
            .collect())
    }

    pub fn out_edges_with_data<'py>(
        &self,
        py: Python<'py>,
        idx: u64,
    ) -> PyResult<Vec<(u64, u64, Bound<'py, PyDict>)>> {
        let mut g = self.lock()?;
        g.store
            .out_edges_rec(idx)?
            .into_iter()
            .map(|(d, e)| Ok((idx, d, g.edge_dict(py, &e)?)))
            .collect()
    }

    pub fn in_edges_with_data<'py>(
        &self,
        py: Python<'py>,
        idx: u64,
    ) -> PyResult<Vec<(u64, u64, Bound<'py, PyDict>)>> {
        let mut g = self.lock()?;
        g.store
            .in_edges_rec(idx)?
            .into_iter()
            .map(|(s, e)| Ok((s, idx, g.edge_dict(py, &e)?)))
            .collect()
    }

    /// `(dst, jumpkind)` of every out-edge.
    pub fn out_edges_jumpkinds<'py>(
        &self,
        py: Python<'py>,
        idx: u64,
    ) -> PyResult<Vec<(u64, Option<Bound<'py, PyString>>)>> {
        let mut g = self.lock()?;
        Ok(g.store
            .out_edges_rec(idx)?
            .into_iter()
            .map(|(d, e)| (d, g.rec_tuple(py, &e).0))
            .collect())
    }

    /// `(src, jumpkind)` of every in-edge.
    pub fn in_edges_jumpkinds<'py>(
        &self,
        py: Python<'py>,
        idx: u64,
    ) -> PyResult<Vec<(u64, Option<Bound<'py, PyString>>)>> {
        let mut g = self.lock()?;
        Ok(g.store
            .in_edges_rec(idx)?
            .into_iter()
            .map(|(s, e)| (s, g.rec_tuple(py, &e).0))
            .collect())
    }

    pub fn successors(&self, idx: u64) -> PyResult<Vec<u64>> {
        let mut g = self.lock()?;
        Ok(g.store.successors(idx)?)
    }

    pub fn predecessors(&self, idx: u64) -> PyResult<Vec<u64>> {
        let mut g = self.lock()?;
        Ok(g.store.predecessors(idx)?)
    }

    pub fn out_degree(&self, idx: u64) -> PyResult<usize> {
        let mut g = self.lock()?;
        Ok(g.store.out_degree(idx)?)
    }

    pub fn in_degree(&self, idx: u64) -> PyResult<usize> {
        let mut g = self.lock()?;
        Ok(g.store.in_degree(idx)?)
    }

    // --- call destinations -----------------------------------------------------------------------

    pub fn is_call_destination(&self, idx: u64) -> PyResult<bool> {
        let mut g = self.lock()?;
        Ok(g.store.is_call_destination(idx)?)
    }

    pub fn call_destinations(&self) -> PyResult<Vec<u64>> {
        let mut g = self.lock()?;
        Ok(g.store.call_destinations()?)
    }

    // --- serialization ---------------------------------------------------------------------------

    /// One blob holding the header and every segment.
    pub fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let mut g = self.lock()?;
        Ok(PyBytes::new(py, &g.store.to_bytes()?))
    }

    #[classmethod]
    pub fn from_bytes(_cls: &Bound<'_, PyType>, py: Python<'_>, data: &[u8]) -> PyResult<Self> {
        Ok(Self::wrap(py, Store::from_bytes(data)?))
    }

    /// `(header, [segment blob, ...])`: segment blobs come straight from the backend when evicted, so
    /// saving never needs the whole graph resident.
    pub fn to_blobs<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyList>)> {
        let mut g = self.lock()?;
        let blobs = g.store.segment_blobs()?;
        let header = PyBytes::new(py, &g.store.header_bytes()?);
        let list = PyList::new(py, blobs.iter().map(|b| PyBytes::new(py, b)))?;
        Ok((header, list))
    }

    /// True if every node record has a function address. No segment is loaded.
    pub fn node_functions_complete(&self) -> PyResult<bool> {
        Ok(self.lock()?.store.node_functions_complete()?)
    }

    /// The format version of a `to_blobs` header (readable versions only).
    #[staticmethod]
    pub fn header_version(header: &[u8]) -> PyResult<u8> {
        Ok(Store::header_version(header)?)
    }

    /// Inverse of `to_blobs`; segments are decoded lazily on first touch (version 2 blobs are upgraded on load).
    #[classmethod]
    pub fn from_blobs(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        header: &[u8],
        blobs: Vec<Vec<u8>>,
    ) -> PyResult<Self> {
        Ok(Self::wrap(py, Store::from_blobs(header, blobs)?))
    }

    fn __reduce__<'py>(slf: Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, ReduceArgs<'py>)> {
        let py = slf.py();
        let (header, blobs) = slf.get().lock()?.blobs_out(py)?;
        let from_blobs = slf.get_type().getattr("from_blobs")?;
        Ok((from_blobs, (header, blobs)))
    }
}

pub fn import(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<CfgGraph>()?;
    m.add("PRESENT_JUMPKIND", PRESENT_JUMPKIND)?;
    m.add("PRESENT_INS_ADDR", PRESENT_INS_ADDR)?;
    m.add("PRESENT_STMT_IDX", PRESENT_STMT_IDX)?;
    m.add("DEFAULT_WINDOW_SHIFT", DEFAULT_WINDOW_SHIFT)?;
    m.add("BYTES_NONE", BYTES_NONE)?;
    m.add("BYTES_LOADER", BYTES_LOADER)?;
    m.add("BYTES_MANUAL", BYTES_MANUAL)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: u8 = PRESENT_JUMPKIND | PRESENT_INS_ADDR | PRESENT_STMT_IDX;

    fn edge(g: &mut Store, a: u64, b: u64, jk: &str) -> bool {
        g.add_edge(a, b, PRESENT_JUMPKIND, Some(jk), None, None)
            .unwrap()
    }

    #[test]
    fn range_queries_across_windows() -> SResult<()> {
        let mut g = Store::new(4);
        let (empty, _) = g.add_node(0x12, 0)?;
        let (short, _) = g.add_node(0xe, 2)?;
        let (long, _) = g.add_node(0xe, 9)?;
        let (middle, _) = g.add_node(0x10, 5)?;
        let (top, _) = g.add_node(u64::MAX - 1, 8)?;
        let mut g = Store::from_bytes(&g.to_bytes()?)?;
        // The first node at 0xe ends at 0x10 and hides the longer one for this lookup.
        assert_eq!(g.first_containing_node(0x11, 8)?, Some(middle));
        assert_eq!(g.nodes_containing(0x12)?, [empty, long, middle]);
        assert_eq!(g.nodes_intersecting(0x12, 0x13)?.unwrap(), [long, middle]);
        assert_eq!(g.nodes_intersecting(0x10, 0x10)?.unwrap(), [long]);
        assert_eq!(g.nodes_containing(u64::MAX)?, [top]);
        assert_eq!(g.nodes_intersecting(0, u64::MAX)?.unwrap().len(), 5);

        g.remove_node(short)?;
        assert_eq!(g.first_containing_node(0x11, 8)?, Some(long));
        assert_eq!(g.first_containing_node(0x11, 2)?, Some(middle));
        let (wide, _) = g.add_node(0, 0x40)?;
        assert_eq!(g.nodes_intersecting(0x20, 0x21)?.unwrap(), [wide]);
        let mut copy = g.copy()?;
        g.remove_node(wide)?;
        assert!(g.nodes_intersecting(0x20, 0x21)?.unwrap().is_empty());
        assert_eq!(copy.nodes_intersecting(0x20, 0x21)?.unwrap(), [wide]);
        Ok(())
    }

    #[test]
    fn small_ranges_page_only_relevant_windows() -> SResult<()> {
        let mut g = Store::new(8);
        let mut ids = Vec::new();
        for i in 0..128 {
            ids.push(g.add_node((i << 8) + 0x40, 8)?.0);
        }
        g.attach_backend(Box::new(MemoryBackend::default()), 1)?;
        g.evict_all()?;
        let loads = g.stats().loads;
        assert_eq!(g.nodes_containing(0x2342)?, [ids[0x23]]);
        assert_eq!(g.nodes_intersecting(0x2345, 0x2349)?.unwrap(), [ids[0x23]]);
        assert_eq!(g.stats().loads - loads, 1);
        Ok(())
    }

    #[test]
    fn trace_coverage_tracks_external_insertions_removals_and_recycled_ids() {
        let mut g = Store::new(DEFAULT_WINDOW_SHIFT);
        let mut traced = crate::cfg::jobs::ScanAddresses::default();
        traced.enable_dense(0x1000, 0x2000);
        g.check_trace(&mut traced);
        let ScanEntry::Vacant(place) = g.ready_entry(0x1010, None, &traced).unwrap().0 else {
            panic!("empty graph");
        };
        let id = place.insert(3, &NodeFields::default()).unwrap();
        g.trace_insertion(&mut traced, id, 0x1010);
        assert!(traced.covered.covers(&g, 1));

        // A node constructed by a callback may be absent from the trace.
        let external = g.add_node(0x1020, 2).unwrap().0;
        g.check_trace(&mut traced);
        assert!(!g.can_skip_probe(&traced.covered, 0x1020));
        assert!(g.can_skip_probe(&traced.covered, 0x1012));
        assert!(matches!(
            g.ready_entry(0x1020, None, &traced).unwrap().0,
            ScanEntry::Occupied(..)
        ));
        traced.insert(0x1020);
        g.check_trace(&mut traced);
        assert!(traced.covered.covers(&g, 2));

        // Removing a trace from a clone cannot invalidate the original.
        let mut subset = traced.clone();
        subset.remove(&0x1010);
        g.check_trace(&mut subset);
        assert!(!g.can_skip_probe(&subset.covered, 0x1010));
        assert!(traced.covered.covers(&g, 2));
        assert!(g.remove_node(external).unwrap());
        assert_eq!(g.add_node(0x1030, 3).unwrap().0, external);
        g.check_trace(&mut traced);
        assert!(!g.can_skip_probe(&traced.covered, 0x1030));
        assert!(matches!(
            g.ready_entry(0x1030, None, &traced).unwrap().0,
            ScanEntry::Occupied(..)
        ));

        let mut copy = g.copy().unwrap();
        assert!(!traced.covered.covers(&copy, traced.covered.end));
        copy.clear().unwrap();
        copy.add_node(0x1040, 4).unwrap();
        copy.add_node(0x1040, 5).unwrap();
        copy.check_trace(&mut traced);
        assert!(!copy.can_skip_probe(&traced.covered, 0x1040));
        assert!(matches!(
            copy.ready_entry(0x1040, None, &traced).unwrap().0,
            ScanEntry::Occupied(..)
        ));
    }

    #[test]
    fn window_collision_round_trip() {
        let mut g = Store::new(DEFAULT_WINDOW_SHIFT);
        let step = 1u64 << (DEFAULT_WINDOW_SHIFT + 6);
        for x in [0, step, 2 * step, step + 1, 0x1_0000_0000, u64::MAX] {
            assert_eq!(g.first_node_at_addr(x).unwrap(), None);
            let (id, new) = g.add_node(x, 1).unwrap();
            assert!(new);
            assert_eq!(g.add_node(x, 1).unwrap(), (id, false));
        }
        let mut copy = g.copy().unwrap();
        for id in g.order.clone() {
            let addr = g.node_key(id).unwrap().0;
            assert_eq!(copy.first_node_at_addr(addr).unwrap(), Some(id));
        }
        copy.clear().unwrap();
        assert_eq!(copy.first_node_at_addr(0).unwrap(), None);
    }

    #[test]
    fn first_brief_respects_alias_order_and_syscall_filter() {
        let mut store = Store::new(DEFAULT_WINDOW_SHIFT);
        let addr = u64::MAX - 0x100;
        let syscall = NodeFields {
            is_syscall: true,
            ..Default::default()
        };
        let (first, _) = store.add_node_rec(addr, 2, &syscall).unwrap();
        let (second, _) = store.add_node_rec(addr, 4, &NodeFields::default()).unwrap();
        store.add_node_rec(addr, 6, &syscall).unwrap();
        let first_brief = Some(store.node_brief(first).unwrap());
        let second_brief = Some(store.node_brief(second).unwrap());
        assert_eq!(store.first_node_brief(addr, None).unwrap(), first_brief);
        assert_eq!(
            store.first_node_brief(addr, Some(true)).unwrap(),
            first_brief
        );
        assert_eq!(
            store.first_node_brief(addr, Some(false)).unwrap(),
            second_brief
        );
        store.remove_node(second).unwrap();
        assert_eq!(store.first_node_brief(addr, Some(false)).unwrap(), None);
        assert_eq!(store.first_node_brief(addr - 1, None).unwrap(), None);
    }

    #[test]
    fn parallel_flush_keeps_only_committed_windows_clean() {
        #[derive(Default)]
        struct StopOnce {
            data: MemoryBackend,
            reads: std::sync::Arc<FlushView>,
            writes: Vec<u64>,
        }
        impl SegmentBackend for StopOnce {
            fn get(&mut self, window: u64) -> SResult<Option<Vec<u8>>> {
                self.data.get(window)
            }
            fn put(&mut self, window: u64, data: &[u8]) -> SResult<()> {
                // Read from a different thread while the encoder still
                // owns the original storage. No store mutex is available.
                let view = self.reads.clone();
                std::thread::spawn(move || {
                    let read = view.read().unwrap();
                    let pages = read.as_ref().expect("published");
                    let addr = 5 << DEFAULT_WINDOW_SHIFT;
                    assert_eq!(pages.block(addr), Some((4, false)));
                    assert_eq!(pages.block(9 << DEFAULT_WINDOW_SHIFT), None);
                    assert_eq!(pages.block(1 << DEFAULT_WINDOW_SHIFT), None);
                    assert_eq!(pages.instructions(addr, 6), Some((addr, &[2, 0][..])));
                    assert_eq!(pages.instructions(addr, 5), None);
                })
                .join()
                .unwrap();
                self.writes.push(window);
                if self.writes.len() == 2 {
                    return Err(StoreError::Backend("interrupted".into()));
                }
                self.data.put(window, data)
            }
            fn delete(&mut self, window: u64) -> SResult<()> {
                self.data.delete(window)
            }
            fn delete_all(&mut self) -> SResult<()> {
                self.data.delete_all()
            }
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let mut g = Store::new(DEFAULT_WINDOW_SHIFT);
        for window in [5, 9, 1, 3] {
            g.add_node_rec(
                window << DEFAULT_WINDOW_SHIFT,
                4,
                &NodeFields {
                    is_syscall: window == 9,
                    simprocedure_name: (window == 1).then(|| "test".to_owned()),
                    ..NodeFields::default()
                },
            )
            .unwrap();
        }
        let addr = 5 << DEFAULT_WINDOW_SHIFT;
        g.add_node_rec(
            addr,
            6,
            &NodeFields {
                ins_base: addr,
                ins_sizes: vec![2, 0],
                ..NodeFields::default()
            },
        )
        .unwrap();
        let expected = g.node_views().unwrap();
        let backend = StopOnce::default();
        let view = backend.reads.clone();
        g.attach_backend(Box::new(backend), usize::MAX).unwrap();
        let tick = g.tick;
        assert!(
            g.flush_parallel(&[0, 1, 2, 3], &pool, 1, Some(&view))
                .is_err()
        );
        assert!(view.read().unwrap().is_none());
        assert_eq!(g.tick, tick + 10);
        assert_eq!(g.seg(0).last_used, g.tick);
        assert_eq!(g.seg(1).last_used, g.tick - 3);
        assert_eq!(g.seg(2).last_used, g.tick - 2);
        assert_eq!(g.stats.writebacks, 1);
        assert!(!g.seg(0).dirty);
        assert!((1..=3).all(|i| g.seg(i).dirty));
        g.flush_parallel(&[1, 2, 3], &pool, usize::MAX, Some(&view))
            .unwrap();
        assert!(view.read().unwrap().is_none());
        assert_eq!(g.tick, tick + 25);
        assert_eq!(g.stats.writebacks, 4);
        assert_eq!(g.stats.put_batches, 2);
        g.evict_all().unwrap();
        assert_eq!(g.stats.writebacks, 4);
        assert_eq!(g.node_views().unwrap(), expected);
    }

    #[test]
    fn address_tables_yield_to_graph_pages_under_pressure() {
        let mut store = Store::new(DEFAULT_WINDOW_SHIFT);
        let fields = NodeFields::default();
        let width = AddressHeads::WIDTH;
        for window in 0..2 {
            for offset in (0..AddressHeads::PROMOTE * 32).step_by(32) {
                store
                    .add_node_rec((window * width + offset) as u64, 5, &fields)
                    .unwrap();
            }
        }
        let warm = store
            .first_node_at_addr(width as u64 + 32)
            .unwrap()
            .unwrap();
        let budget = store.resident_bytes() - 1;
        store
            .attach_backend(Box::new(MemoryBackend::default()), budget)
            .unwrap();
        assert!(store.resident_bytes() <= budget);
        assert!(store.seg(0).by_addr.direct.is_empty());
        assert!(!store.seg(1).by_addr.direct.is_empty());
        assert_eq!(store.first_node_at_addr(32).unwrap(), Some(1));
        assert_eq!(
            store.first_node_at_addr(width as u64 + 32).unwrap(),
            Some(warm)
        );
        assert_eq!(store.stats().evictions, 0);
        assert_eq!(store.stats().writebacks, 0);
        // Real pressure still evicts and reloads normal graph blobs.
        store.budget = 1;
        store.evict_beyond_budget(&[]).unwrap();
        assert_eq!(store.stats().evictions, 2);
        assert_eq!(store.first_node_at_addr(32).unwrap(), Some(1));
        assert_eq!(
            store.first_node_at_addr(width as u64 + 32).unwrap(),
            Some(warm)
        );
        assert_eq!(store.stats().loads, 2);
    }

    #[test]
    fn dense_address_heads_handle_collisions_and_large_local_ids() {
        let mut heads = AddressHeads::default();
        heads.promote();
        let mut expected = FxHashMap::default();
        for (i, local) in [
            (0, 0),
            (1, u16::MAX as u32),
            (15, 1_000_000),
            (16, u32::MAX - 1),
            (24, 1),
            (24, 3),
            (25, 0),
            (31, 2),
            (8, 1),
            (8, u32::MAX - 3),
            (276, 70_000),
            (AddressHeads::WIDTH as u32, 2),
        ] {
            heads.insert(i, local);
            expected.insert(i, local);
            assert_eq!(heads.len(), expected.len());
            for key in 0..40 {
                assert_eq!(heads.get(key), expected.get(&key).copied());
            }
        }
        assert_eq!(heads.insert_new(24, || panic!()), None);
        assert_eq!(heads.insert_new(31, || panic!()), None);
        assert_eq!(heads.insert_new(30, || 65000), Some(65000));
        expected.insert(30, 65000);
        for i in [0, 30, 14, 16] {
            heads.remove(i);
            expected.remove(&i);
        }
        let entries = |h: &AddressHeads| {
            h.keys()
                .map(|k| (k, h.get(k).unwrap()))
                .collect::<FxHashMap<_, _>>()
        };
        assert_eq!(entries(&heads), expected);
        heads.compact();
        assert_eq!(entries(&heads), expected);
    }

    #[test]
    fn shared_address_rows_keep_full_width_values_and_reuse_empty_groups() {
        let mut heads = AddressHeads::dense(4096);
        for round in 0..10 {
            for off in 0..8 {
                let key = 192 + off;
                let value = if off == 1 { u32::MAX } else { round * 4 + off };
                assert_eq!(heads.insert_new(key, || value), Some(value));
                assert_eq!(heads.get(key), Some(value));
                assert!(heads.insert_new(key, || panic!("duplicate")).is_none());
            }
            assert_eq!(heads.rows.len(), 1);
            assert_eq!(heads.len(), 8);
            assert_eq!(
                heads.keys().collect::<Vec<_>>(),
                [192, 193, 194, 195, 196, 197, 198, 199]
            );
            for off in [2, 1, 7, 4, 3, 6, 0, 5] {
                heads.remove(192 + off);
                heads.remove(192 + off);
            }
            assert_eq!(heads.len(), 0);
            assert_eq!(heads.keys().count(), 0);
        }
        heads.compact();
        assert_eq!(heads.bytes(), 0);
    }

    #[test]
    fn dense_groups_keep_address_order_across_partial_and_empty_rows() {
        for width in [0, 1, 249, 256, 257, 512, 525, 1024] {
            let mut heads = AddressHeads::dense(width);
            let mut expected = std::collections::BTreeMap::new();
            for k in (0..width as u32).rev().filter(|k| k % 13 <= 3) {
                let value = if k % 5 == 0 { u32::MAX } else { k + 1 };
                heads.insert(k, value);
                expected.insert(k, value);
            }
            for k in (0..width as u32).filter(|k| k / 8 % 3 == 0) {
                heads.remove(k);
                expected.remove(&k);
            }
            assert!(heads.entries().eq(expected));
        }
    }

    #[test]
    fn packed_address_groups_keep_sorted_lanes_on_replacements_and_expansion() {
        let mut heads = AddressHeads::dense(100);
        let mut expected = std::collections::BTreeMap::new();
        let max = AddressHeads::VALUE - 1;
        // Cover every insertion position, zero and the largest inline
        // payload, tag zero, removal from the middle and row expansion.
        for (key, value) in [
            (31, Some(0)),
            (0, Some(max)),
            (23, Some(1)),
            (7, Some(3)),
            (23, None),
            (9, Some(max)),
            (0, None),
            (31, Some(max)),
            (29, Some(0)),
            (32, Some(0)),
            (63, Some(max)),
            (7, Some(max + 1)),
            (29, None),
            (0, Some(u32::MAX)),
            (47, Some(1)),
            (33, Some(14)),
            (46, Some(7)),
            (63, None),
        ] {
            if let Some(value) = value {
                heads.insert(key, value);
                expected.insert(key, value);
            } else {
                heads.remove(key);
                expected.remove(&key);
            }
            assert_eq!(heads.len(), expected.len());
            assert!(heads.entries().eq(expected.iter().map(|(&k, &v)| (k, v))));
            for k in 0..64 {
                assert_eq!(heads.get(k), expected.get(&k).copied());
            }
        }
        assert_eq!(heads.rows.len(), 2);
    }

    #[test]
    fn vacant_scan_entry_preserves_first_node_and_pager_order() {
        let mut eager = Store::new(DEFAULT_WINDOW_SHIFT);
        let mut scan = Store::new(DEFAULT_WINDOW_SHIFT);
        let mut fields = NodeFields {
            func: Some(120),
            ..Default::default()
        };
        for i in 0..AddressHeads::PROMOTE + 7 {
            // The first insertion creates a window. Fill its sparse
            // index, then force multiple nearby starts in one dense row.
            let addr = if i < AddressHeads::PROMOTE {
                (i * 32) as u64
            } else {
                (i - AddressHeads::PROMOTE + 1) as u64
            };
            fields.ins_base = addr;
            fields.ins_sizes = vec![1, 2, 2];
            assert!(eager.scan_node_at(addr).unwrap().is_none());
            let id = eager.add_node_rec(addr, 5, &fields).unwrap().0;
            eager.set_block_id_node(id).unwrap();
            let ScanEntry::Vacant(place) = scan.scan_entry(addr, None).unwrap() else {
                panic!("unexpected node")
            };
            assert_eq!(place.insert(5, &fields).unwrap(), id);
            assert_eq!(scan.tick, eager.tick);
            assert_eq!(scan.seg(0).last_used, eager.seg(0).last_used);
            assert_eq!(scan.resident_bytes, eager.resident_bytes);
            assert_eq!(scan.block_id_node(addr).unwrap(), Some(id));
            assert_eq!(eager.block_id_node(addr).unwrap(), Some(id));
        }
        assert_eq!(scan.tick, eager.tick);
        assert_eq!(scan.resident_bytes, eager.resident_bytes);
        assert_eq!(scan.order, eager.order);
        let first = scan.first_node_at_addr(3).unwrap().unwrap();
        let other = scan.add_node(3, 8).unwrap().0;
        let ScanEntry::Occupied(n, owner) = scan.scan_entry(3, Some(split_id(other).1)).unwrap()
        else {
            panic!("missing node")
        };
        assert_eq!((n.id, n.size, owner), (first, 5, Some(120)));
        scan.remove_node(first).unwrap();
        let ScanEntry::Occupied(next, _) = scan.scan_entry(3, Some(split_id(first).1)).unwrap()
        else {
            panic!("missing alias")
        };
        assert_eq!(next.size, 8);
        let new = scan.add_node(17, 6).unwrap().0;
        assert_eq!(new, first);
        assert_eq!(
            scan.lookup_with_hint(3, Some(split_id(first).1))
                .unwrap()
                .1
                .map(|(n, _)| n.id),
            Some(other)
        );
        assert_eq!(
            scan.lookup_with_hint(17, Some(split_id(first).1))
                .unwrap()
                .1
                .map(|(n, _)| n.id),
            Some(new)
        );
    }

    #[test]
    fn dense_segment_heads_preserve_aliases_and_wide_offsets() {
        let mut store = Store::new(DEFAULT_WINDOW_SHIFT + 1);
        let fields = NodeFields::default();
        let count = AddressHeads::PROMOTE;
        for i in 0..count {
            store.add_node_rec((i * 32) as u64, 5, &fields).unwrap();
        }
        assert_eq!(store.seg(0).by_addr.occupied, count);
        let heads = &mut store.seg_mut(0).by_addr;
        heads.insert(1, 65534);
        assert_eq!(heads.get(1), Some(65534));
        heads.insert(1, 65533);
        assert_eq!(heads.get(1), Some(65533));
        heads.insert(1, 100_000);
        assert_eq!(heads.get(1), Some(100_000));
        heads.remove(1);
        assert_eq!(heads.len(), count);
        assert_eq!(heads.get(1), None);
        let first = store.first_node_at_addr(32).unwrap().unwrap();
        let (alias, created) = store.add_node_rec(32, 2, &fields).unwrap();
        assert!(created);
        assert_eq!(store.nodes_at_addr(32).unwrap(), [first, alias]);
        let high = AddressHeads::WIDTH as u64 + 32;
        let (other, _) = store.add_node_rec(high, 5, &fields).unwrap();
        store.remove_node(first).unwrap();
        assert_eq!(store.first_node_at_addr(32).unwrap(), Some(alias));
        assert_eq!(store.first_node_at_addr(high).unwrap(), Some(other));
        assert_eq!(store.addrs().unwrap().len(), count + 1);
        store.remove_node(alias).unwrap();
        assert!(!store.has_addr(32).unwrap());
        store.compact().unwrap();
        assert!(store.seg(0).by_addr.direct.is_empty());
        assert_eq!(store.first_node_at_addr(64).unwrap(), Some(2));
        assert_eq!(store.first_node_at_addr(high).unwrap(), Some(other));
        assert_eq!(store.addrs().unwrap().len(), count);
    }

    #[test]
    fn sort_keys_by_window_preserves_signed_sizes_and_aliases() {
        let mut g = Store::new(DEFAULT_WINDOW_SHIFT);
        let (a, _) = g.add_node(u64::MAX, i32::MAX as i64).unwrap();
        let (b, _) = g.add_node(12, 1).unwrap();
        g.add_edge(a, b, ALL, Some("Ijk_Boring"), None, None)
            .unwrap();
        g.add_node(u64::MAX, i32::MIN as i64).unwrap();
        for addr in (0..1 << 16).rev() {
            g.add_node(addr, 5).unwrap();
        }
        let mut keys = g.node_keys().unwrap();
        keys.sort_unstable();
        assert_eq!(g.sorted_node_keys().unwrap(), keys);
    }

    #[test]
    fn dense_key_order_handles_inline_and_shared_groups() {
        let mut store = Store::new(12);
        let mut keys = Vec::new();
        for i in (0..512).rev() {
            let addr = i * 4 + (i % 3);
            store.add_node(addr, 3).unwrap();
            keys.push((addr as u32, 3));
        }
        let seg = store.seg_mut(0);
        let mut heads = AddressHeads::dense(4096);
        for addr in seg.by_addr.keys() {
            heads.insert(addr, seg.by_addr.get(addr).unwrap());
        }
        seg.by_addr = heads;
        for (addr, size) in [(1, 2), (0, 5)] {
            store.add_node(addr, size).unwrap();
            keys.push((addr as u32, size as i32));
            keys.sort_unstable();
            assert_eq!(store.seg(0).sorted_keys(), keys);
        }
    }

    #[test]
    fn overlapping_instruction_lookups_respect_live_keys_and_paging() {
        let page = 1u64 << DEFAULT_WINDOW_SHIFT;
        for start in [page - 16, page - 2] {
            let mut g = Store::new(DEFAULT_WINDOW_SHIFT);
            let a = (start, 8);
            let b = (start + 2, 6);
            g.add_node(start, 7).unwrap(); // alias
            let i = g.add_node(a.0, a.1).unwrap().0;
            let j = g.add_node(b.0, b.1).unwrap().0;
            g.set_node_ins(i, start, &[2, 3, 0]).unwrap();
            assert_eq!(g.overlap_instructions(a, b, false).unwrap(), None);
            g.set_node_ins(j, b.0 + 1, &[1, 0]).unwrap();
            assert_eq!(g.overlap_instructions(a, b, true).unwrap(), None);
            let expected = Some((start, &[2u8, 3, 0][..], b.0 + 1));
            assert_eq!(g.overlap_instructions(a, b, false).unwrap(), expected);
            edge(&mut g, i, j, "Ijk_Boring");
            assert_eq!(g.overlap_instructions(a, b, true).unwrap(), expected);
            g.attach_backend(Box::new(MemoryBackend::default()), 1)
                .unwrap();
            assert_eq!(g.overlap_instructions(a, b, true).unwrap(), expected);
            assert_eq!(g.overlap_instructions(a, (b.0, 5), false).unwrap(), None);
            g.remove_node(j).unwrap();
            assert_eq!(g.overlap_instructions(a, b, false).unwrap(), None);
            g.remove_node(i).unwrap();
            assert_eq!(g.overlap_instructions(a, b, false).unwrap(), None);
        }
    }

    #[test]
    fn nodes_edges_and_addr_index() {
        let mut g = Store::new(DEFAULT_WINDOW_SHIFT);
        let (a, _) = g.add_node(0x1000, 8).unwrap();
        let (b, _) = g.add_node(0x1008, 4).unwrap();
        let (b2, created) = g.add_node(0x1008, 6).unwrap();
        assert!(created);
        assert_eq!(g.add_node(0x1000, 8).unwrap(), (a, false));
        assert_eq!(g.nodes_at_addr(0x1008).unwrap(), vec![b, b2]);
        assert!(
            g.add_edge(a, b, ALL, Some("Ijk_Boring"), Some(0x1004), Some(3))
                .unwrap()
        );
        assert!(
            !g.add_edge(a, b, PRESENT_JUMPKIND, Some("Ijk_Call"), None, None)
                .unwrap()
        );
        let e = g.edge_rec(a, b).unwrap().unwrap();
        assert_eq!(g.jumpkind_str(e.jk), Some("Ijk_Call"));
        assert_eq!(e.ins_addr, 0x1004);
        assert_eq!(e.present.bits(), ALL);
        assert_eq!(g.out_degree(a).unwrap(), 1);
        assert_eq!(g.in_degree(b).unwrap(), 1);
        assert!(g.is_call_destination(b).unwrap());
        assert!(g.remove_edge(a, b).unwrap());
        assert!(!g.is_call_destination(b).unwrap());
        assert!(!g.remove_edge(a, b).unwrap());
        assert_eq!(g.node_key(a).unwrap(), (0x1000, 8));
    }

    #[test]
    fn resolved_successor_skips_placeholders_even_on_another_page() {
        let mut g = Store::new(12);
        let a = g.add_node(0x10, 2).unwrap().0;
        let b = g.add_node(0x12, 2).unwrap().0;
        let c = g.add_node(0x2000, 2).unwrap().0;
        let d = g.add_node(0x3000, 2).unwrap().0;
        let unknown = (0x12, 0x3000);
        assert!(!g.has_resolved_successor(a, unknown).unwrap());
        edge(&mut g, a, b, "Ijk_Boring");
        edge(&mut g, a, d, "Ijk_Call");
        assert!(!g.has_resolved_successor(a, unknown).unwrap());
        edge(&mut g, a, c, "Ijk_Boring");
        assert!(g.has_resolved_successor(a, unknown).unwrap());
        g.remove_node(c).unwrap();
        assert!(!g.has_resolved_successor(a, unknown).unwrap());
    }

    #[test]
    fn remove_node_detaches_and_keeps_order() {
        let mut g = Store::new(DEFAULT_WINDOW_SHIFT);
        let (a, _) = g.add_node(0x10, 2).unwrap();
        let (b, _) = g.add_node(0x12, 2).unwrap();
        let (c, _) = g.add_node(0x14, 2).unwrap();
        edge(&mut g, a, b, "Ijk_Call");
        edge(&mut g, c, b, "Ijk_Call");
        assert!(g.remove_node(a).unwrap());
        assert!(g.is_call_destination(b).unwrap());
        assert!(g.remove_node(c).unwrap());
        assert!(!g.is_call_destination(b).unwrap());
        assert_eq!(g.number_of_edges(), 0);
        assert_eq!(g.nodes(), vec![b]);
        assert_eq!(g.select_nodes(|_| true), [b]);
        assert!(g.select_nodes(|id| id != b).is_empty());
        assert!(!g.has_addr(0x10).unwrap());
        let (a2, created) = g.add_node(0x10, 2).unwrap();
        assert!(created);
        assert_eq!(g.nodes(), vec![b, a2]);
        assert_eq!(g.node_keys().unwrap(), vec![(0x12, 2), (0x10, 2)]);
        assert_eq!(g.nodes_at_addr(0x10).unwrap(), vec![a2]);
    }

    #[test]
    fn sticky_call_destination_survives_jumpkind_change() {
        let mut g = Store::new(DEFAULT_WINDOW_SHIFT);
        let (a, _) = g.add_node(1, 1).unwrap();
        let (b, _) = g.add_node(2, 1).unwrap();
        edge(&mut g, a, b, "Ijk_Sys_syscall");
        edge(&mut g, a, b, "Ijk_Boring");
        assert!(g.is_call_destination(b).unwrap());
        // only re-checked when the removed edge is a call at removal time
        assert!(g.remove_edge(a, b).unwrap());
        assert!(g.is_call_destination(b).unwrap());
        assert!(g.remove_node(b).unwrap());
        assert!(!g.is_call_destination(b).unwrap());
    }

    /// Two windows of 16 bytes: nodes straddle the boundary, edges cross it.
    fn cross_graph() -> (Store, u64, u64, u64, u64) {
        let mut g = Store::new(4);
        let (a, _) = g.add_node(0x0c, 8).unwrap(); // window 0, extends into window 1
        let (b, _) = g.add_node(0x14, 4).unwrap(); // window 1
        let (c, _) = g.add_node(0x18, 4).unwrap(); // window 1
        let (d, _) = g.add_node(0x02, 2).unwrap(); // window 0
        assert_ne!(split_id(a).0, split_id(b).0);
        g.add_edge(a, b, ALL, Some("Ijk_Call"), Some(0x10), Some(1))
            .unwrap();
        edge(&mut g, b, c, "Ijk_Boring");
        edge(&mut g, c, a, "Ijk_Ret");
        edge(&mut g, c, d, "Ijk_Boring");
        edge(&mut g, a, a, "Ijk_Boring");
        (g, a, b, c, d)
    }

    #[test]
    fn split_only_carries_instruction_lengths_owner_and_code_flags() {
        let mut g = Store::new(4);
        let addr = 1_u64 << 45;
        let old = NodeFields {
            func: Some(0x8000_0000_0000_0000),
            ins_base: addr,
            ins_sizes: vec![3, 2, 1, 0],
            no_ret: Some(true),
            bytes_mode: BYTES_LOADER,
            uses_x87_stack: Some(true),
            name: Some("original".into()),
            ..NodeFields::default()
        };
        let id = g.add_node_rec(addr, 8, &old).unwrap().0;
        let mut part = old.clone();
        assert!(
            g.split_fields(id, addr, true, &mut part, |sizes| sizes.get(2..))
                .unwrap()
        );
        assert_eq!(
            part,
            NodeFields {
                func: old.func,
                ins_base: addr,
                ins_sizes: vec![1, 0],
                bytes_mode: old.bytes_mode,
                uses_x87_stack: old.uses_x87_stack,
                ..NodeFields::default()
            }
        );
        assert_eq!(g.node_fields(id).unwrap(), old);
        let next = NodeFields {
            ins_base: addr + 16,
            ins_sizes: vec![0],
            thumb: true,
            ..NodeFields::default()
        };
        let id = g.add_node_rec(addr + 16, 2, &next).unwrap().0;
        assert!(
            !g.split_fields(id, addr + 16, true, &mut part, |sizes| Some(sizes))
                .unwrap()
        );
        assert!(
            g.split_fields(id, addr + 16, false, &mut part, |sizes| Some(sizes))
                .unwrap()
        );
        assert_eq!(part, next);
        assert!(
            !g.split_fields(id, addr, false, &mut part, |sizes| Some(sizes))
                .unwrap()
        );
    }

    #[test]
    fn prepared_rows_preserve_high_bits_holes_and_empty_tails() {
        let mut graph = Store::new(32);
        let a = graph.add_node(0x1_80001234, 2).unwrap().0;
        let b = graph.add_node(0x1_80001238, 4).unwrap().0;
        let c = graph.add_node(0x1_80001240, 6).unwrap().0;
        let d = graph.add_node(0xffff_ffff_8000_1240, 8).unwrap().0;
        edge(&mut graph, a, d, "Ijk_Call");
        edge(&mut graph, c, a, "Ijk_Boring");
        graph.remove_node(b).unwrap();
        let Some(plan) = graph.prepare_walk(|_| ()) else {
            return;
        };
        let mut seen = Vec::new();
        let source = plan
            .read(a, |_, target, _, _| seen.push(target.key()))
            .unwrap();
        assert_eq!(source.key(), (0x1_80001234, 2));
        assert_eq!(seen, [(0xffff_ffff_8000_1240, 8)]);
        assert!(plan.read(b, |_, _, _, _| panic!("hole")).is_none());
        assert_eq!(
            plan.read(d, |_, _, _, _| panic!("empty")).unwrap().key(),
            seen[0]
        );
        assert_eq!(
            plan.read(c, |_, target, _, _| assert_eq!(target.key(), source.key()))
                .unwrap()
                .key(),
            (0x1_80001240, 6)
        );
    }

    #[test]
    fn prepared_walk_matches_order_and_invalidates_on_mutation() {
        let (mut graph, a, b, _, d) = cross_graph();
        let read = |g: &mut Store| {
            let mut out = Vec::new();
            g.walk_block(a, |id, block, _rec, kind| {
                out.push((id, block.addr, kind.map(str::to_owned)))
            })
            .unwrap();
            out
        };
        let normal = read(&mut graph);
        let plan = graph.prepare_walk(|s| s == Some("Ijk_Call"));
        assert_eq!(plan.is_some(), crate::cfg::parallel::pool().is_some());
        let tick = graph.tick;
        if let Some(plan) = &plan {
            let mut seen = Vec::new();
            let node = plan
                .read(a, |id, block, _, call| seen.push((id, block.addr, call)))
                .unwrap();
            assert_eq!(node.addr, 0xc);
            assert_eq!(
                seen,
                normal
                    .iter()
                    .rev()
                    .map(|(i, a, k)| (*i, *a, k.as_deref() == Some("Ijk_Call")))
                    .collect::<Vec<_>>()
            );
            graph.node_brief(b).unwrap();
            assert_eq!(graph.tick, tick + 2);
            plan.read(a, |_, _, _, _| {}).unwrap();
        }
        assert_eq!(read(&mut graph), normal);
        edge(&mut graph, a, d, "Ijk_Ret");
        if let Some(plan) = plan {
            assert!(plan.read(a, |_, _, _, _| panic!("stale plan")).is_none());
            assert!(plan.read(b, |_, _, _, _| panic!("stale plan")).is_none());
        }
        assert!(graph.active_walk.is_none());
        assert_eq!(
            read(&mut graph).iter().map(|e| e.0).collect::<Vec<_>>(),
            [d, a, b]
        );
        let t = graph.tick;
        let reader = graph.prepare_walk(|_| ());
        if let Some(r) = &reader {
            r.read(b, |_, _, _, _| {}).unwrap();
            r.read(a, |_, _, _, _| {}).unwrap();
        }
        graph.finish_walk();
        if reader.is_some() {
            assert_eq!(graph.tick, t + 2);
            assert_eq!(graph.seg(split_id(b).0).last_used, t + 1);
            assert_eq!(graph.seg(split_id(a).0).last_used, t + 2);
        }
        assert!(graph.active_walk.is_none());
    }

    #[test]
    fn prepared_read_counts_before_the_pager_picks_a_victim() {
        let (mut graph, a, b, _, _) = cross_graph();
        graph
            .attach_backend(Box::new(MemoryBackend::default()), usize::MAX)
            .unwrap();
        let Some(reader) = graph.prepare_walk(|_| ()) else {
            return;
        };
        let (first, _) = split_id(a);
        let (second, _) = split_id(b);
        // The graph and prepared reads deliberately disagree about
        // which window was touched last.
        graph.node_brief(b).unwrap();
        reader.read(a, |_, _, _, _| {}).unwrap();
        graph.budget = graph.seg(first).bytes;
        graph.evict_beyond_budget(&[]).unwrap();
        assert!(matches!(graph.slots[first as usize], Slot::Resident(_)));
        assert!(matches!(graph.slots[second as usize], Slot::Evicted));
        assert!(reader.read(a, |_, _, _, _| panic!("stale plan")).is_none());
        assert!(reader.read(b, |_, _, _, _| panic!("stale plan")).is_none());
        assert_eq!(graph.node_brief(b).unwrap().0, 0x14);
    }

    #[test]
    fn instruction_metadata_across_page_reload_and_slot_reuse() {
        let page = 0xffff_ffff_8110_0000;
        let mut store = Store::new(12);
        let mut expected = Vec::new();
        for (i, (base, len)) in [
            (0, 0),
            (page + 1, 1),
            (page + 2, 254),
            (page + 3, 255),
            (page + 4, 700),
            (u64::MAX, 3),
            (page + 6, 0),
        ]
        .into_iter()
        .enumerate()
        {
            let addr = page + i as u64;
            let id = store.add_node(addr, 7).unwrap().0;
            let sizes = vec![i as u8; len];
            store.set_node_ins(id, base, &sizes).unwrap();
            expected.push((id, addr, base, sizes));
        }
        assert_eq!(store.seg(0).wide_ins.len(), 4);
        let last = expected.pop().unwrap().0;
        store.set_node_ins(last, page + 6, &[1, 2]).unwrap();
        assert_eq!(store.seg(0).wide_ins.len(), 3);
        assert_eq!(store.node_ins(last).unwrap(), (page + 6, vec![1, 2]));
        store.set_node_ins(last, 0, &[7]).unwrap();
        assert_eq!(store.seg(0).wide_ins.len(), 4);
        assert!(store.remove_node(last).unwrap());
        assert_eq!(store.seg(0).wide_ins.len(), 3);
        let fresh = store.add_node(page + 7, 7).unwrap().0;
        assert_eq!(last, fresh);
        expected.push((fresh, page + 7, 0, Vec::new()));

        store.compact().unwrap();
        let seg = store.seg(0);
        assert_eq!(
            seg.encode().unwrap(),
            postcard::to_stdvec(&seg.to_payload()).unwrap()
        );
        store
            .attach_backend(Box::new(MemoryBackend::default()), 1)
            .unwrap();
        store.evict_beyond_budget(&[]).unwrap();
        assert_eq!(store.stats().evictions, 1);
        for (id, addr, base, sizes) in expected {
            let brief = store.node_brief(id).unwrap();
            assert_eq!((brief.0, brief.3), (addr, sizes.len()));
            assert_eq!(store.node_ins(id).unwrap(), (base, sizes));
        }
        assert_eq!(store.stats().loads, 1);
    }

    #[test]
    fn legacy_interleaved_proxies_preserve_live_ids() {
        let mut graph = Store::new(6);
        let a = graph.add_node(0x10, 4).unwrap().0;
        let b = graph.add_node(0x50, 4).unwrap().0;
        edge(&mut graph, a, b, "Ijk_Call");
        let c = graph.add_node(0x20, 4).unwrap().0;
        edge(&mut graph, b, c, "Ijk_Boring");
        let mut blob = graph.seg(0).to_payload();
        assert!(matches!(blob.nodes[2], Some(NodeRec::Proxy { .. })));
        // Old writers allocated a real slot for the proxy before C.
        blob.nodes.swap(1, 2);
        let renumber = |i| match i {
            1 => 2,
            2 => 1,
            _ => i,
        };
        for (src, dst, _) in &mut blob.edges {
            *src = renumber(*src);
            *dst = renumber(*dst);
        }
        let mut restored = Segment::from_payload(0, blob).unwrap();
        restored.g.compact();
        let encoded = restored.encode().unwrap();
        for seg in [restored, Segment::decode(0, &encoded).unwrap()] {
            assert_eq!(seg.g.node_count(), 2);
            assert_eq!(seg.g.proxy_bound(), 1);
            assert_eq!(seg.find_local(0x20, 4), Some(2));
            assert!(seg.g.node(1).is_none());
            let p = seg.proxy_of.get(&seg.g, b).unwrap();
            assert_eq!(seg.out_locals(0), vec![p]);
            assert_eq!(seg.in_locals(2), vec![p]);
            assert_eq!(seg.id_of_local(0, p), b);
        }
    }

    #[test]
    fn compact_remote_pages_keep_links_after_holes_and_reuse() {
        let mut g = Store::new(16);
        let mut pairs = Vec::new();
        for i in 0..8201 {
            let a = g.add_node(2 * i, 2).unwrap().0;
            let b = g.add_node(0x10000 + 2 * i, 2).unwrap().0;
            edge(&mut g, a, b, "Ijk_Call");
            edge(&mut g, b, a, "Ijk_Boring");
            pairs.push((a, b));
        }
        for &(a, b) in pairs.iter().step_by(3) {
            assert!(g.remove_edge(a, b).unwrap());
            assert!(g.remove_edge(b, a).unwrap());
        }
        g.compact().unwrap();
        assert!(g.seg(0).g.proxy_bytes() <= 8201 * 16);
        for &(a, b) in pairs.iter().step_by(6) {
            edge(&mut g, a, b, "Ijk_Boring");
        }
        g.compact().unwrap();
        for (i, &(a, b)) in pairs.iter().enumerate() {
            assert_eq!(g.has_edge(a, b).unwrap(), i % 6 != 3);
            assert_eq!(g.has_edge(b, a).unwrap(), i % 3 != 0);
        }
        for s in [0, 1] {
            let seg = g.seg(s);
            let payload = postcard::to_stdvec(&seg.to_payload()).unwrap();
            assert_eq!(seg.encode().unwrap(), payload);
            let reloaded = Segment::decode(0, &payload).unwrap();
            assert_eq!(reloaded.g.node_count(), pairs.len());
            for local in seg.g.node_indices() {
                for dir in [OUT, IN] {
                    assert_eq!(
                        seg.incident_edges(s, local, dir),
                        reloaded.incident_edges(s, local, dir)
                    );
                }
            }
        }
    }

    #[test]
    fn local_scan_edges_keep_counts_clock_and_growth_accounting() {
        use crate::cfg::jobs::{JK_CALL, JK_FAKERET};
        let mut g = Store::new(16);
        let a = g.add_node(0x10, 4).unwrap().0;
        for i in 0..4200 {
            let b = g.add_node(0x20 + i, 1).unwrap().0;
            let tick = g.tick;
            assert!(
                g.add_live_edge(a, b, JK_CALL, Some(0x11), Some(-2), true)
                    .unwrap()
                    .unwrap()
            );
            assert_eq!(g.tick, tick + 1);
            assert_eq!(g.seg(0).last_used, g.tick);
            assert!(g.is_call_destination(b).unwrap());
            assert!(
                !g.add_live_edge(a, b, JK_CALL, Some(0x12), Some(-2), false)
                    .unwrap()
                    .unwrap()
            );
            assert_eq!(g.edge_rec(a, b).unwrap().unwrap().ins_addr, 0x12);
            assert!(
                g.add_live_edge(b, a, JK_FAKERET, Some(0x20 + i), Some(-2), false)
                    .unwrap()
                    .unwrap()
            );
            assert_eq!(g.resident_bytes, g.seg(0).estimate_bytes());
        }
        assert!(!g.is_call_destination(a).unwrap());
        assert_eq!(g.number_of_edges(), 8400);
    }

    #[test]
    fn fresh_cross_window_target_reuses_slots_without_old_proxies() {
        let mut g = Store::new(6);
        let a = g.add_node(0x10, 4).unwrap().0;
        let c = g.add_node(0x20, 4).unwrap().0;
        let mut last = None;
        for offset in 0..8 {
            let b = g.add_node(0x50 + offset, 2).unwrap().0;
            if let Some(old) = last {
                assert_eq!(b, old);
            }
            assert!(
                g.add_live_edge(a, b, crate::cfg::jobs::JK_CALL, Some(0x10), Some(-2), true)
                    .unwrap()
                    .unwrap()
            );
            assert!(
                g.add_live_edge(
                    c,
                    b,
                    crate::cfg::jobs::JK_BORING,
                    Some(0x20),
                    Some(7),
                    false
                )
                .unwrap()
                .unwrap()
            );
            assert!(
                !g.add_live_edge(a, b, crate::cfg::jobs::JK_CALL, Some(0x11), Some(-2), false)
                    .unwrap()
                    .unwrap()
            );
            assert_eq!(g.seg(0).proxy_of.len(), 1);
            assert_eq!(g.seg(1).proxy_of.len(), 2);
            assert_eq!(g.in_edges_rec(b).unwrap().len(), 2);
            assert!(g.remove_node(b).unwrap());
            assert_eq!(g.seg(0).proxy_of.len(), 0);
            assert_eq!(g.seg(1).proxy_of.len(), 0);
            assert_eq!(g.number_of_edges(), 0);
            last = Some(b);
        }
    }

    #[test]
    fn proxy_ids_never_alias_across_widths() {
        let mut map = ProxyIndex::default();
        let ids = [
            node_id(0, 0),
            node_id(1023, (1 << 22) - 1),
            node_id(1024, 0),
            node_id(0, 1 << 22),
            node_id(1, 0),
            node_id(2, u32::MAX - 1),
        ];
        let mut graph = SegGraph::<Vertex>::with_capacity(0, 0);
        let slots = ids.map(|id| {
            let (v, fresh) = map.resolve(&mut graph, id);
            assert!(fresh);
            assert_eq!(map.resolve(&mut graph, id), (v, false));
            v
        });
        map.shrink_to_fit(&graph);
        for (id, v) in ids.into_iter().zip(slots) {
            assert_eq!(map.get(&graph, id), Some(v));
            assert_eq!(map.remove(&graph, id), Some(v));
            graph.remove_proxy(v);
            assert_eq!(map.get(&graph, id), None);
            let other = id ^ 0x200;
            assert_eq!(map.resolve(&mut graph, other), (v, true));
            assert_eq!(map.get(&graph, id), None);
            assert_eq!(map.remove(&graph, other), Some(v));
            graph.remove_proxy(v);
        }
        assert_eq!(map.len(), 0);
    }

    #[test]
    fn first_crossing_accounts_for_both_directions_and_survives_reuse() {
        let mut g = Store::new(4);
        let (a, _) = g.add_node(2, 3).unwrap();
        let (b, _) = g.add_node(6, 3).unwrap();
        let (r, _) = g.add_node(18, 3).unwrap();
        let (s, _) = g.add_node(22, 3).unwrap();
        assert!(edge(&mut g, a, b, "Ijk_Boring"));
        assert!(edge(&mut g, a, r, "Ijk_Boring"));
        // Reverse direction must use both existing proxies.
        assert!(edge(&mut g, r, a, "Ijk_Call"));
        assert!(!edge(&mut g, a, r, "Ijk_Call"));
        // Only one of the two endpoints is new to the opposite page.
        assert!(edge(&mut g, b, r, "Ijk_Boring"));
        assert!(edge(&mut g, a, s, "Ijk_Boring"));
        assert_eq!(g.seg(0).proxy_of.len(), 2);
        assert_eq!(g.seg(1).proxy_of.len(), 2);
        let mut g = Store::from_bytes(&g.to_bytes().unwrap()).unwrap();
        assert!(!edge(&mut g, r, a, "Ijk_Boring"));
        assert!(edge(&mut g, s, b, "Ijk_Boring"));
        assert!(g.remove_node(a).unwrap());
        assert_eq!(g.seg(1).proxy_of.len(), 1);
        let (new, _) = g.add_node(10, 1).unwrap();
        assert_eq!(new, a);
        assert!(edge(&mut g, r, new, "Ijk_Boring"));
        assert!(edge(&mut g, new, r, "Ijk_Call"));
        assert!(!edge(&mut g, new, r, "Ijk_Call"));
        assert_eq!(g.predecessors(new).unwrap(), [r]);
        assert_eq!(g.successors(new).unwrap(), [r]);
        assert_eq!(g.seg(1).proxy_of.len(), 2);
    }

    #[test]
    fn cross_segment_edges() {
        let (mut g, a, b, c, d) = cross_graph();
        assert_eq!(g.number_of_edges(), 5);
        assert_eq!(g.successors(a).unwrap(), vec![b, a]);
        assert_eq!(g.predecessors(a).unwrap(), vec![c, a]);
        assert_eq!(g.out_degree(c).unwrap(), 2);
        assert_eq!(g.in_degree(a).unwrap(), 2);
        assert!(g.has_edge(a, b).unwrap() && !g.has_edge(b, a).unwrap());
        let e = g.edge_rec(a, b).unwrap().unwrap();
        assert_eq!((e.ins_addr, e.stmt_idx), (0x10, 1));
        // merge through the mirror: data must agree from both sides
        g.add_edge(a, b, PRESENT_STMT_IDX, None, None, Some(7))
            .unwrap();
        assert_eq!(g.edge_rec(a, b).unwrap().unwrap().stmt_idx, 7);
        assert_eq!(g.in_edges_rec(b).unwrap()[0].1.stmt_idx, 7);
        assert!(g.is_call_destination(b).unwrap());
        let pairs: Vec<(u64, u64)> = g.edges_rec().unwrap().iter().map(|e| (e.0, e.1)).collect();
        assert_eq!(pairs, vec![(a, b), (a, a), (b, c), (c, a), (c, d)]);

        assert!(g.remove_edge(a, b).unwrap());
        assert!(!g.is_call_destination(b).unwrap());
        assert_eq!(g.predecessors(b).unwrap(), Vec::<u64>::new());
        assert_eq!(g.number_of_edges(), 4);
        assert_eq!(g.seg(split_id(a).0).proxy_of.len(), 1); // only c remains foreign to a's segment

        assert!(g.remove_node(c).unwrap());
        assert_eq!(g.number_of_edges(), 1);
        assert_eq!(g.predecessors(a).unwrap(), vec![a]);
        assert_eq!(g.successors(b).unwrap(), Vec::<u64>::new());
        assert_eq!(g.predecessors(d).unwrap(), Vec::<u64>::new());
        assert_eq!(g.seg(split_id(a).0).proxy_of.len(), 0);
        assert_eq!(g.seg(split_id(b).0).proxy_of.len(), 0);
        assert_eq!(g.nodes(), vec![a, b, d]);
    }

    #[test]
    fn compact_keeps_cheaper_dense_heads() {
        let mut heads = AddressHeads::dense(4096);
        for i in 0..1024 {
            heads.insert(i * 4, i);
        }
        heads.insert(13, 17);
        let before = heads.bytes();
        heads.compact();
        assert!(!heads.direct.is_empty());
        assert!(heads.bytes() <= before);
        assert_eq!(heads.get(13), Some(17));
        for i in 0..1024 {
            assert_eq!(heads.get(i * 4), Some(i));
            if i > 3 {
                heads.remove(i * 4);
            }
        }
        heads.compact();
        assert!(heads.direct.is_empty());
        assert_eq!(heads.get(12), Some(3));
        assert_eq!(heads.get(13), Some(17));
    }

    #[test]
    fn compact_stream_matches_payload_across_windows() {
        let (mut g, a, b, c, d) = cross_graph();
        g.set_node_ins(a, 0x0c, &[3, 3, 2]).unwrap();
        g.set_node_ins(b, 0x14, &[1, 3]).unwrap();
        g.set_node_ins(d, 0x02, &[2]).unwrap();
        for _ in 0..2 {
            g.compact().unwrap();
            for i in [0, 1] {
                let seg = g.seg(i);
                assert!(seg.ordered_ins);
                assert_eq!(
                    seg.encode().unwrap(),
                    postcard::to_stdvec(&seg.to_payload()).unwrap()
                );
                let page = seg.encode_page(true).unwrap();
                let bytes = page.strip_prefix(&storage::PREFIX).unwrap();
                let restored = storage::unpack(seg.base, bytes).unwrap();
                assert_eq!(
                    postcard::to_stdvec(&restored).unwrap(),
                    seg.encode().unwrap()
                );
                assert!(storage::unpack(seg.base, &bytes[..bytes.len() - 1]).is_err());
            }
        }
        let before = g.edges_rec().unwrap();
        let mut back = Store::from_bytes(&g.to_bytes().unwrap()).unwrap();
        assert_eq!(back.edges_rec().unwrap(), before);
        assert_eq!(back.successors(c).unwrap(), g.successors(c).unwrap());
        assert_eq!(back.predecessors(a).unwrap(), g.predecessors(a).unwrap());
        assert_eq!(back.node_ins(d).unwrap(), (0x02, vec![2]));
    }

    #[test]
    fn compact_and_reload_after_slot_reuse() {
        let mut g = Store::new(DEFAULT_WINDOW_SHIFT);
        let [a, b, c, d] = [0x10, 0x20, 0x30, 0x40].map(|addr| g.add_node(addr, 4).unwrap().0);
        g.set_node_ins(a, 0x10, &[1, 1, 1, 0]).unwrap();
        g.set_node_ins(b, 0x20, &[2, 0]).unwrap();
        g.set_node_ins(a, 0x10, &[3, 0]).unwrap();
        edge(&mut g, d, a, "Ijk_Boring");
        edge(&mut g, a, c, "Ijk_Boring");
        edge(&mut g, c, b, "Ijk_Boring");
        // The new edge takes the first slot but follows both the other
        // successor of a and the other predecessor of b.
        g.remove_edge(d, a).unwrap();
        edge(&mut g, a, b, "Ijk_Call");
        let before = g.edges_rec().unwrap();
        g.compact().unwrap();
        assert_eq!(g.seg(0).ins_pool.len(), 4);
        assert_eq!(
            g.seg(0).encode().unwrap(),
            postcard::to_stdvec(&g.seg(0).to_payload()).unwrap()
        );
        assert_eq!(g.edges_rec().unwrap(), before);
        let mut back = Store::from_bytes(&g.to_bytes().unwrap()).unwrap();
        assert_eq!(back.predecessors(b).unwrap(), [c, a]);
        assert_eq!(back.successors(a).unwrap(), [c, b]);
        assert_eq!(back.edges_rec().unwrap(), before);
        assert_eq!(back.node_ins(a).unwrap(), (0x10, vec![3, 0]));
        assert_eq!(back.node_ins(b).unwrap(), (0x20, vec![2, 0]));
    }

    #[test]
    fn blob_round_trip() {
        let (mut g, a, b, c, d) = cross_graph();
        let header = g.header_bytes().unwrap();
        let blobs = g.segment_blobs().unwrap();
        let mut back = Store::from_blobs(&header, blobs).unwrap();
        assert_eq!(back.resident_segments(), 0);
        assert_eq!(back.nodes(), g.nodes());
        assert_eq!(back.edges_rec().unwrap(), g.edges_rec().unwrap());
        assert_eq!(back.node_keys().unwrap(), g.node_keys().unwrap());
        assert!(back.all_resident());
        assert_eq!(back.call_destinations().unwrap(), vec![b]);
        assert_eq!(back.predecessors(a).unwrap(), vec![c, a]);
        assert_eq!(back.successors(a).unwrap(), vec![b, a]);
        assert_eq!(back.find_node(0x02, 2).unwrap(), Some(d));
        assert_eq!(back.number_of_edges(), 5);
        let bytes = g.to_bytes().unwrap();
        let mut back2 = Store::from_bytes(&bytes).unwrap();
        assert_eq!(back2.edges_rec().unwrap(), g.edges_rec().unwrap());
    }

    #[test]
    fn narrow_vertices_preserve_owners_aliases_and_byte_accounting() {
        let mut g = Store::new(12);
        let base = 0x1234_5678_8000_0000;
        let owner = |func| NodeFields {
            func,
            ..Default::default()
        };
        let common = base + 8;
        let far = 0x5678_1234_8000_0008;
        let low_max = base | u64::from(u32::MAX);
        let values = [common, far, low_max, low_max - 1, 0, u64::MAX - 1];
        let mut ids = Vec::new();
        for (i, addr) in values.into_iter().enumerate() {
            ids.push(
                g.add_node_rec(base, i as i64 + 1, &owner(Some(addr)))
                    .unwrap()
                    .0,
            );
        }
        let first = ids[0];
        let middle = ids[1];
        assert_eq!(g.seg(0).wide_owners.len(), 5);
        assert_eq!(g.seg(0).aliases.len(), 5);
        assert!(g.node_functions_complete().unwrap());
        assert_eq!(g.resident_bytes(), g.seg(0).estimate_bytes());
        g.compact().unwrap();
        g.attach_backend(Box::new(MemoryBackend::default()), 1)
            .unwrap();
        g.evict_beyond_budget(&[]).unwrap();
        assert_eq!(g.nodes_at_addr(base).unwrap(), ids);
        for (&id, addr) in ids.iter().zip(values) {
            assert_eq!(g.node_func(id).unwrap(), Some(addr));
        }
        g.set_node_func(first, Some(far)).unwrap();
        assert_eq!(g.node_func(first).unwrap(), Some(far));
        g.set_node_func(first, Some(common)).unwrap();
        assert_eq!(g.node_func(first).unwrap(), Some(common));
        assert!(g.remove_node(middle).unwrap());
        let reuse = g.add_node(base + 1, 4).unwrap().0;
        assert_eq!(reuse, middle);
        assert_eq!(g.node_func(reuse).unwrap(), None);
        assert!(!g.node_functions_complete().unwrap());
        ids.remove(1);
        assert_eq!(g.nodes_at_addr(base).unwrap(), ids);
        assert_eq!(g.nodes_at_addr(base + 1).unwrap(), [reuse]);
        g.set_node_func(reuse, Some(far)).unwrap();
        assert_eq!(g.resident_bytes(), g.seg(0).estimate_bytes());
        g.evict_beyond_budget(&[]).unwrap();
        assert!(g.node_functions_complete().unwrap());
        assert_eq!(g.node_func(reuse).unwrap(), Some(far));
        assert_eq!(g.nodes_at_addr(base).unwrap(), ids);
    }

    #[test]
    fn address_chains_survive_reload() {
        let mut g = Store::new(4);
        let (a, _) = g.add_node(0x10, 4).unwrap();
        let (b, _) = g.add_node(0x10, 8).unwrap();
        let (c, _) = g.add_node(0x10, 2).unwrap();
        g.attach_backend(Box::new(MemoryBackend::default()), 1)
            .unwrap();
        assert_eq!(g.nodes_at_addr(0x10).unwrap(), vec![a, b, c]);
        assert!(g.remove_node(a).unwrap());
        assert_eq!(g.nodes_at_addr(0x10).unwrap(), vec![b, c]);
        assert_eq!(g.first_node_at_addr(0x10).unwrap(), Some(b));
        assert!(g.remove_node(c).unwrap());
        assert_eq!(g.nodes_at_addr(0x10).unwrap(), vec![b]);
        assert_eq!(g.find_node(0x10, 8).unwrap(), Some(b));
        assert_eq!(g.find_node(0x10, 2).unwrap(), None);
        let (d, _) = g.add_node(0x10, 6).unwrap();
        assert_eq!(g.nodes_at_addr(0x10).unwrap(), vec![b, d]);
        assert!(g.remove_node(b).unwrap());
        assert!(g.remove_node(d).unwrap());
        assert!(!g.has_addr(0x10).unwrap());
    }

    #[test]
    fn node_fields_round_trip_and_upgrade() {
        let mut g = Store::new(4);
        let f = NodeFields {
            func: Some(0x10),
            ins_base: 0x10,
            ins_sizes: vec![2, 2, 0],
            thumb: true,
            is_syscall: false,
            no_ret: None,
            bytes_mode: BYTES_MANUAL,
            manual_bytes: Some(vec![1, 2, 3, 4]),
            name: Some("main".into()),
            simprocedure_name: None,
            uses_x87_stack: Some(false),
        };
        let (a, created) = g.add_node_rec(0x10, 4, &f).unwrap();
        assert!(created);
        assert_eq!(g.node_fields(a).unwrap(), f);
        // overwrite keeps the id and the call_dst flag
        let (b, _) = g.add_node(0x20, 2).unwrap();
        edge(&mut g, b, a, "Ijk_Call");
        let f2 = NodeFields {
            bytes_mode: BYTES_LOADER,
            manual_bytes: None,
            ins_sizes: vec![4, 0],
            ..f.clone()
        };
        assert_eq!(g.add_node_rec(0x10, 4, &f2).unwrap(), (a, false));
        assert_eq!(g.node_fields(a).unwrap(), f2);
        assert!(g.is_call_destination(a).unwrap());
        g.set_node_func(a, None).unwrap();
        g.set_node_uses_x87_stack(a, Some(true)).unwrap();
        assert_eq!(g.node_fields(a).unwrap().uses_x87_stack, Some(true));
        g.set_node_no_ret(a, Some(true)).unwrap();
        g.set_node_ins(a, 0x11, &[1, 1, 1, 1, 0]).unwrap();
        g.set_node_name(a, None).unwrap();
        let got = g.node_fields(a).unwrap();
        assert_eq!(got.func, None);
        assert_eq!(got.no_ret, Some(true));
        assert_eq!(
            (got.ins_base, got.ins_sizes.as_slice()),
            (0x11, &[1u8, 1, 1, 1, 0][..])
        );
        assert_eq!(got.name, None);
        // blob round trip (compacts the pool) and paging keep the fields
        let header = g.header_bytes().unwrap();
        let blobs = g.segment_blobs().unwrap();
        let mut back = Store::from_blobs(&header, blobs).unwrap();
        assert_eq!(back.node_fields(a).unwrap(), got);
        assert_eq!(back.node_view(a).unwrap(), (0x10, 4, None));
        assert_eq!(back.node_views().unwrap().len(), 2);
        g.attach_backend(Box::new(MemoryBackend::default()), 1)
            .unwrap();
        assert_eq!(g.node_fields(a).unwrap(), got);
        assert!(g.remove_node(a).unwrap());
        let (a2, _) = g.add_node(0x10, 4).unwrap();
        assert_eq!(a2, a);
        assert_eq!(g.node_fields(a2).unwrap(), NodeFields::default());

        // a version 2 blob upgrades to empty fields
        let v2 = SegPayloadV2Enc {
            nodes: vec![
                Some(NodeRecV2Enc::Live {
                    addr_lo: 0x3,
                    size: 2,
                    next_at_addr: NIL,
                    seq: 0,
                    call_dst: true,
                }),
                None,
            ],
            edges: vec![(
                0,
                0,
                EdgeRec {
                    ins_addr: NO_INS_ADDR,
                    stmt_idx: NO_STMT_IDX,
                    jk: 0,
                    present: Present::P1,
                },
            )],
        };
        let blob = postcard::to_stdvec(&v2).unwrap();
        let h = Header {
            shift: 4,
            slot_windows: vec![0],
            order: vec![node_id(0, 0)],
            n_live: 1,
            n_edges: 1,
            jumpkinds: vec!["Ijk_Call".into()],
        };
        let mut header = vec![2u8];
        postcard::to_io(&h, &mut header).unwrap();
        let mut up = Store::from_blobs(&header, vec![blob]).unwrap();
        let id = node_id(0, 0);
        assert_eq!(up.node_key(id).unwrap(), (0x3, 2));
        assert_eq!(up.node_fields(id).unwrap(), NodeFields::default());
        assert!(up.is_call_destination(id).unwrap());
        assert_eq!(up.successors(id).unwrap(), vec![id]);
        assert_eq!(up.header_bytes().unwrap()[0], FORMAT_VERSION);
        let (nid, created) = up.add_node(0x3, 4).unwrap();
        assert!(created && nid != id);
        assert!(Store::from_blobs(&[9u8], vec![]).is_err());
    }

    /// Serializable twins of the version 2 types (the real ones only derive `Deserialize`).
    #[derive(Serialize)]
    enum NodeRecV2Enc {
        Live {
            addr_lo: u32,
            size: i32,
            next_at_addr: u32,
            seq: u32,
            call_dst: bool,
        },
        #[expect(dead_code)]
        Proxy { slot: u32, local: u32 },
    }

    #[derive(Serialize)]
    struct SegPayloadV2Enc {
        nodes: Vec<Option<NodeRecV2Enc>>,
        edges: Vec<(u32, u32, EdgeRec)>,
    }

    #[test]
    fn large_node_projections_keep_insertion_order() {
        let mut g = Store::new(16);
        let mut expected = Vec::new();
        for i in 0..80000 {
            let addr = (i % 4) * 0x10000 + i / 4;
            let (id, _) = g.add_node(addr, 4).unwrap();
            if i % 11 == 0 {
                // Leave a hole in the order array and a reusable slot in the segment.
                g.remove_node(id).unwrap();
            } else {
                expected.push((id, addr, 4, None));
            }
        }
        assert_eq!(g.node_views().unwrap(), expected);
        let keys = g.node_keys().unwrap();
        let records = g.node_records().unwrap();
        assert_eq!(keys.len(), expected.len());
        assert_eq!(records.len(), expected.len());
        for (i, &(id, addr, size, _)) in expected.iter().enumerate() {
            assert_eq!(keys[i], (addr, size));
            assert_eq!(records[i], (id, addr, size, g.node_fields(id).unwrap()));
        }
        // Encode multiple dirty segments together and compare the reloaded
        // graph with the projection taken before eviction.
        g.attach_backend(Box::new(MemoryBackend::default()), usize::MAX)
            .unwrap();
        g.evict_all().unwrap();
        assert_eq!(g.resident_segments(), 0);
        assert_eq!(g.node_views().unwrap(), expected);
        assert!(g.all_resident());
    }

    #[test]
    fn accounting_after_reserved_writes_matches_all_allocations() {
        let mut g = Store::new(DEFAULT_WINDOW_SHIFT);
        let f = NodeFields {
            ins_sizes: vec![2, 1, 0],
            ..NodeFields::default()
        };
        let check = |g: &Store| {
            let mut total = 0;
            for slot in &g.slots {
                if let Slot::Resident(seg) = slot {
                    assert_eq!(seg.estimate_bytes(), seg.bytes);
                    total += seg.bytes;
                }
            }
            assert_eq!(g.resident_bytes, total);
        };
        let mut prev = g.add_node(0, 4).unwrap().0;
        for addr in 1..40_000 {
            let (id, _) = g.add_node_rec(addr, 4, &f).unwrap();
            check(&g);
            g.add_edge(prev, id, 7, Some("Ijk_Call"), Some(addr - 1), Some(-2))
                .unwrap();
            check(&g);
            if addr % 10019 == 0 {
                g.add_edge(
                    prev,
                    id,
                    7,
                    Some("Ijk_Boring"),
                    Some((addr << 32) + 1),
                    Some(1),
                )
                .unwrap();
                check(&g);
                g.add_edge(prev, id, 7, Some("Ijk_Boring"), Some(addr), Some(2))
                    .unwrap();
                check(&g);
            }
            // Force mirror and proxy page growth, updates of existing
            // edges, deletion, and reuse of both kinds of slots.
            if addr % 5 == 0 {
                let foreign = g.add_node(addr + (1 << DEFAULT_WINDOW_SHIFT), 4).unwrap().0;
                check(&g);
                for to in [foreign, prev] {
                    let from = if to == foreign { id } else { foreign };
                    assert!(
                        g.add_edge(from, to, 7, Some("Ijk_Call"), Some(addr), Some(-2))
                            .unwrap()
                    );
                    check(&g);
                    assert!(
                        !g.add_edge(from, to, 7, Some("Ijk_Boring"), Some(addr + 2), Some(1))
                            .unwrap()
                    );
                    check(&g);
                    if addr % 15 == 0 {
                        g.remove_edge(from, to).unwrap();
                        check(&g);
                    }
                }
            }
            prev = id;
        }
    }

    #[test]
    fn paged_matches_resident() {
        let (mut r, a, b, c, d) = cross_graph();
        let mut p = Store::new(4);
        p.attach_backend(Box::new(MemoryBackend::default()), 1)
            .unwrap(); // at most one segment resident
        let (pa, _) = p.add_node(0x0c, 8).unwrap();
        let (pb, _) = p.add_node(0x14, 4).unwrap();
        let (pc, _) = p.add_node(0x18, 4).unwrap();
        let (pd, _) = p.add_node(0x02, 2).unwrap();
        assert_eq!((pa, pb, pc, pd), (a, b, c, d));
        p.add_edge(a, b, ALL, Some("Ijk_Call"), Some(0x10), Some(1))
            .unwrap();
        edge(&mut p, b, c, "Ijk_Boring");
        edge(&mut p, c, a, "Ijk_Ret");
        edge(&mut p, c, d, "Ijk_Boring");
        edge(&mut p, a, a, "Ijk_Boring");
        assert!(p.stats().evictions > 0 && p.stats().loads > 0);
        assert!(p.resident_segments() <= 1);
        for source in [a, b, c, d] {
            let walk = |graph: &mut Store| {
                let mut out = Vec::new();
                let block = graph
                    .walk_block(source, |dst, target, rec, kind| {
                        out.push((dst, target.key(), rec, kind.map(str::to_owned)));
                    })
                    .unwrap();
                (block.key(), out)
            };
            assert_eq!(walk(&mut p), walk(&mut r));
        }
        assert_eq!(p.edges_rec().unwrap(), r.edges_rec().unwrap());
        assert_eq!(p.node_keys().unwrap(), r.node_keys().unwrap());
        assert_eq!(p.node_views().unwrap(), r.node_views().unwrap());
        assert_eq!(p.node_records().unwrap(), r.node_records().unwrap());
        assert_eq!(
            p.call_destinations().unwrap(),
            r.call_destinations().unwrap()
        );
        p.remove_node(c).unwrap();
        r.remove_node(c).unwrap();
        assert_eq!(p.edges_rec().unwrap(), r.edges_rec().unwrap());
        assert_eq!(p.number_of_edges(), r.number_of_edges());
        // promotion mid-build: attach after the fact, then detach
        let mut q = cross_graph().0;
        q.attach_backend(Box::new(MemoryBackend::default()), 1)
            .unwrap();
        assert!(q.resident_segments() <= 1);
        q.remove_node(c).unwrap();
        assert_eq!(q.edges_rec().unwrap(), r.edges_rec().unwrap());
        q.detach_backend().unwrap();
        assert!(!q.is_paged() && q.all_resident());
        assert_eq!(q.edges_rec().unwrap(), r.edges_rec().unwrap());
        q.compact().unwrap();
        assert_eq!(q.edges_rec().unwrap(), r.edges_rec().unwrap());
        assert_eq!(q.node_keys().unwrap(), r.node_keys().unwrap());
        assert_eq!(q.predecessors(a).unwrap(), r.predecessors(a).unwrap());
    }

    fn reach_end(g: &Store, window: u64) -> Option<u32> {
        g.reach[*g.windows.get(&window).unwrap() as usize].map(|r| r.end)
    }

    #[test]
    fn reach_follows_nodes_evictions_and_blobs() {
        let mut g = Store::new(8);
        g.attach_backend(Box::new(MemoryBackend::default()), usize::MAX)
            .unwrap();
        g.add_node(0x110, 0x20).unwrap();
        let (big, _) = g.add_node(0x1f8, 0x300).unwrap();
        g.add_node(0x900, 4).unwrap();
        assert_eq!(reach_end(&g, 1), Some(0xf8 + 0x300));
        assert_eq!(reach_end(&g, 9), Some(4));
        // a removed node lowers the reach when the segment is loaded again
        g.remove_node(big).unwrap();
        assert_eq!(reach_end(&g, 1), Some(0xf8 + 0x300));
        g.evict_all().unwrap();
        assert_eq!(reach_end(&g, 1), Some(0xf8 + 0x300));
        g.has_addr(0x110).unwrap();
        assert_eq!(reach_end(&g, 1), Some(0x30));

        let (unsized_id, _) = g.add_node(0x120, -1).unwrap();
        assert!(
            g.reach[*g.windows.get(&1).unwrap() as usize]
                .unwrap()
                .unsized_node
        );
        g.remove_node(unsized_id).unwrap();

        // a cold segment is read from its blob and stays cold
        let blobs = g.segment_blobs().unwrap();
        let mut cold = Store::from_blobs(&g.header_bytes().unwrap(), blobs).unwrap();
        assert_eq!(reach_end(&cold, 1), None);
        let slot = *cold.windows.get(&1).unwrap();
        assert_eq!(
            cold.reach_of(slot).unwrap(),
            Reach {
                end: 0x30,
                max_size: 0x20,
                unsized_node: false
            }
        );
        assert_eq!(cold.resident_segments(), 0);
        assert_eq!(cold.copy().unwrap().reach, cold.reach);
    }

    /// The region and containing-address queries agree with a scan of all node keys under random mutations.
    #[test]
    fn region_queries_match_a_full_scan() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        let mut g = Store::new(8);
        g.attach_backend(Box::new(MemoryBackend::default()), 1)
            .unwrap();
        let mut ids = Vec::new();
        for round in 0..400 {
            let size = if next(20) == 0 {
                0x100 + next(0x400)
            } else {
                1 + next(0x18)
            };
            ids.push(g.add_node(next(0x1000), size as i64).unwrap().0);
            if next(4) == 0 {
                let victim = ids.swap_remove(next(ids.len() as u64) as usize);
                g.remove_node(victim).unwrap();
            }
            if round % 50 == 49 {
                let blobs = g.segment_blobs().unwrap();
                g = Store::from_blobs(&g.header_bytes().unwrap(), blobs).unwrap();
                g.attach_backend(Box::new(MemoryBackend::default()), 1)
                    .unwrap();
            }
            if round % 5 != 0 {
                continue;
            }
            let keys = g.node_keys().unwrap();
            let (addr, len) = (next(0x1100), 1 + next(0x40));
            let mut expected: Vec<(u64, i64)> = keys
                .iter()
                .copied()
                .filter(|&(a, s)| a < addr + len && addr < a + s as u64)
                .collect();
            expected.sort_unstable();
            let found = g.nodes_intersecting(addr, addr + len).unwrap().unwrap();
            let mut found: Vec<(u64, i64)> = found
                .into_iter()
                .map(|id| g.node_key(id).unwrap())
                .collect();
            found.sort_unstable();
            assert_eq!(found, expected);

            let min_start = addr.saturating_sub(0x60);
            let mut firsts: Vec<(u64, i64)> = Vec::new();
            for &(a, s) in &keys {
                if !firsts.iter().any(|&(b, _)| b == a) {
                    firsts.push((a, s));
                }
            }
            firsts.retain(|&(a, s)| {
                min_start <= a && a <= addr && (a == addr || addr < a + s as u64)
            });
            firsts.sort_unstable();
            assert_eq!(
                g.first_keys_containing(addr, min_start, false, true)
                    .unwrap(),
                firsts
            );
        }
    }

    #[test]
    fn region_queries_load_only_reachable_segments() {
        let mut g = Store::new(8);
        g.attach_backend(Box::new(MemoryBackend::default()), usize::MAX)
            .unwrap();
        let (spanning, _) = g.add_node(0x1f8, 0x10).unwrap();
        let (inside, _) = g.add_node(0x204, 4).unwrap();
        let (huge, _) = g.add_node(0x080, 0x400).unwrap();
        g.add_node(0x310, 4).unwrap();
        g.add_node(0x700, 4).unwrap();
        g.evict_all().unwrap();
        let loads = g.stats().loads;
        let mut found = g.nodes_intersecting(0x204, 0x206).unwrap().unwrap();
        found.sort_unstable();
        let mut expected = vec![spanning, inside, huge];
        expected.sort_unstable();
        assert_eq!(found, expected);
        assert_eq!(g.stats().loads - loads, 3);

        g.evict_all().unwrap();
        let loads = g.stats().loads;
        assert!(
            g.nodes_intersecting(0x704, 0x708)
                .unwrap()
                .unwrap()
                .is_empty()
        );
        assert_eq!(g.stats().loads - loads, 0);
        // the window before the address is loaded only when one of its nodes reaches the address
        assert_eq!(
            g.first_keys_containing(0x312, 0x2f0, false, true).unwrap(),
            vec![(0x310, 4)]
        );
        assert_eq!(g.stats().loads - loads, 1);
        assert_eq!(
            g.first_keys_containing(0x204, 0x1f0, true, true).unwrap(),
            vec![(0x1f8, 0x10), (0x204, 4)]
        );

        let (unsized_id, _) = g.add_node(0x320, -1).unwrap();
        assert_eq!(g.nodes_intersecting(0x400, 0x404).unwrap(), None);
        assert!(g.nodes_intersecting(0x204, 0x206).unwrap().is_some());
        g.remove_node(unsized_id).unwrap();
    }

    /// `Segment::find` agrees with a walk of the whole out-list under random mutations.
    #[test]
    fn find_matches_out_list_walk() {
        fn check(g: &Store) {
            for slot in &g.slots {
                let Slot::Resident(seg) = slot else { continue };
                let walk = |s: u32, d: u32| seg.g.edges(s, OUT).find(|e| e.dst == d).map(|e| e.id);
                let degree = |l: u32| seg.g.edges(l, OUT).count() + seg.g.edges(l, IN).count();
                let mut locals: Vec<u32> = seg
                    .g
                    .node_indices()
                    .chain(seg.proxy_of.ids.iter().copied())
                    .collect();
                // big segments: pair everything with the highest-degree nodes only
                locals.sort_by_key(|&l| std::cmp::Reverse(degree(l)));
                let hubs = &locals[..locals.len().min(64)];
                for &s in &locals {
                    for &d in hubs {
                        assert_eq!(seg.find(s, d), walk(s, d));
                        assert_eq!(seg.find(d, s), walk(d, s));
                    }
                }
            }
        }
        let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut rnd = move |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % n as u64) as usize
        };
        // windows of 64 bytes: many edges cross segments through proxies
        let mut g = Store::new(6);
        let mut ids: Vec<u64> = (0..40u64)
            .map(|i| g.add_node(i * 8, 8).unwrap().0)
            .collect();
        for step in 0..3000 {
            let (a, b) = (ids[rnd(ids.len())], ids[rnd(ids.len())]);
            match rnd(10) {
                0..=4 => {
                    edge(&mut g, a, b, "Ijk_Boring");
                }
                5 => {
                    edge(&mut g, a, a, "Ijk_Boring");
                }
                6..=8 => {
                    g.remove_edge(a, b).unwrap();
                }
                _ => {
                    g.remove_node(a).unwrap();
                    let addr = (rnd(40) * 8) as u64;
                    let n = g.add_node(addr, 8).unwrap().0;
                    ids.iter_mut().filter(|i| **i == a).for_each(|i| *i = n);
                }
            }
            if step % 100 == 0 {
                check(&g);
            }
        }
        check(&g);
        // fan-out hub and fan-in sink
        let mut g = Store::new(DEFAULT_WINDOW_SHIFT);
        let (hub, _) = g.add_node(0x10_0000, 4).unwrap();
        let (sink, _) = g.add_node(0x20_0000, 4).unwrap();
        let ts: Vec<u64> = (0..5000u64)
            .map(|i| g.add_node(0x1000 + i * 4, 4).unwrap().0)
            .collect();
        for &t in &ts {
            edge(&mut g, hub, t, "Ijk_Boring");
            edge(&mut g, t, sink, "Ijk_Boring");
        }
        for &t in ts.iter().step_by(3) {
            assert!(g.has_edge(hub, t).unwrap() && g.has_edge(t, sink).unwrap());
            assert!(!g.has_edge(t, hub).unwrap());
            assert!(g.remove_edge(hub, t).unwrap());
            assert!(!g.has_edge(hub, t).unwrap());
        }
        check(&g);
    }
}
