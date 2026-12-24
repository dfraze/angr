//! CFGFast lifting on the dedicated Rayon pool. All threads call one
//! libpyvex. The versioned thread API gives each thread a private decoder,
//! jump buffer, arena and result. Only owned summaries cross threads.
//!
//! A speculative lift is only a hint. It cannot create a CFG node, change
//! bounds, or enqueue a job. The main scan still checks every address. A miss,
//! changed bytes, or a tighter bound falls back to the ordinary lift.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::recovery_functions::RecoveryFunctions;
use crate::segmentlist::SegmentList;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;
use rustc_hash::FxHashMap;

use super::{
    ArchInfo, IJK_CALL, IJK_NODECODE, LiftOptions, LiftSummary, LifterCore, NextExpr,
    VEX_IRSB_MAX_SIZE, invoke, summarize, vex_ffi,
};

mod outlines;
mod projection;
mod storage;
use projection::{Probe, Projection};
pub(crate) use storage::Instructions;
use storage::{Storage, Tile};

const WINDOW: usize = VEX_IRSB_MAX_SIZE as usize;
const GUARD: usize = 32;
const TILE: usize = 16 * 1024;
const MIN_TEXT: usize = 1024 * 1024;
const MAX_TEXT: usize = 32 * 1024 * 1024;
// The previous allowance of one million full summaries, in bytes.
// Check at batch boundaries and give space back as the scanner consumes pages.
const MAX_PREDICTION_BYTES: usize = 1024 * 1024 * size_of::<LiftSummary>();
const MAX_READONLY_BYTES: usize = 128 * 1024 * 1024;
const MAX_FRONTIER: usize = 8192;
const MAX_GAPS: usize = 128 * 1024;
type GapResults = Arc<Mutex<FxHashMap<u64, (u32, Box<LiftSummary>)>>>;

type Boundary = (u32, smallvec::SmallVec<[u64; 6]>);

impl LiftSummary {
    /// A private destination for worker records. Keep the spill buffers
    /// of longer blocks across scanner iterations.
    pub(crate) fn scratch() -> Self {
        Self {
            addr: 0,
            size: 0,
            jumpkind: IJK_NODECODE,
            next: NextExpr::Other,
            is_noop_block: false,
            only_imarks: false,
            uses_x87_stack: false,
            projected: false,
            instructions: 0,
            instruction_addresses: Default::default(),
            exits: Default::default(),
            default_exit_target: None,
            data_refs: Default::default(),
            const_vals: Vec::new(),
            mips_gp: None,
        }
    }
}

struct Worker {
    lift: vex_ffi::VexLiftFn,
}

// A thread can serve different projects in successive tasks. Bind its private
// VEX table only for this batch, including on a partial registration or panic.
struct ClearRegions(vex_ffi::DeregisterAllReadonlyRegionsFn);

impl Drop for ClearRegions {
    fn drop(&mut self) {
        // SAFETY: the worker remains borrowed, and Work still owns every image.
        unsafe { (self.0)() };
    }
}

thread_local! {
    // Refuse nested work while the current task borrows this thread's IR.
    static LOCAL: RefCell<Option<Worker>> = const { RefCell::new(None) };
}

fn with_instance<T>(f: impl FnOnce(&mut Worker) -> T) -> Option<T> {
    LOCAL.with(|cell| {
        let mut slot = cell.try_borrow_mut().ok()?;
        if slot.is_none() {
            let init = vex_ffi::thread_init_fn()?;
            // SAFETY: the v1 API explicitly supports per-thread initialization.
            if unsafe { init() } == 0 {
                return None;
            }
            *slot = Some(Worker {
                lift: vex_ffi::vex_lift_fn()?,
            });
        }
        Some(f(slot.as_mut()?))
    })
}

fn with_worker<T>(work: &Work, f: impl FnOnce(&mut Worker) -> T) -> Option<T> {
    // These closures run only on the dedicated CFG pool. Scanner-side probes
    // call with_instance directly to keep their existing registrations intact.
    with_instance(|worker| {
        let _active = work.workers.enter();
        let register = vex_ffi::register_readonly_region_fn()?;
        let _guard = ClearRegions(vex_ffi::deregister_all_readonly_regions_fn()?);
        for (base, bytes) in &work.readonly {
            // SAFETY: Work owns the immutable bytes until the guard clears this
            // thread's registrations, including partial failures and unwind.
            if unsafe { register(*base, bytes.len() as u64, bytes.as_ptr()) } == 0 {
                return None;
            }
        }
        let _windows = vex_ffi::data_ref_window_fns()
            .and_then(|fns| super::DataRefWindows::register_with(&work.data_ref_windows, fns));
        Some(f(worker))
    })?
}

impl Worker {
    /// Measure an instruction or condition with the options and constant
    /// ranges of a normal lift on the calling thread.
    fn probe(&mut self, work: &Work, addr: u64, code: &[u8]) -> Option<Probe> {
        let mut image = [0u8; WINDOW + GUARD];
        image.get_mut(..code.len())?.copy_from_slice(code);
        // SAFETY: the thread exclusively owns the arena. The scratch
        // image has the full lookahead and lives until all IR has been read.
        unsafe {
            let ptr = invoke(
                self.lift,
                work.guest,
                work.archinfo,
                image.as_ptr(),
                addr,
                VEX_IRSB_MAX_SIZE,
                0,
                &LiftOptions::cfgfast_main(true),
            );
            let result = ptr.cast::<super::VEXLiftResult>().as_ref()?;
            let summary = summarize(result, addr, false).ok()?;
            if summary.size as usize != code.len() {
                return None;
            }
            let irsb = result.irsb.as_ref()?;
            let second = (1..irsb.stmts_used)
                .find(|&i| (**irsb.stmts.add(i as usize)).tag == vex_ffi::IST_IMARK);
            Some(Probe { summary, second })
        }
    }

    fn lift(
        &mut self,
        work: &Work,
        region: &Region,
        offset: usize,
        size: u32,
        options: &LiftOptions,
    ) -> Option<LiftSummary> {
        let start = region.first + offset;
        let addr = region.base + offset as u64;
        let bytes = region.image.get(start..start + WINDOW + GUARD)?;
        // SAFETY: only this thread uses this arena. The input is
        // immutable, has a full backer prefix and look-ahead, and we copy all
        // fields out of libVEX before making the next call.
        unsafe {
            let r = invoke(
                self.lift,
                work.guest,
                work.archinfo,
                bytes.as_ptr(),
                addr,
                size,
                start as u32,
                options,
            );
            if r.is_null() {
                return None;
            }
            summarize(r.cast(), addr, options.cross_insn_opt)
                .ok()
                // summarize already rejects partial decodes. A decoded UD2
                // terminates a main-scan block just like the synchronous lift.
                .filter(|s| {
                    s.jumpkind != IJK_NODECODE
                        || (options.strict_block_end
                            && bytes
                                .get(..s.size as usize)
                                .is_some_and(|b| b.ends_with(&[0x0f, 0x0b])))
                })
        }
    }
}

// A full-window prediction can also prove a boundary for a later factory
// lift. Keep that fact after the scanner consumes the summary. Never
// set it for bounded gap lifts, provisional skips or synchronous retries.
// A result has a positive length, two boundary flags and a one-based
// index within a tile. An index of zero records only a scheduling hint.
const LENGTH: u32 = (1 << 9) - 1;
const FACTORY_END: u32 = 1 << 9;
const SINGLE_CALL_OR_RET: u32 = 1 << 10;
const INDEX_SHIFT: u32 = 11;
const TAG_SHIFT: u32 = 26;
const VALUE_MASK: u32 = (1 << TAG_SHIFT) - 1;
const _: () = assert!(VEX_IRSB_MAX_SIZE <= LENGTH);
const _: () = assert!(TILE < (1 << (TAG_SHIFT - INDEX_SHIFT)));

// Most instruction streams have much less than one block per four
// bytes. Store a word per four bytes and probe a bounded consecutive
// range. The high six bits store the low six bits of the byte offset.
// Equal tags on distinct addresses are at least 64 bytes apart, so
// their probe ranges never intersect, even across a tile boundary.
struct PredictionIndex {
    len: usize,
    words: Box<[AtomicU32]>,
}

impl PredictionIndex {
    const GROUP: usize = 4;
    const PROBES: usize = (1 << (32 - TAG_SHIFT)) / Self::GROUP;

    fn new(len: usize) -> Self {
        let n = len.div_ceil(Self::GROUP) + Self::PROBES - 1;
        Self {
            len,
            words: (0..n).map(|_| AtomicU32::new(0)).collect(),
        }
    }

    fn len(&self) -> usize {
        self.len
    }

    fn probe(&self, off: usize) -> &[AtomicU32] {
        debug_assert!(off < self.len);
        let first = off / Self::GROUP;
        &self.words[first..first + Self::PROBES]
    }

    #[inline]
    fn get(&self, off: usize) -> u32 {
        let tag = (off as u32) << TAG_SHIFT;
        for slot in self.probe(off) {
            let word = slot.load(Ordering::Relaxed);
            if word == 0 {
                break;
            }
            if word & !VALUE_MASK == tag {
                return word & VALUE_MASK;
            }
        }
        0
    }

    // Slots are never deleted. Two producers racing to publish the same
    // offset must claim the same first empty word. The tile mutex still
    // protects the summary itself. A saturated probe leaves the address
    // to the ordinary lifter, exactly like an unavailable worker.
    fn publish(&self, off: usize, key: u32) -> bool {
        debug_assert_ne!(key & LENGTH, 0);
        debug_assert_eq!(key & !VALUE_MASK, 0);
        let tag = (off as u32) << TAG_SHIFT;
        for slot in self.probe(off) {
            let mut word = slot.load(Ordering::Relaxed);
            if word == 0 {
                match slot.compare_exchange(0, tag | key, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => return true,
                    Err(winner) => word = winner,
                }
            }
            if word & !VALUE_MASK == tag {
                return false;
            }
        }
        false
    }
}

fn factory_end(s: &LiftSummary, bytes: &[u8]) -> bool {
    if !matches!(
        s.jumpkind,
        super::IJK_BORING | super::IJK_CALL | super::IJK_RET
    ) || s.instructions as usize != s.instruction_addresses.len()
        || s.instruction_addresses.first() != Some(&s.addr)
    {
        return false;
    }
    let Some(decoded) = bytes.get(..s.size as usize) else {
        return false;
    };
    // The AMD64 strict-block switch only terminates LOOP*, J[ER]CXZ
    // early. All forms place their opcode just before the 8-bit offset.
    // Allow side exits only on the last instruction.
    let last = *s.instruction_addresses.last().unwrap();
    factory_terminator(decoded) && s.exits.iter().all(|e| e.ins_addr == last)
}

fn factory_terminator(decoded: &[u8]) -> bool {
    !matches!(decoded, [.., 0xe0..=0xe3, _])
}

/// Outlines are immutable once published and do not use the payload
/// pages. Count the two exclusive kinds locally to each tile so a hit
/// need not serialize with a reader or writer of an unrelated payload.
#[derive(Default)]
struct Results {
    payloads: Mutex<Tile>,
    outlined: AtomicUsize,
    reused: AtomicUsize,
}

struct Region {
    image: Vec<u8>,
    backer_index: usize,
    first: usize,
    base: u64,
    slots: PredictionIndex,
    results: Vec<Results>,
}

impl Region {
    fn new(core: &LifterCore, base: u64, end: u64, budget: usize) -> Option<Self> {
        let index = core
            .backers
            .partition_point(|b| b.start <= base)
            .checked_sub(1)?;
        let backer = &core.backers[index];
        // Never reuse a backer offset for a lift that starts in a later
        // mapping, even if the overlapping mappings have identical bytes.
        let end = core
            .backers
            .get(index + 1)
            .map_or(end, |b| b.start.min(end));
        let first = usize::try_from(base.checked_sub(backer.start)?).ok()?;
        let len = usize::try_from(end.checked_sub(base)?)
            .ok()?
            .min(backer.len.checked_sub(first.checked_add(WINDOW + GUARD)?)?)
            .min(budget.checked_sub(first)?);
        if len < TILE {
            return None;
        }
        let image = backer.bytes(0, first + len + WINDOW + GUARD)?.to_owned();
        Some(Self {
            image,
            backer_index: index,
            first,
            base,
            slots: PredictionIndex::new(len),
            results: (0..len.div_ceil(TILE))
                .map(|_| Results::default())
                .collect(),
        })
    }

    /// Only the exact live byte limit may terminate a run of one-byte
    /// NOPs. A prefix followed by another instruction is a normal block.
    fn nop_run(&self, off: usize, limit: i64) -> bool {
        if !(1..=32).contains(&limit) {
            return false;
        }
        let start = self.first + off;
        self.image[start..start + limit as usize]
            .iter()
            .all(|&b| b == 0x90)
    }

    fn decoded_boundary(&self, live: &LifterCore, off: usize) -> Option<(u32, bool)> {
        if off >= self.slots.len() {
            return None;
        }
        let key = self.slots.get(off);
        if key & FACTORY_END == 0 {
            return None;
        }
        self.verified(live, off)?;
        Some((key & LENGTH, key & SINGLE_CALL_OR_RET != 0))
    }

    /// Only the consumer reads live memory. The worker's image also
    /// contains the guard at the end of every allowed lift window.
    #[inline]
    fn compare<const N: usize>(&self, live: &LifterCore, off: usize) -> Option<&[u8]> {
        let start = self.first + off;
        let bytes = &self.image[start..start + N];
        (live.backers[self.backer_index].bytes(start, N)? == bytes).then_some(bytes)
    }

    fn verified(&self, live: &LifterCore, off: usize) -> Option<&[u8]> {
        self.compare::<{ WINDOW + GUARD }>(live, off)
    }

    /// A projected block ends on a decoded transfer. The projection
    /// consumes only those instructions, including the displacement.
    /// Compare a fixed-width prefix covering the entire block plus
    /// look-ahead. Full VEX results always check the entire window.
    #[inline]
    fn projected_bytes(&self, live: &LifterCore, off: usize, size: u32) -> Option<&[u8]> {
        if size <= 32 {
            self.compare::<{ 32 + GUARD }>(live, off)
        } else {
            self.verified(live, off)
        }
    }
}

struct Frontier {
    branches: VecDeque<u64>,
    // The live scan tries these starts in ascending order between waves
    // of direct successors. Keep them out of the bounded branch queue.
    prologues: std::vec::IntoIter<u64>,
}

impl Frontier {
    /// Exchange the previous wave's discoveries for a batch of work.
    /// Older global hints take precedence. Keep an uncontended small
    /// wave on the same worker without routing it through the deque.
    /// Returns true only for batches of speculative prologue matches.
    fn exchange(&mut self, todo: &mut Vec<u64>, next: &mut Vec<u64>) -> bool {
        const BATCH: usize = 48;
        debug_assert!(todo.is_empty());
        if self.branches.is_empty() && next.len() <= BATCH {
            std::mem::swap(todo, next);
        } else {
            let space = MAX_FRONTIER - self.branches.len();
            self.branches.extend(next.drain(..).take(space));
            todo.extend(self.branches.drain(..self.branches.len().min(BATCH)));
        }
        if todo.is_empty() {
            todo.extend(self.prologues.by_ref().take(4));
            return true;
        }
        false
    }
}

// Follow conditional control flow, without enqueueing retries or
// exceptions that point back into the same instruction. This affects
// only optional worker requests, never the exits in the stored summary.
fn branches(s: &LiftSummary) -> impl Iterator<Item = u64> + '_ {
    s.conditional_successors(false, false)
        .filter(|e| matches!(e.jumpkind, super::IJK_BORING | IJK_CALL) || e.dst != e.ins_addr)
        .map(|e| e.dst)
}

// A stack adjustment often matches a second prologue pattern inside the
// same block. Check the last cache line or two of recorded boundaries
// before spending a lift on the suffix. This is only a scheduling hint:
// never mark the start consumed or suppress a direct successor.
fn inside_prediction(slots: &PredictionIndex, offset: usize) -> bool {
    // All starts in the lookback window probe a single contiguous
    // interval. Scan it once, instead of repeating overlapping probes
    // for each byte. No published word can have crossed an empty slot.
    const GROUP: usize = PredictionIndex::GROUP;
    const PROBES: usize = PredictionIndex::PROBES;
    const MASK: usize = GROUP * PROBES - 1;
    let Some(prev) = offset.checked_sub(1) else {
        return false;
    };
    let first = offset.saturating_sub(32) / GROUP;
    let last = prev / GROUP;
    for (i, slot) in slots.words[first..last + PROBES].iter().enumerate() {
        let word = slot.load(Ordering::Relaxed);
        let pos = first + i;
        if word == 0 {
            if pos >= last {
                break;
            }
            continue;
        }
        // A word in this slot must originate in the preceding PROBES
        // groups (including this one). Its tag selects one byte there.
        let upper = (pos + 1) * GROUP - 1;
        let tag = (word >> TAG_SHIFT) as usize;
        let start = upper - (upper.wrapping_sub(tag) & MASK);
        let distance = offset.wrapping_sub(start);
        if (1..=32).contains(&distance) && distance < (word & LENGTH) as usize {
            return true;
        }
    }
    false
}

/// Count workers that initialized thread-local VEX state and registered their
/// read-only regions. A failed registration must not count as parallel work.
#[derive(Default)]
struct WorkerCount {
    active: AtomicUsize,
    peak: AtomicUsize,
}

struct Active<'a>(&'a WorkerCount);

impl WorkerCount {
    fn enter(&self) -> Active<'_> {
        let active = self.active.fetch_add(1, Ordering::Relaxed) + 1;
        self.peak.fetch_max(active, Ordering::Relaxed);
        Active(self)
    }
}

impl Drop for Active<'_> {
    fn drop(&mut self) {
        self.0.active.fetch_sub(1, Ordering::Relaxed);
    }
}

struct Work {
    workers: WorkerCount,
    producers: WorkerCount,
    storage: Storage,
    outlines: outlines::Outlines,
    guest: u32,
    archinfo: ArchInfo,
    regions: Vec<Region>,
    // Exactly the sections registered for constant folding by this analysis,
    // including the delay-load IAT, which can be marked writable in the PE.
    readonly: Vec<(u64, Vec<u8>)>,
    data_ref_windows: Vec<(u64, u64)>,
    project: bool,
    next_tile: AtomicUsize,
    /// Prioritize the part of the image that the ordered scan is likely
    /// to reach first. This bounded queue can drop hints at any time.
    frontier: Mutex<Frontier>,
    finished_tiles: AtomicBool,
    stop: AtomicBool,
}

impl Work {
    fn locate(&self, addr: u64) -> Option<(&Region, usize)> {
        self.regions.iter().find_map(|r| {
            let off = usize::try_from(addr.checked_sub(r.base)?).ok()?;
            (off < r.slots.len()).then_some((r, off))
        })
    }

    fn tile(&self) -> Option<(&Region, usize)> {
        let mut tile = self.next_tile.fetch_add(1, Ordering::Relaxed);
        for region in &self.regions {
            if tile < region.results.len() {
                return Some((region, tile * TILE));
            }
            tile -= region.results.len();
        }
        None
    }

    fn predict(
        &self,
        worker: &mut Worker,
        projection: &mut Projection,
        r: &Region,
        off: usize,
        extra: Option<&mut Vec<u64>>,
        follow: bool,
    ) -> usize {
        let size = r.slots.get(off) & LENGTH;
        if size != 0 {
            return size as usize;
        }
        let bytes = &r.image[r.first + off..];
        let addr = r.base + off as u64;
        if let Some(hit) = projection.patterns.get(&self.outlines, addr, bytes) {
            if r.slots.publish(off, hit.key) {
                r.results[off / TILE].reused.fetch_add(1, Ordering::Relaxed);
                if let Some(extra) = extra {
                    hit.enqueue(extra, follow);
                }
            }
            return hit.size;
        }
        let projected = if self.project {
            projection.lift(addr, &bytes[..WINDOW], &self.readonly, &mut |ip, code| {
                worker.probe(self, ip, code)
            })
        } else {
            None
        };
        let Some(s) = projected.or_else(|| {
            worker.lift(
                self,
                r,
                off,
                VEX_IRSB_MAX_SIZE,
                &LiftOptions::cfgfast_main(!self.readonly.is_empty()),
            )
        }) else {
            r.slots.publish(off, 1);
            return 1;
        };
        let size = s.size as usize;
        if Tile::accepts(&s) {
            let results = &r.results[off / TILE];
            let outline = self.outlines.insert(&s, bytes);
            if let Some(index) = outline
                && projection.position_independent
                && (1..u32::MAX as u64).contains(&(addr >> 32))
            {
                projection
                    .patterns
                    .remember(&self.outlines, index, size, bytes);
            }
            let mut flags = size as u32;
            if factory_end(&s, bytes) {
                flags |= FACTORY_END;
                if s.instructions == 1 && matches!(s.jumpkind, IJK_CALL | super::IJK_RET) {
                    flags |= SINGLE_CALL_OR_RET;
                }
            }
            let publish = |index: usize| {
                r.slots
                    .publish(off, ((index as u32 + 1) << INDEX_SHIFT) | flags)
            };
            if let Some(index) = outline {
                if !publish(index) {
                    return size;
                }
                results.outlined.fetch_add(1, Ordering::Relaxed);
            } else {
                // Publish the index and install the payload under the
                // same lock. Readers never wait for this operation.
                let Ok(mut tile) = results.payloads.lock() else {
                    return size;
                };
                if !publish(tile.len) {
                    return size;
                }
                tile.push(&s, &self.storage);
            }
            if let Some(extra) = extra {
                extra.extend(branches(&s));
                if let NextExpr::Const(t) = s.next
                    && (follow || t != s.addr.wrapping_add(s.size as u64))
                {
                    extra.push(t);
                }
                if follow && s.jumpkind == IJK_CALL {
                    extra.push(s.addr.wrapping_add(s.size as u64));
                }
            }
        }
        size
    }

    // Pull small batches to let several workers explore the same wave of
    // branches. Do not hold the queue lock during a lift or a tile write.
    fn follow(
        &self,
        worker: &mut Worker,
        projection: &mut Projection,
        todo: &mut Vec<u64>,
        next: &mut Vec<u64>,
    ) -> bool {
        // Workers should only switch to a linear tile when the queue is
        // actually empty. The scan itself still uses nonblocking hints.
        let Ok(mut q) = self.frontier.lock() else {
            return false;
        };
        let hints = q.exchange(todo, next);
        drop(q);
        if todo.is_empty() {
            return false;
        }
        for addr in todo.drain(..) {
            if let Some((r, off)) = self.locate(addr) {
                if hints && inside_prediction(&r.slots, off) {
                    continue;
                }
                self.predict(worker, projection, r, off, Some(next), true);
            }
        }
        true
    }

    fn run(&self, worker: &mut Worker) {
        let _active = self.producers.enter();
        let mut projection = Projection::default();
        let mut extra = Vec::new();
        let mut todo = Vec::new();
        let mut next = Vec::new();
        while !self.stop.load(Ordering::Relaxed)
            && self.storage.bytes.load(Ordering::Relaxed) < MAX_PREDICTION_BYTES
        {
            if self.follow(worker, &mut projection, &mut todo, &mut next) {
                continue;
            }
            let Some((r, mut off)) = self.tile() else {
                self.finished_tiles.store(true, Ordering::Relaxed);
                return;
            };
            let limit = (off + TILE).min(r.slots.len());
            let mut blocks = 0usize;
            while off < limit && !self.stop.load(Ordering::Relaxed) {
                let i = r.first + off;
                let byte = r.image[i];
                // Linear discovery need not predict a trap for each
                // byte of short INT3 alignment padding. Explicit targets
                // are still followed, even inside the run.
                if byte == 0xcc {
                    off += 1;
                    continue;
                }
                if matches!(byte, 0 | 0x90) && r.image[i..i + 8] == [byte; 8] {
                    off += 8;
                    while off < limit && r.image[r.first + off] == byte {
                        off += 1;
                    }
                    continue;
                }
                off += self.predict(worker, &mut projection, r, off, Some(&mut extra), false);
                // Even a tile full of previously visited blocks must
                // poll for new work, but only once per batch.
                blocks += 1;
                if blocks.is_multiple_of(16) {
                    self.follow(worker, &mut projection, &mut todo, &mut next);
                }
            }
            // A branch to the middle of a previously lifted block needs its
            // own lift. The live scan decides whether to use either result.
            for addr in extra.drain(..) {
                if self.stop.load(Ordering::Relaxed) {
                    return;
                }
                if let Some((region, off)) = self.locate(addr) {
                    self.predict(worker, &mut projection, region, off, None, false);
                }
            }
        }
    }
}

/// Predictions are produced concurrently but consumed by one scanner.
/// Keep the counters with that exclusive borrow, outside the shared work.
#[derive(Default)]
pub(crate) struct Consumption {
    pub hits: usize,
    pub outlined: usize,
    pub projected: usize,
    pub padding: usize,
    pub on_demand: usize,
    pub gap_hits: usize,
}

pub(crate) struct Prefetch {
    // The live PyBuffers stay on the calling thread. Workers receive
    // only Work, which contains copies of the bytes. Recheck the full
    // look-ahead against the live view before consuming any prediction.
    live: Arc<LifterCore>,
    work: Arc<Work>,
    // On images where the ordered scan catches up to the Rayon
    // frontier, use the same measured layouts on the scanning thread.
    // Never share mutable decoder or libVEX state with the pool.
    local: Mutex<Option<Projection>>,
    gaps: Option<GapResults>,
    pub gap_requests: usize,
}

impl Drop for Prefetch {
    fn drop(&mut self) {
        self.work.stop.store(true, Ordering::Relaxed);
    }
}

impl Prefetch {
    pub(crate) fn peak_workers(&self) -> usize {
        self.work.workers.peak.load(Ordering::Relaxed)
    }

    pub(crate) fn peak_producers(&self) -> usize {
        self.work.producers.peak.load(Ordering::Relaxed)
    }

    pub(crate) fn peak_prediction_bytes(&self) -> usize {
        self.work.storage.peak.load(Ordering::Relaxed)
    }

    pub(crate) fn repeated(&self) -> usize {
        self.work
            .regions
            .iter()
            .flat_map(|r| &r.results)
            .map(|tile| tile.reused.load(Ordering::Relaxed))
            .sum()
    }

    pub(crate) fn predictions(&self) -> usize {
        // Tile indices never shrink, even when a page is reclaimed. Sum
        // them here instead of contending on one atomic for every lift.
        self.work
            .regions
            .iter()
            .flat_map(|r| &r.results)
            .map(|tile| {
                let payloads = tile.payloads.lock().unwrap_or_else(|e| e.into_inner());
                payloads.len
                    + tile.outlined.load(Ordering::Relaxed)
                    + tile.reused.load(Ordering::Relaxed)
            })
            .sum()
    }

    #[expect(clippy::too_many_arguments)]
    pub fn start(
        py: Python<'_>,
        core: &Arc<LifterCore>,
        regions: &[(u64, u64)],
        data_ref_windows: &[(u64, u64)],
        readonly: Option<Bound<'_, PyAny>>,
        high_image: bool,
        seeds: impl Iterator<Item = u64>,
        prologues: impl FnOnce() -> Vec<u64>,
    ) -> Option<Self> {
        // Check the capability before copying any images or spawning work.
        vex_ffi::init_symbols(py);
        vex_ffi::thread_init_fn()?;
        let pool = crate::cfg::parallel::pool()?;
        let mut candidates = regions.to_vec();
        candidates.sort_unstable_by_key(|&(a, b)| std::cmp::Reverse(b.saturating_sub(a)));
        let mut regions = Vec::new();
        let mut budget = MAX_TEXT;
        for (base, end) in candidates.into_iter().take(8) {
            if let Some(region) = Region::new(core, base, end, budget) {
                if regions.is_empty() && region.slots.len() < MIN_TEXT {
                    return None;
                }
                budget -= region.slots.len() + region.first;
                regions.push(region);
            }
        }
        if regions.is_empty() {
            return None;
        }
        // Detached work can outlive the scanner. Do not share borrowed
        // PyBuffers or consult the scanner thread's VEX tables.
        let mut sections = Vec::new();
        if let Some(readonly) = readonly {
            let mut remaining = MAX_READONLY_BYTES;
            for entry in readonly.try_iter().ok()? {
                let (base, bytes) = entry.ok()?.extract::<(u64, Bound<'_, PyBytes>)>().ok()?;
                let bytes = bytes.as_bytes();
                remaining = remaining.checked_sub(bytes.len())?;
                base.checked_add(bytes.len() as u64)?;
                sections.push((base, bytes.to_owned()));
            }
            if sections.is_empty() {
                return None;
            }
        }
        let outlines = outlines::Outlines::new(high_image && !sections.is_empty());
        let storage = Storage::default();
        storage.resize(0, outlines.bytes());
        let work = Arc::new(Work {
            workers: WorkerCount::default(),
            producers: WorkerCount::default(),
            storage,
            outlines,
            guest: core.guest,
            archinfo: core.archinfo,
            regions,
            project: high_image && !sections.is_empty(),
            readonly: sections,
            data_ref_windows: data_ref_windows.to_vec(),
            next_tile: AtomicUsize::new(0),
            frontier: Mutex::new(Frontier {
                branches: seeds.take(MAX_FRONTIER).collect(),
                prologues: prologues().into_iter(),
            }),
            finished_tiles: AtomicBool::new(false),
            stop: AtomicBool::new(false),
        });
        // Keep the long-lived workers from competing with the scanner
        // and Rayon index updates. On a pool with two or three threads,
        // keep the previous split. Bound speculative work on larger hosts.
        let n = pool.current_num_threads();
        let producers = (n - 1 - usize::from(n >= 4)).min(6);
        for _ in 0..producers {
            let work = Arc::clone(&work);
            pool.spawn(move || {
                // Rayon aborts on unhandled panics in detached work. Predictions
                // are optional, so a failed worker can simply stop producing them.
                let _ = std::panic::catch_unwind(|| with_worker(&work, |w| work.run(w)));
            });
        }
        Some(Self {
            live: Arc::clone(core),
            work,
            local: Mutex::new(Some(Projection::default())),
            gaps: None,
            gap_requests: 0,
        })
    }

    /// The linear sweep often enters padding or data in the middle of an
    /// earlier prediction. Submit the missing starts and any tighter limits
    /// now that the ordered scan knows most of the function boundaries.
    pub(crate) fn prepare_gaps(
        &mut self,
        segments: &SegmentList,
        functions: &RecoveryFunctions,
        prologues: impl FnOnce() -> rustc_hash::FxHashSet<u64>,
    ) {
        if self.gaps.is_some() {
            return;
        }
        let gaps = self.gaps.insert(Default::default());
        let Some(pool) = crate::cfg::parallel::pool() else {
            return;
        };
        let used = prologues();
        let mut requests = Vec::new();
        'regions: for r in &self.work.regions {
            for start in segments.dense_gaps(r.base, r.base + r.slots.len() as u64) {
                let mut addr = start;
                for _ in 0..3 {
                    let off = (addr - r.base) as usize;
                    if off >= r.slots.len() {
                        break;
                    }
                    // The x86 sweep recognizes an INT3 run or two
                    // zeros as alignment before asking for a lift.
                    // This only suppresses speculation. The scanner
                    // still classifies the live bytes at each gap.
                    if addr == start {
                        let at = r.first + off;
                        if r.image[at] == 0xcc || r.image[at..at + 2] == [0, 0] {
                            break;
                        }
                    }
                    let key = r.slots.get(off);
                    if key != 0 && key >> INDEX_SHIFT == 0 {
                        break;
                    }
                    // Match the main scan's extra allowance at a prologue
                    // hint. A preceding call can leave more than one block in
                    // a gap, so also consider the next predicted boundary.
                    let Some(head) = functions.next_head(addr, WINDOW as u64) else {
                        if key == 0 {
                            requests.push((addr, VEX_IRSB_MAX_SIZE));
                        }
                        break;
                    };
                    let limit = ((head - addr) as u32 + if used.contains(&head) { 15 } else { 0 })
                        .min(VEX_IRSB_MAX_SIZE);
                    let predicted = key & LENGTH;
                    if predicted > limit || key == 0 {
                        // The scanner can handle an exact padding run
                        // directly. Recheck the bound when it gets there.
                        if !self.work.project || !r.nop_run(off, i64::from(limit)) {
                            requests.push((addr, limit));
                        }
                        break;
                    }
                    addr = addr.saturating_add(u64::from(predicted));
                    if addr >= head || segments.is_occupied(addr) {
                        break;
                    }
                }
                if requests.len() == MAX_GAPS {
                    break 'regions;
                }
            }
        }
        self.gap_requests = requests.len();
        if requests.len() < 256 {
            return;
        }
        gaps.lock().unwrap().reserve(requests.len());
        for batch in requests.chunks(128) {
            let work = self.work.clone();
            let results = gaps.clone();
            let items = batch.to_vec();
            pool.spawn_fifo(move || {
                if work.stop.load(Ordering::Relaxed) {
                    return;
                }
                let _ = std::panic::catch_unwind(|| {
                    with_worker(&work, |w| {
                        let mut blocks = Vec::with_capacity(items.len());
                        for (addr, limit) in items {
                            if let Some((r, off)) = work.locate(addr)
                                && let Some(s) = w.lift(
                                    &work,
                                    r,
                                    off,
                                    limit,
                                    &LiftOptions::cfgfast_main(!work.readonly.is_empty()),
                                )
                            {
                                blocks.push((addr, (limit, Box::new(s))));
                            }
                        }
                        if let Ok(mut cache) = results.lock() {
                            cache.extend(blocks);
                        }
                    })
                });
            });
        }
    }

    pub fn record(&self, s: &LiftSummary) {
        if self.work.finished_tiles.load(Ordering::Relaxed) {
            return;
        }
        let addr = s.addr;
        let size = s.size;
        if let Some((r, off)) = self.work.locate(addr) {
            if (1..=VEX_IRSB_MAX_SIZE).contains(&size) {
                r.slots.publish(off, size);
            }
            if let Ok(mut q) = self.work.frontier.try_lock()
                && q.branches.len() < MAX_FRONTIER - 4
            {
                q.branches.extend(branches(s).take(2));
                if let NextExpr::Const(t) = s.next {
                    q.branches.push_back(t);
                }
                if s.jumpkind == IJK_CALL {
                    q.branches.push_back(s.addr.wrapping_add(s.size as u64));
                }
            }
        }
    }

    /// Relift independent post-analysis queries with their own bounds and
    /// options. Workers see only owned, verified loader bytes. Each missing
    /// result is retried by the original serial path in discovery order.
    pub fn map_blocks<T: Send>(
        &self,
        _py: Python<'_>,
        requests: &[(u64, u32)],
        opts: &LiftOptions,
        map: impl Fn(&LiftSummary) -> Option<T> + Sync,
    ) -> Option<Vec<Option<T>>> {
        let pool = crate::cfg::parallel::pool()?;
        let work = &self.work;
        let inputs: Vec<_> = requests
            .iter()
            .map(|&(addr, size)| {
                if size == 0 || size > VEX_IRSB_MAX_SIZE {
                    return None;
                }
                let (r, off) = work.locate(addr)?;
                r.verified(&self.live, off)?;
                Some((r, off, size))
            })
            .collect();
        let mut out: Vec<_> = (0..inputs.len()).map(|_| None).collect();
        // Split small alignment batches across the available workers.
        // Keep the larger grain for full passes over the CFG.
        let chunk = inputs
            .len()
            .div_ceil(pool.current_num_threads())
            .clamp(8, 256);
        pool.install(|| {
            out.par_chunks_mut(chunk)
                .zip(inputs.par_chunks(chunk))
                .for_each(|(results, window)| {
                    with_worker(work, |w| {
                        for (dst, src) in results.iter_mut().zip(window) {
                            if let Some((r, off, size)) = src
                                && let Some(s) = w.lift(work, r, *off, *size, opts)
                            {
                                *dst = map(&s);
                            }
                        }
                    });
                });
        });
        Some(out)
    }

    /// Size and whether this is a single call or return. These facts are
    /// independent of IR optimization. Check the entire live window again.
    pub(crate) fn decoded_boundary(&self, addr: u64) -> Option<(u32, bool)> {
        let (r, off) = self.work.locate(addr)?;
        r.decoded_boundary(&self.live, off)
    }

    /// A block starting one byte further must use the same backing
    /// buffer as the original instruction, even near overlapping mappings.
    pub(crate) fn decoded_after_byte(&self, addr: u64) -> bool {
        self.work.locate(addr).is_some_and(|(r, off)| {
            r.decoded_boundary(&self.live, off + 1)
                .is_some_and(|(n, _)| n > 0 && n < VEX_IRSB_MAX_SIZE)
        })
    }

    /// Look at the AMD64 instruction boundary without consuming the
    /// summary the scanner will use for this address.
    pub(crate) fn factory_boundary(&self, _py: Python<'_>, addr: u64) -> Option<Boundary> {
        let (r, off) = self.work.locate(addr)?;
        let key = r.slots.get(off);
        let index = (key >> INDEX_SHIFT).checked_sub(1)? as usize;
        let bytes = r.verified(&self.live, off)?;
        let s = if index >= TILE {
            let mut s = LiftSummary::scratch();
            self.work.outlines.read(
                index,
                addr,
                &bytes[..(key & LENGTH) as usize],
                &mut s,
                None,
            )?;
            s
        } else {
            r.results[off / TILE]
                .payloads
                .try_lock()
                .ok()?
                .get(index, addr)?
        };
        factory_end(&s, bytes).then_some((s.size, s.instruction_addresses))
    }

    pub(crate) fn candidate(&self, addr: u64) -> Option<Candidate<'_>> {
        let (region, offset) = self.work.locate(addr)?;
        let key = region.slots.get(offset);
        Some(Candidate {
            prefetch: self,
            region,
            offset,
            key,
        })
    }

    pub fn take(&self, addr: u64, distance: i64, counts: &mut Consumption) -> Option<LiftSummary> {
        let mut out = LiftSummary::scratch();
        self.candidate(addr)?
            .take_into(distance, &mut out, None, counts)?;
        Some(out)
    }
}

/// A single slot read for the scanner's boundary check and lift. A
/// prediction can only shorten the search for a nearer function or data
/// region. Consumption still checks the tile and the live byte window.
pub(crate) struct Candidate<'a> {
    prefetch: &'a Prefetch,
    region: &'a Region,
    offset: usize,
    key: u32,
}

fn search_limit(key: u32, distance: u64) -> u64 {
    if key >> INDEX_SHIFT != 0 && key & LENGTH != 0 {
        distance.min(u64::from(key & LENGTH))
    } else {
        distance
    }
}

impl Candidate<'_> {
    pub(crate) fn limit(&self, distance: u64) -> u64 {
        search_limit(self.key, distance)
    }
    /// Fill the scanner's instruction-size buffer in the same pass as
    /// the lift summary. Packed results need materialization before
    /// using the address list or returning the summary to other callers.
    pub(crate) fn take_into(
        self,
        distance: i64,
        s: &mut LiftSummary,
        mut lengths: Option<&mut Vec<u8>>,
        counts: &mut Consumption,
    ) -> Option<Instructions> {
        if let Some(sink) = &mut lengths {
            sink.clear();
        }
        let Self {
            prefetch,
            region: r,
            offset: off,
            key,
        } = self;
        let addr = r.base + off as u64;
        // Never wait for a worker (even if the process forked while a tile
        // was locked). A busy or unavailable tile is just a cache miss.
        let mut instructions = Instructions::Full;
        let from_gap = if let Some(index) = (key >> INDEX_SHIFT).checked_sub(1)
            && i64::from(key & LENGTH) <= distance
        {
            if (index as usize) >= TILE {
                let bytes = r.projected_bytes(&prefetch.live, off, key & LENGTH)?;
                let layout = prefetch.work.outlines.read(
                    index as usize,
                    addr,
                    &bytes[..(key & LENGTH) as usize],
                    s,
                    lengths,
                )?;
                counts.hits += 1;
                counts.projected += 1;
                counts.outlined += 1;
                return Some(layout);
            }
            instructions = r.results[off / TILE].payloads.try_lock().ok()?.take_into(
                index as usize,
                addr,
                &prefetch.work.storage,
                s,
                lengths,
            )?;
            false
        } else if prefetch.work.project && r.nop_run(off, distance) {
            r.verified(&prefetch.live, off)?;
            let end = addr.checked_add(distance as u64)?;
            // The strict scan disables cross-instruction optimization.
            // VEX emits one IMark per 90 byte, then a constant fallthrough.
            counts.padding += 1;
            // Keep all four scratch vectors, even across short gaps.
            s.addr = addr;
            s.size = distance as u32;
            s.jumpkind = super::IJK_BORING;
            s.next = NextExpr::Const(end);
            s.is_noop_block = true;
            s.only_imarks = false;
            s.uses_x87_stack = false;
            s.instructions = distance as u32;
            s.instruction_addresses.clear();
            if let Some(sink) = lengths {
                sink.resize(distance as usize, 1);
                *sink.last_mut()? = 0;
                instructions = Instructions::Packed { last: end - 1 };
            } else {
                s.instruction_addresses.extend(addr..end);
            }
            s.exits.clear();
            s.default_exit_target = Some(end);
            s.data_refs.clear();
            s.const_vals.clear();
            s.mips_gp = None;
            s.projected = true;
            return Some(instructions);
        } else if let Some((limit, summary)) = prefetch
            .gaps
            .as_ref()
            .and_then(|g| g.try_lock().ok()?.remove(&addr))
        {
            if i64::from(limit) < distance {
                return None;
            }
            *s = *summary;
            true
        } else if key == 0 && prefetch.work.project && lengths.is_some() {
            // Only accept complete projected blocks inside the live
            // limit. Probe new forms on the scanner thread using its existing
            // regions and windows. No other IR is borrowed at this point.
            let bytes = r.verified(&prefetch.live, off)?;
            let mut local = prefetch.local.try_lock().ok()?;
            let mut failed = false;
            let result = local.as_mut()?.lift(
                addr,
                &bytes[..WINDOW],
                &prefetch.work.readonly,
                &mut |ip, code| {
                    let probe = with_instance(|w| w.probe(&prefetch.work, ip, code));
                    if probe.is_none() {
                        failed = true;
                    }
                    probe.flatten()
                },
            );
            if failed {
                *local = None;
            }
            let summary = result?;
            if i64::from(summary.size) > distance {
                return None;
            }
            counts.on_demand += 1;
            prefetch.record(&summary);
            *s = summary;
            return Some(instructions);
        } else {
            return None;
        };
        if distance < s.size as i64 {
            return None;
        }
        if s.projected {
            r.projected_bytes(&prefetch.live, off, s.size)?;
        } else {
            r.verified(&prefetch.live, off)?;
        }
        if from_gap {
            counts.gap_hits += 1;
        }
        if s.projected {
            counts.projected += 1;
        }
        counts.hits += 1;
        Some(instructions)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vexlift::Backer;
    use pyo3::buffer::PyBuffer;
    use pyo3::types::PyByteArray;

    #[test]
    fn frontier_prioritizes_branches_and_caps_the_queue() {
        let mut queue = Frontier {
            branches: VecDeque::from([1, 2]),
            prologues: vec![8, 9].into_iter(),
        };
        let mut todo = Vec::new();
        let mut next = vec![3, 4];
        assert!(!queue.exchange(&mut todo, &mut next));
        assert_eq!(todo, [1, 2, 3, 4]);
        assert!(next.is_empty());
        todo.clear();
        next.extend([5, 6]);
        queue.exchange(&mut todo, &mut next);
        assert_eq!(todo, [5, 6]);
        assert!(next.is_empty());
        todo.clear();
        assert!(queue.exchange(&mut todo, &mut next));
        assert_eq!(todo, [8, 9]);
        todo.clear();
        queue.branches.extend(0..MAX_FRONTIER as u64);
        next.extend([10000, 10001]);
        queue.exchange(&mut todo, &mut next);
        assert_eq!(todo.len() + queue.branches.len(), MAX_FRONTIER);
        assert!(next.is_empty());
    }

    #[test]
    fn colliding_predictions_are_distinct_and_a_full_probe_is_a_miss() {
        let slots = PredictionIndex::new(2 * TILE + 1);
        let mut expected = vec![0; slots.len()];
        let mut misses = 0;
        // Include a dense run, two tiles, equal tags with disjoint
        // probe ranges and a final partial word.
        for off in (TILE - 64..TILE + 64).chain([0, 64, 2 * TILE]) {
            let key = (TILE as u32) << INDEX_SHIFT
                | FACTORY_END
                | SINGLE_CALL_OR_RET
                | (off % WINDOW + 1) as u32;
            if slots.publish(off, key) {
                expected[off] = key;
            } else {
                misses += 1;
            }
        }
        assert!(misses > 0);
        assert_ne!(expected[2 * TILE], 0);
        for (off, key) in expected.into_iter().enumerate() {
            assert_eq!(slots.get(off), key);
            if key != 0 {
                assert!(!slots.publish(off, 1));
                assert_eq!(slots.get(off), key);
            }
        }
    }

    #[test]
    fn competing_producers_publish_one_prediction_per_address() {
        let slots = PredictionIndex::new(TILE);
        let wins = std::thread::scope(|s| {
            let slots = &slots;
            let jobs: Vec<_> = (1..=4u32)
                .map(|i| {
                    s.spawn(move || {
                        (0..TILE)
                            .step_by(8)
                            .flat_map(|a| [a, a + 1])
                            .filter(|&a| slots.publish(a, i))
                            .count()
                    })
                })
                .collect();
            jobs.into_iter().map(|h| h.join().unwrap()).sum::<usize>()
        });
        assert_eq!(wins, TILE / 4);
        for off in 0..TILE {
            let value = slots.get(off);
            if off % 8 < 2 {
                assert!((1..=4).contains(&value));
            } else {
                assert_eq!(value, 0);
            }
        }
    }

    #[test]
    fn worker_windows_are_scoped_even_on_partial_failure() {
        use crate::vexlift::DataRefWindows;
        use std::cell::Cell;
        thread_local! {
            static ACTIVE: Cell<usize> = const { Cell::new(0) };
        }
        unsafe extern "C" fn add(start: u64, end: u64) -> u8 {
            if start < end {
                ACTIVE.set(ACTIVE.get() + 1);
                1
            } else {
                0
            }
        }
        unsafe extern "C" fn clear() {
            ACTIVE.set(0);
        }

        assert!(DataRefWindows::register_with(&[(1, 5), (8, 7)], (add, clear)).is_none());
        assert_eq!(ACTIVE.get(), 0);
        {
            let _windows = DataRefWindows::register_with(&[(1, 5), (7, 8)], (add, clear)).unwrap();
            assert_eq!(ACTIVE.get(), 2);
        }
        assert_eq!(ACTIVE.get(), 0);
    }

    #[test]
    fn nested_hint_window_matches_individual_probes() {
        for shift in 0..64 {
            let slots = PredictionIndex::new(323);
            // Force overlapping probes, failed insertions, tag and
            // group boundaries, holes and a partial last group.
            for off in (shift..shift + 98)
                .rev()
                .chain((0..323).step_by(13))
                .chain([319, 321, 322])
            {
                slots.publish(off, FACTORY_END | (off % 45 + 1) as u32);
            }
            for off in 0..=slots.len() {
                let expected = (off.saturating_sub(32)..off)
                    .any(|start| (slots.get(start) & LENGTH) as usize > off - start);
                assert_eq!(
                    inside_prediction(&slots, off),
                    expected,
                    "shift={shift}, off={off}"
                );
            }
        }
    }

    #[test]
    fn a_nested_hint_does_not_claim_the_suffix_or_the_boundary() {
        let slots = PredictionIndex::new(64);
        assert!(slots.publish(0, (1 << INDEX_SHIFT) | FACTORY_END | 10));
        assert!(slots.publish(2, 1));
        assert!(!inside_prediction(&slots, 0));
        assert!(inside_prediction(&slots, 1));
        assert!(inside_prediction(&slots, 9));
        assert!(!inside_prediction(&slots, 10));
        assert_eq!(slots.get(9), 0);
        assert!(slots.publish(8, 40));
        assert!(inside_prediction(&slots, 40));
        assert!(!inside_prediction(&slots, 41)); // bounded lookback
    }

    #[test]
    fn only_indexed_predictions_can_narrow_the_boundary_query() {
        for size in [1, 15, 64, 400] {
            for flags in [0, FACTORY_END, FACTORY_END | SINGLE_CALL_OR_RET] {
                let bare = flags | size;
                assert_eq!(search_limit(bare, 400), 400);
                assert_eq!(search_limit(bare | 1 << INDEX_SHIFT, 400), u64::from(size));
                assert_eq!(
                    search_limit(bare | 1 << INDEX_SHIFT, 8),
                    u64::from(size).min(8)
                );
            }
        }
    }

    pub(super) fn example() -> LiftSummary {
        use crate::vexlift::{Exit, IJK_BORING};
        LiftSummary {
            addr: 0x4000,
            size: 3,
            jumpkind: IJK_BORING,
            next: NextExpr::Const(0x4003),
            is_noop_block: false,
            only_imarks: false,
            uses_x87_stack: false,
            instructions: 2,
            instruction_addresses: smallvec::smallvec![0x4000, 0x4001],
            exits: smallvec::smallvec![Exit {
                stmt_idx: 0,
                ins_addr: 0x4001,
                dst: 0x4010,
                jumpkind: IJK_BORING,
            }],
            default_exit_target: Some(0x4003),
            data_refs: Default::default(),
            const_vals: Vec::new(),
            mips_gp: None,
            projected: false,
        }
    }

    #[test]
    fn speculative_branches_do_not_claim_retry_or_fault_targets() {
        use crate::vexlift::{Exit, IJK_BORING};
        let mut block = example();
        let retry = Exit {
            stmt_idx: 1,
            ins_addr: 0x4000,
            dst: 0x4000,
            jumpkind: IJK_BORING,
        };
        block.exits.push(retry.clone());
        block.exits.push(Exit {
            jumpkind: IJK_NODECODE,
            ..retry
        });
        assert_eq!(branches(&block).collect::<Vec<_>>(), [0x4010]);
        assert_eq!(block.exits.len(), 3);
        block.exits[1].ins_addr = 0x4001;
        block.exits[1].dst = 0x4001;
        assert_eq!(branches(&block).collect::<Vec<_>>(), [0x4010, 0x4001]);
    }

    #[test]
    fn factory_boundary_rejects_early_exits_and_strict_terminators() {
        let mut s = example();

        let jnz = [0x90, 0x75, 0x0d];
        assert!(factory_end(&s, &jnz));
        for opcode in 0xe0..=0xe3 {
            assert!(!factory_end(&s, &[0x90, opcode, 0x0d]));
        }
        assert!(!factory_end(&s, &jnz[..2]));
        s.exits[0].ins_addr = s.addr;
        assert!(!factory_end(&s, &jnz));
        s.exits.clear();
        s.jumpkind = IJK_NODECODE;
        assert!(!factory_end(&s, &jnz));
    }

    #[test]
    fn bounded_nops_require_the_entire_window() {
        let mut r = Region {
            image: vec![0x90; WINDOW + GUARD + 10],
            backer_index: 0,
            first: 3,
            base: 0x1000,
            slots: PredictionIndex::new(0),
            results: Vec::new(),
        };
        assert!(!r.nop_run(2, 0));
        assert!(!r.nop_run(2, -1));
        assert!(!r.nop_run(2, 33));
        assert!(r.nop_run(2, 32));
        r.image[11] = 0xc3;
        assert!(r.nop_run(2, 6));
        assert!(!r.nop_run(2, 7));
        assert!(!r.nop_run(2, 8));
    }

    #[test]
    fn region_uses_the_original_offset_and_checks_the_live_guard() {
        Python::initialize();
        Python::attach(|py| {
            let base = 0xffff_ffff_8100_0000;
            let bytes = PyByteArray::new(py, &vec![0x90; 3 * TILE]);
            let backer = |start| Backer {
                start,
                len: 3 * TILE,
                buf: Some(PyBuffer::get(&bytes).unwrap()),
            };
            let core = LifterCore {
                guest: 0,
                archinfo: ArchInfo::default(),
                is_arm: false,
                backers: vec![backer(base - 64), backer(base + TILE as u64)],
            };
            let region = Region::new(&core, base, base + 2 * TILE as u64, MAX_TEXT).unwrap();
            assert_eq!(region.slots.len(), TILE);
            let off = TILE - 1;
            assert!(region.decoded_boundary(&core, off + 1).is_none());
            assert!(region.decoded_boundary(&core, off).is_none());
            assert!(region.slots.publish(off, FACTORY_END | 3));
            assert_eq!(region.decoded_boundary(&core, off), Some((3, false)));
            assert!(region.verified(&core, off).is_some());
            bytes.set_item(64 + off + WINDOW + GUARD - 1, 0xcc).unwrap();
            assert!(region.decoded_boundary(&core, off).is_none());
            assert!(region.verified(&core, off).is_none());
            assert!(region.verified(&core, off - 1).is_some());
            // An unrelated later write must not reject the shorter
            // projection, but a changed final displacement or guard must.
            assert!(region.projected_bytes(&core, off, 32).is_some());
            assert!(region.projected_bytes(&core, off, 33).is_none());
            for i in [0, 31, 32 + GUARD - 1] {
                bytes.set_item(64 + off + i, 0xcc).unwrap();
                assert!(region.projected_bytes(&core, off, 32).is_none());
                bytes.set_item(64 + off + i, 0x90).unwrap();
            }
        });
    }
}
