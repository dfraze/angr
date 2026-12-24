//! Read-only entry-block queries during function recovery. The caller holds the graph lock;
//! workers only see resident segments, so they never touch the pager or call into Python.

use super::{EdgeRec, IN, OUT, SResult, Slot, Store, split_id};
use super::{SegGraph, Vertex, node_id};
use rayon::prelude::*;
use smallvec::SmallVec;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

#[derive(Clone, Copy)]
pub(crate) struct Node<'a> {
    store: &'a Store,
    slot: u32,
    local: u32,
}

/// When the first block at an address is an ordinary block, callers
/// can build its snippet directly, without another graph lookup.
#[derive(Clone, Copy)]
pub(crate) struct WalkBlock {
    pub addr: u64,
    size: i32,
    pub first_thumb: Option<bool>,
}

impl WalkBlock {
    pub(crate) fn key(self) -> (u64, i64) {
        (self.addr, i64::from(self.size))
    }
}

/// Edge information consumed by the function builder in insertion order.
/// Keep optional attributes in the graph's compact representation until needed.
#[derive(Clone, Copy)]
pub(crate) struct WalkEdge<K> {
    pub dst: u64,
    pub block: WalkBlock,
    pub jk: K,
    pub rec: EdgeRec,
}
type Successors<K> = SmallVec<[WalkEdge<K>; 2]>;

/// Read resident topology directly. Any graph edit or eviction ends
/// this view before changing the underlying slots. The clock combines
/// ordered touches from the main traversal with ordinary Store reads.
pub(crate) struct WalkRows<K> {
    kinds: Vec<K>,
    missing: K,
    clock: Arc<WalkClock>,
}

/// One private adjacency reader, one graph. The graph and reader issue
/// ticks from the same sequence. The last tick for a slot is also the
/// validity check for that slot. Invalidation takes the final tick before
/// changing any data or choosing a victim. No Python object or graph lock
/// needs to be held across an edge handler.
pub(super) struct WalkClock {
    windows: RwLock<Vec<Window>>,
    now: AtomicU64,
    last: Vec<AtomicU64>,
}
impl WalkClock {
    pub(super) fn tick(&self) -> u64 {
        self.now.fetch_add(1, Ordering::Relaxed) + 1
    }
    fn touch(&self, slot: usize) -> bool {
        self.last[slot].fetch_max(self.tick(), Ordering::Release) != u64::MAX
    }
}
/// The worker takes one read guard per bounded task. It never enters
/// the Store or calls into Python while it holds the guard.
pub(crate) struct WalkView<'a, K> {
    rows: &'a WalkRows<K>,
    windows: std::sync::RwLockReadGuard<'a, Vec<Window>>,
}
impl<K: Copy> WalkView<'_, K> {
    /// Workers cannot consume the shared LRU clock speculatively.
    pub(crate) fn preview(&self, id: u64, edges: &mut Successors<K>) -> Option<WalkBlock> {
        self.rows.walk(id, &self.windows, false, edges)
    }

    /// The local target was validated by an earlier edge in this
    /// very same view. Its slot is live until we release the guard.
    pub(crate) fn preview_outgoing(&self, id: u64, edges: &mut Successors<K>) -> Option<()> {
        let (slot, local) = split_id(id);
        debug_assert!(self.windows[slot as usize].block(local).is_some());
        self.rows.outgoing(id, &self.windows, false, edges)
    }
}
impl<K: Copy> WalkRows<K> {
    /// Populate the builder's own scratch vector while the view is
    /// valid. Release the guard before the caller handles any edge.
    pub(crate) fn collect(&self, id: u64, edges: &mut Successors<K>) -> Option<WalkBlock> {
        let windows = self.clock.windows.read().ok()?;
        self.walk(id, &windows, true, edges)
    }

    #[cfg(test)]
    pub(crate) fn read(
        &self,
        id: u64,
        mut visit: impl FnMut(u64, WalkBlock, EdgeRec, K),
    ) -> Option<WalkBlock> {
        let mut edges = SmallVec::new();
        let block = self.collect(id, &mut edges)?;
        for e in edges {
            visit(e.dst, e.block, e.rec, e.jk);
        }
        Some(block)
    }

    pub(crate) fn view(&self) -> Option<WalkView<'_, K>> {
        let windows = self.clock.windows.read().ok()?;
        (!windows.is_empty()).then_some(WalkView {
            rows: self,
            windows,
        })
    }
    /// A start ID resolved against this view remains valid up to
    /// invalidation. Account for the page touch in traversal order,
    /// even when the block has already been visited.
    pub(crate) fn touch(&self, id: u64) -> bool {
        self.clock.touch(split_id(id).0 as usize)
    }

    pub(crate) fn accept(&self, blocks: &[(u64, u64)]) -> bool {
        // Between two ordered callbacks only this walk publishes
        // touches. Keep every logical tick but publish only the final
        // tick of a consecutive run in one segment.
        blocks
            .chunk_by(|a, b| split_id(a.0).0 == split_id(b.0).0)
            .all(|run| {
                let slot = split_id(run[0].0).0 as usize;
                let n = run.len() as u64;
                let tick = self.clock.now.fetch_add(n, Ordering::Relaxed) + n;
                self.clock.last[slot].fetch_max(tick, Ordering::Release) != u64::MAX
            })
    }
    fn walk(
        &self,
        id: u64,
        windows: &[Window],
        touch: bool,
        edges: &mut Successors<K>,
    ) -> Option<WalkBlock> {
        let (slot, local) = split_id(id);
        let window = windows.get(slot as usize)?;
        let source = window.block(local)?;
        if touch && !self.clock.touch(slot as usize) {
            return None;
        }
        self.outgoing(id, windows, touch, edges)?;
        Some(source)
    }

    #[inline]
    fn outgoing(
        &self,
        id: u64,
        windows: &[Window],
        touch: bool,
        edges: &mut Successors<K>,
    ) -> Option<()> {
        edges.clear();
        let (slot, local) = split_id(id);
        let window = windows.get(slot as usize)?;
        // The live list starts at the newest edge. Inspect the first
        // two links before looking up either target, so a walk with a
        // larger fanout can immediately return to the ordered traversal.
        let mut out = window.g.edges(local, OUT);
        let Some(last) = out.next() else {
            return Some(());
        };
        let before_last = out.next();
        if !touch && !out.is_empty() {
            return None;
        }
        let decode = |e: super::seg_graph::EdgeRef| {
            let (s, l) = window.g.foreign(e.dst).map_or((slot, e.dst), split_id);
            let block = windows.get(s as usize)?.block(l)?;
            let rec = window.g.record(e);
            let jk = rec
                .jumpkind_code()
                .map_or(self.missing, |c| self.kinds[c as usize]);
            Some(WalkEdge {
                dst: node_id(s, l),
                block,
                rec,
                jk,
            })
        };
        if out.is_empty() {
            // Emit the ordinary call/return pair or conditional
            // directly in forward order, with no list reversal.
            if let Some(first) = before_last {
                edges.push(decode(first)?);
            }
            edges.push(decode(last)?);
        } else {
            edges.push(decode(last)?);
            edges.push(decode(before_last?)?);
            for e in out {
                edges.push(decode(e)?);
            }
            edges.reverse();
        }
        Some(())
    }
}

/// Keep mutable topology local while scanning. When all pages are
/// resident we can temporarily share the *same* pages with traversal
/// workers. Ordinary writes do not need reference counting.
#[cfg_attr(
    target_pointer_width = "64",
    expect(
        clippy::large_enum_variant,
        reason = "One header per segment. Keep the common local graph inline for every node and edge access."
    )
)]
pub(super) enum Topology {
    Local(SegGraph<Vertex>),
    Reading(Arc<SegGraph<Vertex>>),
}

impl Clone for Topology {
    fn clone(&self) -> Self {
        // Store::copy creates an independent graph. A copy made by a
        // callback must not pin the original traversal's pages or
        // require a second allocation when the original view closes.
        Self::Local((**self).clone())
    }
}

impl Default for Topology {
    fn default() -> Self {
        Self::Local(SegGraph::default())
    }
}
impl std::ops::Deref for Topology {
    type Target = SegGraph<Vertex>;
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Local(g) => g,
            Self::Reading(g) => g,
        }
    }
}
impl std::ops::DerefMut for Topology {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.release();
        let Self::Local(g) = self else { unreachable!() };
        g
    }
}
impl Topology {
    fn share(&mut self) -> Arc<SegGraph<Vertex>> {
        if let Self::Local(g) = self {
            *self = Self::Reading(Arc::new(std::mem::take(g)));
        }
        let Self::Reading(g) = self else {
            unreachable!()
        };
        Arc::clone(g)
    }
    fn release(&mut self) {
        if matches!(self, Self::Reading(_)) {
            let Self::Reading(g) = std::mem::take(self) else {
                unreachable!()
            };
            *self = Self::Local(Arc::unwrap_or_clone(g));
        }
    }
}

struct Window {
    base: u64,
    g: Arc<SegGraph<Vertex>>,
    unique: bool,
    procedures: rustc_hash::FxHashSet<u32>,
}
impl Window {
    fn block(&self, local: u32) -> Option<WalkBlock> {
        let Vertex::Live {
            addr_lo,
            size,
            flags,
            ..
        } = *self.g.node(local)?
        else {
            return None;
        };
        let first =
            self.unique && flags & super::FLAG_SYSCALL == 0 && !self.procedures.contains(&local);
        Some(WalkBlock {
            addr: self.base | u64::from(addr_lo),
            size,
            first_thumb: first.then_some(flags & super::FLAG_THUMB != 0),
        })
    }
}

impl super::Segment {
    pub(super) fn sorted_keys(&self) -> Vec<(u32, i32)> {
        let n = self.g.node_count();
        let mut keys = Vec::with_capacity(n);
        // Dense directory groups and the bits of each occupied row
        // both follow address order. Read the size only once. The
        // full sort below handles sparse windows and size aliases.
        if !self.by_addr.direct.is_empty()
            && self.by_addr.sparse.is_empty()
            && self.by_addr.len() == n
            && size_of_val(&*self.by_addr.direct) <= n.saturating_mul(32)
        {
            for (lo, local) in self.by_addr.entries() {
                let Some(Vertex::Live { size, .. }) = self.g.node(local) else {
                    unreachable!("address head without a live node")
                };
                keys.push((lo, *size));
            }
        } else {
            for local in self.g.node_indices() {
                if let Some(Vertex::Live { addr_lo, size, .. }) = self.g.node(local) {
                    keys.push((*addr_lo, *size));
                }
            }
            keys.sort_unstable();
        }
        keys
    }
}

impl Store {
    /// The overlap walks only need address order. Resident segments
    /// already partition that order into non-overlapping windows, so
    /// sort their compact local keys independently, skipping proxies.
    pub(crate) fn sorted_node_keys(&mut self) -> SResult<Vec<(u64, i64)>> {
        if self.all_resident()
            && self.slots.len() > 1
            && let Some(pool) = crate::cfg::parallel::node_pool(self.n_live)
        {
            let mut slots: Vec<_> = (0..self.slots.len() as u32).collect();
            slots.sort_unstable_by_key(|&slot| self.base(slot));
            let parts: Vec<_> = pool.install(|| {
                slots
                    .into_par_iter()
                    .map(|slot| {
                        let seg = self.seg(slot);
                        let keys = seg.sorted_keys();
                        (self.base(slot), keys)
                    })
                    .collect()
            });
            let mut out = Vec::with_capacity(self.n_live);
            for (base, keys) in parts {
                out.extend(
                    keys.into_iter()
                        .map(|(lo, size)| (base | u64::from(lo), i64::from(size))),
                );
            }
            return Ok(out);
        }
        let mut keys = self.node_keys()?;
        if let Some(pool) = crate::cfg::parallel::node_pool(keys.len()) {
            pool.install(|| keys.par_sort_unstable());
        } else {
            keys.sort_unstable();
        }
        Ok(keys)
    }

    pub(crate) fn prepare_walk<K>(&mut self, kind: fn(Option<&str>) -> K) -> Option<WalkRows<K>> {
        self.finish_walk();
        crate::cfg::parallel::pool()?;
        if !self.all_resident() || self.slots.len() < 2 || self.resident_bytes > self.budget {
            return None;
        }
        let mut windows = Vec::with_capacity(self.slots.len());
        for i in 0..self.slots.len() {
            let base = self.base(i as u32);
            let Slot::Resident(seg) = &mut self.slots[i] else {
                unreachable!()
            };
            windows.push(Window {
                base,
                unique: seg.by_addr.len() == seg.g.node_count(),
                procedures: seg.spnames.keys().copied().collect(),
                g: seg.g.share(),
            });
        }
        let clock = Arc::new(WalkClock {
            windows: RwLock::new(windows),
            now: AtomicU64::new(self.tick),
            last: (0..self.slots.len()).map(|_| AtomicU64::new(0)).collect(),
        });
        self.active_walk = Some(Arc::clone(&clock));
        Some(WalkRows {
            kinds: self.jumpkinds.iter().map(|s| kind(Some(s))).collect(),
            missing: kind(None),
            clock,
        })
    }
    #[inline]
    pub(crate) fn finish_walk(&mut self) {
        if let Some(clock) = self.active_walk.take() {
            // The main thread releases its guard before calling the
            // visitor. Workers drain their current bounded groups before
            // we change any page, even if a walk remains.
            clock
                .windows
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
            for (stamp, slot) in clock.last.iter().zip(&mut self.slots) {
                let last = stamp.swap(u64::MAX, Ordering::Acquire);
                if let Slot::Resident(s) = slot {
                    s.g.release();
                    s.last_used = s.last_used.max(last);
                }
            }
            self.tick = clock.now.load(Ordering::Relaxed);
        }
    }

    /// Give the owner map a snapshot of hot block starts without touching
    /// the LRU. Later insertions (and addresses outside the hot region)
    /// are handled by the sparse owner map.
    pub(crate) fn start_masks(&self, code: &std::ops::Range<u64>) -> Option<Vec<u32>> {
        let width = code.end.saturating_sub(code.start);
        if !self.all_resident()
            || self.order.len() < 65536
            || width == 0
            || width > 64 * 1024 * 1024
            || width > self.order.len() as u64 * 24
        {
            return None;
        }
        let mut masks = vec![0; (width as usize).div_ceil(32)];
        for &id in &self.order {
            if id == super::NIL_ID {
                continue;
            }
            let (slot, local) = split_id(id);
            let (lo, ..) = self.seg(slot).live_fields(local);
            let off = (self.base(slot) | u64::from(lo)).wrapping_sub(code.start);
            if off < width {
                masks[off as usize >> 5] |= 1u32 << (off & 31);
            }
        }
        Some(masks)
    }

    /// Both start sets used by make_functions are sparse. Keep insertion
    /// order and only copy the names and sizes of the selected nodes. This
    /// also handles holes left by overlap removal without copying all IDs.
    pub(crate) fn select_entries(
        &self,
        keep: impl Fn(u64, bool) -> bool + Sync,
    ) -> Option<Vec<(u64, i64, Option<String>)>> {
        if !self.all_resident() {
            return None;
        }
        let read = |&id: &u64| {
            if id == super::NIL_ID {
                return None;
            }
            let (slot, local) = split_id(id);
            let seg = self.seg(slot);
            let (lo, size, _, call_dst) = seg.live_fields(local);
            let addr = self.base(slot) | u64::from(lo);
            keep(addr, call_dst).then(|| (addr, i64::from(size), seg.spnames.get(&local).cloned()))
        };
        Some(match crate::cfg::parallel::node_pool(self.order.len()) {
            Some(pool) => pool.install(|| {
                self.order
                    .par_iter()
                    .with_min_len(4096)
                    .filter_map(read)
                    .collect()
            }),
            None => self.order.iter().filter_map(read).collect(),
        })
    }

    /// Each worker emits only changed assignments and folds consecutive
    /// uses of the same x87 flag into one owner record. Ordered chunks
    /// retain the insertion order of both the updates and the first use
    /// of each function, including owners split across worker boundaries.
    pub(crate) fn update_owners<T: Send>(
        &mut self,
        owner_at: impl Fn(u64) -> Option<u64> + Sync,
        tracks_x87: bool,
        summarize: impl Fn(u64, bool) -> T + Sync,
        mut observe: impl FnMut(T),
    ) -> SResult<()> {
        if self.all_resident()
            && let Some(pool) = crate::cfg::parallel::node_pool(self.n_live)
        {
            // The graph's order vector can have holes after overlap removal.
            // Do not allocate a live-ID list or a result per CFG node.
            let groups: Vec<_> = pool.install(|| {
                self.order
                    .par_chunks(8192)
                    .map(|ids| {
                        let mut edits = Vec::new();
                        let mut facts = Vec::new();
                        let mut previous: Option<(u64, bool)> = None;
                        for &id in ids {
                            if id == super::NIL_ID {
                                continue;
                            }
                            let (slot, local) = split_id(id);
                            let seg = self.seg(slot);
                            let Some(&Vertex::Live {
                                addr_lo,
                                func,
                                flags,
                                ..
                            }) = seg.g.node(local)
                            else {
                                unreachable!("live slot in graph order")
                            };
                            let Some(owner) = owner_at(seg.base | u64::from(addr_lo)) else {
                                continue;
                            };
                            if seg.owner(local, func) != Some(owner) {
                                edits.push((id, owner));
                            }
                            if tracks_x87 {
                                let flag = super::uses_x87_stack_of(flags) != Some(false);
                                if let Some((addr, any)) = &mut previous {
                                    if *addr == owner {
                                        *any |= flag;
                                        continue;
                                    }
                                    facts.push(summarize(*addr, *any));
                                }
                                previous = Some((owner, flag));
                            }
                        }
                        if let Some((owner, flag)) = previous {
                            facts.push(summarize(owner, flag));
                        }
                        (edits, facts)
                    })
                    .collect()
            });
            for (edits, facts) in groups {
                for (id, owner) in edits {
                    self.set_node_func(id, Some(owner))?;
                    self.set_node_name(id, None)?;
                }
                for fact in facts {
                    observe(fact);
                }
            }
        } else {
            for id in self.nodes() {
                let (addr, _) = self.node_key(id)?;
                if let Some(owner) = owner_at(addr) {
                    if self.node_func(id)? != Some(owner) {
                        self.set_node_func(id, Some(owner))?;
                        self.set_node_name(id, None)?;
                    }
                    // Keep the pager touches of the ordinary traversal.
                    let flags = self.node_flags(id)?;
                    if tracks_x87 {
                        observe(summarize(
                            owner,
                            super::uses_x87_stack_of(flags) != Some(false),
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// The source key and its outgoing edges, newest first. Keep the source
    /// pinned only while reading the resident adjacency. A cross-segment
    /// load may evict it, so run the regular copying path in that case.
    pub(crate) fn walk_block(
        &mut self,
        id: u64,
        mut visit: impl FnMut(u64, WalkBlock, EdgeRec, Option<&str>),
    ) -> SResult<WalkBlock> {
        let (slot, local) = self.check_live_loaded(id)?;
        let key = Node {
            store: self,
            slot,
            local,
        }
        .walk_block();
        let seg = self.seg(slot);
        if !self.all_resident()
            && seg.g.edges(local, OUT).any(|e| {
                let (dst, _) = split_id(seg.id_of_local(slot, e.dst));
                dst != slot && !matches!(self.slots[dst as usize], Slot::Resident(_))
            })
        {
            for (dst, rec) in self.out_edges_rec(id)?.into_iter().rev() {
                let (addr, size) = self.node_key(dst)?;
                let target = WalkBlock {
                    addr,
                    // Live node records hold a signed 32-bit size.
                    size: size as i32,
                    first_thumb: None,
                };
                let jk = rec.jumpkind_code().and_then(|c| self.jumpkind_str(c));
                visit(dst, target, rec, jk);
            }
        } else {
            for e in seg.g.edges(local, OUT) {
                let dst = seg.id_of_local(slot, e.dst);
                let (slot, local) = split_id(dst);
                let target = Node {
                    store: self,
                    slot,
                    local,
                }
                .walk_block();
                let rec = seg.g.record(e);
                let jk = rec.jumpkind_code().and_then(|c| self.jumpkind_str(c));
                visit(dst, target, rec, jk);
            }
        }
        Ok(key)
    }

    /// Filter entries in input order. Keep unresolved keys (e.g., a Thumb alias) and paged
    /// graphs for the ordinary Python checks, which can perform the full lookup.
    pub(crate) fn filter_entries<T: Send>(
        &self,
        entries: Vec<T>,
        key: impl Fn(&T) -> (u64, Option<i64>) + Sync,
        keep: impl Fn(Node<'_>) -> bool + Sync,
    ) -> Vec<T> {
        if !self.all_resident() {
            return entries;
        }
        crate::cfg::parallel::retain(entries, |entry| {
            let (addr, size) = key(entry);
            self.entry_node(addr, size).is_none_or(&keep)
        })
    }

    /// One result per head in the original set order. A missing node or
    /// jumpkind requires the Python lookup, before any target is registered.
    pub(crate) fn thunk_targets(&self, keys: Vec<(u64, i64)>) -> Option<Vec<(u64, u64)>> {
        if !self.all_resident() {
            return None;
        }
        let resolve = |(addr, size)| self.entry_node(addr, Some(size))?.thunk_target();
        let targets: Option<Vec<_>> = match crate::cfg::parallel::node_pool(keys.len()) {
            Some(pool) => pool.install(|| keys.into_par_iter().map(resolve).collect()),
            None => keys.into_iter().map(resolve).collect(),
        };
        Some(targets?.into_iter().flatten().collect())
    }

    /// Resolve starts once for this specific reader. A callback may
    /// invalidate it or start another walk before this group runs.
    pub(crate) fn walk_start_ids<K>(
        &self,
        rows: &WalkRows<K>,
        keys: &[(u64, i64)],
    ) -> Option<Vec<Option<u64>>> {
        if !Arc::ptr_eq(self.active_walk.as_ref()?, &rows.clock) || !self.all_resident() {
            return None;
        }
        Some(
            keys.iter()
                .map(|&(a, size)| {
                    let n = self.entry_node(a, Some(size))?;
                    Some(super::node_id(n.slot, n.local))
                })
                .collect(),
        )
    }

    fn entry_node(&self, addr: u64, size: Option<i64>) -> Option<Node<'_>> {
        let (window, lo) = self.split_addr(addr);
        let slot = *self.windows.get(&window)?;
        let seg = self.seg(slot);
        let local = match size {
            Some(size) => seg.find_local(lo, size.try_into().ok()?)?,
            None => seg.by_addr.get(lo)?,
        };
        Some(Node {
            store: self,
            slot,
            local,
        })
    }
}

impl<'a> Node<'a> {
    pub(crate) fn key(self) -> (u64, i64) {
        let (lo, size, ..) = self.store.seg(self.slot).live_fields(self.local);
        (self.store.base(self.slot) | lo as u64, size as i64)
    }

    fn walk_block(self) -> WalkBlock {
        let seg = self.store.seg(self.slot);
        let (lo, size, ..) = seg.live_fields(self.local);
        let flags = seg.flags(self.local);
        // With no aliases every live block is the first at its address.
        // Otherwise defer to the regular address lookup.
        let first = seg.by_addr.len() == seg.g.node_count()
            && flags & super::FLAG_SYSCALL == 0
            && !seg.spnames.contains_key(&self.local);
        WalkBlock {
            addr: self.store.base(self.slot) | u64::from(lo),
            size,
            first_thumb: first.then_some(flags & super::FLAG_THUMB != 0),
        }
    }

    pub(crate) fn instruction_count(self) -> usize {
        self.store.seg(self.slot).ins(self.local).1.len()
    }

    /// CFGBase._is_likely_function_thunk asks for a single instruction
    /// with just one non-fakeret edge, going somewhere other than fallthrough.
    /// Return its (address, node id), or None for an undecidable head.
    pub(crate) fn thunk_target(self) -> Option<Option<(u64, u64)>> {
        if self.instruction_count() != 1 {
            return Some(None);
        }
        let (addr, size) = self.key();
        if size == -1 {
            return None;
        }
        let mut target = None;
        let mut count = 0;
        for (dst, jk) in self.successors() {
            if jk? != "Ijk_FakeRet" {
                count += 1;
                target = Some((dst.key().0, super::node_id(dst.slot, dst.local)));
            }
        }
        Some(target.filter(|(dst, _)| count == 1 && *dst as i128 != addr as i128 + size as i128))
    }

    /// Newest first. Only use for order-independent predicates.
    fn neighbors(self, dir: usize) -> impl Iterator<Item = (Self, Option<&'a str>)> {
        let store = self.store;
        let seg = store.seg(self.slot);
        seg.g.edges(self.local, dir).map(move |edge| {
            let other = if dir == OUT { edge.dst } else { edge.src };
            let (slot, local) = split_id(seg.id_of_local(self.slot, other));
            let jk = seg
                .g
                .record(edge)
                .jumpkind_code()
                .and_then(|jk| store.jumpkind_str(jk));
            (Node { store, slot, local }, jk)
        })
    }

    pub(crate) fn predecessors(self) -> impl Iterator<Item = (Self, Option<&'a str>)> {
        self.neighbors(IN)
    }

    pub(crate) fn successors(self) -> impl Iterator<Item = (Self, Option<&'a str>)> {
        self.neighbors(OUT)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owner_groups_preserve_order_unknown_flags_and_names() {
        let mut g = Store::new(16);
        let start = 0x1000_0000;
        let mut ids = Vec::new();
        // An owner crosses the 8192-node chunk boundary. A nonadjacent
        // observation also changes the flag of the first owner.
        for i in 0..65540 {
            let fields = crate::cfg::graph::NodeFields {
                func: Some(3),
                name: (i < 4).then(|| format!("n{i}")),
                uses_x87_stack: match i {
                    8192 => None,
                    32769 => Some(true),
                    _ => Some(false),
                },
                ..Default::default()
            };
            ids.push(g.add_node_rec(start + i, 1, &fields).unwrap().0);
        }
        g.remove_node(ids[4]).unwrap();
        let owner = |addr| match addr - start {
            0 | 32769 => Some(8),
            1 => Some(3),
            2 => None,
            4 => Some(7),
            8191 | 8192 => Some(6),
            _ => Some(4),
        };
        let mut flags = indexmap::IndexMap::<u64, bool>::new();
        g.update_owners(
            owner,
            true,
            |f, v| (f, v),
            |(f, v)| *flags.entry(f).or_default() |= v,
        )
        .unwrap();
        assert_eq!(
            flags.into_iter().collect::<Vec<_>>(),
            [(8, true), (3, false), (4, false), (6, true)]
        );
        assert_eq!(g.node_func(ids[0]).unwrap(), Some(8));
        assert_eq!(g.node_name(ids[0]).unwrap(), None);
        assert_eq!(g.node_name(ids[1]).unwrap().as_deref(), Some("n1"));
        assert_eq!(g.node_name(ids[2]).unwrap().as_deref(), Some("n2"));
        assert_eq!(g.node_name(ids[3]).unwrap(), None);
        g.update_owners(
            |_| Some(5),
            false,
            |_, _| panic!("unrequested observation"),
            |()| {},
        )
        .unwrap();
        assert_eq!(g.node_func(ids[8192]).unwrap(), Some(5));
    }

    #[test]
    fn resident_walk_shares_and_releases_pages_before_an_edit() {
        let mut graph = Store::new(6);
        let src = graph.add_node(0x1000, 2).unwrap().0;
        let mut targets = Vec::new();
        for (i, ins) in [0x1000, u64::MAX - 1, 0x1_0000_0004, 3]
            .into_iter()
            .enumerate()
        {
            let dst = graph.add_node(0x1200 + i as u64 * 64, 3).unwrap().0;
            graph
                .add_edge(
                    src,
                    dst,
                    7,
                    Some("Ijk_Boring"),
                    Some(ins),
                    Some(i64::from(i32::MIN + 1)),
                )
                .unwrap();
            targets.push((dst, ins));
        }
        let first = split_id(src).0;
        let ptr = graph.seg(first).g.node(split_id(src).1).unwrap() as *const _;
        let bytes = graph.resident_bytes;
        let Some(reader) = graph.prepare_walk(|_| ()) else {
            return;
        };
        assert!(
            reader
                .view()
                .unwrap()
                .preview(src, &mut SmallVec::new())
                .is_none()
        );
        {
            let view = reader.clock.windows.read().unwrap();
            assert_eq!(
                ptr,
                view[first as usize].g.node(split_id(src).1).unwrap() as *const _
            );
        }
        let mut seen = Vec::new();
        reader
            .read(src, |id, _, rec, _| {
                assert_eq!(rec.stmt_idx_opt(), Some(i64::from(i32::MIN + 1)));
                seen.push((id, rec.ins_addr_opt().unwrap()));
            })
            .unwrap();
        assert_eq!(targets, seen);
        let start = reader.clock.now.load(Ordering::Relaxed);
        let other = targets.iter().find(|t| split_id(t.0).0 != first).unwrap().0;
        assert!(reader.accept(&[(src, 0), (src, 0), (other, 0), (src, 0), (src, 0)]));
        assert_eq!(reader.clock.now.load(Ordering::Relaxed), start + 5);
        assert_eq!(
            reader.clock.last[first as usize].load(Ordering::Relaxed),
            start + 5
        );
        assert_eq!(
            reader.clock.last[split_id(other).0 as usize].load(Ordering::Relaxed),
            start + 3
        );
        assert_eq!(graph.resident_bytes, bytes);
        let mut copy = graph.copy().unwrap();
        assert!(matches!(&copy.seg(first).g, Topology::Local(_)));
        let other = copy.seg(first).g.node(split_id(src).1).unwrap() as *const _;
        assert_ne!(ptr, other);
        graph.remove_edge(src, targets[2].0).unwrap();
        assert_eq!(copy.successors(src).unwrap().len(), targets.len());
        assert!(reader.read(src, |_, _, _, _| panic!("stale")).is_none());
        assert!(reader.clock.windows.read().unwrap().is_empty());
        assert_eq!(
            ptr,
            graph.seg(first).g.node(split_id(src).1).unwrap() as *const _
        );
    }
}
