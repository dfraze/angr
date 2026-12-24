//! The temporary call graph is normally read only for return propagation.
//! Log links once, with a reverse chain per callee. Walking a chain must
//! yield the first occurrence of each caller in insertion order. All other
//! graph operations can materialize the ordinary bidirectional graph.

use super::{CallGraph, FxHashSet, OnceLock};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use std::num::NonZeroU32;
use std::ops::{Deref, DerefMut};

struct Row {
    addr: u64,
    last: Option<NonZeroU32>,
    // Reuse the spare word in the row to reject non-duplicate
    // callers without chasing a random link into the journal.
    last_caller: u32,
}
impl Row {
    // recording() reserves this index, even on a two-node insertion.
    const REMOVED: u32 = u32::MAX;

    fn removed(&self) -> bool {
        self.last_caller == Self::REMOVED
    }
}

struct Link {
    caller: u32,
    callee: u32,
    // The four scan kinds fit in the low two bits of the previous
    // link index. Zero in the index field ends this callee's list.
    previous_kind: u32,
}

impl Link {
    const KIND: u8 = 3;
    const LIMIT: usize = (u32::MAX >> 2) as usize;

    fn new(caller: u32, callee: u32, previous: Option<NonZeroU32>, kind: u8) -> Self {
        let index = previous.map_or(0, NonZeroU32::get);
        debug_assert!(kind <= Self::KIND && index as usize <= Self::LIMIT);
        Self {
            caller,
            callee,
            previous_kind: (index << 2) | u32::from(kind),
        }
    }

    fn previous(&self) -> Option<NonZeroU32> {
        NonZeroU32::new(self.previous_kind >> 2)
    }

    fn kind(&self) -> u8 {
        self.previous_kind as u8 & Self::KIND
    }
}

/// Slots are never reused, even if a removed address is added back.
/// A deleted endpoint invalidates all its incident edges immediately.
#[derive(Default)]
struct Journal {
    nodes: Vec<Row>,
    by_addr: FxHashMap<u64, u32>,
    links: Vec<Link>,
}

impl Journal {
    fn position(&mut self, addr: u64, hint: usize, extra: usize) -> u32 {
        let matches = |i| {
            self.nodes
                .get(i)
                .is_some_and(|row: &Row| !row.removed() && row.addr == addr)
        };
        // Graph-only nodes and tombstones can displace the rest of
        // the rows. Both stores normally append at the same rate after
        // that point. Try counting from the end, then from the start.
        let shifted = hint.saturating_add(extra);
        if matches(shifted) {
            return shifted as u32;
        }
        if extra != 0 && matches(hint) {
            return hint as u32;
        }
        *self.by_addr.entry(addr).or_insert_with(|| {
            let i = self.nodes.len();
            self.nodes.push(Row {
                addr,
                last: None,
                last_caller: 0,
            });
            i as u32
        })
    }

    /// Reverse journal order, possibly with duplicates. Return propagation
    /// can stop at its first match; the public order is restored in callers.
    fn incoming(&self, addr: u64) -> Option<impl Iterator<Item = &u64>> {
        let mut next = self.nodes[*self.by_addr.get(&addr)? as usize].last;
        Some(std::iter::from_fn(move || {
            loop {
                let link = &self.links[next?.get() as usize - 1];
                next = link.previous();
                let row = &self.nodes[link.caller as usize];
                if !row.removed() {
                    return Some(&row.addr);
                }
            }
        }))
    }

    fn callers(&self, addr: u64) -> Option<SmallVec<[&u64; 4]>> {
        let mut callers: SmallVec<[&u64; 4]> = self.incoming(addr)?.collect();
        callers.reverse();
        if callers.len() > 8 {
            let mut seen = FxHashSet::default();
            callers.retain(|&mut addr| seen.insert(*addr));
        } else {
            let mut keep = 0;
            for i in 0..callers.len() {
                if !callers[..keep].contains(&callers[i]) {
                    callers[keep] = callers[i];
                    keep += 1;
                }
            }
            callers.truncate(keep);
        }
        Some(callers)
    }

    fn replay(&self) -> CallGraph {
        let mut g = CallGraph::default();
        g.reserve(self.by_addr.len());
        for node in self.nodes.iter().filter(|n| !n.removed()) {
            g.add_node(node.addr);
        }
        for link in &self.links {
            let src = &self.nodes[link.caller as usize];
            let dst = &self.nodes[link.callee as usize];
            if !src.removed() && !dst.removed() {
                g.add_edge_at(
                    src.addr,
                    dst.addr,
                    link.kind(),
                    link.caller as usize,
                    link.callee as usize,
                );
            }
        }
        g
    }
}

#[derive(Default)]
pub struct ScanCalls {
    journal: Journal,
    graph: OnceLock<CallGraph>,
}

impl Deref for ScanCalls {
    type Target = CallGraph;
    fn deref(&self) -> &Self::Target {
        self.graph.get_or_init(|| self.journal.replay())
    }
}

impl DerefMut for ScanCalls {
    fn deref_mut(&mut self) -> &mut Self::Target {
        let log = std::mem::take(&mut self.journal);
        self.graph.get_or_init(|| log.replay());
        self.graph.get_mut().unwrap()
    }
}

impl ScanCalls {
    // Switch permanently on publication or if an append could exceed the
    // compact IDs. An edge can implicitly add both of its endpoints.
    fn recording(&self) -> bool {
        self.graph.get().is_none()
            && self.journal.nodes.len() < u32::MAX as usize - 1
            && self.journal.links.len() < Link::LIMIT
            // Very dense graphs or repeated duplicates are better served
            // by the exact incremental index than an unbounded link log.
            && self.journal.links.len() < self.journal.nodes.len().saturating_mul(64).max(16384)
    }

    pub(super) fn reserve(&mut self, count: usize) {
        if self.recording() {
            self.journal.nodes.reserve(count);
            self.journal.by_addr.reserve(count);
        } else {
            self.deref_mut().reserve(count);
        }
    }

    pub(super) fn add_node(&mut self, addr: u64) {
        if self.recording() {
            self.journal.position(addr, usize::MAX, 0);
        } else {
            self.deref_mut().add_node(addr);
        }
    }

    pub(super) fn remove_node(&mut self, addr: u64) -> bool {
        if !self.recording() {
            return self.deref_mut().remove_node(addr);
        }
        let log = &mut self.journal;
        let Some(row) = log.by_addr.remove(&addr) else {
            return false;
        };
        log.nodes[row as usize].last_caller = Row::REMOVED;
        if log.nodes.len() > log.by_addr.len().saturating_mul(2).max(1024) {
            // Don't retain an unbounded history of add/remove cycles.
            self.deref_mut();
        }
        true
    }

    /// Private callers don't ask whether a link was already present.
    /// add_edge returning a boolean goes through the complete graph.
    pub(super) fn link(
        &mut self,
        u: u64,
        v: u64,
        kind: u8,
        src: usize,
        dst: usize,
        functions: usize,
    ) {
        if kind > Link::KIND || !self.recording() {
            self.deref_mut().add_edge_at(u, v, kind, src, dst);
            return;
        }
        let log = &mut self.journal;
        let extra = log.nodes.len().saturating_sub(functions);
        let caller = log.position(u, src, extra);
        let callee = log.position(v, dst, extra);
        let to = &mut log.nodes[callee as usize];
        let previous = to.last;
        if to.last_caller == caller
            && let Some(i) = previous
            && log.links[i.get() as usize - 1].kind() == kind
        {
            return;
        }
        to.last_caller = caller;
        log.links.push(Link::new(caller, callee, previous, kind));
        to.last = NonZeroU32::new(log.links.len() as u32);
    }

    /// Only for an order-independent, idempotent predicate. The private
    /// journal needs neither a caller list nor a deduplication table.
    pub(crate) fn any_predecessor(&self, addr: u64, matches: impl Fn(&u64) -> bool) -> bool {
        if let Some(graph) = self.graph.get() {
            graph.nodes.get(&addr).is_some_and(|row| {
                let mut found = false;
                row.pred.for_each(|a, _| found = found || matches(&a));
                found
            })
        } else {
            self.journal
                .incoming(addr)
                .is_some_and(|mut ps| ps.any(matches))
        }
    }

    pub(crate) fn scan_predecessors(&self, addr: u64) -> Option<Vec<u64>> {
        match self.graph.get() {
            Some(graph) => graph.predecessors(addr).ok(),
            None => self
                .journal
                .callers(addr)
                .map(|items| items.into_iter().copied().collect()),
        }
    }

    pub(crate) fn for_each_predecessor(&self, addr: u64, mut f: impl FnMut(u64)) {
        if let Some(graph) = self.graph.get() {
            graph.for_each_predecessor(addr, f);
        } else if let Some(items) = self.journal.callers(addr) {
            for n in items {
                f(*n);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compare(scan: &ScanCalls, expected: &CallGraph) {
        assert_eq!(scan.nodes(), expected.nodes());
        assert_eq!(
            scan.in_edges(None).unwrap(),
            expected.in_edges(None).unwrap()
        );
        assert_eq!(
            scan.out_edges(None).unwrap(),
            expected.out_edges(None).unwrap()
        );
    }

    #[test]
    fn full_length_previous_and_each_scan_kind_round_trip() {
        assert_eq!(size_of::<Link>(), 12);
        for previous in [
            None,
            NonZeroU32::new(1),
            NonZeroU32::new(Link::LIMIT as u32),
        ] {
            for kind in 0..=Link::KIND {
                let link = Link::new(3, 11, previous, kind);
                assert_eq!((link.previous(), link.kind()), (previous, kind));
            }
        }
    }

    #[test]
    fn existence_probe_skips_deleted_callers_and_stops_at_a_match() {
        let mut scan = ScanCalls::default();
        for src in [8, 9, 8, 10] {
            scan.link(src, 3, 1, 0, 0, 0);
        }
        assert!(scan.remove_node(10));
        assert!(!scan.any_predecessor(3, |&v| v == 10));
        assert!(!scan.any_predecessor(4, |_| true));
        let count = std::cell::Cell::new(0);
        assert!(scan.any_predecessor(3, |_| {
            count.set(count.get() + 1);
            true
        }));
        assert_eq!(count.get(), 1);
        assert!(scan.graph.get().is_none());
        assert!(scan.contains(3));
        assert!(scan.graph.get().is_some());
        assert!(scan.any_predecessor(3, |&v| v == 9));
        assert!(!scan.any_predecessor(3, |&v| v == 10));
    }

    #[test]
    fn only_identical_consecutive_caller_kinds_are_elided() {
        let mut scan = ScanCalls::default();
        for caller in [4, 5, 6] {
            scan.add_node(caller);
        }
        for (caller, kind) in [(4, 0), (4, 0), (4, 1), (5, 1), (4, 1)] {
            scan.link(caller, 6, kind, usize::MAX, 2, 3);
        }
        assert_eq!(scan.journal.links.len(), 4);
        assert_eq!(scan.scan_predecessors(6).unwrap(), [4, 5]);
        assert!(scan.remove_node(4));
        scan.link(4, 6, 1, 0, 2, 3);
        assert_eq!(scan.scan_predecessors(6).unwrap(), [5, 4]);
    }

    #[test]
    fn positions_survive_independent_rows_and_removals() {
        let mut scan = ScanCalls::default();
        for n in [3, 5, 7, 11, 13] {
            scan.add_node(n);
        }
        // 5 is an extra graph-only node. The first row did not move.
        scan.link(11, 3, 1, 2, 0, 4);
        assert!(scan.remove_node(7));
        // Tombstones stay in the journal even after a function moves.
        scan.link(13, 3, 1, 1, 0, 3);
        scan.link(7, 3, 1, usize::MAX, 0, 3);
        assert_eq!(scan.scan_predecessors(3).unwrap(), [11, 13, 7]);
        assert_eq!(scan.journal.nodes.len(), 6);
    }

    #[test]
    fn predecessor_order_matches_live_graph_before_and_after_publication() {
        let mut scan = ScanCalls::default();
        let mut full = CallGraph::default();
        let addr = |i: u64| if i == 47 { u64::MAX } else { i * 32 };
        for pass in 0..8 {
            // Mismatched initial order and wrong positions must not
            // introduce duplicate rows. Include self edges and repeated types.
            for i in 0..48 {
                let u = addr((17 * i + pass) % 48);
                for v in [0, u, addr(i % 8), u64::MAX, 0] {
                    let kind = ((pass + i) % 4) as u8;
                    scan.link(u, v, kind, i as usize, pass as usize, 48);
                    full.add_edge(u, v, kind);
                }
            }
            for i in (pass..48).step_by(7) {
                let n = addr(i);
                assert_eq!(scan.remove_node(n), full.remove_node(n));
                assert!(scan.scan_predecessors(n).is_none());
                if i % 3 == 0 {
                    scan.add_node(n);
                    full.add_node(n);
                }
            }
            for i in 0..48 {
                assert_eq!(
                    scan.scan_predecessors(addr(i)),
                    full.predecessors(addr(i)).ok()
                );
            }
            assert!(scan.graph.get().is_none());
        }
        compare(&scan, &full);
        assert!(scan.graph.get().is_some());
        for n in [0, 1, u64::MAX] {
            assert_eq!(scan.remove_node(n), full.remove_node(n));
            scan.link(n, 0, 1, 0, 0, 0);
            full.add_edge(n, 0, 1);
            assert_eq!(scan.add_edge(n, 0, 1), full.add_edge(n, 0, 1));
        }
        compare(&scan, &full);
    }
}
