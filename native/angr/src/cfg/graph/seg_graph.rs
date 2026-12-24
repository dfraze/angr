//! The graph of one segment: nodes and edges in index-stable slots with intrusive adjacency lists.
//!
//! It allocates indices and orders its lists the way `petgraph::stable_graph::StableGraph` does, so node ids,
//! list orders and edge indices are the ones the segments had with petgraph. A new edge goes to the head of the
//! out-list of its source and of the in-list of its target. Freed slots are reused last in, first out.
//!
//! Reverse links are unnecessary when appending edges or detaching a list head.
//! Only index a long incoming list when deleting an edge deep inside it. The
//! indexed suffix stays valid when new edges are prepended.
//!
//! Control transfers in one window tend to have the same few jump kinds, statement indices and
//! instruction address prefixes. Keep those combinations once per window.

use indexmap::IndexSet;
use rustc_hash::{FxBuildHasher, FxHashMap};

use super::{EdgeRec, NIL, NIL_ID};

pub(super) const OUT: usize = 0;
pub(super) const IN: usize = 1;

// High bits index the immutable part of the edge record. The last index
// is reserved for uncompressed records if a segment fills its dictionary.
// The split is independent of the window shift and of the source window,
// so mirrored edges, absent values and arbitrary addresses round trip.
const OFFSET_BITS: u32 = 22;
const OFFSET_MASK: u32 = (1 << OFFSET_BITS) - 1;
const FULL: u32 = u32::MAX >> OFFSET_BITS;

/// A proxy only needs the remote ID and two adjacency heads. Its
/// private local index counts down from NIL - 1 while live block
/// indices count up from zero. Neither can move while in use.
#[derive(Clone, Copy)]
struct Proxy {
    foreign: u64,
    next: [u32; 2],
}

#[inline]
fn proxy_index(id: u32) -> usize {
    (NIL - 1).wrapping_sub(id) as usize
}

#[inline]
fn proxy_id(index: usize) -> u32 {
    (NIL - 1) - index as u32
}

#[derive(Clone, Copy)]
struct EdgeSlot {
    /// The next edge in the out-list of the source and in the in-list of the target. A vacant slot keeps the next
    /// vacant slot in `next[OUT]`.
    next: [u32; 2],
    /// Source and target. Both are NIL in a vacant slot.
    node: [u32; 2],
    attr: u32,
}

/// An edge as the list iterators yield it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct EdgeRef {
    pub id: u32,
    pub src: u32,
    pub dst: u32,
    // Resolve the record from the same slot read as the endpoints.
    attr: u32,
}

#[derive(Clone)]
pub(super) struct SegGraph<N> {
    nodes: Slots<Option<N>>,
    free_nodes: Vec<u32>,
    node_count: usize,
    detached: bool,
    adjacency: Adjacency,
}

// Keep the two link heads together, independent of the larger vertex.
// An edge update now needs only these compact rows and the edge pages.
#[derive(Clone)]
pub(super) struct Adjacency {
    heads: Slots<[u32; 2]>,
    proxies: Slots<Proxy>,
    free_proxy: u32,
    edges: Slots<EdgeSlot>,
    // For each destination, either empty or a complete suffix of
    // incoming edge IDs, excluding the head. Values point to the
    // preceding edge in that list. No entry survives slot reuse.
    // A zero word means absent (the complement of NIL). Allocate
    // this side table on a deep deletion or a full scan page.
    prev_in: Vec<u32>,
    free_edge: u32,
    // Without reuse every link points to an older, lower slot. This
    // remains true across deletion and order-preserving compaction.
    reused: bool,
    edge_count: usize,
    attributes: IndexSet<EdgeRec, FxBuildHasher>,
    // Most branch kinds and statement numbers repeat inside a window.
    // Index a candidate by those fields, and always check the full key.
    recent_attr: [u16; 32],
    wide: FxHashMap<u32, EdgeRec>,
}

impl<N> std::ops::Deref for SegGraph<N> {
    type Target = Adjacency;
    fn deref(&self) -> &Self::Target {
        &self.adjacency
    }
}
impl<N> std::ops::DerefMut for SegGraph<N> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.adjacency
    }
}

// Slots in a large window never have to move when we add a node or
// an edge. Each index splits into a page number and an offset. Small
// graphs grow like a Vec and only the last page can have unused slots.
const PAGE: usize = 4096;

#[derive(Clone)]
struct Slots<T> {
    pages: Vec<Vec<T>>,
    len: usize,
}

impl<T> Slots<T> {
    fn with_capacity(capacity: usize) -> Self {
        let pages = (0..capacity)
            .step_by(PAGE)
            .map(|base| Vec::with_capacity((capacity - base).min(PAGE)))
            .collect();
        Self { pages, len: 0 }
    }

    fn capacity(&self) -> usize {
        self.pages
            .last()
            .map_or(0, |last| (self.pages.len() - 1) * PAGE + last.capacity())
    }

    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn has_room(&self) -> bool {
        self.pages
            .get(self.len / PAGE)
            .is_some_and(|page| page.len() < page.capacity())
    }

    fn push(&mut self, value: T) {
        let next = self.len / PAGE;
        if next == self.pages.len() {
            self.pages.push(if next == 0 {
                Vec::new()
            } else {
                Vec::with_capacity(PAGE)
            });
        }
        let page = &mut self.pages[next];
        if page.len() == page.capacity() && page.len() > PAGE / 2 {
            page.reserve_exact(PAGE - page.len());
        }
        page.push(value);
        self.len += 1;
    }

    fn get(&self, i: usize) -> Option<&T> {
        self.pages.get(i / PAGE)?.get(i % PAGE)
    }
    fn get_mut(&mut self, i: usize) -> Option<&mut T> {
        self.pages.get_mut(i / PAGE)?.get_mut(i % PAGE)
    }

    fn iter(&self) -> impl DoubleEndedIterator<Item = &T> {
        self.pages.iter().flatten()
    }

    fn bound(&self, live: impl Fn(&T) -> bool) -> usize {
        self.pages
            .iter()
            .enumerate()
            .rev()
            .find_map(|(page, v)| v.iter().rposition(&live).map(|i| page * PAGE + i + 1))
            .unwrap_or(0)
    }

    fn compact(&mut self, len: usize) {
        self.pages.truncate(len.div_ceil(PAGE));
        if let Some(last) = self.pages.last_mut() {
            last.truncate((len - 1) % PAGE + 1);
            last.shrink_to_fit();
        }
        self.len = len;
        self.pages.shrink_to_fit();
    }
}

impl<T> std::ops::Index<usize> for Slots<T> {
    type Output = T;
    fn index(&self, i: usize) -> &T {
        &self.pages[i / PAGE][i % PAGE]
    }
}

impl<T> std::ops::IndexMut<usize> for Slots<T> {
    fn index_mut(&mut self, i: usize) -> &mut T {
        &mut self.pages[i / PAGE][i % PAGE]
    }
}

impl<N> Default for SegGraph<N> {
    fn default() -> Self {
        Self::with_capacity(0, 0)
    }
}

impl<N> SegGraph<N> {
    pub fn with_capacity(nodes: usize, edges: usize) -> Self {
        SegGraph {
            nodes: Slots::with_capacity(nodes),
            free_nodes: Vec::new(),
            node_count: 0,
            detached: false,
            adjacency: Adjacency::with_capacity(nodes, edges),
        }
    }
}

impl Adjacency {
    fn with_capacity(nodes: usize, edges: usize) -> Self {
        Self {
            heads: Slots::with_capacity(nodes),
            proxies: Slots::with_capacity(0),
            free_proxy: NIL,
            edges: Slots::with_capacity(edges),
            prev_in: Vec::new(),
            free_edge: NIL,
            reused: false,
            edge_count: 0,
            attributes: IndexSet::default(),
            recent_attr: [0; 32],
            wide: FxHashMap::default(),
        }
    }
}

impl<N> SegGraph<N> {
    pub(super) fn can_detach(&self) -> bool {
        !self.detached && self.free_nodes.is_empty()
    }

    pub(super) fn take_adjacency(&mut self) -> Adjacency {
        debug_assert!(self.can_detach());
        self.detached = true;
        std::mem::replace(&mut self.adjacency, Adjacency::with_capacity(0, 0))
    }

    pub(super) fn restore_adjacency(&mut self, mut links: Adjacency) {
        debug_assert!(self.detached);
        links.extend_to(self.nodes.len());
        self.adjacency = links;
        self.detached = false;
    }

    /// A single insert using a reserved slot cannot grow the directory.
    #[inline]
    pub(super) fn node_fits(&self) -> bool {
        !self.free_nodes.is_empty()
            || (self.nodes.has_room() && (self.detached || self.adjacency.heads.has_room()))
    }
}

impl Adjacency {
    pub(super) fn extend_to(&mut self, n: usize) {
        while self.heads.len() < n {
            self.heads.push([NIL; 2]);
        }
    }

    pub(super) fn incoming_index_bytes(&self) -> usize {
        self.prev_in.capacity() * size_of::<u32>()
    }

    pub(super) fn proxy_bytes(&self) -> usize {
        self.proxies.capacity() * std::mem::size_of::<Proxy>()
    }

    // Heads grow with the vertices in the main store. Reserve for
    // separate edge/proxy pages and for possible table resizes here.
    pub(super) fn edge_reserve(&self) -> usize {
        let tables = self.attribute_bytes() + self.incoming_index_bytes();
        let directories =
            (self.edges.pages.capacity() + self.proxies.pages.capacity()) * size_of::<Vec<()>>();
        self.edges.capacity() * size_of::<EdgeSlot>()
            + self.proxy_bytes()
            + 4 * (tables + directories)
    }

    #[inline]
    pub(super) fn proxy_fits(&self) -> bool {
        self.free_proxy != NIL || self.proxies.has_room()
    }

    /// Only certify writes that cannot grow the dictionary or add a
    /// record to the side table, including merged attribute updates.
    #[inline]
    pub(super) fn edge_fits(&self) -> bool {
        (self.free_edge != NIL || self.edges.has_room())
            && self.attributes.len() < self.attributes.capacity().min(FULL as usize)
    }
}

impl<N> SegGraph<N> {
    /// The capacities of the node slots and of the edge slots.
    pub fn capacity(&self) -> (usize, usize) {
        (self.nodes.capacity(), self.edges.capacity())
    }

    pub(super) fn slot_bytes(&self) -> usize {
        let (nodes, edges) = self.capacity();
        nodes * size_of::<Option<N>>()
            + self.heads.capacity() * size_of::<[u32; 2]>()
            + self.free_nodes.capacity() * size_of::<u32>()
            + edges * size_of::<EdgeSlot>()
            + self.incoming_index_bytes()
    }

    /// Count the page directories as well as the allocated slots.
    pub(super) fn directory_bytes(&self) -> usize {
        (self.nodes.pages.capacity()
            + self.heads.pages.capacity()
            + self.proxies.pages.capacity()
            + self.edges.pages.capacity())
            * std::mem::size_of::<Vec<()>>()
    }

    /// Keep externally visible node IDs. Vacant slots are reused in the
    /// same order as after deserialization. Edge IDs are segment-local, so
    /// we can close holes by translating the links in both directions.
    pub(super) fn compact(&mut self) {
        self.nodes.compact(self.node_bound());
        if !self.free_nodes.is_empty() {
            self.free_nodes.clear();
            self.free_nodes.extend(
                (0..self.nodes.len())
                    .rev()
                    .filter_map(|i| self.nodes[i].is_none().then_some(i as u32)),
            );
            self.free_nodes.shrink_to_fit();
        }
        self.adjacency.compact(self.nodes.len());
    }
}

impl Adjacency {
    fn compact(&mut self, bound: usize) {
        self.heads.compact(bound);
        self.proxies.compact(self.proxy_bound());
        if self.free_proxy != NIL {
            self.free_proxy = NIL;
            for i in (0..self.proxies.len()).rev() {
                let proxy = &mut self.proxies[i];
                if proxy.foreign == NIL_ID {
                    proxy.next = [self.free_proxy, NIL];
                    self.free_proxy = proxy_id(i);
                }
            }
        }
        if self.free_edge != NIL {
            let mut ids = vec![NIL; self.edges.len()];
            let mut count = 0;
            for (edge, id) in self.edges.iter().zip(&mut ids) {
                if edge.node[OUT] != NIL {
                    *id = count;
                    count += 1;
                }
            }
            let translate = |id: u32| if id == NIL { NIL } else { ids[id as usize] };
            for heads in self.heads.pages.iter_mut().flatten() {
                *heads = heads.map(translate);
            }
            for proxy in self.proxies.pages.iter_mut().flatten() {
                if proxy.foreign != NIL_ID {
                    proxy.next = proxy.next.map(translate);
                }
            }
            let mut out = 0;
            for input in 0..self.edges.len() {
                let mut edge = self.edges[input];
                if edge.node[OUT] == NIL {
                    continue;
                }
                edge.next = edge.next.map(translate);
                self.edges[out] = edge;
                out += 1;
            }
            debug_assert_eq!(out, self.edge_count);
            self.wide = self
                .wide
                .drain()
                .map(|(id, rec)| (translate(id), rec))
                .collect();
            self.free_edge = NIL;
        }
        // This auxiliary index contains pre-compaction edge IDs.
        self.prev_in = Vec::new();
        self.edges.compact(self.edge_count);
        self.wide.shrink_to_fit();
        if self.edge_count == 0 {
            self.attributes.clear();
        }
        self.attributes.shrink_to_fit();
    }

    pub fn attribute_bytes(&self) -> usize {
        // IndexSet keeps a hash and a record plus a separate index table.
        self.attributes.capacity() * 40 + self.wide.capacity() * 32
    }

    pub fn edge_count(&self) -> usize {
        self.edge_count
    }

    /// One more than the highest index of an edge, or 0.
    pub fn edge_bound(&self) -> usize {
        self.edges.bound(|e| e.node[OUT] != NIL)
    }
}

impl<N> SegGraph<N> {
    pub fn node_count(&self) -> usize {
        self.node_count
    }

    /// One more than the highest index of a node, or 0.
    pub fn node_bound(&self) -> usize {
        self.nodes.bound(|n| n.is_some())
    }

    pub fn node(&self, a: u32) -> Option<&N> {
        self.nodes.get(a as usize)?.as_ref()
    }

    pub fn node_mut(&mut self, a: u32) -> Option<&mut N> {
        self.nodes.get_mut(a as usize)?.as_mut()
    }

    /// The indices of the nodes, ascending.
    pub fn node_indices(&self) -> impl Iterator<Item = u32> + '_ {
        self.nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.is_some())
            .map(|(i, _)| i as u32)
    }

    pub fn add_node(&mut self, weight: N) -> u32 {
        self.node_count += 1;
        if let Some(a) = self.free_nodes.pop() {
            self.nodes[a as usize] = Some(weight);
            debug_assert_eq!(self.heads[a as usize], [NIL; 2]);
            return a;
        }
        let a = self.nodes.len() as u32;
        assert!(
            self.nodes.len() + self.proxies.len() < NIL as usize,
            "too many nodes in a segment"
        );
        self.nodes.push(Some(weight));
        if !self.detached {
            self.adjacency.heads.push([NIL; 2]);
        }
        a
    }

    /// Remove a node and its edges: the out-edges first, each list from its head.
    pub fn remove_node(&mut self, a: u32) -> Option<N> {
        let weight = self.nodes.get_mut(a as usize)?.take()?;
        self.unlink_all(a);
        self.free_nodes.push(a);
        self.node_count -= 1;
        Some(weight)
    }
}

impl Adjacency {
    fn unlink_all(&mut self, a: u32) {
        for k in [OUT, IN] {
            loop {
                let e = self.links_mut(a)[k];
                if e == NIL {
                    break;
                }
                self.unlink_edge(e);
            }
        }
    }

    pub(super) fn add_proxy(&mut self, foreign: u64) -> u32 {
        assert_ne!(foreign, NIL_ID);
        let proxy = Proxy {
            foreign,
            next: [NIL; 2],
        };
        if self.free_proxy != NIL {
            let a = self.free_proxy;
            let slot = &mut self.proxies[proxy_index(a)];
            self.free_proxy = slot.next[OUT];
            *slot = proxy;
            return a;
        }
        assert!(
            self.heads.len() + self.proxies.len() < NIL as usize,
            "too many nodes in a segment"
        );
        let a = proxy_id(self.proxies.len());
        self.proxies.push(proxy);
        a
    }

    pub(super) fn remove_proxy(&mut self, a: u32) {
        debug_assert!(self.foreign(a).is_some());
        self.unlink_all(a);
        self.proxies[proxy_index(a)] = Proxy {
            foreign: NIL_ID,
            next: [self.free_proxy, NIL],
        };
        self.free_proxy = a;
    }

    pub(super) fn proxy_bound(&self) -> usize {
        self.proxies.bound(|p| p.foreign != NIL_ID)
    }

    pub(super) fn proxy_at(&self, i: usize) -> Option<u64> {
        let id = self.proxies.get(i)?.foreign;
        (id != NIL_ID).then_some(id)
    }

    #[inline]
    pub(super) fn foreign(&self, a: u32) -> Option<u64> {
        if (a as usize) < self.heads.len() {
            return None;
        }
        self.proxy_at(proxy_index(a))
    }

    /// Only the payload needs a single contiguous namespace for both kinds.
    #[inline]
    pub(super) fn wire_id(&self, a: u32, bound: usize) -> u32 {
        if (a as usize) < self.heads.len() {
            a
        } else {
            (bound + proxy_index(a)) as u32
        }
    }

    #[inline]
    fn links(&self, a: u32) -> Option<&[u32; 2]> {
        if let Some(n) = self.heads.get(a as usize) {
            return Some(n);
        }
        let p = self.proxies.get(proxy_index(a))?;
        (p.foreign != NIL_ID).then_some(&p.next)
    }

    // Also used when unlinking the incident edges of a removed node.
    #[inline]
    fn links_mut(&mut self, a: u32) -> &mut [u32; 2] {
        if (a as usize) < self.heads.len() {
            &mut self.heads[a as usize]
        } else {
            &mut self.proxies[proxy_index(a)].next
        }
    }

    /// Add an edge. Both nodes must exist.
    pub fn add_edge(&mut self, a: u32, b: u32, rec: EdgeRec) -> u32 {
        debug_assert!(self.links(a).is_some() && self.links(b).is_some());
        let e = if self.free_edge != NIL {
            self.free_edge
        } else {
            let e = self.edges.len() as u32;
            assert!(e != NIL, "too many edges in a segment");
            e
        };
        let attr = self.pack_rec(e, rec);
        // Resolve each endpoint once. A self-loop still touches distinct
        // directions. Packing attributes can allocate, so finish it before
        // publishing the new heads.
        let next = [
            std::mem::replace(&mut self.links_mut(a)[OUT], e),
            std::mem::replace(&mut self.links_mut(b)[IN], e),
        ];
        let slot = EdgeSlot {
            next,
            node: [a, b],
            attr,
        };
        if self.free_edge != NIL {
            self.reused = true;
            self.free_edge = self.edges[e as usize].next[OUT];
            self.edges[e as usize] = slot;
        } else {
            self.edges.push(slot);
        }
        self.edge_count += 1;
        e
    }

    /// A fresh scan prepends each incoming edge. Filling complete pages
    /// in insertion order therefore extends a suffix at every destination,
    /// even when its last few edges are still unindexed. Once there are
    /// holes or recycled slots we must use the live lists instead.
    pub(super) fn index_scan_page(&mut self) {
        let base = self.prev_in.len();
        if self.edges.len().saturating_sub(base) < PAGE || self.free_edge != NIL || self.reused {
            return;
        }
        // Each worker batch can add at most one index page per segment.
        // Compaction drops the entire index along with its old slot IDs.
        debug_assert!(base.is_multiple_of(PAGE));
        self.prev_in.resize(base + PAGE, 0);
        let page = &self.edges.pages[base / PAGE];
        for (offset, slot) in page.iter().enumerate() {
            let next = slot.next[IN];
            if next != NIL {
                debug_assert!((next as usize) < base + offset);
                self.prev_in[next as usize] = !((base + offset) as u32);
            }
        }
    }

    /// Find a non-head edge's predecessor and retire the reverse link.
    /// An unindexed edge is either close to the head, or in a prefix
    /// that has never been indexed. Charge each prefix to its insertions.
    fn previous_in(&mut self, head: u32, e: u32) -> u32 {
        if let Some(link) = self.prev_in.get_mut(e as usize)
            && *link != 0
        {
            return !std::mem::take(link);
        }
        let mut prev = head;
        for _ in 0..32 {
            let next = self.edges[prev as usize].next[IN];
            if next == e {
                return prev;
            }
            prev = next;
        }
        self.index_incoming(head);
        let prev = !std::mem::take(&mut self.prev_in[e as usize]);
        debug_assert_ne!(prev, NIL);
        prev
    }

    #[cold]
    fn index_incoming(&mut self, mut prev: u32) {
        self.prev_in.resize(self.edges.len(), 0);
        loop {
            let next = self.edges[prev as usize].next[IN];
            if next == NIL || self.prev_in[next as usize] != 0 {
                break;
            }
            self.prev_in[next as usize] = !prev;
            prev = next;
        }
    }

    pub fn remove_edge(&mut self, e: u32) -> Option<EdgeRec> {
        let rec = self.rec(e)?;
        self.unlink_edge(e);
        Some(rec)
    }

    /// Detaching an entire node or proxy already provides live edge IDs.
    /// Only an explicit edge removal needs to return its old attributes.
    fn unlink_edge(&mut self, e: u32) {
        let slot = self.edges[e as usize];
        let [a, b] = slot.node;
        // the out-list has no back links
        if self.links_mut(a)[OUT] == e {
            self.links_mut(a)[OUT] = slot.next[OUT];
        } else {
            let mut cur = self.links_mut(a)[OUT];
            while self.edges[cur as usize].next[OUT] != e {
                cur = self.edges[cur as usize].next[OUT];
            }
            self.edges[cur as usize].next[OUT] = slot.next[OUT];
        }
        let head = self.links_mut(b)[IN];
        if head == e {
            self.links_mut(b)[IN] = slot.next[IN];
            if let Some(link) = self.prev_in.get_mut(slot.next[IN] as usize) {
                *link = 0;
            }
        } else {
            let prev = self.previous_in(head, e);
            self.edges[prev as usize].next[IN] = slot.next[IN];
            if let Some(link) = self.prev_in.get_mut(slot.next[IN] as usize)
                && *link != 0
            {
                *link = !prev;
            }
        }
        if slot.attr >> OFFSET_BITS == FULL {
            self.wide.remove(&e);
        }
        let slot = &mut self.edges[e as usize];
        slot.next = [self.free_edge, NIL];
        slot.node = [NIL; 2];
        self.free_edge = e;
        self.edge_count -= 1;
    }

    pub(super) fn edges_in_replay_order(&self) -> Vec<(u32, u32, EdgeRec)> {
        let mut out = Vec::with_capacity(self.edge_count());
        self.visit_replay_order(|edge| {
            out.push(edge);
            Ok::<(), std::convert::Infallible>(())
        })
        .unwrap();
        out
    }

    /// Replaying these edges must reproduce both adjacency orders. Each
    /// live slot already links to its two immediate predecessors in insertion
    /// order. Follow those links before emitting the slot, avoiding a second
    /// graph of ordering constraints. Only reused IDs can make a link point
    /// ahead of the scan. Use an explicit stack for arbitrarily long lists.
    pub(super) fn visit_replay_order<E>(
        &self,
        mut emit: impl FnMut((u32, u32, EdgeRec)) -> Result<(), E>,
    ) -> Result<(), E> {
        let bound = self.edge_bound();
        if !self.reused {
            for i in 0..bound {
                if let Some(rec) = self.rec(i as u32) {
                    let [src, dst] = self.edges[i].node;
                    emit((src, dst, rec))?;
                }
            }
            return Ok(());
        }
        let mut emitted = vec![false; bound];
        let mut stack = Vec::new();
        for id in 0..bound {
            if emitted[id] || self.edges[id].node[OUT] == NIL {
                continue;
            }
            let mut current = id;
            loop {
                let slot = &self.edges[current];
                if let Some(older) = slot
                    .next
                    .into_iter()
                    .find(|&e| e != NIL && !emitted[e as usize])
                {
                    stack.push(current);
                    current = older as usize;
                    continue;
                }
                emit((
                    slot.node[OUT],
                    slot.node[IN],
                    self.unpack(current as u32, slot.attr),
                ))?;
                emitted[current] = true;
                let Some(parent) = stack.pop() else { break };
                current = parent;
            }
        }
        Ok(())
    }

    /// Source and target of an edge.
    pub fn endpoints(&self, e: u32) -> Option<(u32, u32)> {
        let slot = self.edges.get(e as usize)?;
        (slot.node[OUT] != NIL).then_some((slot.node[OUT], slot.node[IN]))
    }

    pub fn rec(&self, e: u32) -> Option<EdgeRec> {
        let slot = self.edges.get(e as usize)?;
        if slot.node[OUT] == NIL {
            return None;
        }
        Some(self.unpack(e, slot.attr))
    }

    /// For a live edge from the current immutable adjacency walk.
    #[inline]
    pub(super) fn record(&self, e: EdgeRef) -> EdgeRec {
        debug_assert_eq!(self.edges[e.id as usize].attr, e.attr);
        self.unpack(e.id, e.attr)
    }

    #[inline]
    fn unpack(&self, e: u32, attr: u32) -> EdgeRec {
        let index = attr >> OFFSET_BITS;
        if index == FULL {
            return self.wide[&e];
        }
        let mut rec = self.attributes[index as usize];
        rec.ins_addr |= u64::from(attr & OFFSET_MASK);
        rec
    }

    /// Replace the record of an edge.
    pub fn set_rec(&mut self, e: u32, rec: EdgeRec) {
        assert!(self.endpoints(e).is_some(), "not an edge");
        if self.edges[e as usize].attr >> OFFSET_BITS == FULL {
            self.wide.remove(&e);
        }
        self.edges[e as usize].attr = self.pack_rec(e, rec);
    }

    fn pack_rec(&mut self, e: u32, rec: EdgeRec) -> u32 {
        let attributes = EdgeRec {
            ins_addr: rec.ins_addr & !u64::from(OFFSET_MASK),
            ..rec
        };
        // Most edges reuse a small set of templates. Keep the common
        // lookup on the read-only path, even when the dictionary is full.
        let slot = (usize::from(rec.jk).wrapping_mul(13) ^ rec.stmt_idx as usize) & 31;
        let hint = self.recent_attr[slot] as usize;
        let index = if self.attributes.get_index(hint) == Some(&attributes) {
            hint as u32
        } else if let Some(i) = self.attributes.get_index_of(&attributes) {
            i as u32
        } else if self.attributes.len() < FULL as usize {
            self.attributes.insert_full(attributes).0 as u32
        } else {
            self.wide.insert(e, rec);
            FULL
        };
        self.recent_attr[slot] = index as u16;
        (index << OFFSET_BITS) | (rec.ins_addr as u32 & OFFSET_MASK)
    }

    /// The out-edges (`OUT`) or in-edges (`IN`) of a node, newest first.
    pub fn edges(&self, a: u32, dir: usize) -> Edges<'_> {
        let cur = self.links(a).map_or(NIL, |links| links[dir]);
        Edges {
            edges: &self.edges,
            cur,
            dir,
        }
    }

    /// Whether a node has an edge in either direction.
    pub fn has_edges(&self, a: u32) -> bool {
        !self.edges(a, OUT).is_empty() || !self.edges(a, IN).is_empty()
    }
}

pub(super) struct Edges<'a> {
    edges: &'a Slots<EdgeSlot>,
    cur: u32,
    dir: usize,
}

impl Edges<'_> {
    pub(super) fn is_empty(&self) -> bool {
        self.cur == NIL
    }
}

impl Iterator for Edges<'_> {
    type Item = EdgeRef;

    fn next(&mut self) -> Option<EdgeRef> {
        if self.cur == NIL {
            return None;
        }
        let id = self.cur;
        let slot = &self.edges[id as usize];
        self.cur = slot.next[self.dir];
        Some(EdgeRef {
            id,
            src: slot.node[OUT],
            dst: slot.node[IN],
            attr: slot.attr,
        })
    }
}

#[cfg(test)]
mod tests {
    use petgraph::Direction::{Incoming, Outgoing};
    use petgraph::graph::{EdgeIndex, NodeIndex};
    use petgraph::stable_graph::StableDiGraph;
    use petgraph::visit::{EdgeIndexable, EdgeRef as _, NodeIndexable};

    use super::*;
    use crate::cfg::graph::{NO_INS_ADDR, NO_STMT_IDX, Present};

    type Reference = StableDiGraph<u64, EdgeRec, u32>;

    #[test]
    fn edge_slot_takes_20_bytes() {
        assert_eq!(std::mem::size_of::<EdgeSlot>(), 20);
    }

    #[test]
    fn reverse_links_follow_high_fan_in_reuse_and_compaction() {
        let mut g = SegGraph::default();
        let callee = g.add_node(0);
        let rec = EdgeRec {
            ins_addr: NO_INS_ADDR,
            stmt_idx: -2,
            jk: 1,
            present: Present::P7,
        };
        let mut live = Vec::new();
        for i in 1..=160 {
            let src = g.add_node(i);
            let edge = g.add_edge(src, callee, rec);
            live.push((src, edge));
        }
        let original = g.slot_bytes();
        for i in [159, 155] {
            assert_eq!(g.remove_edge(live.remove(i).1), Some(rec));
        }
        assert!(g.prev_in.is_empty());
        let old = live.remove(5).1;
        assert_eq!(g.remove_edge(old), Some(rec));
        assert!(!g.prev_in.is_empty());
        assert!(g.slot_bytes() > original);
        for i in 161..=178 {
            let src = g.add_node(i);
            let e = g.add_edge(src, callee, rec);
            if i == 161 {
                assert_eq!(e, old);
            }
            live.push((src, e));
        }
        // Deletion from the new prefix must stop indexing at the old
        // suffix, repairing the link at that boundary.
        for i in [157, 100, 166, 0, 3, 151] {
            assert_eq!(g.remove_edge(live.remove(i).1), Some(rec));
            assert!(
                g.edges(callee, IN)
                    .map(|e| (e.src, e.id))
                    .eq(live.iter().rev().copied())
            );
        }
        g.compact();
        assert!(g.prev_in.is_empty());
        assert!(
            g.edges(callee, IN)
                .map(|e| e.src)
                .eq(live.iter().rev().map(|row| row.0))
        );
        let ids: Vec<_> = g.edges(callee, IN).map(|e| e.id).collect();
        for id in ids.into_iter().rev() {
            assert_eq!(g.remove_edge(id), Some(rec));
        }
        assert!(g.prev_in.iter().all(|&link| link == 0));
        assert!(!g.has_edges(callee));
    }

    #[test]
    fn indexed_scan_pages_keep_incoming_suffixes_across_partial_tail_and_reuse() {
        let mut g = SegGraph::default();
        let dst = g.add_node(0);
        let rec = EdgeRec {
            ins_addr: NO_INS_ADDR,
            stmt_idx: -2,
            jk: 1,
            present: Present::P7,
        };
        let mut live = Vec::new();
        for i in 1..=2 * PAGE + 65 {
            let src = g.add_node(i);
            live.push((src, g.add_edge(src, dst, rec)));
            if i == PAGE || i == 2 * PAGE {
                g.index_scan_page();
                assert_eq!(g.prev_in.len(), i);
            }
        }
        g.index_scan_page();
        assert_eq!(g.prev_in.len(), 2 * PAGE);
        for i in [PAGE - 1, 1, 2 * PAGE - 2] {
            assert_eq!(g.remove_edge(live.remove(i).1), Some(rec));
        }
        for i in 0..=PAGE {
            let src = g.add_node(i);
            live.push((src, g.add_edge(src, dst, rec)));
        }
        g.index_scan_page();
        for i in [2 * PAGE, 5, PAGE + 35] {
            assert_eq!(g.remove_edge(live.remove(i).1), Some(rec));
        }
        assert!(
            g.edges(dst, IN)
                .map(|e| e.src)
                .eq(live.iter().rev().map(|r| r.0))
        );
    }

    #[test]
    fn shared_attributes_preserve_individual_instruction_offsets() {
        let mut g = SegGraph::default();
        let a = g.add_node(1);
        let b = g.add_node(2);
        let rec = |ins_addr| EdgeRec {
            ins_addr,
            stmt_idx: -2,
            jk: 1,
            present: Present::P7,
        };
        let mask = u64::from(OFFSET_MASK);
        let first = g.add_edge(a, b, rec(0));
        let last = g.add_edge(a, b, rec(mask));
        assert_eq!(g.attributes.len(), 1);
        assert_eq!(g.rec(first), Some(rec(0)));
        assert_eq!(g.rec(last), Some(rec(mask)));
        g.set_rec(first, rec(mask + 1));
        g.set_rec(last, rec(mask + 2));
        assert_eq!(g.attributes.len(), 2);
        assert_eq!(g.rec(first), Some(rec(mask + 1)));
        assert_eq!(g.rec(last), Some(rec(mask + 2)));
    }

    #[test]
    fn exhausted_attribute_dictionary_keeps_full_records() {
        let mut g = SegGraph::default();
        let s = g.add_node(1);
        let d = g.add_node(2);
        let rec = |i: u32| EdgeRec {
            ins_addr: u64::MAX - u64::from(i),
            stmt_idx: i as i32,
            jk: u16::MAX,
            present: Present::P7,
        };
        for i in 0..FULL + 2 {
            let e = g.add_edge(s, d, rec(i));
            assert_eq!(g.rec(e), Some(rec(i)));
        }
        assert_eq!(g.wide.len(), 2);
        g.set_rec(FULL, rec(1));
        assert_eq!(g.wide.len(), 1);
        assert_eq!(g.remove_edge(1), Some(rec(1)));
        g.compact();
        assert_eq!(g.rec(FULL - 1), Some(rec(1)));
        assert_eq!(g.rec(FULL), Some(rec(FULL + 1)));
        assert_eq!(g.remove_edge(FULL), Some(rec(FULL + 1)));
        assert!(g.wide.is_empty());
        let e = g.add_edge(s, d, rec(0));
        assert_eq!(g.rec(e), Some(rec(0)));
        assert!(g.wide.is_empty());
    }

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }

        fn rec(&mut self) -> EdgeRec {
            let ins_addr = match self.below(16) {
                0 => NO_INS_ADDR,
                1 => 0x7FFF_0000_0000 | self.next() & 0xFFFF,
                2 => self.next(),
                _ => 0x1_4000_0000 | self.next() & 0xFF_FFFF,
            };
            EdgeRec {
                ins_addr,
                stmt_idx: if self.below(4) == 0 {
                    NO_STMT_IDX
                } else {
                    self.next() as i32
                },
                jk: self.next() as u16,
                present: Present::from_bits(self.next() as u8),
            }
        }
    }

    fn lists(r: &Reference, a: u32) -> [Vec<(u32, u32, u32, EdgeRec)>; 2] {
        [Outgoing, Incoming].map(|dir| {
            r.edges_directed(NodeIndex::new(a as usize), dir)
                .map(|e| {
                    (
                        e.id().index() as u32,
                        e.source().index() as u32,
                        e.target().index() as u32,
                        *e.weight(),
                    )
                })
                .collect()
        })
    }

    #[test]
    fn compact_and_reuse_across_pages() {
        // Deliberately start the last page with a non-power-of-two capacity.
        let n = 2 * PAGE + 13;
        let mut g = SegGraph::with_capacity(PAGE + 7, PAGE + 31);
        let mut r = Reference::default();
        let mut rng = Rng(0x95ab);
        for i in 0..n {
            assert_eq!(g.add_node(i as u64), i as u32);
            r.add_node(i as u64);
        }
        for i in 0..n {
            let j = (i + PAGE) % n;
            let e = rng.rec();
            g.add_edge(i as u32, j as u32, e);
            r.add_edge(NodeIndex::new(i), NodeIndex::new(j), e);
        }
        for i in [PAGE - 1, PAGE, PAGE + 1, 2 * PAGE + 12] {
            g.remove_node(i as u32);
            r.remove_node(NodeIndex::new(i));
        }
        g.compact();
        for i in 0..n as u32 {
            assert_eq!(g.node(i), r.node_weight(NodeIndex::new(i as usize)));
            let expected = lists(&r, i);
            for dir in [OUT, IN] {
                let got: Vec<_> = g
                    .edges(i, dir)
                    .map(|e| (e.src, e.dst, g.rec(e.id).unwrap()))
                    .collect();
                let expected: Vec<_> = expected[dir]
                    .iter()
                    .map(|&(_, a, b, w)| (a, b, w))
                    .collect();
                assert_eq!(got, expected);
            }
        }
        for i in 0..9 {
            let id = g.add_node(i);
            assert_eq!(g.node(id), Some(&i));
            let edge = rng.rec();
            let e = g.add_edge(0, id, edge);
            assert_eq!(g.endpoints(e), Some((0, id)));
            assert_eq!(g.rec(e), Some(edge));
        }
        assert_eq!(g.node_count(), n + 5);
        assert_eq!(g.edge_count(), r.edge_count() + 9);
    }

    #[test]
    fn large_segments_grow_without_doubling_their_budget() {
        let bound = 1 << 16;
        let mut g = SegGraph::with_capacity(bound, bound);
        for i in 0..=bound {
            let id = g.add_node(i);
            assert_eq!(id as usize, i);
            g.add_edge(id, id, Rng(i as u64 + 1).rec());
        }
        let (nodes, edges) = g.capacity();
        assert!(nodes <= bound + bound / 8);
        assert!(edges <= bound + bound / 8);
        assert_eq!(g.node_count(), bound + 1);
        assert_eq!(g.edge_count(), bound + 1);
    }

    fn assert_same(g: &SegGraph<u64>, r: &Reference) {
        assert_eq!(g.node_count, r.node_count());
        assert_eq!(g.edge_count(), r.edge_count());
        assert_eq!(g.node_bound(), r.node_bound());
        assert_eq!(g.edge_bound(), r.edge_bound());
        assert_eq!(g.capacity(), r.capacity());
        let nodes: Vec<u32> = r.node_indices().map(|n| n.index() as u32).collect();
        assert_eq!(g.node_indices().collect::<Vec<_>>(), nodes);
        for a in 0..g.nodes.len() as u32 + 2 {
            assert_eq!(g.node(a), r.node_weight(NodeIndex::new(a as usize)));
            let expected = lists(r, a);
            for dir in [OUT, IN] {
                let got: Vec<_> = g
                    .edges(a, dir)
                    .map(|e| (e.id, e.src, e.dst, g.rec(e.id).unwrap()))
                    .collect();
                assert_eq!(got, expected[dir]);
            }
            let any = r
                .neighbors_undirected(NodeIndex::new(a as usize))
                .next()
                .is_some();
            assert_eq!(g.has_edges(a), any);
        }
        for e in 0..g.edges.len() as u32 + 2 {
            let ei = EdgeIndex::new(e as usize);
            assert_eq!(g.rec(e), r.edge_weight(ei).copied());
            assert_eq!(
                g.endpoints(e),
                r.edge_endpoints(ei)
                    .map(|(s, d)| (s.index() as u32, d.index() as u32))
            );
        }
    }

    /// Drive a SegGraph and a petgraph StableGraph with the same operations and compare all they return and hold.
    fn differential(seed: u64, steps: usize, node_bias: usize) {
        let mut rng = Rng(seed);
        let mut g: SegGraph<u64> = SegGraph::default();
        let mut r = Reference::default();
        for step in 0..steps {
            let bound = g.nodes.len().max(1);
            let pick_node = |rng: &mut Rng| rng.below(bound + 1) as u32;
            match rng.below(100) {
                0..20 => {
                    let w = rng.next();
                    assert_eq!(g.add_node(w), r.add_node(w).index() as u32);
                }
                20..65 => {
                    let (a, b) = if rng.below(8) == 0 {
                        let a = pick_node(&mut rng);
                        (a, a)
                    } else if rng.below(3) == 0 {
                        // a hub
                        (pick_node(&mut rng), 0)
                    } else {
                        (pick_node(&mut rng), pick_node(&mut rng))
                    };
                    if g.node(a).is_some() && g.node(b).is_some() {
                        let rec = rng.rec();
                        let e =
                            r.add_edge(NodeIndex::new(a as usize), NodeIndex::new(b as usize), rec);
                        assert_eq!(g.add_edge(a, b, rec), e.index() as u32);
                    }
                }
                65..80 => {
                    let e = rng.below(g.edges.len() + 2) as u32;
                    assert_eq!(g.remove_edge(e), r.remove_edge(EdgeIndex::new(e as usize)));
                }
                80..88 => {
                    let e = rng.below(g.edges.len() + 2) as u32;
                    if g.endpoints(e).is_some() {
                        let rec = rng.rec();
                        g.set_rec(e, rec);
                        r[EdgeIndex::new(e as usize)] = rec;
                    }
                }
                88..90 => {
                    if let Some(w) = g.node_mut(pick_node(&mut rng)) {
                        *w ^= 1;
                    }
                    for a in 0..g.nodes.len() as u32 {
                        if let Some(w) = g.node(a) {
                            r[NodeIndex::new(a as usize)] = *w;
                        }
                    }
                }
                90..91 => {
                    // a clone has no spare capacity in either implementation
                    g = g.clone();
                    r = r.clone();
                }
                _ => {
                    if rng.below(node_bias) == 0 {
                        let a = pick_node(&mut rng);
                        assert_eq!(g.remove_node(a), r.remove_node(NodeIndex::new(a as usize)));
                    }
                }
            }
            if step % 16 == 0 {
                assert_same(&g, &r);
            }
        }
        assert_same(&g, &r);
        let wide = g
            .edges
            .iter()
            .filter(|e| e.node[OUT] != NIL && e.attr >> OFFSET_BITS == FULL);
        assert_eq!(wide.count(), g.wide.len());

        // Replay before compaction while there can still be holes.
        let mut replay = SegGraph::with_capacity(g.node_bound(), g.edge_count());
        for a in 0..g.node_bound() as u32 {
            replay.add_node(a);
        }
        for (src, dst, rec) in g.edges_in_replay_order() {
            replay.add_edge(src, dst, rec);
        }

        // Local edge slots can move during compaction. Both adjacency
        // lists and uncompressed edge records must still match petgraph.
        g.compact();
        assert_eq!(g.node_bound(), r.node_bound());
        assert_eq!(g.edge_bound(), r.edge_count());
        for a in 0..g.node_bound() as u32 {
            assert_eq!(g.node(a), r.node_weight(NodeIndex::new(a as usize)));
            for (dir, expected) in lists(&r, a).into_iter().enumerate() {
                assert!(
                    replay
                        .edges(a, dir)
                        .map(|e| (e.src, e.dst, replay.rec(e.id).unwrap()))
                        .eq(expected.iter().map(|&(_, s, d, rec)| (s, d, rec)))
                );
                assert!(
                    g.edges(a, dir)
                        .map(|e| (e.src, e.dst, g.rec(e.id).unwrap()))
                        .eq(expected.into_iter().map(|(_, s, d, rec)| (s, d, rec)))
                );
            }
        }
        // Removals must work with the translated links and a fresh index.
        for e in (0..g.edge_count() as u32).rev() {
            assert!(g.remove_edge(e).is_some());
        }
        assert!(g.wide.is_empty());
        assert!(g.node_indices().all(|id| !g.has_edges(id)));
    }

    #[test]
    fn matches_petgraph_on_random_operations() {
        for seed in 1..=12u64 {
            differential(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15), 3000, 1);
        }
        // few removals of nodes, so that lists grow long
        for seed in 100..104u64 {
            differential(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15), 6000, 6);
        }
    }

    #[test]
    fn removal_next_to_a_hub_keeps_the_in_list_order() {
        let mut g: SegGraph<u64> = SegGraph::default();
        let mut r = Reference::default();
        let hub = g.add_node(0);
        r.add_node(0);
        let rec = EdgeRec {
            ins_addr: 0x40_1000,
            stmt_idx: 3,
            jk: 1,
            present: Present::P3,
        };
        for i in 1..=2000u64 {
            let a = g.add_node(i);
            r.add_node(i);
            g.add_edge(a, hub, rec);
            r.add_edge(
                NodeIndex::new(a as usize),
                NodeIndex::new(hub as usize),
                rec,
            );
        }
        for a in (1..=2000u32).filter(|a| a % 3 != 0) {
            assert_eq!(g.remove_node(a), r.remove_node(NodeIndex::new(a as usize)));
        }
        assert_same(&g, &r);
        let a = g.add_node(7);
        r.add_node(7);
        assert_eq!(
            g.add_edge(a, hub, rec),
            r.add_edge(
                NodeIndex::new(a as usize),
                NodeIndex::new(hub as usize),
                rec
            )
            .index() as u32
        );
        assert_same(&g, &r);
    }
}
