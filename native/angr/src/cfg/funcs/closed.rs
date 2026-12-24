//! Try independent breadth-first walks of ordinary functions. Workers
//! assume a plain entry and unclaimed interior addresses.
//! They can only read shared resident pages, never claim an address or
//! run a callback. Validate each result at its turn in the traversal.
//! If an earlier walk got there first, the normal BFS owns the decision.

use super::*;
use crate::cfg::graph::EdgeRec;
use crate::recovery_functions::{FuncOps, FunctionSlots};

// Cap both speculation on a shared tail and the aggregate temporary
// graphs in a batch. A node with more than two outgoing edges stops it.
const GROUP: usize = 256;
// Allow a longer walk to borrow unused space from earlier short ones.
// The total number of retained blocks per group stays bounded.
const PER_START: usize = 64;
const LIMIT: usize = 512;

// A terminal walk never needs to grow the discovery queue. Keep its
// first ID and address in the result and allocate only for branches.
type Order = SmallVec<[(u64, u64); 1]>;

// Discovery numbers are local to one BFS. Share the bins across
// the entire worker group: a stamp resets the table without a fill,
// including after a walk stopped at an alias or discarded a suffix.
const BINS: usize = LIMIT * 2;

struct Positions {
    generation: u16,
    bins: [(u16, u16); BINS],
}

impl Default for Positions {
    fn default() -> Self {
        const _: () = assert!(LIMIT <= u16::MAX as usize && BINS.is_power_of_two());
        Self {
            generation: 0,
            bins: [(0, 0); BINS],
        }
    }
}

struct Discoveries<'a> {
    order: Order,
    positions: &'a mut Positions,
    limit: usize,
}

impl<'a> Discoveries<'a> {
    fn new(start: u64, owner: u64, limit: usize, positions: &'a mut Positions) -> Self {
        assert!(limit <= LIMIT);
        if positions.generation == u16::MAX {
            positions.bins.fill((0, 0));
            positions.generation = 0;
        }
        positions.generation += 1;
        let mut order = Order::new();
        order.push((start, owner));
        Self {
            order,
            positions,
            limit,
        }
    }

    fn claim(&mut self, id: u64, addr: u64) -> Option<u16> {
        // A terminal walk need not touch any bin. Keep the entry
        // separate since calls and transfers already check its address.
        if self.order[0].1 == addr {
            return (self.order[0].0 == id).then_some(0);
        }
        // Use the high bits so instruction alignment does not cluster
        // the first probes. There are at most LIMIT - 1 live bins.
        let hash = addr.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut i = (hash >> (u64::BITS - BINS.trailing_zeros())) as usize;
        let positions = &mut self.positions;
        while positions.bins[i].0 == positions.generation {
            let pos = positions.bins[i].1;
            let (old, key) = self.order[pos as usize];
            if key == addr {
                return (old == id).then_some(pos);
            }
            i = (i + 1) & (BINS - 1);
        }
        if self.order.len() >= self.limit {
            return None;
        }
        positions.bins[i] = (positions.generation, self.order.len() as u16);
        let pos = self.order.len() as u16;
        if pos == 1 {
            // Grow straight to the capacity for a small diamond.
            self.order.reserve(3);
        }
        self.order.push((id, addr));
        Some(pos)
    }
}

// A single jump to a known function head ends speculation. The
// caller decides at publication whether that head must be registered.
enum Transfer {
    Local,
    Tail(NodeSpec),
}

// Each local has a single discovery number. Keep the address and size
// in the discovery tables, and the callee and its status in call order.
// One call edit handles both the call edge and its possible fake return.
#[derive(Clone, Copy)]
enum LocalEdit {
    Ensure(u16),
    Return(u16),
    Transition(u16, u16, EdgeRec),
    Call {
        from: u16,
        fall: Option<u16>,
        edge: EdgeRec,
    },
}

#[derive(Default)]
struct Scratch {
    positions: Positions,
    edits: Vec<LocalEdit>,
    // Indexed by discovery number. Only needed until the worker commits
    // its edits, so reuse the vector across all walks in this group.
    sizes: Vec<u32>,
    ids: Vec<u32>,
}

impl Scratch {
    fn apply(&mut self, graph: &mut FunctionGraph, order: &[(u64, u64)], calls: &[(u64, Callee)]) {
        let mut callees = calls.iter();
        let mut ops = FuncOps {
            rec: &mut (),
            g: graph,
        };
        let ids = &mut self.ids;
        ids.clear();
        // A fresh walk has at most two vertices per discovery. Distinguish
        // a vertex inserted by an unconfirmed return from an unseen one.
        const UNSEEN: u32 = u32::MAX;
        const GRAPH_ONLY: u32 = u32::MAX - 1;
        ids.resize(order.len(), UNSEEN);
        let addr = |pos: u16| order[pos as usize].1;
        let size = |pos: u16| self.sizes[pos as usize];
        let spec = |pos: u16| (NodeKind::Block, addr(pos), size(pos), false);
        let ensure = |ops: &mut FuncOps<'_, &mut FunctionGraph, ()>, ids: &mut [u32], pos: u16| {
            let slot = &mut ids[pos as usize];
            if *slot == UNSEEN {
                // Discovery keys are unique. Every call target is
                // in known, so it cannot also be an interior block.
                // The entry is registered before the first call.
                *slot = ops.g.register_new_local(addr(pos), size(pos));
            } else if *slot == GRAPH_ONLY {
                *slot = ops.register(true, spec(pos));
            }
            *slot
        };
        for &edit in &self.edits {
            match edit {
                LocalEdit::Ensure(block) => {
                    ensure(&mut ops, ids, block);
                }
                LocalEdit::Return(pos) => ops.return_registered(ids[pos as usize]),
                LocalEdit::Transition(pos, to, e) => {
                    let dst = ensure(&mut ops, ids, to);
                    ops.transit_registered(
                        ids[pos as usize],
                        Some(dst),
                        false,
                        e.ins_addr_opt(),
                        e.stmt_idx_opt(),
                        false,
                    );
                }
                LocalEdit::Call { from, fall, edge } => {
                    let &(target, callee) = callees.next().expect("one callee per call");
                    let confirmed = callee.returning == Some(true);
                    let ret = fall.filter(|_| confirmed).map(addr);
                    ops.g.register_new_call(addr(from), target, ret);
                    ops.call_registered(
                        ids[from as usize],
                        (NodeKind::Func, target, 0, false),
                        edge.stmt_idx_opt(),
                        edge.ins_addr_opt(),
                        false,
                    );
                    let Some(to) = fall.filter(|_| callee.returning != Some(false)) else {
                        continue;
                    };
                    // An unconfirmed fake return only inserts a graph
                    // vertex. Registration waits for its first local use.
                    let dst = if confirmed {
                        ensure(&mut ops, ids, to)
                    } else {
                        let slot = &mut ids[to as usize];
                        if *slot == UNSEEN {
                            *slot = GRAPH_ONLY;
                        }
                        ops.graph_node(spec(to))
                    };
                    ops.fakeret_registered(ids[from as usize], dst, Some(confirmed), false);
                }
            }
        }
        debug_assert!(callees.next().is_none());
        debug_assert!(
            ids.iter()
                .enumerate()
                .all(|(i, &id)| id >= GRAPH_ONLY || ops.g.local_at(order[i].1) == Some(id))
        );
    }
}

/// The worker already looks up every call target. Carry the dense
/// record index in the space beside its status. If a registered head
/// changes, use it to check the current key and return status.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Callee {
    row: u32,
    returning: Option<bool>,
}

/// Snapshot the builder's existing address index. A missing row or
/// an entry that does not own itself is ineligible. An eligible entry
/// with an unknown return status still permits a speculative call.
#[derive(Default)]
struct Callees {
    slots: FunctionSlots,
    statuses: Vec<Option<Option<bool>>>,
}

impl Callees {
    fn get(&self, addr: u64) -> Option<Callee> {
        let row = self.slots.lookup(addr)?;
        Some(Callee {
            row: u32::try_from(row).ok()?,
            returning: self.statuses[row]?,
        })
    }
}

/// All speculative reads are of plain Rust data.
struct Walk<'a> {
    rows: &'a WalkRows<Jk>,
    returns: &'a ScanAddresses,
    known: &'a ScanAddresses,
    head_revision: u64,
    targets: &'a Callees,
    hooks: &'a FxHashMap<u64, u32>,
    first_hook: u64,
    syscall_from: Option<u64>,
    sections: Option<&'a crate::cfg::scan::Snapshot>,
}

pub(super) struct Built {
    graph: Box<FunctionGraph>,
    processed: usize,
    head_revision: u64,
    blocks: Order,
    calls: SmallVec<[(u64, Callee); 2]>,
    tail: Option<(u64, WalkBlock)>,
}

// Keep each plan in its input slot alongside the ID hints from the
// graph. Only a tail that runs ahead of its own start needs to search
// for an ID. Its scan is bounded by GROUP and touches just the hints.
#[derive(Default)]
pub(super) struct Plans {
    ids: Vec<Option<u64>>,
    slots: Vec<Option<Built>>,
}
impl Plans {
    fn take_at(&mut self, pos: usize, id: u64) -> Option<Built> {
        if self.ids.get(pos) == Some(&Some(id)) {
            self.slots[pos].take()
        } else {
            None
        }
    }
    pub(super) fn take(&mut self, id: u64) -> Option<Built> {
        let pos = self.ids.iter().position(|&hint| hint == Some(id))?;
        self.slots[pos].take()
    }
}

impl Walk<'_> {
    fn submit<'a>(
        &'a self,
        scope: &rayon::ScopeFifo<'a>,
        keys: &'a [Key],
        ids: Option<Vec<Option<u64>>>,
    ) -> std::sync::mpsc::Receiver<Plans> {
        let (tx, rx) = std::sync::mpsc::channel();
        if let Some(ids) = ids {
            scope.spawn_fifo(move |_| {
                let Some(view) = self.rows.view() else {
                    return;
                };
                let mut edits = Scratch::default();
                let mut spare = 0;
                let slots = keys
                    .iter()
                    .zip(&ids)
                    .map(|(&(addr, _), &id)| {
                        spare += PER_START;
                        let plan = self.build(&view, addr, id?, &mut edits, spare.min(LIMIT))?;
                        spare -= plan.blocks.len();
                        Some(plan)
                    })
                    .collect();
                drop(view);
                let _ = tx.send(Plans { ids, slots });
            });
        }
        rx
    }
    fn plain(&self, block: WalkBlock) -> Option<NodeSpec> {
        let addr = block.addr;
        if block.first_thumb != Some(false)
            || self.syscall_from.is_some_and(|start| addr >= start)
            || addr >= self.first_hook && self.hooks.contains_key(&addr)
        {
            return None;
        }
        Some((
            NodeKind::Block,
            addr,
            u32::try_from(block.key().1).ok()?,
            false,
        ))
    }
    fn local(
        blocks: &mut Discoveries<'_>,
        next: &OutEdge,
        size: u32,
        sizes: &mut Vec<u32>,
    ) -> Option<u16> {
        let pos = blocks.claim(next.dst, next.block.addr)?;
        if pos as usize == sizes.len() {
            sizes.push(size);
        }
        debug_assert_eq!(sizes[pos as usize], size);
        Some(pos)
    }

    fn local_edits(
        &self,
        edges: &[OutEdge],
        source: u16,
        blocks: &mut Discoveries<'_>,
        calls: &mut SmallVec<[(u64, Callee); 2]>,
        edits: &mut Vec<LocalEdit>,
        sizes: &mut Vec<u32>,
    ) -> Option<Transfer> {
        let addr = blocks.order[source as usize].1;
        let (start, owner) = blocks.order[0];
        if let Some(call) = edges.first().filter(|e| e.jk == Jk::Call) {
            // A plain call to a registered function always records the
            // call. The callee status decides whether its local return
            // edge is immediate, unconfirmed or omitted entirely.
            let target = call.block.addr;
            let callee = self.targets.get(target)?;
            let fall = if let Some(next) = edges.get(1) {
                if next.jk != Jk::FakeRet
                    || next.block.addr != addr.wrapping_add(u64::from(sizes[source as usize]))
                {
                    return None;
                }
                let to = self.plain(next.block)?;
                if to.1 == owner || self.known.contains(&to.1) {
                    return None;
                }
                Some(Self::local(blocks, next, to.2, sizes)?)
            } else {
                None
            };
            calls.push((target, callee));
            edits.push(LocalEdit::Call {
                from: source,
                fall,
                edge: call.rec,
            });
        } else {
            for e in edges {
                if e.jk != Jk::Boring
                    || self
                        .sections
                        .is_some_and(|s| !s.addrs_belong_to_same_section(addr, e.block.addr))
                {
                    return None;
                }
                let spec = self.plain(e.block)?;
                if spec.1 == owner || self.known.contains(&spec.1) {
                    // Preserve the original no-alias rule on an edge
                    // to the entry. A fork requires ordered traversal.
                    return (edges.len() == 1 && (spec.1 != owner || e.dst == start))
                        .then_some(Transfer::Tail(spec));
                }
                let to = Self::local(blocks, e, spec.2, sizes)?;
                edits.push(LocalEdit::Transition(source, to, e.rec));
            }
        }
        Some(Transfer::Local)
    }

    fn build(
        &self,
        view: &crate::cfg::graph::WalkView<'_, Jk>,
        owner: u64,
        start: u64,
        scratch: &mut Scratch,
        limit: usize,
    ) -> Option<Built> {
        // A single scratch vector serves all starts in this bounded
        // group. Allocation of the graph waits for the final counts.
        let edits = &mut scratch.edits;
        edits.clear();
        let sizes = &mut scratch.sizes;
        sizes.clear();
        let mut needs_local = [0u64; LIMIT.div_ceil(64)];
        needs_local[0] = 1;
        let mut edge_count = 0usize;
        let mut tail = None;
        let mut calls = SmallVec::new();
        let mut blocks = Discoveries::new(start, owner, limit, &mut scratch.positions);
        let mut edges = SmallVec::<[OutEdge; 2]>::new();
        let mut i = 0;
        while i < blocks.order.len() {
            let (id, addr) = blocks.order[i];
            if i == 0 {
                let entry = self.plain(view.preview(id, &mut edges)?)?;
                if entry.1 != addr {
                    return None;
                }
                sizes.push(entry.2);
            } else if view.preview_outgoing(id, &mut edges).is_none() {
                // local_edits checked the block when it was discovered.
                break;
            }
            let mark = blocks.order.len();
            let before = edits.len();
            let source = i as u16;
            // Ordinary incoming edges already registered their target.
            // Only the entry and an unconfirmed or absent fake return
            // may still require a local when the block is dequeued.
            if needs_local[i / 64] & (1u64 << (i % 64)) != 0 {
                edits.push(LocalEdit::Ensure(source));
            }
            if self.returns.contains(&addr) {
                edits.push(LocalEdit::Return(source));
            }
            // Leave the first block that needs ordered processing on
            // the FIFO. Discard its incomplete edit and discovery tail.
            match self.local_edits(&edges, source, &mut blocks, &mut calls, edits, sizes) {
                None => {
                    blocks.order.truncate(mark);
                    edits.truncate(before);
                    break;
                }
                Some(Transfer::Tail(to)) => {
                    let edge = edges[0];
                    tail = Some((edge.dst, edge.block, to, edge.rec));
                    edge_count += 1;
                    i += 1;
                    break;
                }
                Some(Transfer::Local) => (),
            }
            if blocks.order.len() > mark
                && edges[0].jk == Jk::Call
                && calls.last()?.1.returning != Some(true)
            {
                needs_local[mark / 64] |= 1u64 << (mark % 64);
            }
            edge_count += edges.len();
            i += 1;
        }
        if i == 0 {
            return None;
        }
        let order = blocks.order;
        let mut graph = Box::new(FunctionGraph::new(owner));
        let outside = usize::from(tail.is_some_and(|(_, block, ..)| block.addr != owner));
        graph.reserve_walk(order.len(), edge_count, calls.len(), outside);
        scratch.apply(&mut graph, &order, &calls);
        let tail = tail.map(|(id, block, to, edge)| {
            // The last dequeued block is already local. A jump to the
            // entry first marks an outside endpoint, then overwrites
            // that same edge with the local transition.
            let mut ops = FuncOps {
                rec: &mut (),
                g: &mut *graph,
            };
            let src = scratch.ids[i - 1];
            let dst = if to.1 == owner {
                let entry = scratch.ids[0];
                ops.transit_registered(src, Some(entry), true, None, None, false);
                entry
            } else {
                ops.register(false, to)
            };
            ops.transit_registered(
                src,
                Some(dst),
                to.1 != owner,
                edge.ins_addr_opt(),
                edge.stmt_idx_opt(),
                false,
            );
            (id, block)
        });
        Some(Built {
            graph,
            blocks: order,
            calls,
            processed: i,
            head_revision: self.head_revision,
            tail,
        })
    }
}

// A head is either already registered and untouched, or completely
// new. Never reorder metadata copies for a partially registered function.
fn eligible(mapped: Option<u64>, head: Option<&BuildRecord>, addr: u64) -> bool {
    match (mapped, head) {
        (None, None) => true,
        (Some(owner), Some(f)) => {
            owner == addr && f.graph.is_none() && !f.submitted && f.edits.is_empty()
        }
        _ => false,
    }
}

impl FunctionsBuilder {
    pub(super) fn commit_walk(
        &mut self,
        py: Python<'_>,
        rows: &WalkRows<Jk>,
        built: Built,
        id: u64,
        queue: &mut VecDeque<Visit>,
    ) -> PyResult<bool> {
        let (start, owner) = built.blocks[0];
        debug_assert_eq!(id, start);
        debug_assert!(self.traversed.contains(start));
        let mapped = self.b2f.get(&owner);
        let index = self.store.slots.lookup(owner);
        let existing = index.map(|i| &self.store.funcs[i]);
        if !eligible(mapped, existing, owner) {
            // A preceding outside transition may just have registered a
            // new plain head. It is the exact first edit the worker made.
            if mapped != Some(owner)
                || !existing.is_some_and(|r| {
                    self.batch
                        .as_ref()
                        .is_some_and(|b| b.only_head(r, owner, built.graph.block_size(owner)))
                })
            {
                return Ok(false);
            }
        }
        // The ordered path for an earlier start could have entered a
        // shared tail, created a function or invoked a callback.
        let known = self.known.borrow(py);
        // Walk::local_edits already excluded every address in the snapshot.
        // A changed (or saturated) revision requires a live membership
        // check. Traversal and ownership always need live validation.
        let recheck = known.head_revision == u64::MAX || known.head_revision != built.head_revision;
        if built.blocks[1..].iter().any(|&(id, addr)| {
            self.traversed.contains(id)
                || self.b2f.contains_key(&addr)
                || (recheck && known.contains(addr))
        }) {
            return Ok(false);
        }
        // An existing head records a tail call. A first transfer to
        // an unmapped known head registers it *after* the transition,
        // without recording a tail call. Recheck both possibilities
        // here because earlier walks may have changed ownership.
        let register_tail = if let Some((_, block)) = built.tail
            && block.addr != owner
        {
            match self.b2f.get(&block.addr) {
                Some(head) if head == block.addr && self.has_func(head) => false,
                None if known.contains(block.addr) => true,
                _ => return Ok(false),
            }
        } else {
            false
        };
        drop(known);
        // Every worker call refers to a previously mapped head.
        // New owners cannot affect it. Republishing a head
        // (including a return-status update) enables precise checks again.
        let intact = || {
            built.calls.iter().all(|&(dst, callee)| {
                self.b2f.get(&dst) == Some(dst)
                    && self
                        .store
                        .funcs
                        .get(callee.row as usize)
                        .is_some_and(|f| f.addr == dst && f.returning == callee.returning)
            })
        };
        if self.b2f.unchanged_heads() {
            debug_assert!(intact());
        } else if !intact() {
            return Ok(false);
        }
        if !rows.accept(&built.blocks[..built.processed]) {
            return Ok(false);
        }
        // We hold the builder through validation and publication. The
        // call edits below never change function record positions.
        let index = if let Some(i) = index {
            i
        } else {
            // The worker already applied the local head edit. For a new,
            // plain non-syscall head this is the rest of register_owner,
            // including callgraph insertion and ordered metadata events.
            debug_assert!(self.store.slots.lookup(owner).is_none());
            let row = self.create_func(py, owner)?;
            self.publish_predetermined(py, owner, row)?;
            row
        };
        // Mark the outstanding FIFO too. They were registered by local
        // incoming edges but are not counted or touched until dequeued.
        debug_assert!(queue.is_empty());

        self.traversed.count += built.processed;
        for (i, (id, addr)) in built.blocks.into_iter().enumerate() {
            if i >= built.processed {
                queue.push_back(Visit { id, local: None });
            }
            if i != 0 {
                let fresh = self.traversed.mark(id);
                debug_assert!(fresh);
                self.b2f.insert_new(addr, owner);
            }
        }
        for (dst, callee) in built.calls {
            self.record_call(CallEdit::call(owner, dst, index, callee.row));
        }
        let rec = &mut self.store.funcs[index];
        // The batch will skip the consumed head (or process any new edits).
        rec.edits = graph_batch::EditList::default();
        rec.graph = Some(StoredGraph::Private(built.graph));
        if let Some((target, block)) = built.tail {
            if !register_tail {
                self.tail_calls.push(block.addr);
            }
            self.record_call(CallEdit::Edge(owner, block.addr, CG_TRANSITION));
            if register_tail {
                // The checked target is neither this head nor one of
                // its interior blocks. Publishing those cannot claim it.
                self.register_unowned(py, block, false)?;
            }
            self.traversed.enqueue(target, None, queue);
        }
        Ok(true)
    }

    pub(super) fn independent(
        &mut self,
        py: Python<'_>,
        starts: &[Key],
        returns: &ScanAddresses,
        rows: &WalkRows<Jk>,
        queue: &mut VecDeque<Visit>,
        edges: &mut SmallVec<[OutEdge; 2]>,
    ) -> PyResult<()> {
        let pool = crate::cfg::parallel::pool().unwrap();

        // Do not share borrowed Python records with speculative tasks.
        // The initial entry and callee snapshots are hints. Ordered
        // publication still validates all assumptions on the live maps.
        let hooks = self.hooks.clone();
        let snap = self
            .snapshot
            .as_ref()
            .map(|s| s.bind(py).get().inner.clone());
        let (mut known, head_revision) = {
            let current = self.known.borrow(py);
            (current.head_addresses().into_owned(), current.head_revision)
        };
        if let Some(s) = &snap
            && s.hot_code.start < s.hot_code.end
            && s.hot_code.end - s.hot_code.start <= 64 * 1024 * 1024
        {
            known.enable_dense(s.hot_code.start, s.hot_code.end);
        }
        let targets = Callees {
            slots: self.store.slots.clone(),
            statuses: self
                .store
                .funcs
                .iter()
                .map(|f| {
                    if self.b2f.get(&f.addr) != Some(f.addr) {
                        return None;
                    }
                    known.insert(f.addr);
                    Some(f.returning)
                })
                .collect(),
        };
        // Only this exclusive scope can commit these plans. Workers
        // read the immutable targets while the main thread tracks changes.
        self.b2f.start_snapshot();
        let walk = Walk {
            rows,
            returns,
            known: &known,
            head_revision,
            targets: &targets,
            hooks: &hooks,
            first_hook: self.first_hook,
            syscall_from: self.syscall_from,
            sections: if self.skip_unmapped_addrs {
                snap.as_deref()
            } else {
                None
            },
        };
        let graph = self.graph.clone_ref(py);
        // One small, contiguous group per task. A slow group can hold
        // up publication, but never a worker preparing another group.
        // Bound the total speculative input to 2048 starts. Scope exit
        // joins the workers on cancellation and on callback errors.
        let ahead = (pool.current_num_threads() + 2).min(8);
        pool.in_place_scope_fifo(|scope| -> PyResult<()> {
            let enqueue = |keys| -> PyResult<_> {
                let ids = graph
                    .bind(py)
                    .get()
                    .with_store(|s| Ok(s.walk_start_ids(rows, keys)))?;
                Ok((keys, walk.submit(scope, keys, ids)))
            };
            let mut groups = starts.chunks(GROUP);
            let mut pending = VecDeque::with_capacity(ahead);
            for keys in groups.by_ref().take(ahead) {
                pending.push_back(enqueue(keys)?);
            }
            while let Some((keys, rx)) = pending.pop_front() {
                let mut plans = rx.recv().unwrap_or_default();
                if let Some(next) = groups.next() {
                    pending.push_back(enqueue(next)?);
                }
                for (i, &key) in keys.iter().enumerate() {
                    let hint = plans.ids.get(i).copied().flatten();
                    let id = match hint {
                        Some(id) if rows.touch(id) => id,
                        _ => self
                            .find_node(py, key)?
                            .ok_or_else(|| PyKeyError::new_err(format!("no CFG node {key:?}")))?,
                    };
                    debug_assert!(queue.is_empty());
                    if !self.traversed.mark(id) {
                        continue;
                    }
                    // Commit a planned start in discovery order without
                    // a queue round trip. A previous tail may already
                    // have consumed the plan, or changed the node ID.
                    if let Some(plan) = plans.take_at(i, id)
                        && self.commit_walk(py, rows, plan, id, queue)?
                    {
                        if queue.is_empty() {
                            continue;
                        }
                    } else {
                        queue.push_back(Visit { id, local: None });
                    }
                    self.drain_bfs(py, returns, queue, edges, Some(rows), Some(&mut plans))?;
                }
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn builder(py: Python<'_>, graph: &Py<CfgGraph>) -> FunctionsBuilder {
        let known = Py::new(py, RecoveryFunctions::new()).unwrap();
        let mut b = FunctionsBuilder::new(
            py,
            graph.clone_ref(py),
            known,
            Default::default(),
            None,
            py.None(),
            py.None(),
            py.None(),
            None,
            py.None(),
            false,
            false,
        )
        .unwrap();
        b.batch = Some(Batch::default());
        b
    }

    #[test]
    fn longer_walk_checks_aliases_and_reuses_positions() {
        assert!(std::mem::size_of::<LocalEdit>() <= 24);
        let mut positions = Positions::default();
        let mut blocks = Discoveries::new(0, 0x1000, LIMIT, &mut positions);
        assert!(!blocks.order.spilled());
        for i in 1..LIMIT as u64 {
            assert_eq!(blocks.claim(i, 0x1000 + i * 8), Some(i as u16));
            assert!(blocks.claim(i + 1, 0x1000 + i * 8).is_none());
            blocks.claim(0, 0x1000).unwrap();
        }
        assert_eq!(blocks.order.len(), LIMIT);
        assert_eq!(blocks.claim(64, 0x1200), Some(64));
        assert!(blocks.claim(71, 0x1200).is_none());
        assert!(blocks.claim(1000, 0x9000).is_none());
        let mut blocks = Discoveries::new(1, 0, LIMIT, &mut positions);
        assert_eq!(blocks.claim(77, 0x1200), Some(1));
        assert_eq!(blocks.claim(64, 0x1200), None);
        positions.generation = u16::MAX;
        let mut blocks = Discoveries::new(1, 0, 2, &mut positions);
        assert_eq!(blocks.claim(2, 0x1200), Some(1));
        assert_eq!(blocks.claim(2, 0x1200), Some(1));
        assert_eq!(blocks.claim(3, 0x1210), None);
    }

    #[test]
    fn walk_commits_existing_head_and_resumes_fifo() {
        if crate::cfg::parallel::pool().is_none() {
            return;
        }
        Python::initialize();
        Python::attach(|py| {
            for (tail, unmapped) in [
                (None, false),
                (Some(0x10), false),
                (Some(0x40), false),
                (Some(0x40), true),
            ] {
                let graph = Py::new(py, CfgGraph::new(4).unwrap()).unwrap();
                let (entry, branch, end, other) = graph
                    .bind(py)
                    .get()
                    .with_store(|s| {
                        let entry = s.add_node(0x10, 5)?.0;
                        let branch = s.add_node(0x15, 2)?.0;
                        let end = s.add_node(0x17, 1)?.0;
                        let other = s.add_node(0x40, 5)?.0;
                        s.add_edge(entry, branch, 7, Some("Ijk_Boring"), Some(0x10), Some(3))?;
                        s.add_edge(branch, end, 7, Some("Ijk_Boring"), Some(0x15), Some(3))?;
                        // A return edge forces a handoff. A tail call must
                        // preserve the same ordering even when it targets
                        // the entry itself or an as-yet unvisited function.
                        let (dst, kind) = match tail {
                            None => (other, "Ijk_Ret"),
                            Some(0x10) => (entry, "Ijk_Boring"),
                            Some(_) => (other, "Ijk_Boring"),
                        };
                        s.add_edge(end, dst, 7, Some(kind), Some(0x17), Some(3))?;
                        Ok((entry, branch, end, other))
                    })
                    .unwrap();
                let mut returns = ScanAddresses::default();
                returns.insert(0x17);
                let run = |parallel: bool| {
                    let mut b = builder(py, &graph);
                    if unmapped {
                        b.known.borrow_mut(py).create(py, 0x40).unwrap();
                    } else if tail.is_some() {
                        b.add_predetermined(py, 0x40).unwrap();
                    }
                    // This entry was just registered by an earlier transition.
                    b.register_owner(
                        py,
                        0x10,
                        Snip::Spec((NodeKind::Block, 0x10, 5, false)),
                        false,
                    )
                    .unwrap();
                    let mut queue = VecDeque::new();
                    let mut edges = SmallVec::new();
                    if parallel {
                        let rows = graph
                            .bind(py)
                            .get()
                            .with_store(|s| Ok(s.prepare_walk(Jk::of)))
                            .unwrap()
                            .unwrap();
                        b.independent(
                            py,
                            &[(0x10, 5), (0x40, 5)],
                            &returns,
                            &rows,
                            &mut queue,
                            &mut edges,
                        )
                        .unwrap();
                        // The unflushed batch has no graph for an ordinary
                        // ordered walk yet. Check the prefix was actually used.
                        assert!(b.store.rec(0x10).unwrap().graph.is_some());
                        if tail.is_some() {
                            assert!(b.store.rec(0x10).unwrap().edits.is_empty());
                        }
                        graph
                            .bind(py)
                            .get()
                            .with_store(|s| {
                                s.finish_walk();
                                Ok(())
                            })
                            .unwrap();
                    } else {
                        for id in [entry, other] {
                            b.bfs(py, id, &returns, &mut queue, &mut edges, None)
                                .unwrap();
                        }
                    }
                    b.batch.take().unwrap().flush(py, &mut b.store).unwrap();
                    b.store.callgraph.finish();
                    assert!(queue.is_empty());
                    assert_eq!(b.traversed.count, 4);
                    for id in [entry, branch, end, other] {
                        assert!(b.traversed.contains(id));
                    }
                    assert_eq!(b.b2f.get(&0x17), Some(0x10));
                    let blobs = b
                        .store
                        .funcs
                        .iter()
                        .map(|f| {
                            (
                                f.addr,
                                f.graph
                                    .as_ref()
                                    .unwrap()
                                    .read(py)
                                    .unwrap()
                                    .encode()
                                    .unwrap(),
                            )
                        })
                        .collect::<Vec<_>>();
                    let called = tail.filter(|_| !unmapped);
                    assert_eq!(b.tail_calls, called.into_iter().collect::<Vec<_>>());
                    (blobs, b.updated_nonreturning, b.tail_calls)
                };
                assert_eq!(run(false), run(true));
            }
        });
    }

    #[test]
    fn terminal_transfer_matches_ordered_graph_and_fork_requires_handoff() {
        let mut graph = crate::cfg::graph::Store::new(4);
        let (entry, _) = graph.add_node(0x10, 5).unwrap();
        let (other, _) = graph.add_node(0x40, 7).unwrap();
        graph
            .add_edge(entry, other, 7, Some("Ijk_Boring"), Some(0x13), Some(4))
            .unwrap();
        let mut known = ScanAddresses::default();
        known.insert(0x40);
        let visit = |rows: &WalkRows<Jk>| {
            Walk {
                rows,
                returns: &ScanAddresses::default(),
                known: &known,
                head_revision: 0,
                targets: &Callees::default(),
                hooks: &FxHashMap::default(),
                first_hook: u64::MAX,
                syscall_from: None,
                sections: None,
            }
            .build(&rows.view()?, 0x10, entry, &mut Scratch::default(), LIMIT)
        };
        let Some(rows) = graph.prepare_walk(Jk::of) else {
            assert!(crate::cfg::parallel::pool().is_none());
            return;
        };
        let built = visit(&rows).unwrap();
        assert_eq!(built.blocks.as_slice(), [(entry, 0x10)]);
        assert_eq!(
            built.tail.map(|(id, block)| (id, block.addr)),
            Some((other, 0x40))
        );
        let mut expected = FunctionGraph::new(0x10);
        FuncOps {
            rec: &mut (),
            g: &mut expected,
        }
        .transit_to(
            (NodeKind::Block, 0x10, 5, false),
            Some((NodeKind::Block, 0x40, 7, false)),
            true,
            Some(0x13),
            Some(4),
            false,
        );
        assert_eq!(built.graph.encode().unwrap(), expected.encode().unwrap());

        let (local, _) = graph.add_node(0x15, 2).unwrap();
        graph
            .add_edge(entry, local, 7, Some("Ijk_Boring"), Some(0x13), Some(-2))
            .unwrap();
        assert!(visit(&graph.prepare_walk(Jk::of).unwrap()).is_none());
    }

    #[test]
    fn confirmed_call_and_diamond_match_ordered_graph() {
        let mut graph = crate::cfg::graph::Store::new(4);
        let (entry, _) = graph.add_node(0x10, 5).unwrap();
        let (branch, _) = graph.add_node(0x15, 3).unwrap();
        let (left, _) = graph.add_node(0x18, 4).unwrap();
        let (end, _) = graph.add_node(0x1c, 2).unwrap();
        let (callee, _) = graph.add_node(0x40, 5).unwrap();
        for (src, dst, kind, ins) in [
            (entry, callee, "Ijk_Call", 0x10),
            (entry, branch, "Ijk_FakeRet", 0x10),
            (branch, left, "Ijk_Boring", 0x15),
            (branch, end, "Ijk_Boring", 0x15),
            (left, end, "Ijk_Boring", 0x18),
        ] {
            graph
                .add_edge(src, dst, 7, Some(kind), Some(ins), Some(3))
                .unwrap();
        }
        let Some(rows) = graph.prepare_walk(Jk::of) else {
            assert!(crate::cfg::parallel::pool().is_none());
            return;
        };
        assert_eq!(
            graph
                .walk_start_ids(&rows, &[(0x10, 5), (0x40, 6)])
                .unwrap(),
            [Some(entry), None]
        );
        let mut owners = Owners::default();
        let mut records = IndexMap::default();
        for addr in [0x10, 0x40] {
            owners.insert(addr, addr);
            records.insert(
                addr,
                BuildRecord {
                    addr,
                    graph: None,
                    submitted: false,
                    edits: Default::default(),
                    is_plt: None,
                    is_syscall: false,
                    is_simprocedure: false,
                    returning: Some(true),
                },
            );
        }
        let mut returns = ScanAddresses::default();
        returns.insert(0x1c);
        let mut known = ScanAddresses::default();
        let hooks = FxHashMap::default();
        let try_walk =
            |known: &ScanAddresses,
             owners: &Owners,
             records: &IndexMap<u64, BuildRecord, FxBuildHasher>| {
                if !eligible(owners.get(&0x10), records.get(&0x10), 0x10) {
                    return None;
                }
                let mut targets = Callees::default();
                for (&addr, record) in records {
                    targets.slots.record(addr, targets.statuses.len());
                    targets.statuses.push(Some(record.returning));
                }
                Walk {
                    rows: &rows,
                    returns: &returns,
                    known,
                    head_revision: 0,
                    targets: &targets,
                    hooks: &hooks,
                    first_hook: u64::MAX,
                    syscall_from: None,
                    sections: None,
                }
                .build(&rows.view()?, 0x10, entry, &mut Scratch::default(), LIMIT)
            };
        let built = try_walk(&known, &owners, &records).unwrap();
        assert_eq!(
            built.blocks.as_slice(),
            [(entry, 0x10), (branch, 0x15), (left, 0x18), (end, 0x1c)]
        );
        assert_eq!(
            &built.calls[..],
            &[(
                0x40,
                Callee {
                    row: records.get_index_of(&0x40).unwrap() as u32,
                    returning: Some(true)
                }
            )]
        );
        let expected_graph = |status: Option<bool>| {
            let mut expected = FunctionGraph::new(0x10);
            let block = |a, n| (NodeKind::Block, a, n, false);
            Edit::Node(block(0x10, 5)).apply(&mut expected);
            Edit::Call {
                from: block(0x10, 5),
                target: 0x40,
                ret: (status == Some(true)).then_some(block(0x15, 3)),
                syscall: false,
                stmt: Some(3),
                ins: Some(0x10),
                outside: false,
            }
            .apply(&mut expected);
            if status.is_none() {
                Edit::FakeRet {
                    from: block(0x10, 5),
                    to: block(0x15, 3),
                    confirmed: Some(false),
                    outside: false,
                }
                .apply(&mut expected);
            }
            if status != Some(true) {
                Edit::EnsureLocal(block(0x15, 3)).apply(&mut expected);
            }
            for (from, to) in [
                (block(0x15, 3), block(0x18, 4)),
                (block(0x15, 3), block(0x1c, 2)),
                (block(0x18, 4), block(0x1c, 2)),
            ] {
                Edit::Transition {
                    from,
                    to,
                    outside: false,
                    ins: Some(from.1),
                    stmt: Some(3),
                    exception: false,
                }
                .apply(&mut expected);
            }
            Edit::Return(block(0x1c, 2)).apply(&mut expected);
            expected
        };
        let expected = expected_graph(Some(true));
        assert_eq!(built.graph.encode().unwrap(), expected.encode().unwrap());

        let old = records.shift_remove(&0x10).unwrap();
        owners.remove(&0x10);
        let first = try_walk(&known, &owners, &records).unwrap();
        assert_eq!(first.graph.encode().unwrap(), expected.encode().unwrap());
        records.insert(0x10, old);
        assert!(try_walk(&known, &owners, &records).is_none());
        owners.insert(0x10, 0x10);
        for status in [None, Some(false)] {
            records[&0x40].returning = status;
            let plan = try_walk(&known, &owners, &records).unwrap();
            assert_eq!(
                plan.graph.encode().unwrap(),
                expected_graph(status).encode().unwrap()
            );
        }
        records[&0x40].returning = Some(true);
        // A return status or an ownership decision may have changed
        // between submission and the first dequeue of this start.
        Python::initialize();
        Python::attach(|py| {
            let cfg = Py::new(py, CfgGraph::new(4).unwrap()).unwrap();
            let mut b = builder(py, &cfg);
            b.add_predetermined(py, 0x40).unwrap();
            assert!(b.traversed.mark(entry));
            let mut queue = VecDeque::new();
            let plan = || try_walk(&known, &owners, &records).unwrap();
            assert!(!b.commit_walk(py, &rows, plan(), entry, &mut queue).unwrap());
            assert!(!b.has_func(0x10));
            assert!(!b.traversed.contains(branch));
            b.store.rec_mut(0x40).unwrap().returning = Some(true);
            b.b2f.start_snapshot();
            b.b2f.insert(0x40, 0x10);
            assert!(!b.commit_walk(py, &rows, plan(), entry, &mut queue).unwrap());
            b.b2f.insert(0x40, 0x40);
            b.b2f.start_snapshot();
            // The worker saw no interior head. Simulate a callback that
            // adds one before the ordered builder reaches this entry.
            let stale = plan();
            assert_eq!(stale.head_revision, b.known.borrow(py).head_revision);
            b.known.borrow_mut(py).create(py, 0x1c).unwrap();
            assert!(!b.commit_walk(py, &rows, stale, entry, &mut queue).unwrap());
            assert!(b.known.borrow_mut(py).remove(0x1c));
            assert!(!b.has_func(0x10));
            assert!(!b.traversed.contains(branch));
            b.b2f.insert(0x1c, 0x40);
            assert!(!b.commit_walk(py, &rows, plan(), entry, &mut queue).unwrap());
            assert!(queue.is_empty());
            assert_eq!(b.traversed.count, 0);
            assert!(!b.traversed.contains(branch));
            assert_eq!(b.b2f.get(&0x1c), Some(0x40));
            assert!(!b.has_func(0x10));
        });
        known.insert(0x1c);
        let prefix = try_walk(&known, &owners, &records).unwrap();
        assert_eq!(prefix.processed, 1);
        assert_eq!(prefix.blocks.as_slice(), [(entry, 0x10), (branch, 0x15)]);
        graph.remove_edge(branch, left).unwrap();
        assert!(!rows.accept(&built.blocks));
        // An old traversal cannot reuse IDs resolved for a later one.
        let fresh = graph.prepare_walk(Jk::of).unwrap();
        assert!(graph.walk_start_ids(&rows, &[(0x10, 5)]).is_none());
        assert!(!rows.touch(entry));
        assert_eq!(
            graph.walk_start_ids(&fresh, &[(0x10, 5)]).unwrap(),
            [Some(entry)]
        );
        assert!(fresh.touch(entry));
    }
}
