//! The BFS decides ownership and the callgraph in order. Graph edits for different
//! functions commute. Group them by owner, retaining BFS order within each function.

use super::StoredGraph;
use pyo3::prelude::*;
use rayon::prelude::*;
use std::sync::{Mutex, mpsc};

use super::{BuildStore, CallGraph, FunctionGraph, FunctionsBuilder, NodeKind, NodeSpec};
use crate::cfg::parallel::ScanTable;
use crate::recovery_functions::{CG_CALL, FuncOps};

// Bound temporary storage even when a single BFS reaches most of the binary.
const BATCH_SIZE: usize = 64 * 1024;

/// Ownership never depends on the new callgraph. One worker can maintain
/// its two ordered adjacency indexes while the caller continues the BFS.
pub(crate) enum CallEdit {
    Node(u64),
    Edge(u64, u64, u8),
    // A completed walk already knows both function positions. Use the
    // shared address prefix to carry both hints in a normal edit slot.
    Call {
        high: u32,
        from: u32,
        to: u32,
        src: u32,
        dst: u32,
    },
}

impl CallEdit {
    pub(super) fn call(from: u64, to: u64, source: usize, dst: u32) -> Self {
        if from >> 32 == to >> 32
            && let Ok(src) = u32::try_from(source)
        {
            Self::Call {
                high: (from >> 32) as u32,
                from: from as u32,
                to: to as u32,
                src,
                dst,
            }
        } else {
            Self::Edge(from, to, CG_CALL)
        }
    }
}

impl ScanTable for CallGraph {
    type Item = CallEdit;

    fn append(&mut self, edit: CallEdit) {
        match edit {
            CallEdit::Node(addr) => self.add_node(addr),
            CallEdit::Edge(from, to, kind) => {
                self.add_edge(from, to, kind);
            }
            CallEdit::Call {
                high,
                from,
                to,
                src,
                dst,
            } => {
                // An earlier edge can insert a node before its function
                // is created. Always check both addresses in add_edge_at.
                let base = u64::from(high) << 32;
                self.add_edge_at(
                    base | u64::from(from),
                    base | u64::from(to),
                    CG_CALL,
                    src as usize,
                    dst as usize,
                );
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Edit {
    Node(NodeSpec),
    EnsureLocal(NodeSpec),
    Return(NodeSpec),
    Call {
        from: NodeSpec,
        target: u64,
        ret: Option<NodeSpec>,
        syscall: bool,
        stmt: Option<i64>,
        ins: Option<u64>,
        outside: bool,
    },
    FakeRet {
        from: NodeSpec,
        to: NodeSpec,
        confirmed: Option<bool>,
        outside: bool,
    },
    Transition {
        from: NodeSpec,
        to: NodeSpec,
        outside: bool,
        ins: Option<u64>,
        stmt: Option<i64>,
        exception: bool,
    },
}

impl Edit {
    pub(super) fn apply(self, g: &mut FunctionGraph) {
        let mut ops = FuncOps { rec: &mut (), g };
        match self {
            Self::EnsureLocal(spec) => {
                if !ops.g.is_local(spec.1) {
                    ops.register(true, spec);
                }
            }
            Self::Node(spec) => {
                ops.register(true, spec);
            }
            Self::Return(spec) => ops.add_return_site(spec),
            Self::Call {
                from,
                target,
                ret,
                syscall,
                stmt,
                ins,
                outside,
            } => {
                ops.g.add_call_site(from.1, Some(target), ret.map(|n| n.1));
                // The builder supplies a return snippet only when it will
                // confirm the edge immediately. Create that edge once,
                // after the call, with its final attributes.
                ops.call_to(
                    from,
                    (NodeKind::Func, target, 0, false),
                    None,
                    stmt,
                    ins,
                    outside,
                    syscall,
                );
                if outside {
                    ops.add_retout_site(from);
                }
                if let Some(ret) = ret {
                    ops.fakeret_to(from, ret, Some(true), outside);
                }
            }
            Self::FakeRet {
                from,
                to,
                confirmed,
                outside,
            } => {
                ops.fakeret_to(from, to, confirmed, outside);
            }
            Self::Transition {
                from,
                to,
                outside,
                ins,
                stmt,
                exception,
            } => {
                ops.transit_to(from, Some(to), outside, ins, stmt, exception);
            }
        }
    }
}

// The traversal emits edits in BFS order. Most runs are short and
// adjacent. Link them by index in one reusable, bounded batch buffer
// so an owner needs no heap allocation when its first edge arrives.
#[derive(Default, Clone, Copy)]
pub(super) struct EditList {
    first: u32,
    last: u32,
    len: u32,
    calls: u32,
    edges: u32,
}
// Each edit crosses from the traversal thread to a worker. Keep two
// ordinary links per cache line. For an unusual block, instruction or
// statement index the original edit is retained in full.
enum Record {
    Node(NodeSpec),
    Ensure(NodeSpec),
    Return(NodeSpec),
    Call {
        from: u64,
        target: u64,
        stmt: i16,
        size: u8,
        offset: u8,
        ret_size: u8,
        outside: bool,
    },
    Transition {
        from: u64,
        to: u64,
        stmt: i16,
        size: u8,
        offset: u8,
        dst_size: u8,
        outside: bool,
        exception: bool,
    },
    FakeRet {
        from: u64,
        to: u64,
        size: u8,
        dst_size: u8,
        confirmed: Option<bool>,
        outside: bool,
    },
    Other(Box<Edit>),
}
impl Record {
    fn narrow(edit: Edit) -> Option<Self> {
        let plain = |(kind, addr, size, thumb): NodeSpec| {
            (kind == NodeKind::Block && !thumb).then_some((addr, u8::try_from(size).ok()?))
        };
        Some(match edit {
            Edit::Node(n) => Self::Node(n),
            Edit::EnsureLocal(n) => Self::Ensure(n),
            Edit::Return(n) => Self::Return(n),
            Edit::Call {
                from,
                target,
                ret,
                syscall: false,
                stmt,
                ins,
                outside,
            } => {
                let (from, size) = plain(from)?;
                let ret_size = if let Some(n) = ret {
                    let (to, n) = plain(n)?;
                    if n == 0 || from.wrapping_add(size.into()) != to {
                        return None;
                    }
                    n
                } else {
                    0
                };
                Self::Call {
                    from,
                    target,
                    stmt: i16::try_from(stmt?).ok()?,
                    size,
                    offset: u8::try_from(ins?.wrapping_sub(from)).ok()?,
                    ret_size,
                    outside,
                }
            }
            Edit::Call { .. } => return None,
            Edit::Transition {
                from,
                to,
                outside,
                ins,
                stmt,
                exception,
            } => {
                let (from, size) = plain(from)?;
                let (to, dst_size) = plain(to)?;
                Self::Transition {
                    from,
                    to,
                    stmt: i16::try_from(stmt?).ok()?,
                    size,
                    offset: u8::try_from(ins?.wrapping_sub(from)).ok()?,
                    dst_size,
                    outside,
                    exception,
                }
            }
            Edit::FakeRet {
                from,
                to,
                confirmed,
                outside,
            } => {
                let (from, size) = plain(from)?;
                let (to, dst_size) = plain(to)?;
                Self::FakeRet {
                    from,
                    to,
                    size,
                    dst_size,
                    confirmed,
                    outside,
                }
            }
        })
    }
    fn encode(edit: Edit) -> Self {
        Self::narrow(edit).unwrap_or_else(|| Self::Other(Box::new(edit)))
    }
    fn decode(&self) -> Edit {
        let block = |a, n: u8| (NodeKind::Block, a, u32::from(n), false);
        match *self {
            Self::Node(n) => Edit::Node(n),
            Self::Ensure(n) => Edit::EnsureLocal(n),
            Self::Return(n) => Edit::Return(n),
            Self::Call {
                from,
                target,
                stmt,
                size,
                offset,
                ret_size,
                outside,
            } => Edit::Call {
                from: block(from, size),
                target,
                stmt: Some(stmt.into()),
                ins: Some(from.wrapping_add(offset.into())),
                ret: (ret_size != 0).then(|| block(from.wrapping_add(size.into()), ret_size)),
                outside,
                syscall: false,
            },
            Self::Transition {
                from,
                to,
                stmt,
                size,
                offset,
                dst_size,
                outside,
                exception,
            } => Edit::Transition {
                from: block(from, size),
                to: block(to, dst_size),
                stmt: Some(stmt.into()),
                ins: Some(from.wrapping_add(offset.into())),
                outside,
                exception,
            },
            Self::FakeRet {
                from,
                to,
                size,
                dst_size,
                confirmed,
                outside,
            } => Edit::FakeRet {
                from: block(from, size),
                to: block(to, dst_size),
                confirmed,
                outside,
            },
            Self::Other(ref edit) => **edit,
        }
    }
}
struct Item {
    edit: Record,
    next: u32,
}
impl EditList {
    pub(super) fn is_empty(self) -> bool {
        self.len == 0
    }
    fn append(&mut self, buffer: &mut Vec<Item>, edit: Edit) {
        let index = buffer.len() as u32;
        if self.len == 0 {
            self.first = index;
        } else {
            buffer[self.last as usize].next = index;
        }
        self.last = index;
        self.len += 1;
        self.edges += match edit {
            Edit::Call { ret, .. } => {
                self.calls += 1;
                1 + u32::from(ret.is_some())
            }
            Edit::Transition { .. } | Edit::FakeRet { .. } => 1,
            _ => 0,
        };
        buffer.push(Item {
            edit: Record::encode(edit),
            next: 0,
        });
    }

    fn apply(self, buffer: &[Item], graph: &mut FunctionGraph) {
        if graph.local_count() == 0 {
            graph.reserve_edits(self.edges as usize, self.calls as usize);
        }
        let mut i = self.first;
        for _ in 0..self.len {
            let item = &buffer[i as usize];
            item.edit.decode().apply(graph);
            i = item.next;
        }
    }
}

struct Work {
    index: usize,
    addr: u64,
    graph: Option<Box<FunctionGraph>>,
    edits: EditList,
}

impl Work {
    fn apply(&mut self, items: &[Item]) {
        let graph = self
            .graph
            .get_or_insert_with(|| Box::new(FunctionGraph::new(self.addr)));
        self.edits.apply(items, graph);
    }
}

#[derive(Default)]
struct Buffer {
    items: Vec<Item>,
    graphs: Vec<Work>,
}

type Running = Mutex<mpsc::Receiver<std::thread::Result<Buffer>>>;

#[derive(Default)]
pub(super) struct Batch {
    touched: Vec<usize>,
    last_owner: usize,
    items: Vec<Item>,
    calls: Vec<CallEdit>,
    running: Option<Running>,
    spare: Buffer,
}

impl Batch {
    pub(super) fn only_head(&self, rec: &super::BuildRecord, addr: u64, size: Option<u32>) -> bool {
        !rec.submitted
            && rec.graph.is_none()
            && rec.edits.len == 1
            && matches!(self.items[rec.edits.first as usize].edit.decode(),
              Edit::Node((NodeKind::Block,a,n,false)) if addr==a && size==Some(n))
    }

    fn send_calls(&mut self, store: &mut BuildStore) {
        if let Some(pool) = crate::cfg::parallel::pool() {
            store.callgraph.enqueue(pool, &mut self.calls);
        } else {
            for edit in self.calls.drain(..) {
                store.callgraph.append(edit);
            }
        }
    }

    fn join(&mut self, store: &mut BuildStore) {
        if let Some(rx) = self.running.take() {
            let result = rx
                .into_inner()
                .unwrap()
                .recv()
                .expect("function graph worker");
            self.spare = result.unwrap_or_else(|p| std::panic::resume_unwind(p));
            self.restore(store);
        }
    }

    fn restore(&mut self, store: &mut BuildStore) {
        for work in self.spare.graphs.drain(..) {
            let rec = &mut store.funcs[work.index];
            debug_assert!(rec.graph.is_none());
            rec.graph = Some(StoredGraph::Private(work.graph.expect("built graph")));
        }
        self.spare.items.clear();
    }

    /// Submit only private graphs. The next batch can decide its owners,
    /// register callees and append edits without reading the previous
    /// graphs. Rejoin before any graph read, next submission or return.
    fn submit(&mut self, py: Python<'_>, store: &mut BuildStore) -> PyResult<()> {
        self.send_calls(store);
        self.join(store);
        if self.items.is_empty() {
            self.touched.clear();
            return Ok(());
        }
        let spare = &mut self.spare;
        spare.graphs.reserve(self.touched.len());
        // A Python observer may retain graphs from an earlier traversal.
        // Apply their edits in place before moving any private graph.
        for &index in &self.touched {
            let rec = &mut store.funcs[index];
            if rec.edits.len != 0
                && let Some(graph @ StoredGraph::Shared(_)) = &mut rec.graph
            {
                let mut g = graph.write(py)?;
                std::mem::take(&mut rec.edits).apply(&self.items, &mut g);
            }
        }
        for index in self.touched.drain(..) {
            let rec = &mut store.funcs[index];
            let addr = rec.addr;
            if rec.edits.len != 0 {
                rec.submitted = true;
                let graph = match rec.graph.take() {
                    Some(StoredGraph::Shared(_)) => unreachable!(),
                    Some(StoredGraph::Private(g)) => Some(g),
                    None => None,
                };
                spare.graphs.push(Work {
                    index,
                    addr,
                    graph,
                    edits: std::mem::take(&mut rec.edits),
                });
            }
        }
        std::mem::swap(&mut self.items, &mut spare.items);
        if spare.graphs.len() < 8 || spare.items.len() < 1024 {
            for work in &mut spare.graphs {
                work.apply(&spare.items);
            }
            self.restore(store);
        } else {
            let mut buffer = std::mem::take(spare);
            let (tx, rx) = mpsc::channel();
            crate::cfg::parallel::pool().unwrap().spawn_fifo(move || {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                    buffer
                        .graphs
                        .par_iter_mut()
                        .for_each(|w| w.apply(&buffer.items));
                    buffer
                }));
                let _ = tx.send(result);
            });
            self.running = Some(Mutex::new(rx));
        }
        Ok(())
    }

    pub(super) fn flush(&mut self, py: Python<'_>, store: &mut BuildStore) -> PyResult<()> {
        self.submit(py, store)?;
        self.join(store);
        Ok(())
    }
}
impl FunctionsBuilder {
    pub(super) fn record_call(&mut self, edit: CallEdit) {
        if let Some(batch) = &mut self.batch {
            batch.calls.push(edit);
            if batch.calls.len() >= 8192 {
                batch.send_calls(&mut self.store);
            }
        } else {
            self.store.callgraph.append(edit);
        }
    }

    pub(super) fn is_local(&mut self, py: Python<'_>, func: u64, addr: u64) -> PyResult<bool> {
        if let Some(batch) = &mut self.batch {
            batch.join(&mut self.store);
        }
        let rec = self.store.rec_mut(func)?;
        if let Some(batch) = &mut self.batch
            && rec.edits.len != 0
        {
            let edits = std::mem::take(&mut rec.edits);
            let mut g = rec.graph_mut(func).write(py)?;
            edits.apply(&batch.items, &mut g);
            return Ok(g.is_local(addr));
        }
        Ok(rec.graph_mut(func).read(py)?.is_local(addr))
    }

    pub(super) fn edit(&mut self, py: Python<'_>, func: u64, edit: Edit) -> PyResult<()> {
        // A run of local transitions normally belongs to one owner.
        let index = if let Some(batch) = &self.batch
            && self
                .store
                .funcs
                .get(batch.last_owner)
                .is_some_and(|r| r.addr == func)
        {
            batch.last_owner
        } else {
            self.store.index(func)?
        };
        self.edit_at(py, func, index, edit)
    }

    pub(super) fn edit_at(
        &mut self,
        py: Python<'_>,
        func: u64,
        index: usize,
        edit: Edit,
    ) -> PyResult<()> {
        debug_assert_eq!(self.store.slots.lookup(func), Some(index));
        if let Some(batch) = &mut self.batch {
            batch.last_owner = index;
            let rec = &mut self.store.funcs[index];
            if rec.edits.len == 0 {
                batch.touched.push(index);
            }
            rec.edits.append(&mut batch.items, edit);
            if batch.items.len() >= BATCH_SIZE {
                batch.submit(py, &mut self.store)?;
            }
        } else {
            edit.apply(&mut *self.store.funcs[index].graph_mut(func).write(py)?);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cfg::funcs::BuildRecord;

    #[test]
    fn call_edits_keep_order_when_node_and_function_positions_differ() {
        assert!(size_of::<CallEdit>() <= 24);
        let mut g = CallGraph::default();
        let (a, b, c) = (u64::MAX - 3, u64::MAX, 1);
        g.append(CallEdit::Node(b));
        g.append(CallEdit::Node(a));
        g.append(CallEdit::call(a, b, 0, 1));
        g.append(CallEdit::call(a, b, 1, 0));
        g.append(CallEdit::call(a, a, 1, 1));
        g.append(CallEdit::call(a, c, 1, 2));
        g.append(CallEdit::call(c, b, usize::MAX, 0));
        assert_eq!(g.nodes(), [b, a, c]);
        assert_eq!(g.predecessors(b).unwrap(), [a, c]);
        let edges = g.out_edges(None).unwrap();
        assert_eq!(
            edges,
            [(a, b), (a, a), (a, c), (c, b)].map(|(x, y)| (x, y, CG_CALL))
        );
    }

    #[test]
    fn batch_records_preserve_wrapping_and_nonstandard_edges() {
        assert!(size_of::<Item>() <= 32);
        let from = (NodeKind::Block, u64::MAX - 1, 4, false);
        for to in [
            (NodeKind::Block, 2, 3, false),
            (NodeKind::Block, 2, 0, false),
            (NodeKind::Block, 9, 3, false),
            (NodeKind::Block, 2, 3, true),
            (NodeKind::Hook, 2, 3, false),
        ] {
            for stmt in [None, Some(-2), Some(257), Some(i64::MAX)] {
                for ins in [None, Some(0), Some(u64::MAX), Some(257)] {
                    for outside in [true, false] {
                        for edit in [
                            Edit::Call {
                                from,
                                target: 123,
                                stmt,
                                ins,
                                ret: Some(to),
                                syscall: false,
                                outside,
                            },
                            Edit::Call {
                                from,
                                target: 123,
                                stmt,
                                ins,
                                ret: None,
                                syscall: false,
                                outside,
                            },
                            Edit::Transition {
                                from,
                                to,
                                outside,
                                ins,
                                stmt,
                                exception: true,
                            },
                            Edit::FakeRet {
                                from,
                                to,
                                confirmed: None,
                                outside,
                            },
                            Edit::FakeRet {
                                from,
                                to,
                                confirmed: Some(false),
                                outside,
                            },
                        ] {
                            assert_eq!(Record::encode(edit).decode(), edit);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn overlapped_edits_preserve_order_across_shared_and_private_graphs() {
        if crate::cfg::parallel::pool().is_none() {
            return;
        }
        Python::initialize();
        Python::attach(|py| {
            let mut store = BuildStore {
                funcs: Default::default(),
                callgraph: Default::default(),
                slots: Default::default(),
            };
            for i in 0..64 {
                let addr = 1 + (i << 16);
                store.append(BuildRecord {
                    addr,
                    graph: None,
                    edits: EditList::default(),
                    submitted: false,
                    is_plt: None,
                    is_syscall: false,
                    is_simprocedure: false,
                    returning: None,
                });
            }
            let published = store.funcs[0].graph_mut(1).publish(py).unwrap();
            let mut batch = Batch::default();
            for phase in 0..3 {
                for i in 0usize..64 * 24 {
                    let index = i % 64;
                    let rec = &mut store.funcs[index];
                    let addr = rec.addr;
                    let n = phase * 24 + (i / 64) as u64;
                    if rec.edits.len == 0 {
                        batch.touched.push(index);
                    }
                    rec.edits.append(
                        &mut batch.items,
                        Edit::Node((NodeKind::Block, addr + n, 1, false)),
                    );
                }
                batch.submit(py, &mut store).unwrap();
                assert_eq!(
                    published.borrow(py).local_count(),
                    24 * (phase as usize + 1)
                );
            }
            batch.flush(py, &mut store).unwrap();
            for rec in &store.funcs {
                let addr = rec.addr;
                let g = rec.graph.as_ref().unwrap().read(py).unwrap();
                assert_eq!(g.local_addrs(), (addr..addr + 72).collect::<Vec<_>>());
            }
        });
    }
}
