//! A large resident scan can keep appending nodes while a worker links
//! earlier edges. There is one owner of all links, including cross-page
//! mirrors. It consumes an ordered stream and never reads the vertices,
//! invokes Python or touches the pager. An observer joins before it reads
//! anything except the separately owned node fields.
use super::{Adjacency, EdgePage, EdgeRec, ProxyIndex, Slot, Store, split_id};
use std::sync::{Mutex, mpsc};

const BATCH: usize = 4096;

// The high bit is never used by a resident scan with <= 128
// segments. Pack the new-target bit in the ID so a
// pair of edits occupies one 64-byte line.
const FIRST: u64 = 1 << 63;
struct Edit {
    src: u64,
    dst: u64,
    rec: EdgeRec,
}

struct Page {
    g: Adjacency,
    proxy_of: ProxyIndex,
}

impl Page {
    fn view(&mut self, local: u32) -> EdgePage<'_> {
        self.g.extend_to(local as usize + 1);
        EdgePage {
            g: &mut self.g,
            proxies: &mut self.proxy_of,
        }
    }
}

struct Pages {
    pages: Vec<Page>,
    added: usize,
}

impl Pages {
    fn apply(&mut self, edits: &mut Vec<Edit>) {
        for Edit { src, dst, rec } in edits.drain(..) {
            let fresh = dst & FIRST != 0;
            let dst = dst & !FIRST;
            let (a, sl) = split_id(src);
            let (b, dl) = split_id(dst);
            let created = if a == b {
                self.pages[a as usize]
                    .view(sl.max(dl))
                    .g
                    .local_edge(sl, dl, rec, fresh)
            } else {
                let [out, inc] = self
                    .pages
                    .get_disjoint_mut([a as usize, b as usize])
                    .unwrap();
                out.view(sl).cross(inc.view(dl), src, dst, rec, fresh).0
            };
            self.added += usize::from(created);
        }
    }

    fn limit(&self, budget: usize) -> usize {
        // Stop staging well before the first victim could be needed.
        // Both the batch being linked and the next one must fit. Each
        // can add two 20-byte slots, proxies and wide attributes. Allow
        // for resizing the lookup tables and rounding the slot pages.
        let mut reserve = 2 * BATCH * 1024;
        for p in &self.pages {
            reserve += p.g.edge_reserve() + 4 * p.proxy_of.bytes() + (1 << 20);
        }
        // The 8-byte heads grow alongside the main store's 24-byte
        // vertex slots. Leave a further half of its size for them.
        budget.saturating_sub(reserve) / 3 * 2
    }
}

type Output = (Pages, Vec<Edit>);
enum State {
    Local(Pages),
    InFlight(Mutex<mpsc::Receiver<Output>>),
}

impl State {
    fn finish(self) -> Output {
        match self {
            Self::Local(pages) => (pages, Vec::with_capacity(BATCH)),
            Self::InFlight(rx) => {
                // After fork the parent process's workers no longer
                // exist in this process. Never wait for a dead worker.
                assert!(
                    crate::cfg::parallel::pool().is_some(),
                    "inherited unfinished graph writer"
                );
                rx.into_inner()
                    .unwrap()
                    .recv()
                    .expect("scan edge worker failed")
            }
        }
    }
}

pub(super) struct Writer {
    pool: &'static rayon::ThreadPool,
    state: State,
    edits: Vec<Edit>,
    pub(super) limit: usize,
    budget: usize,
}

impl Writer {
    /// Only a turnover can lower the available space.
    #[inline]
    pub(super) fn push(&mut self, src: u64, dst: u64, rec: EdgeRec, fresh: bool) -> bool {
        debug_assert_eq!((src | dst) & FIRST, 0);
        self.edits.push(Edit {
            src,
            dst: dst | (u64::from(fresh) << 63),
            rec,
        });
        if self.edits.len() == BATCH {
            self.submit();
            return true;
        }
        false
    }

    #[cold]
    fn submit(&mut self) {
        let (tx, rx) = mpsc::channel();
        let previous = std::mem::replace(&mut self.state, State::InFlight(Mutex::new(rx)));
        let (mut pages, recycle) = previous.finish();
        self.limit = pages.limit(self.budget);
        let mut edits = std::mem::replace(&mut self.edits, recycle);
        self.pool.spawn_fifo(move || {
            // A panic disconnects the channel rather than unwinding
            // through a detached Rayon task. Only the scanner waits.
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                pages.apply(&mut edits);
                for page in &mut pages.pages {
                    page.g.index_scan_page();
                }
            }))
            .is_ok()
            {
                let _ = tx.send((pages, edits));
            }
        });
    }
}

impl Store {
    pub(crate) fn start_edge_batches(&mut self, pool: Option<&'static rayon::ThreadPool>) {
        if self.writer.is_some() || self.synchronous || self.n_live < 4096 {
            return;
        }
        let Some(pool) = pool else {
            return;
        };
        if !self.all_resident()
            || self.active_walk.is_some()
            || self.order.len() != self.n_live
            || self.slots.len() > 128
            || pool.current_num_threads() < 2
            || pool.current_thread_index().is_some()
            || !self
                .slots
                .iter()
                .all(|p| matches!(p,Slot::Resident(s) if s.g.can_detach()))
        {
            self.synchronous = true;
            return;
        }
        let mut pages = Vec::with_capacity(self.slots.len());
        let mut bytes = 0;
        for slot in &mut self.slots {
            let Slot::Resident(s) = slot else {
                unreachable!()
            };
            pages.push(Page {
                g: s.g.take_adjacency(),
                proxy_of: std::mem::take(&mut s.proxy_of),
            });
            s.bytes = s.estimate_bytes();
            bytes += s.bytes;
        }
        self.resident_bytes = bytes;
        let pages = Pages { pages, added: 0 };
        self.writer = Some(Box::new(Writer {
            pool,
            budget: self.budget,
            limit: pages.limit(self.budget),
            state: State::Local(pages),
            edits: Vec::with_capacity(BATCH),
        }));
        self.check_edge_budget();
    }

    #[inline]
    pub(super) fn check_edge_budget(&mut self) {
        if self
            .writer
            .as_ref()
            .is_some_and(|w| self.resident_bytes > w.limit)
        {
            self.finish_edges();
            self.synchronous = true;
        }
    }

    pub(super) fn finish_edges(&mut self) {
        let Some(w) = self.writer.take() else { return };
        let Writer {
            state, mut edits, ..
        } = *w;
        let (mut result, _) = state.finish();
        result.apply(&mut edits);
        self.n_edges += result.added;
        assert_eq!(self.slots.len(), result.pages.len());
        let mut bytes = 0;
        for (slot, page) in self.slots.iter_mut().zip(result.pages) {
            let Slot::Resident(s) = slot else {
                unreachable!()
            };
            s.g.restore_adjacency(page.g);
            s.proxy_of = page.proxy_of;
            s.bytes = s.estimate_bytes();
            bytes += s.bytes;
        }
        self.resident_bytes = bytes;
    }
}

#[cfg(test)]
mod tests {
    use crate::cfg::graph::{DEFAULT_WINDOW_SHIFT, Endpoints, MemoryBackend, Slot, Store};

    fn baseline() -> (Store, Vec<u64>) {
        let mut store = Store::new(DEFAULT_WINDOW_SHIFT);
        store
            .attach_backend(Box::<MemoryBackend>::default(), 64 << 20)
            .unwrap();
        let ids = (0u64..5000)
            .map(|i| {
                let addr = ((i & 1) << DEFAULT_WINDOW_SHIFT) + i * 2;
                store.add_node(addr, 1).unwrap().0
            })
            .collect();
        (store, ids)
    }

    #[test]
    fn worker_matches_live_edges_across_handoffs() {
        let Some(pool) = crate::cfg::parallel::pool() else {
            return;
        };
        if pool.current_num_threads() < 2 {
            return;
        }
        let (mut left, ids) = baseline();
        let (mut right, _) = baseline();
        for round in 0..2 {
            right.start_edge_batches(Some(pool));
            assert!(right.writer.is_some());
            let a = left.add_node(0x8000 + round, 1).unwrap().0;
            let b = right.add_node(0x8000 + round, 1).unwrap().0;
            assert_eq!(a, b);
            // Exercise both first-use interning and the scanner path
            // with a known numeric kind, new targets and existing nodes.
            use crate::cfg::jobs::{JK_BORING, JK_CALL, JK_FAKERET};
            for (src, dst, jk, new) in [
                (ids[1], a, JK_CALL, true),
                (ids[1], a, JK_CALL, false),
                (a, ids[1], JK_FAKERET, false),
                (a, ids[0], JK_BORING, false),
                (ids[0], ids[2], JK_CALL, false),
                (ids[0], ids[2], JK_BORING, false),
            ] {
                let at = Some(0x180000000 + src);
                assert!(
                    left.add_live_edge(src, dst, jk, at, Some(-2), new)
                        .unwrap()
                        .is_some()
                );
                assert_eq!(
                    right
                        .add_live_edge(src, dst, jk, at, Some(-2), new)
                        .unwrap(),
                    None
                );
            }
            for i in 0..2 * super::BATCH + 7 {
                let src = ids[i % ids.len()];
                let dst = if i == 0 {
                    a
                } else if i % 7 == 0 {
                    ids[1]
                } else if i % 11 == 0 {
                    src
                } else {
                    ids[(i + 1 + i % 2) % ids.len()]
                };
                let present = if round == 0 { 7 } else { 2 };
                let jk = if round == 0 && i % 7 == 0 {
                    Some("Ijk_Call")
                } else {
                    None
                };
                let at = Some(0x180000000u64 + i as u64 + round);
                let stmt = Some((i % 1150) as i64);
                left.add_edge(src, dst, present, jk, at, stmt).unwrap();
                let queued = right
                    .edge_with_fields(src, dst, (present, jk), at, stmt, Endpoints::Validate)
                    .unwrap();
                assert_eq!(queued, None);
            }
            assert_eq!(
                left.is_call_destination(a).unwrap(),
                right.is_call_destination(b).unwrap()
            );
            assert!(right.writer.is_some());
            right.finish_edges();
            assert_eq!(left.tick, right.tick);
            for (x, y) in left.slots.iter().zip(&right.slots) {
                let (Slot::Resident(x), Slot::Resident(y)) = (x, y) else {
                    panic!("missing resident page")
                };
                // Only the worker builds the reverse index before a
                // deletion. Its actual allocation must count in the budget.
                assert_eq!(x.g.incoming_index_bytes(), 0);
                assert_eq!(y.bytes, y.estimate_bytes());
                assert_eq!(
                    (x.last_used, x.dirty, x.bytes + y.g.incoming_index_bytes()),
                    (y.last_used, y.dirty, y.bytes)
                );
            }
            assert_eq!(left.n_edges, right.n_edges);
            assert_eq!(left.to_bytes().unwrap(), right.to_bytes().unwrap());
        }
        // A worker with a partial tail must drain before a new window
        // can join. Its earlier writes are visible on the normal path.
        right.start_edge_batches(Some(pool));
        let _ = right
            .edge_with_fields(ids[1], ids[42], (7, None), None, None, Endpoints::Live)
            .unwrap();
        right.add_node(0x200001, 1).unwrap();
        assert!(right.writer.is_none());
        assert!(right.has_edge(ids[1], ids[42]).unwrap());
    }

    #[test]
    fn insufficient_working_space_leaves_live_adjacency() {
        let (mut graph, ids) = baseline();
        let bytes = graph.resident_bytes;
        graph.budget = bytes;
        graph.start_edge_batches(crate::cfg::parallel::pool());
        assert!(graph.writer.is_none());
        assert_eq!(graph.resident_bytes, bytes);
        graph
            .add_edge(ids[0], ids[1], 7, Some("Ijk_Call"), None, None)
            .unwrap();
        assert!(graph.has_edge(ids[0], ids[1]).unwrap());
    }
}
