//! Rayon workers shared by the large, independent passes of CFG recovery.

use std::sync::LazyLock;
use std::sync::{Mutex, OnceLock, mpsc};

use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};

use crate::function_graph::FunctionGraph;

/// An ordered index that CFGFast can update without accessing Python.
pub(crate) trait ScanTable: Send + 'static {
    type Item: Send;
    fn append(&mut self, item: Self::Item);
}

// Return the drained input with the updated table. Each producer
// can alternate between two buffers instead of allocating at every
// handoff, even while the worker still owns the other one.
type Output<T> = (T, Vec<<T as ScanTable>::Item>);
enum Base<T: ScanTable> {
    Local(T),
    Worker(mpsc::Receiver<Output<T>>),
}

impl<T: ScanTable> Base<T> {
    fn join(self) -> Output<T> {
        match self {
            Self::Local(t) => (t, Vec::new()),
            Self::Worker(rx) => rx.recv().expect("scan worker failed"),
        }
    }
}

struct Batch<T: ScanTable> {
    base: Base<T>,
    pending: Vec<T::Item>,
}

impl<T: ScanTable> Batch<T> {
    fn apply(self) -> T {
        let mut value = self.base.join().0;
        for item in self.pending {
            value.append(item);
        }
        value
    }
}

/// One worker can build each index as the scan continues. All access,
/// including a read through a different Python reference, joins the worker
/// and folds in the pending tail. Multiple readers share the same result.
pub(crate) struct ScanIndex<T: ScanTable> {
    value: OnceLock<T>,
    batch: Mutex<Option<Batch<T>>>,
}

impl<T: Default + ScanTable> Default for ScanIndex<T> {
    fn default() -> Self {
        Self {
            value: T::default().into(),
            batch: Mutex::new(None),
        }
    }
}

impl<T: Clone + ScanTable> Clone for ScanIndex<T> {
    fn clone(&self) -> Self {
        Self {
            value: (**self).clone().into(),
            batch: Mutex::new(None),
        }
    }
}

impl<T: ScanTable> std::ops::Deref for ScanIndex<T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.value.get_or_init(|| {
            self.batch
                .lock()
                .unwrap()
                .take()
                .expect("unpublished batch")
                .apply()
        })
    }
}

impl<T: ScanTable> std::ops::DerefMut for ScanIndex<T> {
    fn deref_mut(&mut self) -> &mut T {
        self.finish();
        self.value.get_mut().unwrap()
    }
}

impl<T: ScanTable> ScanIndex<T> {
    pub(crate) fn finish(&mut self) {
        if self.value.get().is_none() {
            let work = self
                .batch
                .get_mut()
                .unwrap()
                .take()
                .expect("unpublished batch");
            self.value = work.apply().into();
        }
    }

    /// Record one ordered update. Readers join just as for bulk appends.
    pub(crate) fn enqueue_one(&mut self, pool: &ThreadPool, item: T::Item) {
        let batch = self.batch.get_mut().unwrap().get_or_insert_with(|| Batch {
            base: Base::Local(self.value.take().expect("published index")),
            pending: Vec::new(),
        });
        batch.pending.push(item);
        // Don't poll the completion channel on every following block
        // when a worker is busy. The last multiple forces a handoff.
        if batch.pending.len().is_multiple_of(2048) || batch.pending.len() >= 64 * 1024 {
            batch.submit(pool);
        }
    }

    pub(crate) fn enqueue(&mut self, pool: &ThreadPool, items: &mut Vec<T::Item>) {
        if items.is_empty() {
            return;
        }
        let batch = self.batch.get_mut().unwrap().get_or_insert_with(|| Batch {
            base: Base::Local(self.value.take().expect("published index")),
            pending: Vec::new(),
        });
        if batch.pending.is_empty() {
            // Hand off whole buffers on a fresh batch. Recycle the empty
            // allocation on the scanning side when one is available.
            std::mem::swap(&mut batch.pending, items);
        } else {
            batch.pending.append(items);
        }
        if batch.pending.len() >= 2048 {
            batch.submit(pool);
        }
    }
}

impl<T: ScanTable> Batch<T> {
    fn submit(&mut self, pool: &ThreadPool) {
        let batch = self;
        // The scanner may reach another checkpoint before a large batch
        // has finished. Coalesce this tail while the worker is busy. Cap
        // it to keep memory bounded even for a slow consumer.
        let ready = match &batch.base {
            Base::Worker(rx) if batch.pending.len() < 64 * 1024 => match rx.try_recv() {
                Ok(result) => Some(result),
                Err(mpsc::TryRecvError::Empty) => return,
                Err(mpsc::TryRecvError::Disconnected) => panic!("scan worker failed"),
            },
            _ => None,
        };
        // Only the scanner may wait. Workers never join a task queued
        // on their own thread pool.
        let (tx, rx) = mpsc::channel();
        let prev = std::mem::replace(&mut batch.base, Base::Worker(rx));
        let (mut value, spare) = ready.unwrap_or_else(|| prev.join());
        let mut pending = std::mem::replace(&mut batch.pending, spare);
        pool.spawn_fifo(move || {
            // Disconnect the channel on panic instead of aborting the process.
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                for item in pending.drain(..) {
                    value.append(item);
                }
            }))
            .is_ok()
            {
                let _ = tx.send((value, pending));
            }
        });
    }
}

/// Build the pool only after a pass has enough work to split. Rayon honors RAYON_NUM_THREADS.
/// After fork the child has inherited the pool but none of its workers. Keep the serial path
/// in that case, as well as when threads are unavailable.
pub(crate) fn pool() -> Option<&'static ThreadPool> {
    static POOL: LazyLock<(u32, Option<ThreadPool>)> = LazyLock::new(|| {
        let pid = std::process::id();
        if std::env::var("RAYON_NUM_THREADS").as_deref() == Ok("1") {
            return (pid, None);
        }
        let pool = ThreadPoolBuilder::new()
            .thread_name(|i| format!("angr-cfg-{i}"))
            .build()
            .ok()
            .filter(|pool| pool.current_num_threads() > 1);
        (pid, pool)
    });
    let (pid, pool) = &*POOL;
    pool.as_ref().filter(|_| *pid == std::process::id())
}

/// Sorting and copying node keys is cheap enough to need larger inputs than edge queries.
pub(crate) fn node_pool(len: usize) -> Option<&'static ThreadPool> {
    if len < 64 * 1024 { None } else { pool() }
}

/// An ordered filter for independent node queries. Keep small batches on the calling thread.
pub(crate) fn retain<T: Send>(mut items: Vec<T>, keep: impl Fn(&T) -> bool + Sync) -> Vec<T> {
    if items.len() >= 16 * 1024
        && let Some(pool) = pool()
    {
        pool.install(|| {
            items
                .into_par_iter()
                .with_min_len(2048)
                .filter(&keep)
                .collect()
        })
    } else {
        items.retain(keep);
        items
    }
}

/// Keep PyO3 borrow guards on the calling thread and pass only immutable Rust
/// data to workers. Both paths preserve the order of the surviving functions.
pub(crate) fn filter_map_graphs<K: Copy + Send, T: Send>(
    graphs: &[(K, impl std::ops::Deref<Target = FunctionGraph>)],
    map: impl Fn(K, &FunctionGraph) -> Option<T> + Sync,
) -> Vec<T> {
    if graphs.len() >= 1024
        && let Some(pool) = pool()
    {
        let inputs: Vec<_> = graphs.iter().map(|(k, g)| (*k, &**g)).collect();
        pool.install(|| {
            inputs
                .into_par_iter()
                .with_min_len(128)
                .filter_map(|(key, graph)| map(key, graph))
                .collect()
        })
    } else {
        graphs
            .iter()
            .filter_map(|(key, graph)| map(*key, graph))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    impl ScanTable for Vec<u32> {
        type Item = u32;
        fn append(&mut self, v: u32) {
            self.push(v);
        }
    }

    #[test]
    fn scan_index_combines_single_and_bulk_updates() {
        let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let mut index = ScanIndex::<Vec<u32>>::default();
        for base in (0..200_000).step_by(4000) {
            index.enqueue(&pool, &mut (base..base + 307).collect());
            for i in base + 307..base + 4000 {
                index.enqueue_one(&pool, i);
            }
        }
        index.finish();
        assert!(index.iter().copied().eq(0..200_000));
    }

    #[test]
    fn scan_index_joins_on_reads_and_before_the_next_update() {
        let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let mut index = ScanIndex::<Vec<u32>>::default();
        index.push(0);
        index.enqueue(&pool, &mut (1..3).collect());
        assert_eq!(&index[..], &[0, 1, 2]);
        let mut batch: Vec<u32> = (3..4000).collect();
        index.enqueue(&pool, &mut batch);
        assert!(batch.is_empty());
        assert_eq!(batch.capacity(), 0); // fresh batch handed off without a copy
        index.enqueue(&pool, &mut (4000..8200).collect());
        index.enqueue(&pool, &mut (8200..8203).collect());
        let copy = index.clone();
        index.enqueue(&pool, &mut (8203..8204).collect());
        index.push(8204);
        assert!(index.iter().copied().eq(0..8205));
        assert!(copy.iter().copied().eq(0..8203));
    }
}
