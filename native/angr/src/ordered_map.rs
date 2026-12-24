//! An insertion-ordered map with O(1) removal.
//!
//! Iteration order is the order of insertion, like a Python dict or `IndexMap` with `shift_remove`; a removed key
//! that is inserted again goes to the end. Removal leaves a tombstone that later compactions drop, so removing is
//! amortized O(1) instead of `IndexMap::shift_remove`'s O(n).

use std::hash::{BuildHasher, Hash};
use std::ops::Index;

use hashbrown::{HashTable, hash_table::Entry};
use rustc_hash::FxBuildHasher;

#[derive(Clone, Debug)]
pub struct OrderedMap<K, V> {
    slots: Vec<Option<(K, V)>>,
    // The ordered slot owns the key. Indexing only its position is
    // particularly useful for the model's entry for every block.
    index: HashTable<usize>,
}

impl<K, V> Default for OrderedMap<K, V> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            index: HashTable::new(),
        }
    }
}

impl<K: Copy + Eq + Hash, V> OrderedMap<K, V> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.index.len()
    }

    pub fn reserve(&mut self, additional: usize) {
        self.slots.reserve(additional);
        self.index.reserve(additional, |&i| {
            FxBuildHasher.hash_one(Self::key(&self.slots, i))
        });
    }

    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    #[inline]
    fn key(slots: &[Option<(K, V)>], i: usize) -> K {
        slots[i].as_ref().expect("indexed slot is live").0
    }

    #[inline]
    pub(crate) fn lookup(&self, k: &K) -> Option<usize> {
        self.index
            .find(FxBuildHasher.hash_one(k), |&i| {
                Self::key(&self.slots, i) == *k
            })
            .copied()
    }

    #[inline]
    fn entry<'a>(
        index: &'a mut HashTable<usize>,
        slots: &[Option<(K, V)>],
        k: K,
    ) -> Entry<'a, usize> {
        index.entry(
            FxBuildHasher.hash_one(k),
            |&i| Self::key(slots, i) == k,
            |&i| FxBuildHasher.hash_one(Self::key(slots, i)),
        )
    }

    pub fn contains_key(&self, k: &K) -> bool {
        self.lookup(k).is_some()
    }

    pub fn get(&self, k: &K) -> Option<&V> {
        let i = self.lookup(k)?;
        self.slots[i].as_ref().map(|(_, v)| v)
    }

    pub fn get_mut(&mut self, k: &K) -> Option<&mut V> {
        let i = self.lookup(k)?;
        self.slots[i].as_mut().map(|(_, v)| v)
    }

    /// The value of `k`, inserting `f()` at the end first if `k` is missing.
    pub fn get_or_insert_with(&mut self, k: K, f: impl FnOnce() -> V) -> &mut V {
        let i = match Self::entry(&mut self.index, &self.slots, k) {
            Entry::Occupied(e) => *e.get(),
            Entry::Vacant(e) => {
                let i = self.slots.len();
                self.slots.push(Some((k, f())));
                e.insert(i);
                i
            }
        };
        &mut self.slots[i].as_mut().expect("indexed slot is live").1
    }

    pub fn get_or_insert_default(&mut self, k: K) -> &mut V
    where
        V: Default,
    {
        self.get_or_insert_with(k, V::default)
    }

    /// A client iterating a second map in similar insertion order can
    /// often supply a slot. Always check the key, since deletions and
    /// compaction may have moved the value.
    #[inline]
    pub(crate) fn get_or_insert_at(&mut self, k: K, hint: usize) -> &mut V
    where
        V: Default,
    {
        if matches!(self.slots.get(hint),Some(Some((key,_))) if *key==k) {
            return &mut self.slots[hint].as_mut().unwrap().1;
        }
        self.get_or_insert_default(k)
    }

    /// Inserts or replaces; a replaced value keeps its position. Returns the old value.
    pub fn insert(&mut self, k: K, v: V) -> Option<V> {
        match Self::entry(&mut self.index, &self.slots, k) {
            Entry::Occupied(e) => self.slots[*e.get()].replace((k, v)).map(|(_, old)| old),
            Entry::Vacant(e) => {
                e.insert(self.slots.len());
                self.slots.push(Some((k, v)));
                None
            }
        }
    }

    /// Removes `k` and keeps the order of the remaining entries.
    pub fn shift_remove(&mut self, k: &K) -> Option<V> {
        let (i, _) = self
            .index
            .find_entry(FxBuildHasher.hash_one(k), |&i| {
                Self::key(&self.slots, i) == *k
            })
            .ok()?
            .remove();
        let v = self.slots[i].take().map(|(_, v)| v);
        // The pending queue repeatedly pops the most recent callee.
        // Don't make it walk a growing suffix of deleted entries.
        while matches!(self.slots.last(), Some(None)) {
            self.slots.pop();
        }
        if self.slots.len() > 32 && self.slots.len() > 2 * self.index.len() {
            self.compact();
        }
        v
    }

    fn compact(&mut self) {
        self.slots.retain(Option::is_some);
        self.index.clear();
        let hash = |&i: &usize| FxBuildHasher.hash_one(Self::key(&self.slots, i));
        for i in 0..self.slots.len() {
            self.index.insert_unique(hash(&i), i, hash);
        }
    }

    /// Exclusive upper bound for reverse scans, including tombstones.
    /// Removal and compaction can only move existing positions left.
    /// If this is positive, the last slot is live.
    pub(crate) fn slot_count(&self) -> usize {
        self.slots.len()
    }

    pub(crate) fn key_at(&self, pos: usize) -> Option<K> {
        self.slots.get(pos)?.as_ref().map(|&(k, _)| k)
    }

    /// Positions must come from the current map, before any removal
    /// can compact it. The key itself is immutable.
    pub(crate) fn at_mut(&mut self, pos: usize) -> Option<(K, &mut V)> {
        self.slots.get_mut(pos)?.as_mut().map(|(key, v)| (*key, v))
    }

    pub(crate) fn clear(&mut self) {
        // Don't pay for clearing a large index on each subsequent tiny wave.
        if self.index.capacity() > 4096 && self.index.len() < self.index.capacity() / 16 {
            *self = Self::default();
        } else {
            self.slots.clear();
            self.index.clear();
        }
    }

    pub fn iter(&self) -> impl DoubleEndedIterator<Item = (&K, &V)> {
        self.slots
            .iter()
            .filter_map(|s| s.as_ref().map(|(k, v)| (k, v)))
    }

    pub fn keys(&self) -> impl DoubleEndedIterator<Item = &K> {
        self.iter().map(|(k, _)| k)
    }

    pub fn values(&self) -> impl Iterator<Item = &V> {
        self.iter().map(|(_, v)| v)
    }

    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut V> {
        self.slots
            .iter_mut()
            .filter_map(|s| s.as_mut().map(|(_, v)| v))
    }

    /// Give back the unused capacity of the map.
    pub fn shrink_to_fit(&mut self) {
        if self.slots.len() != self.index.len() {
            self.compact();
        }
        self.slots.shrink_to_fit();
        self.index
            .shrink_to_fit(|&i| FxBuildHasher.hash_one(self.slots[i].as_ref().unwrap().0));
    }
}

impl<'a, K: Copy + Eq + Hash, V> IntoIterator for &'a OrderedMap<K, V> {
    type Item = (&'a K, &'a V);
    type IntoIter = Box<dyn Iterator<Item = (&'a K, &'a V)> + 'a>;

    fn into_iter(self) -> Self::IntoIter {
        Box::new(self.iter())
    }
}

impl<K: Copy + Eq + Hash, V> Index<&K> for OrderedMap<K, V> {
    type Output = V;

    fn index(&self, k: &K) -> &V {
        self.get(k).expect("key not in OrderedMap")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collisions_after_compaction_and_growth() {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        struct Key(u64);
        impl Hash for Key {
            fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
                0u8.hash(h)
            }
        }
        let mut m = OrderedMap::new();
        for i in 0..200 {
            *m.get_or_insert_with(Key(i), || i) = i + 1;
        }
        for i in 0..150 {
            assert_eq!(m.shift_remove(&Key(i)), Some(i + 1));
        }
        m.reserve(2048);
        for i in 0..200 {
            assert_eq!(m.insert(Key(i), i + 7), (i >= 150).then_some(i + 1));
        }
        assert!(m.keys().copied().eq((150..200).chain(0..150).map(Key)));
        for i in 0..200 {
            *m.get_mut(&Key(i)).unwrap() += 1;
            assert_eq!(m[&Key(i)], i + 8);
        }
    }

    #[test]
    fn keeps_insertion_order_across_removals() {
        let mut m: OrderedMap<u64, u64> = OrderedMap::new();
        for i in 0..100 {
            m.insert(i, i * 10);
        }
        for i in (0..100).step_by(3) {
            assert_eq!(m.shift_remove(&i), Some(i * 10));
        }
        m.insert(0, 7);
        m.insert(1, 11);
        let keys: Vec<u64> = m.keys().copied().collect();
        let mut expected: Vec<u64> = (0..100).filter(|i| i % 3 != 0).collect();
        expected.push(0);
        assert_eq!(keys, expected);
        assert_eq!(m[&1], 11);
        assert_eq!(m.len(), expected.len());
        assert_eq!(m.shift_remove(&1000), None);
    }
}
