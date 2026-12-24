//! Sparse integer indexes for per-instruction records. Keep values on the
//! same page together. Once a page is busy, a compact offset table handles
//! point lookups directly. Only range readers need a sorted set of keys.

use std::collections::BTreeSet;
use std::ops::RangeBounds;
use std::sync::OnceLock;

use rustc_hash::FxHashMap;
use smallvec::SmallVec;

const PAGE: usize = 1024;
const DIRECT_THRESHOLD: usize = 16;

#[derive(Clone)]
struct Page<T> {
    entries: SmallVec<[(u64, T); 1]>,
    // Zero means unoccupied. All other slots hold an entry index plus one.
    slots: Option<Box<[u16; PAGE]>>,
}

impl<T> Default for Page<T> {
    fn default() -> Self {
        Self {
            entries: SmallVec::new(),
            slots: None,
        }
    }
}

fn offset(key: u64) -> usize {
    key as usize % PAGE
}

impl<T> Page<T> {
    fn position(&self, key: u64) -> Option<usize> {
        match &self.slots {
            None => self.entries.iter().position(|(k, _)| *k == key),
            Some(table) => (table[offset(key)] as usize).checked_sub(1),
        }
    }

    fn push(&mut self, key: u64, value: T) -> &mut T {
        self.entries.push((key, value));
        let n = self.entries.len();
        if let Some(table) = &mut self.slots {
            table[offset(key)] = n as u16;
        } else if n == DIRECT_THRESHOLD {
            let mut table = Box::new([0; PAGE]);
            for (i, (k, _)) in self.entries.iter().enumerate() {
                table[offset(*k)] = (i + 1) as u16;
            }
            self.slots = Some(table);
        }
        &mut self.entries[n - 1].1
    }

    fn remove(&mut self, key: u64) -> Option<T> {
        let idx = self.position(key)?;
        let (_, old) = self.entries.swap_remove(idx);
        if let Some(slots) = &mut self.slots {
            slots[offset(key)] = 0;
            if let Some((swapped, _)) = self.entries.get(idx) {
                slots[offset(*swapped)] = (idx + 1) as u16;
            }
        }
        Some(old)
    }
}

#[derive(Clone)]
pub(crate) struct AddressMap<T> {
    pages: FxHashMap<u64, Page<T>>,
    count: usize,
    ordered: OnceLock<BTreeSet<u64>>,
}

impl<T> Default for AddressMap<T> {
    fn default() -> Self {
        Self {
            pages: FxHashMap::default(),
            count: 0,
            ordered: OnceLock::new(),
        }
    }
}

impl<T> AddressMap<T> {
    fn sorted(&self) -> &BTreeSet<u64> {
        self.ordered.get_or_init(|| {
            self.pages
                .values()
                .flat_map(|page| page.entries.iter().map(|(k, _)| *k))
                .collect()
        })
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn get(&self, key: &u64) -> Option<&T> {
        let page = self.pages.get(&(key / PAGE as u64))?;
        Some(&page.entries[page.position(*key)?].1)
    }

    pub fn contains_key(&self, key: &u64) -> bool {
        self.get(key).is_some()
    }

    pub fn insert(&mut self, key: u64, value: T)
    where
        T: Default,
    {
        *self.entry(key) = value;
    }

    pub fn remove(&mut self, key: &u64) -> Option<T> {
        let num = key / PAGE as u64;
        let page = self.pages.get_mut(&num)?;
        let old = page.remove(*key)?;
        if page.entries.is_empty() {
            self.pages.remove(&num);
        }
        self.count -= 1;
        if let Some(keys) = self.ordered.get_mut() {
            keys.remove(key);
        }
        Some(old)
    }

    pub fn get_mut(&mut self, key: &u64) -> Option<&mut T> {
        let page = self.pages.get_mut(&(key / PAGE as u64))?;
        let idx = page.position(*key)?;
        Some(&mut page.entries[idx].1)
    }

    pub fn entry(&mut self, key: u64) -> &mut T
    where
        T: Default,
    {
        let page = self.pages.entry(key / PAGE as u64).or_default();
        if let Some(idx) = page.position(key) {
            return &mut page.entries[idx].1;
        }
        self.count += 1;
        if let Some(keys) = self.ordered.get_mut() {
            keys.insert(key);
        }
        page.push(key, T::default())
    }

    pub fn keys(&self) -> impl Iterator<Item = &u64> {
        self.sorted().iter()
    }

    pub fn values(&self) -> impl Iterator<Item = &T> {
        self.keys().map(|k| self.get(k).unwrap())
    }

    pub fn range(
        &self,
        bounds: impl RangeBounds<u64>,
    ) -> impl DoubleEndedIterator<Item = (&u64, &T)> {
        self.sorted()
            .range(bounds)
            .map(|k| (k, self.get(k).unwrap()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pages_match_tree_across_promotion_and_removal() {
        let mut map = AddressMap::<u64>::default();
        let mut expected = std::collections::BTreeMap::new();
        for base in [0, PAGE as u64, u64::MAX - (PAGE as u64 - 1)] {
            for i in 0..PAGE as u64 {
                let key = base + (37 * i % PAGE as u64);
                assert_eq!(map.get(&key), None);
                map.insert(key, i);
                expected.insert(key, i);
                if i == 4 {
                    assert_eq!(map.keys().count(), expected.len());
                }
            }
            for i in (0..PAGE as u64).step_by(3) {
                let key = base + i;
                assert_eq!(map.remove(&key), expected.remove(&key));
            }
        }
        assert_eq!(map.len(), expected.len());
        assert!(map.range(..).eq(expected.iter()));
        assert!(
            map.range(17..=4200)
                .rev()
                .eq(expected.range(17..=4200).rev())
        );
    }
}
