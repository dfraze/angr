//! A block address has one owner, including when several nodes have
//! the same address. In dense code both sides fit in image-relative
//! offsets. Share the packed address table with graph segments.
use rustc_hash::FxHashMap;

use crate::cfg::graph::AddressDirectory;

/// In a scanned image, reserve one owner slot for each known block
/// start. Within a group the number of starts below a bit gives the
/// slot. Store the owner offset plus one, reserving zero for an
/// unclaimed start. The rank table stays read-only during recovery.
#[derive(Default)]
struct Ranked {
    groups: Vec<Group>,
    owners: Vec<u32>,
}

struct Group {
    starts: u32,
    base: u32,
}

impl Group {
    fn index(&self, bit: u32) -> usize {
        (self.base + (self.starts & (bit - 1)).count_ones()) as usize
    }
}

impl Ranked {
    fn new(masks: impl Iterator<Item = u32>) -> Self {
        let mut next = 0;
        let groups = masks
            .map(|starts| {
                let base = next;
                next += starts.count_ones();
                Group { starts, base }
            })
            .collect();
        Self {
            groups,
            owners: vec![0; next as usize],
        }
    }
}

#[derive(Default)]
pub(super) struct Owners {
    base: u64,
    width: u64,
    local: AddressDirectory<false>,
    ranked: Ranked,
    sparse: FxHashMap<u64, u64>,
    count: usize,
    // True only while a snapshot of already registered heads is current.
    append_only: bool,
}
pub(super) enum Claim {
    Owned(u64),
    New,
    External,
}
impl Owners {
    // The largest encodable offset plus one marks a sparse owner.
    const EXTERNAL: u32 = u32::MAX - 1;
    pub(super) fn prepare(&mut self, code: &std::ops::Range<u64>, n: usize) {
        self.prepare_with_keys(code, n, None);
    }

    pub(super) fn prepare_with_keys(
        &mut self,
        code: &std::ops::Range<u64>,
        n: usize,
        keys: Option<&[u32]>,
    ) {
        if self.width != 0 {
            return;
        }
        let width = code.end.saturating_sub(code.start);
        if n < 65536 || width == 0 || width > 64 * 1024 * 1024 || width > n as u64 * 24 {
            return self.reserve(n.saturating_sub(self.len()));
        }
        self.base = code.start;
        self.width = width;
        if let Some(masks) = keys.filter(|m| m.len() == (width as usize).div_ceil(32)) {
            self.ranked = Ranked::new(masks.iter().copied());
        } else {
            self.local = AddressDirectory::dense(width as usize);
        }
        self.count = 0;
        for (a, f) in std::mem::take(&mut self.sparse) {
            self.insert(a, f);
        }
    }
    pub(super) fn start_snapshot(&mut self) {
        self.append_only = true;
    }
    pub(super) fn unchanged_heads(&self) -> bool {
        self.append_only
    }
    pub(super) fn invalidate_heads(&mut self) {
        self.append_only = false;
    }
    pub(super) fn len(&self) -> usize {
        self.count
    }
    pub(super) fn reserve(&mut self, n: usize) {
        if self.width == 0 {
            self.sparse.reserve(n);
        }
    }
    pub(super) fn contains_key(&self, a: &u64) -> bool {
        let k = a.wrapping_sub(self.base);
        let bit = 1 << (k & 31);
        if k < self.width
            && let Some(group) = self.ranked.groups.get((k >> 5) as usize)
            && group.starts & bit != 0
        {
            return self.ranked.owners[group.index(bit)] != 0;
        }
        self.get(a).is_some()
    }
    pub(super) fn get(&self, &a: &u64) -> Option<u64> {
        let k = a.wrapping_sub(self.base);
        if k < self.width {
            let bit = 1 << (k & 31);
            let offset = if let Some(group) = self.ranked.groups.get((k >> 5) as usize)
                && group.starts & bit != 0
            {
                self.ranked.owners[group.index(bit)].checked_sub(1)?
            } else {
                self.local.get(k as u32)?
            };
            if offset != Self::EXTERNAL {
                return Some(self.base + u64::from(offset));
            }
        }
        self.sparse.get(&a).copied()
    }
    fn owner_offset(&self, owner: u64) -> Option<u32> {
        let delta = owner.checked_sub(self.base)?;
        (delta < u64::from(Self::EXTERNAL)).then_some(delta as u32)
    }

    fn put<const NEW: bool>(&mut self, a: u64, owner: u64) {
        let k = a.wrapping_sub(self.base);
        if k < self.width {
            let offset = self.owner_offset(owner).unwrap_or(Self::EXTERNAL);
            let bit = 1 << (k & 31);
            if let Some(group) = self.ranked.groups.get((k >> 5) as usize)
                && group.starts & bit != 0
            {
                self.ranked.owners[group.index(bit)] = offset + 1;
            } else if NEW {
                self.local.insert_absent(k as u32, offset);
            } else {
                self.local.insert(k as u32, offset);
            }
            if offset != Self::EXTERNAL {
                return;
            }
        }
        self.sparse.insert(a, owner);
    }
    pub(super) fn insert(&mut self, a: u64, f: u64) {
        if let Some(old) = self.get(&a) {
            // Even an identical mapping might have refreshed its metadata.
            self.invalidate_heads();
            if old == f {
                return;
            }
            if self.owner_offset(old).is_none() {
                self.sparse.remove(&a);
            }
        } else {
            self.count += 1;
        }
        self.put::<false>(a, f);
    }
    pub(super) fn remove(&mut self, &a: &u64) -> Option<u64> {
        let value = self.get(&a)?;
        self.invalidate_heads();
        let k = a.wrapping_sub(self.base);
        if k < self.width {
            let bit = 1 << (k & 31);
            if let Some(group) = self.ranked.groups.get((k >> 5) as usize)
                && group.starts & bit != 0
            {
                self.ranked.owners[group.index(bit)] = 0;
            } else {
                self.local.remove(k as u32);
            }
        }
        self.sparse.remove(&a);
        self.count -= 1;
        Some(value)
    }
    pub(super) fn claim(&mut self, a: u64, f: u64, external: impl FnOnce() -> bool) -> Claim {
        if let Some(owner) = self.get(&a) {
            return Claim::Owned(owner);
        }
        if external() {
            return Claim::External;
        }
        self.insert_new(a, f);
        Claim::New
    }

    /// Call only for a unique, unclaimed address.
    pub(super) fn insert_new(&mut self, a: u64, f: u64) {
        debug_assert!(!self.contains_key(&a));
        self.put::<true>(a, f);
        self.count += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ranked_owner_offset_boundary_does_not_alias_unassigned_or_sparse() {
        let base = 0x1_0000_0000;
        let keys = [1, 0];
        let mut owners = Owners::default();
        owners.prepare_with_keys(&(base..base + 64), 65536, Some(&keys));
        let end = base + u64::from(Owners::EXTERNAL);
        for addr in [base, base + 7] {
            for owner in [base, end - 1, end, end + 1, 0, u64::MAX, base + 1] {
                owners.insert(addr, owner);
                assert_eq!(owners.len(), 1);
                assert_eq!(owners.get(&addr), Some(owner));
                assert!(owners.contains_key(&addr));
            }
            assert_eq!(owners.remove(&addr), Some(base + 1));
            assert!(!owners.contains_key(&addr));
            assert_eq!(owners.get(&addr), None);
            assert!(owners.sparse.is_empty());
        }
    }

    #[test]
    fn ranked_owners_use_the_mask_as_a_hint_even_across_reassignment() {
        let base = 0x1_0000_0000;
        let code = base..base + 99;
        let keys = [u32::MAX, 0, 1, 5];
        let mut owners = Owners::default();
        owners.insert(base, base);
        owners.insert(base + 31, 0);
        owners.insert(base + 63, base + 16);
        owners.prepare_with_keys(&code, 65536, Some(&keys));
        assert_eq!(owners.ranked.owners.len(), 35);
        assert_eq!(owners.len(), 3);
        assert_eq!(owners.get(&base), Some(base));
        assert_eq!(owners.get(&(base + 31)), Some(0));
        assert_eq!(owners.get(&(base + 63)), Some(base + 16));
        assert!(!owners.contains_key(&(base + 30)));
        // A new start in the scanned range must not shift any assigned slot.
        for i in (0..105).rev() {
            let addr = base + i;
            owners.insert(addr, if i % 2 == 0 { addr } else { u64::MAX });
            assert!(owners.contains_key(&addr));
        }
        assert_eq!(owners.len(), 105);
        for i in 0..105 {
            let addr = base + i;
            let expected = if i % 2 == 0 { addr } else { u64::MAX };
            assert_eq!(owners.remove(&addr), Some(expected));
            assert!(!owners.contains_key(&addr));
            owners.insert_new(addr, base);
            assert_eq!(owners.get(&addr), Some(base));
        }
        assert_eq!(owners.sparse.len(), 6);
        assert!(owners.sparse.keys().all(|addr| !code.contains(addr)));
    }

    #[test]
    fn owners_survive_unordered_removal_reinsertion_and_promotion() {
        let mut owners = Owners::default();
        owners.prepare(&(0x2000..0x3000), 65536);
        for i in [29, 2, 31, 1] {
            owners.insert_new(0x2000 + i, 0x2100 + i);
        }
        assert_eq!(owners.remove(&0x2002), Some(0x2102));
        owners.insert_new(0x2005, 0x2105);
        owners.insert(0x2001, 0x2101);
        for i in [29, 31, 1, 5] {
            assert_eq!(owners.get(&(0x2000 + i)), Some(0x2100 + i));
        }
        owners.insert_new(0x2007, 0x2107);
        assert_eq!(owners.get(&0x2002), None);
        for i in [1, 5, 7, 29, 31] {
            assert_eq!(owners.remove(&(0x2000 + i)), Some(0x2100 + i));
        }
        assert_eq!(owners.len(), 0);
    }

    #[test]
    fn adding_a_block_preserves_existing_heads_but_republishing_one_does_not() {
        let mut owners = Owners::default();
        owners.insert(1, 1);
        assert!(!owners.unchanged_heads());
        owners.start_snapshot();
        owners.insert(2, 2);
        owners.insert_new(3, 1);
        assert!(owners.unchanged_heads());
        owners.insert(1, 1);
        assert!(!owners.unchanged_heads());
        owners.start_snapshot();
        owners.insert(3, 2);
        assert!(!owners.unchanged_heads());
        owners.start_snapshot();
        assert_eq!(owners.remove(&2), Some(2));
        assert!(!owners.unchanged_heads());
    }

    #[test]
    fn hot_addresses_share_groups_and_owners_can_move_out_of_range() {
        let mut m = Owners::default();
        let base = u64::MAX - 0x110000;
        let code = base..base + 0x100000;
        m.insert(base + 3, base + 1);
        m.insert(base + 4, 0);
        m.insert(0, base);
        m.prepare(&code, 100000);
        assert_eq!(m.len(), 3);
        assert_eq!(m.get(&(base + 4)), Some(0));
        assert_eq!(m.sparse.get(&(base + 4)), Some(&0));
        assert_eq!(m.get(&(base + 3)), Some(base + 1));
        assert!(matches!(
            m.claim(base + 3, base, || panic!()),
            Claim::Owned(_)
        ));
        assert!(matches!(m.claim(base + 2, base, || true), Claim::External));
        assert_eq!(m.len(), 3);
        assert!(matches!(m.claim(base + 2, base, || false), Claim::New));
        assert_eq!(m.len(), 4);
        m.insert(base + 3, 0);
        m.insert(base + 4, base);
        assert_eq!(m.remove(&(base + 3)), Some(0));
        assert_eq!(m.remove(&(base + 3)), None);
        assert_eq!(m.len(), 3);
        assert_eq!(m.get(&(base + 4)), Some(base));
        assert_eq!(m.get(&(base + 2)), Some(base));
        assert_eq!(m.get(&0), Some(base));
        assert!(m.sparse.contains_key(&0));
        assert!(!m.sparse.contains_key(&(base + 4)));
    }
}
