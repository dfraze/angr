//! Byte-granularity occupancy for the large contiguous executable span of
//! a whole-binary scan. Other ranges stay in the ordinary sparse map.

use std::sync::OnceLock;

use rangemap::RangeMap;

type Ranges = RangeMap<u64, Option<String>>;
const FREE: u8 = 0;
const CODE: u8 = 1;

// Most of the executable region is free space or code. A single set bit
// means occupied. Only groups with other sorts need a byte per address.
// A zero in the optional tag page means use the occupancy bit as the sort.
const WORDS: usize = 8;
type Tags = [[u8; 64]; WORDS];

#[inline]
fn masks(lo: usize, hi: usize) -> impl DoubleEndedIterator<Item = (usize, u64)> {
    (lo / 64..hi.div_ceil(64)).map(move |i| {
        let base = i * 64;
        let low = u64::MAX << lo.saturating_sub(base);
        let high = u64::MAX >> (base + 64).saturating_sub(hi);
        (i, low & high)
    })
}

#[derive(Clone)]
pub(super) struct Dense {
    pub(super) start: u64,
    pub(super) end: u64,
    busy: Vec<u64>,
    tags: Vec<Option<Box<Tags>>>,
    zero_mask: fn(&[u8; 64]) -> u64,
    sorts: Vec<Option<String>>,
    cache: OnceLock<Ranges>,
}

impl Dense {
    pub(super) fn new(start: u64, end: u64) -> Self {
        let words = ((end - start) as usize).div_ceil(64);
        Self {
            start,
            end,
            busy: vec![0; words],
            tags: vec![None; words.div_ceil(WORDS)],
            zero_mask: crate::cfg::simd::gaps::zero_mask(),
            sorts: vec![None, Some("code".to_owned())],
            cache: OnceLock::new(),
        }
    }

    fn len(&self) -> usize {
        (self.end - self.start) as usize
    }

    pub(super) fn contains(&self, addr: u64) -> bool {
        addr >= self.start && addr < self.end
    }

    pub(super) fn occupied(&self, addr: u64) -> bool {
        let i = (addr - self.start) as usize;
        self.busy[i / 64] & (1 << (i % 64)) != 0
    }

    fn tags(&self, word: usize) -> Option<&[u8; 64]> {
        self.tags[word / WORDS].as_ref().map(|p| &p[word % WORDS])
    }

    fn at(&self, i: usize) -> u8 {
        if self.busy[i / 64] & (1 << (i % 64)) == 0 {
            FREE
        } else {
            self.tags(i / 64).map_or(CODE, |t| t[i % 64].max(CODE))
        }
    }

    // A gap already open at the start of the slice is excluded. Carry
    // the last occupied bit across words, including at unaligned bounds.
    pub(super) fn gaps(&self, start: u64, end: u64) -> impl Iterator<Item = u64> + '_ {
        let lo = (start.saturating_sub(self.start) as usize).min(self.len());
        let hi = (end.saturating_sub(self.start) as usize).min(self.len());
        let mut carry = 0;
        masks(lo, hi).flat_map(move |(i, mask)| {
            let used = self.busy[i] & mask;
            let mut starts = ((used << 1) | carry) & !used & mask;
            carry = used >> 63;
            let base = self.start + (i * 64) as u64;
            std::iter::from_fn(move || {
                if starts == 0 {
                    return None;
                }
                let addr = base + u64::from(starts.trailing_zeros());
                starts &= starts - 1;
                Some(addr)
            })
        })
    }

    pub(super) fn sort_at(&self, addr: u64) -> Option<&str> {
        self.sorts[self.at((addr - self.start) as usize) as usize].as_deref()
    }

    fn data_mask(&self, i: usize) -> u64 {
        self.tags(i).map_or(0, |t| !(self.zero_mask)(t))
    }

    fn matching(&self, i: usize, code: u8) -> u64 {
        match code {
            FREE => !self.busy[i],
            CODE => self.busy[i] & !self.data_mask(i),
            _ => self.tags(i).map_or(0, |tags| {
                let mut matches = 0;
                for (j, bytes) in tags.as_chunks::<16>().0.iter().enumerate() {
                    matches |= u64::from(crate::cfg::simd::equal_mask(bytes, code)) << (16 * j);
                }
                matches
            }),
        }
    }

    fn first(&self, lo: usize, hi: usize, mut f: impl FnMut(usize) -> u64) -> Option<usize> {
        masks(lo, hi).find_map(|(i, mask)| {
            let bits = f(i) & mask;
            (bits != 0).then(|| i * 64 + bits.trailing_zeros() as usize)
        })
    }

    fn run_end(&self, start: usize, code: u8) -> Option<usize> {
        self.first(start, self.len(), |i| !self.matching(i, code))
    }

    fn run_start(&self, end: usize, code: u8) -> usize {
        masks(0, end)
            .rev()
            .find_map(|(i, mask)| {
                let bits = !self.matching(i, code) & mask;
                (bits != 0).then(|| (i + 1) * 64 - bits.leading_zeros() as usize)
            })
            .unwrap_or(0)
    }

    pub(super) fn invalidate(&mut self) {
        self.cache.take();
    }

    pub(super) fn ranges(&self, sparse: &Ranges) -> &Ranges {
        self.cache.get_or_init(|| {
            let mut sorted = sparse.clone();
            let mut i = 0;
            while i < self.len() {
                let code = self.at(i);
                let end = self.run_end(i, code).unwrap_or(self.len());
                if code != FREE {
                    sorted.insert(
                        self.start + i as u64..self.start + end as u64,
                        self.sorts[code as usize].clone(),
                    );
                }
                i = end;
            }
            sorted
        })
    }

    fn code(&mut self, sort: Option<&str>) -> Option<u8> {
        if sort == Some("code") {
            return Some(CODE);
        }
        if let Some(i) = self.sorts[1..].iter().position(|s| s.as_deref() == sort) {
            return Some((i + 1) as u8);
        }
        let i = u8::try_from(self.sorts.len()).ok()?;
        self.sorts.push(sort.map(str::to_owned));
        Some(i)
    }

    // Return the number of previously occupied bytes. On release clear
    // any overrides as well, so the scanner can claim free spans by
    // updating just the common bitmap.
    fn replace(&mut self, start: u64, end: u64, code: u8) -> u64 {
        let mut prior = 0;
        for (i, mask) in masks((start - self.start) as usize, (end - self.start) as usize) {
            if mask == 0 {
                continue;
            }
            let old = self.busy[i] & mask;
            prior += u64::from(old.count_ones());
            if code == FREE {
                self.busy[i] &= !mask;
            } else {
                self.busy[i] |= mask;
            }
            let page = &mut self.tags[i / WORDS];
            if code > CODE && page.is_none() {
                *page = Some(Box::new([[0; 64]; WORDS]));
            }
            if let Some(tags) = page {
                let lo = mask.trailing_zeros() as usize;
                let hi = 64 - mask.leading_zeros() as usize;
                tags[i % WORDS][lo..hi].fill(if code > CODE { code } else { 0 });
            }
        }
        prior
    }

    pub(super) fn occupy(&mut self, start: u64, end: u64, sort: Option<&str>) -> Option<u64> {
        let code = self.code(sort)?;
        Some(end - start - self.replace(start, end, code))
    }

    pub(super) fn release(&mut self, start: u64, end: u64) -> u64 {
        self.replace(start, end, FREE)
    }

    /// If a predicted span is free, keep its mask for the eventual
    /// write. Zero denotes a free span that needs the general word loop.
    #[inline]
    pub(super) fn free_mask(&self, start: u64, end: u64) -> Option<u64> {
        let off = (start - self.start) as usize;
        let bit = off % 64;
        let width = (end - start) as usize;
        if width != 0 && width <= 64 - bit {
            let mask = (u64::MAX >> (64 - width)) << bit;
            return (self.busy[off / 64] & mask == 0).then_some(mask);
        }
        self.free(start, end).then_some(0)
    }

    #[inline]
    pub(super) fn fill_word(&mut self, start: u64, mask: u64) {
        self.invalidate();
        let word = &mut self.busy[(start - self.start) as usize / 64];
        debug_assert_eq!(*word & mask, 0);
        *word |= mask;
    }

    #[inline]
    pub(super) fn free(&self, start: u64, end: u64) -> bool {
        masks((start - self.start) as usize, (end - self.start) as usize)
            .all(|(i, mask)| self.busy[i] & mask == 0)
    }

    #[inline]
    pub(super) fn fill_code(&mut self, start: u64, end: u64) {
        debug_assert!(self.free(start, end));
        self.invalidate();
        for (i, mask) in masks((start - self.start) as usize, (end - self.start) as usize) {
            self.busy[i] |= mask;
        }
    }

    pub(super) fn next_noncode(&self, start: u64, end: u64) -> Option<u64> {
        self.first(
            (start - self.start) as usize,
            (end - self.start) as usize,
            |i| self.data_mask(i),
        )
        .map(|offset| self.start + offset as u64)
    }

    pub(super) fn next_free(&self, addr: u64, stop: u64) -> Option<u64> {
        self.first(
            (addr - self.start) as usize,
            (stop - self.start) as usize,
            |i| !self.busy[i],
        )
        .map(|offset| self.start + offset as u64)
    }

    pub(super) fn next_occupied(
        &self,
        start: u64,
        end: u64,
        exclude: &std::collections::HashSet<Option<String>>,
    ) -> Option<u64> {
        let mut pos = (start - self.start) as usize;
        let limit = (end - self.start) as usize;
        while let Some(hit) = self.first(pos, limit, |i| self.busy[i]) {
            let code = self.at(hit);
            if !exclude.contains(&self.sorts[code as usize]) {
                return Some(self.start + hit as u64);
            }
            pos = self.first(hit, limit, |i| !self.matching(i, code))?;
        }
        None
    }

    #[cfg(test)]
    pub(super) fn cached(&self) -> bool {
        self.cache.get().is_some()
    }

    /// Walk complete runs backwards, counting the whole starting run even
    /// when the cutoff is in its middle. Follow predecessors across the
    /// lower boundary without expanding the entire byte table to ranges.
    pub(super) fn ratio(
        &self,
        addr: u64,
        window: u64,
        sort: Option<&str>,
        sparse: &Ranges,
    ) -> Option<f64> {
        let probe = addr.saturating_sub(1);
        if !self.contains(probe) {
            return None;
        }
        let i = self.first((probe - self.start) as usize, self.len(), |i| self.busy[i])?;
        let wanted = self.at(i);
        if self.sorts[wanted as usize].as_deref() != sort {
            return Some(0.0);
        }
        let mut end = self.run_end(i, wanted)?;
        let mut total = 0u64;
        let mut matched = 0u64;
        loop {
            let code = self.at(end - 1);
            let start = self.run_start(end, code);
            if code != FREE {
                let len = (end - start) as u64;
                total += len;
                if code == wanted {
                    matched += len;
                }
            }
            if start == 0 {
                // A touching sparse run of the same sort belongs to the
                // first dense run, even if we already reached the cutoff.
                let mut before = self.start;
                let joins = code != FREE
                    && before > 0
                    && sparse.get(&(before - 1)) == Some(&self.sorts[code as usize]);
                while total < window || (before == self.start && joins) {
                    let Some((range, kind)) = super::SegmentList::prev_segment_in(sparse, before)
                    else {
                        return Some(0.0);
                    };
                    let size = range.end - range.start;
                    total += size;
                    if kind.as_deref() == sort {
                        matched += size;
                    }
                    before = range.start;
                }
            }
            if total >= window {
                return Some(matched as f64 / total as f64);
            }
            end = start;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks_match_byte_occupancy_across_unaligned_pages_and_sort_changes() {
        const N: usize = 2 * WORDS * 64 + 13;
        let base = 0x1234_0000_0003;
        let at = |i: usize| base + i as u64;
        let mut d = Dense::new(base, at(N));
        let mut plain = [FREE; N];
        let names = [
            None,
            Some("code"),
            Some("pointer-array"),
            None,
            Some("other"),
        ];
        let mut seed = 7usize;
        for round in 0..512 {
            seed = seed.wrapping_mul(214013).wrapping_add(2531011);
            let lo = (seed >> 8) % (N + 1);
            let hi = (lo + (seed & 255)).min(N);
            let kind = round % names.len();
            let previous = plain[lo..hi].iter().filter(|&&v| v != FREE).count();
            assert_eq!(d.free(at(lo), at(hi)), previous == 0);
            if kind == 0 {
                assert_eq!(d.release(at(lo), at(hi)), previous as u64);
            } else if kind == 1 && previous == 0 {
                d.fill_code(at(lo), at(hi));
            } else {
                assert_eq!(
                    d.occupy(at(lo), at(hi), names[kind]),
                    Some((hi - lo - previous) as u64)
                );
            }
            plain[lo..hi].fill(kind as u8);
            let from = lo.saturating_sub(13);
            let until = (hi + 101).min(N);
            assert_eq!(
                d.next_free(at(from), at(until)),
                (from..until).find(|&i| plain[i] == FREE).map(at)
            );
            assert_eq!(
                d.next_noncode(at(from), at(until)),
                (from..until).find(|&i| plain[i] > CODE).map(at)
            );
            let excluded =
                std::collections::HashSet::from([Some("pointer-array".to_string()), None]);
            assert_eq!(
                d.next_occupied(at(from), at(until), &excluded),
                (from..until).find(|&i| matches!(plain[i], 1 | 4)).map(at)
            );
            assert!(
                d.gaps(at(from), at(until)).eq((from + 1..until)
                    .filter(|&i| plain[i - 1] != FREE && plain[i] == FREE)
                    .map(at))
            );
            for i in [from, lo, hi, N - 1] {
                if i >= N {
                    continue;
                }
                let code = plain[i];
                assert_eq!(d.at(i), code);
                assert_eq!(
                    d.run_start(i + 1, code),
                    plain[..=i]
                        .iter()
                        .rposition(|&c| c != code)
                        .map_or(0, |j| j + 1)
                );
                assert_eq!(d.run_end(i, code), (i..N).find(|&j| plain[j] != code));
            }
        }
    }
}
