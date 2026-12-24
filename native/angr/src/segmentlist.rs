use std::borrow::Cow;
use std::cmp::{max, min};
use std::collections::HashSet;
use std::ops::Range;

use pyo3::{
    exceptions::{PyStopIteration, PyValueError},
    prelude::*,
    types::PyTuple,
};
use rangemap::RangeMap;

mod dense;
use dense::Dense;

#[pyclass(module = "angr.rustylib.segmentlist", from_py_object, get_all)]
#[derive(Clone, Debug)]
pub struct Segment {
    start: u64,
    end: u64,
    sort: Option<String>,
}

#[pymethods]
impl Segment {
    #[new]
    #[pyo3(signature = (start, end, sort=None))]
    pub fn new(start: u64, end: u64, sort: Option<String>) -> PyResult<Self> {
        if end < start {
            return Err(PyValueError::new_err(format!(
                "Segment end {end:#x} precedes start {start:#x}"
            )));
        }
        Ok(Segment { start, end, sort })
    }

    pub fn __getnewargs__(&self) -> (u64, u64, Option<String>) {
        (self.start, self.end, self.sort.clone())
    }

    pub fn copy(&self) -> Self {
        self.clone()
    }

    #[getter]
    pub fn size(&self) -> u64 {
        self.end - self.start
    }

    fn __repr__(&self) -> String {
        format!(
            "[{:#x}-{:#x}, {}]",
            self.start,
            self.end,
            self.sort.clone().unwrap_or("None".to_string())
        )
    }
}

/// Should be called a SegmentMap!
#[derive(Clone, Default)]
#[pyclass(module = "angr.rustylib.segmentlist", from_py_object)]
pub struct SegmentList {
    map: RangeMap<u64, Option<String>>,
    dense: Option<Dense>,
    bytes_occupied: u64,
}

/// Hold the same segment state between checking a predicted block's
/// boundary and committing its actual length. A rejected prediction
/// simply drops the view without changing occupancy.
pub(crate) struct CodeSpan<'a> {
    list: &'a mut SegmentList,
    start: u64,
    pub limit: u64,
    free_mask: Option<u64>,
}

impl CodeSpan<'_> {
    pub(crate) fn occupy(self, size: u64) {
        if let Some(mask) = self.free_mask
            && size <= self.limit
        {
            let dense = self.list.dense.as_mut().unwrap();
            if mask != 0 && size == self.limit {
                dense.fill_word(self.start, mask);
            } else {
                dense.fill_code(self.start, self.start + size);
            }
            self.list.bytes_occupied += size;
        } else {
            self.list.occupy_borrowed(self.start, size, Some("code"));
        }
    }
}

impl SegmentList {
    /// A free dense span has no code or data boundary and every byte
    /// we eventually mark contributes to the occupied count.
    pub(crate) fn code_span(&mut self, start: u64, distance: u64) -> CodeSpan<'_> {
        let free_mask = self.dense.as_ref().and_then(|dense| {
            let end = start.checked_add(distance)?;
            if start < dense.start || end > dense.end {
                return None;
            }
            dense.free_mask(start, end)
        });
        let limit = if free_mask.is_some() {
            distance
        } else {
            self.next_noncode(start, distance)
                .map_or(distance, |end| end - start)
        };
        CodeSpan {
            list: self,
            start,
            limit,
            free_mask,
        }
    }

    pub(crate) fn enable_dense(
        &mut self,
        regions: &[(u64, u64)],
        segments: &[crate::cfg::scan::RegionInfo],
    ) -> Option<(u64, u64)> {
        let &(start, end) = regions.iter().max_by_key(|(a, b)| b.saturating_sub(*a))?;
        if self.dense.is_none()
            && (1024 * 1024..=64 * 1024 * 1024).contains(&end.saturating_sub(start))
            && !self.map.overlaps(&(start..end))
        {
            // Follow the code span into neighboring data segments when
            // collecting references. Limit the total allocation even when
            // the input describes a very large address space or BSS.
            let limit = start.saturating_add((4 * (end - start)).min(64 << 20));
            let mut stop = end;
            for seg in segments {
                if seg.vaddr <= stop.saturating_add(2 << 20)
                    && seg.end() > stop
                    && seg.end() <= limit
                {
                    stop = seg.end();
                }
            }
            // Sections may already contain a few pointers discovered
            // while parsing metadata. Copy just their intersections with
            // this span into the byte map and leave the rest sparse.
            let mut dense = Dense::new(start, stop);
            if end < stop && self.map.overlaps(&(end..stop)) {
                for (r, sort) in self.map.overlapping(end..stop) {
                    dense.occupy(end.max(r.start), stop.min(r.end), sort.as_deref())?;
                }
                self.map.remove(end..stop);
            }
            self.dense = Some(dense);
            // Tracing and the function head index only need code.
            return Some((start, end));
        }
        self.dense.as_ref().map(|d| {
            if d.start == start && end <= d.end {
                (start, end)
            } else {
                (d.start, d.end)
            }
        })
    }

    pub(crate) fn dense_gaps(&self, start: u64, end: u64) -> impl Iterator<Item = u64> + '_ {
        self.dense.iter().flat_map(move |d| d.gaps(start, end))
    }

    fn ranges(&self) -> &RangeMap<u64, Option<String>> {
        self.dense
            .as_ref()
            .map_or(&self.map, |d| d.ranges(&self.map))
    }

    /// An edit straddling the two representations (or exhausting the
    /// dictionary of sorts) switches back to the general range map.
    fn merge_dense(&mut self) {
        if let Some(dense) = self.dense.take() {
            self.map = dense.ranges(&self.map).clone();
        }
    }

    pub(crate) fn occupy_borrowed(&mut self, address: u64, size: u64, sort: Option<&str>) {
        self.occupy_inner(address, size, sort.map(Cow::Borrowed));
    }

    fn occupy_inner(&mut self, address: u64, size: u64, sort: Option<Cow<'_, str>>) {
        if size == 0 {
            return;
        }
        // ensure address + size does not overflow
        if address.checked_add(size).is_none() {
            return;
        }
        let end = address + size;
        if let Some(d) = &mut self.dense {
            d.invalidate();
            if address >= d.start
                && end <= d.end
                && let Some(added) = d.occupy(address, end, sort.as_deref())
            {
                self.bytes_occupied += added;
                return;
            }
            if end > d.start && address < d.end {
                self.merge_dense();
            }
        }
        // Tidy passes can confirm the same sparse data record many
        // times. Replacing an equal subrange leaves the map unchanged.
        if let Some((range, previous)) = self.map.get_key_value(&address)
            && end <= range.end
            && previous.as_deref() == sort.as_deref()
        {
            return;
        }
        let new_range = address..end;
        let overlapped: u64 = self
            .map
            .overlapping(new_range.clone())
            .map(|(r, _)| {
                let s = max(r.start, new_range.start);
                let e = min(r.end, new_range.end);
                e.saturating_sub(s)
            })
            .sum();
        let added = size.saturating_sub(overlapped);
        self.map.insert(new_range, sort.map(Cow::into_owned));
        self.bytes_occupied = self.bytes_occupied.saturating_add(added);
    }

    pub(crate) fn sort_at(&self, addr: u64) -> Option<&str> {
        if let Some(d) = &self.dense
            && d.contains(addr)
        {
            return d.sort_at(addr);
        }
        self.map.get(&addr)?.as_deref()
    }

    /// Like next_free_pos, clamped to the next data record. Gap filling
    /// visits records in order, often inside the same long occupied run.
    /// Only stop early when a free byte is known to exist farther on.
    pub(crate) fn next_free_for_gap(&self, addr: u64, limit: u64) -> Option<u64> {
        if let Some(d) = &self.dense
            && d.contains(addr)
            && limit <= d.end
            && d.end < u64::MAX
            && !self.map.contains_key(&d.end)
        {
            return Some(d.next_free(addr, limit).unwrap_or(limit));
        }
        self.next_free_pos(addr).map(|v| v.min(limit))
    }

    /// The block scanner asks this at every lift. It only ever excludes `code`.
    pub(crate) fn next_noncode(&self, address: u64, distance: u64) -> Option<u64> {
        let end = address.saturating_add(distance);
        let mut candidate = None;
        if let Some(d) = &self.dense
            && end > d.start
            && address < d.end
        {
            candidate = d.next_noncode(address.max(d.start), end.min(d.end));
            if address >= d.start && (candidate.is_some() || end <= d.end) {
                return candidate;
            }
        }
        self.map
            .overlapping(address..candidate.unwrap_or(end))
            .find(|(_, sort)| sort.as_deref() != Some("code"))
            .map(|(range, _)| range.start.max(address))
            .or(candidate)
    }

    pub fn len(&self) -> usize {
        self.ranges().len()
    }

    pub fn is_empty(&self) -> bool {
        self.bytes_occupied == 0
    }

    pub fn get_segment(&self, address: u64) -> Option<(u64, u64, Option<String>)> {
        self.ranges()
            .get_key_value(&address)
            .map(|(range, sort)| (range.start, range.end - range.start, sort.clone()))
    }

    /// The last segment that starts before `before`.
    ///
    /// `rangemap` offers no predecessor query, and its `Overlapping` iterator is unbounded above,
    /// which makes iterating it backwards linear in the number of segments above `before`. Instead,
    /// grow a search window exponentially until it reaches a segment, then bisect it down to the
    /// smallest window that still does: that window can only contain the segment we are after.
    /// Every step is a point query, so this is O(log n * log gap).
    fn prev_segment_in(
        map: &RangeMap<u64, Option<String>>,
        before: u64,
    ) -> Option<(&Range<u64>, &Option<String>)> {
        if before == 0 {
            return None;
        }
        let mut hi = 1u64;
        while !map.overlaps(&(before.saturating_sub(hi)..before)) {
            if before.saturating_sub(hi) == 0 {
                return None;
            }
            hi = hi.saturating_mul(2);
        }
        let mut lo = hi / 2; // does not reach a segment (0 when hi == 1)
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if map.overlaps(&(before.saturating_sub(mid)..before)) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        map.overlapping(before.saturating_sub(hi)..before).next()
    }

    #[cfg(test)]
    fn prev_segment(&self, before: u64) -> Option<(&Range<u64>, &Option<String>)> {
        Self::prev_segment_in(self.ranges(), before)
    }

    fn map_ratio(
        map: &RangeMap<u64, Option<String>>,
        probe: u64,
        window_size: u64,
        sort: &Option<String>,
        dense_end: Option<u64>,
    ) -> Option<f64> {
        let Some((mut range, mut seg_sort)) = map.overlapping(probe..u64::MAX).next() else {
            return Some(0.0);
        };
        if seg_sort != sort {
            return Some(0.0);
        }
        let mut total = 0u64;
        let mut matching = 0u64;
        loop {
            if dense_end.is_some_and(|end| range.start <= end) {
                return None;
            }
            let size = range.end - range.start;
            if seg_sort == sort {
                matching = matching.saturating_add(size);
            }
            total = total.saturating_add(size);
            if total >= window_size {
                return Some(matching as f64 / total as f64);
            }
            (range, seg_sort) = Self::prev_segment_in(map, range.start)?;
        }
    }
}

#[pymethods]
impl SegmentList {
    #[new]
    pub fn new() -> Self {
        SegmentList {
            map: RangeMap::new(),
            dense: None,
            bytes_occupied: 0,
        }
    }

    pub fn __getnewargs__(&self, py: Python<'_>) -> Py<PyTuple> {
        PyTuple::empty(py).unbind()
    }

    pub fn __getstate__(&self) -> Vec<(u64, u64, Option<String>)> {
        self.ranges()
            .iter()
            .map(|(r, sort)| (r.start, r.end - r.start, sort.clone()))
            .collect()
    }

    pub fn __setstate__(&mut self, state: Vec<(u64, u64, Option<String>)>) {
        // occupy() only ever adds to bytes_occupied, so reset it along with the map
        self.map.clear();
        self.dense = None;
        self.bytes_occupied = 0;
        for (start, size, sort) in state {
            self.occupy(start, size, sort);
        }
    }

    pub fn __len__(&self) -> usize {
        self.ranges().len()
    }

    pub fn __getitem__(&self, idx: usize) -> PyResult<Segment> {
        self.ranges()
            .iter()
            .nth(idx)
            .map(|(r, sort)| Segment {
                start: r.start,
                end: r.end,
                sort: sort.clone(),
            })
            .ok_or_else(|| {
                PyErr::new::<pyo3::exceptions::PyIndexError, _>(format!("Index {idx} out of range"))
            })
    }

    pub fn __iter__(&self) -> SegmentListIter {
        SegmentListIter::new(self)
    }

    #[getter]
    pub fn occupied_size(&self) -> u64 {
        self.bytes_occupied
    }

    #[getter]
    pub fn has_blocks(&self) -> bool {
        self.bytes_occupied != 0
    }

    /// The index of the segment containing `addr` or, if `addr` is in a gap, of the next segment
    /// after it; `None` past the last segment. Segments are half-open, so the address just past a
    /// segment's end belongs to whatever follows it.
    ///
    /// This is O(n): an index into the map cannot be computed any faster. Prefer the point-query
    /// methods (`occupied_by`, `occupied_by_sort`, ...) wherever an index is not strictly needed.
    pub fn search(&self, addr: u64) -> Option<usize> {
        self.ranges()
            .iter()
            .enumerate()
            .find(|(_, (range, _))| range.end > addr)
            .map(|(index, _)| index)
    }

    /// The fraction of bytes belonging to segments of sort `sort`, among the last `window_size`
    /// occupied bytes at or before `addr`.
    ///
    /// The walk starts at the first segment that ends at or after `addr` (so a segment ending
    /// exactly at `addr` counts) and moves backwards, skipping over gaps, until `window_size`
    /// bytes have been covered. Returns 0.0 when the starting segment has a different sort, or
    /// when fewer than `window_size` occupied bytes are available.
    #[pyo3(signature = (addr, window_size, sort))]
    pub fn sort_ratio_backwards(&self, addr: u64, window_size: u64, sort: Option<String>) -> f64 {
        let probe = addr.saturating_sub(1);
        if let Some(d) = &self.dense {
            if let Some(ratio) = d.ratio(addr, window_size, sort.as_deref(), &self.map) {
                return ratio;
            }
            // Later executable regions are sparse. Rebuilding the merged
            // map for every new candidate costs a full walk of the text
            // region each time. Only merge if a run can reach its boundary.
            if probe >= d.end
                && let Some(ratio) =
                    Self::map_ratio(&self.map, probe, window_size, &sort, Some(d.end))
            {
                return ratio;
            }
        }
        Self::map_ratio(self.ranges(), probe, window_size, &sort, None).unwrap_or(0.0)
    }

    pub fn next_free_pos(&self, address: u64) -> Option<u64> {
        let next_sparse = |a| self.map.gaps(&(a..u64::MAX)).next().map(|r| r.start);
        if let Some(d) = &self.dense {
            let addr = if d.contains(address) {
                address
            } else {
                next_sparse(address)?
            };
            if d.contains(addr) {
                return d.next_free(addr, d.end).or_else(|| next_sparse(d.end));
            }
            Some(addr)
        } else {
            next_sparse(address)
        }
    }

    /// Returns the next occupied position that is not in the given set of sorts.
    #[pyo3(signature = (address, sorts, max_distance = None))]
    pub fn next_pos_with_sort_not_in(
        &self,
        address: u64,
        sorts: HashSet<Option<String>>,
        max_distance: Option<u64>,
    ) -> Option<u64> {
        // Determine the end of the search range
        let end = address.saturating_add(max_distance.unwrap_or(u64::MAX));
        if sorts.len() == 1
            && sorts
                .iter()
                .next()
                .is_some_and(|s| s.as_deref() == Some("code"))
        {
            return self.next_noncode(address, end - address);
        }
        // Gap filling interleaves this query with many point updates.
        // Search both spans without rebuilding the ordered view on every write.
        if let Some(d) = &self.dense
            && address >= d.start
            && end <= d.end
        {
            return d.next_occupied(address, end, &sorts);
        }
        let sparse = self
            .map
            .overlapping(address..end)
            .filter(|(_, sort)| !sorts.contains(sort))
            .map(|(range, _)| std::cmp::max(range.start, address))
            .next();
        if let Some(d) = &self.dense {
            let start = address.max(d.start);
            let limit = sparse.unwrap_or(end).min(d.end);
            if start < limit {
                return d.next_occupied(start, limit, &sorts).or(sparse);
            }
        }
        sparse
    }

    pub fn is_occupied(&self, address: u64) -> bool {
        if let Some(d) = &self.dense
            && d.contains(address)
        {
            return d.occupied(address);
        }
        self.map.contains_key(&address)
    }

    pub fn occupied_by_sort(&self, address: u64) -> Option<String> {
        self.sort_at(address).map(str::to_owned)
    }

    pub fn occupied_by(&self, address: u64) -> Option<(u64, u64, Option<String>)> {
        self.ranges()
            .get_key_value(&address)
            .map(|(range, sort)| (range.start, range.end - range.start, sort.clone()))
    }

    pub fn occupy(&mut self, address: u64, size: u64, sort: Option<String>) {
        self.occupy_inner(address, size, sort.map(Cow::Owned));
    }

    pub fn update(&mut self, other: &SegmentList) {
        for (r, sort) in other.ranges().iter() {
            let size = r.end - r.start;
            self.occupy(r.start, size, sort.clone());
        }
    }

    pub fn release(&mut self, address: u64, size: u64) {
        if size == 0 {
            return;
        }
        // ensure address + size does not overflow
        if address.checked_add(size).is_none() {
            return;
        }
        let end = address + size;
        if let Some(d) = &mut self.dense {
            d.invalidate();
            if address >= d.start && end <= d.end {
                self.bytes_occupied -= d.release(address, end);
                return;
            }
            if end > d.start && address < d.end {
                self.merge_dense();
            }
        }
        let rem = address..end;
        let removed: u64 = self
            .map
            .overlapping(rem.clone())
            .map(|(r, _)| {
                let s = max(r.start, rem.start);
                let e = min(r.end, rem.end);
                e.saturating_sub(s)
            })
            .sum();
        self.map.remove(rem);
        self.bytes_occupied = self.bytes_occupied.saturating_sub(removed);
    }

    pub fn copy(&self) -> SegmentList {
        self.clone()
    }
}

#[pyclass]
pub struct SegmentListIter {
    // snapshot taken up front: walking the map by index would be quadratic over a full iteration
    segments: std::vec::IntoIter<Segment>,
}

#[pymethods]
impl SegmentListIter {
    #[new]
    fn new(segmentlist: &SegmentList) -> Self {
        Self {
            segments: segmentlist
                .ranges()
                .iter()
                .map(|(range, sort)| Segment {
                    start: range.start,
                    end: range.end,
                    sort: sort.clone(),
                })
                .collect::<Vec<_>>()
                .into_iter(),
        }
    }

    fn __iter__(self_: Bound<'_, Self>) -> Bound<'_, Self> {
        self_
    }

    fn __next__(&mut self) -> PyResult<Segment> {
        self.segments
            .next()
            .ok_or_else(|| PyErr::new::<PyStopIteration, _>(""))
    }
}

#[pymodule]
pub fn segmentlist(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Segment>()?;
    m.add_class::<SegmentList>()?;
    m.add_class::<SegmentListIter>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::SegmentList;

    /// The pre-existing O(n) algorithm: search() for the starting index, then walk backwards
    /// through the map by index. Used to pin sort_ratio_backwards() to the old behavior, which
    /// starts at a segment ending exactly at `addr`, hence `search(addr - 1)`.
    fn ratio_reference(sl: &SegmentList, addr: u64, window_size: u64, sort: Option<&str>) -> f64 {
        let sort = sort.map(str::to_string);
        let segments: Vec<_> = sl
            .map
            .iter()
            .map(|(r, s)| (r.end - r.start, s.clone()))
            .collect();
        let Some(mut idx) = sl.search(addr.saturating_sub(1)) else {
            return 0.0;
        };
        if segments[idx].1 != sort {
            return 0.0;
        }
        let (mut total, mut matching) = (0u64, 0u64);
        loop {
            let (size, seg_sort) = &segments[idx];
            if *seg_sort == sort {
                matching += size;
            }
            total += size;
            if total >= window_size {
                break;
            }
            if idx == 0 {
                return 0.0;
            }
            idx -= 1;
        }
        matching as f64 / total as f64
    }

    /// A deterministic xorshift, so the randomized cases stay reproducible.
    struct Rng(u64);

    #[test]
    fn ratio_across_dense_start_includes_touching_runs() {
        let mut plain = SegmentList::new();
        let mut dense = SegmentList::new();
        dense.enable_dense(&[(1000, 2 << 20)], &[]);
        for sl in [&mut plain, &mut dense] {
            sl.occupy(800, 70, Some("code".into()));
            sl.occupy(940, 60, Some("nodecode".into()));
            sl.occupy(1000, 30, Some("nodecode".into()));
            sl.occupy(1030, 40, Some("code".into()));
            sl.occupy(1075, 4, Some("nodecode".into()));
        }
        for addr in [1001, 1030, 1040, 1074, 1079] {
            for len in [0, 1, 20, 50, 100, 200, 512] {
                let ratio =
                    |sl: &SegmentList| sl.sort_ratio_backwards(addr, len, Some("nodecode".into()));
                assert_eq!(ratio(&plain), ratio(&dense));
            }
        }
        assert!(!dense.dense.as_ref().unwrap().cached());
    }

    #[test]
    fn sweep_predictions_only_visit_holes_in_the_dense_region() {
        let base = 0xffff_ffff_8100_0000;
        let mut sl = SegmentList::new();
        sl.enable_dense(&[(base, base + (2 << 20))], &[]);
        sl.occupy(base, 3, Some("code".into()));
        sl.occupy(base + 3, 2, Some("alignment".into()));
        sl.occupy(base + 9, 4, Some("code".into()));
        sl.occupy(base + (3 << 20), 8, Some("data".into()));
        assert_eq!(
            sl.dense_gaps(0, u64::MAX).collect::<Vec<_>>(),
            vec![base + 5, base + 13]
        );
        assert_eq!(
            sl.dense_gaps(base + 3, base + 13).collect::<Vec<_>>(),
            vec![base + 5]
        );
        assert!(sl.dense_gaps(base + 5, base + 12).next().is_none());
        assert!(!sl.dense.as_ref().unwrap().cached());
    }

    #[test]
    fn dense_gaps_match_adjacent_bytes_for_every_tail_and_alignment() {
        let base = u64::MAX - 256;
        let mut dense = super::Dense::new(base, u64::MAX);
        let mut cells = [false; 256];
        for (i, bit) in cells.iter_mut().enumerate() {
            if i % 7 < 3 || i % 64 == 63 {
                let a = base + i as u64;
                let kind = if i % 2 == 0 { "code" } else { "alignment" };
                dense.occupy(a, a + 1, Some(kind)).unwrap();
                *bit = true;
            }
        }
        for start in 0..64 {
            for end in start..=cells.len() {
                let lo = base + start as u64;
                let hi = base + end as u64;
                assert_eq!(dense.free(lo, hi), !cells[start..end].contains(&true));
                let expected = (start + 1..end)
                    .filter(|&i| cells[i - 1] && !cells[i])
                    .map(|i| base + i as u64);
                assert!(dense.gaps(lo, hi).eq(expected), "{start}..{end}");
            }
        }
    }

    #[test]
    fn filling_gaps_never_materializes_dense_ranges() {
        let mut sl = SegmentList::new();
        sl.enable_dense(&[(100, 2 << 20)], &[]);
        sl.occupy(200, 20, Some("code".into()));
        sl.occupy(800, 8, Some("alignment".into()));
        sl.occupy(3 << 20, 16, Some("data".into()));
        for start in [0, 200, 211, 222, 800, 3 << 20] {
            for size in [0, 1, 12, 32, 2 << 20] {
                let limit = start + size;
                assert_eq!(
                    sl.next_free_for_gap(start, limit),
                    sl.next_free_pos(start).map(|v| v.min(limit))
                );
            }
        }
        for (from, want) in [(50, 200), (200, 200), (222, 800), (819, 3 << 20)] {
            assert_eq!(
                sl.next_pos_with_sort_not_in(from, Default::default(), None),
                Some(want)
            );
        }
        assert_eq!(
            sl.next_pos_with_sort_not_in(200, [Some("code".into())].into(), None),
            Some(800)
        );
        assert_eq!(
            sl.next_pos_with_sort_not_in(200, [Some("code".into())].into(), Some(600)),
            None
        );
        assert_eq!(
            sl.sort_ratio_backwards(3 << 20, 8, Some("nodecode".into())),
            0.0
        );
        sl.occupy((3 << 20) + 16, 4, Some("nodecode".into()));
        assert_eq!(
            sl.sort_ratio_backwards((3 << 20) + 18, 8, Some("nodecode".into())),
            0.2
        );
        assert!(!sl.dense.as_ref().unwrap().cached());
    }

    #[test]
    fn existing_data_ranges_move_into_the_dense_span_without_recounting() {
        let start = 0x1000;
        let end = start + (1 << 20);
        let stop = end + 2048;
        let regions = [(start, end)];
        let segments = [crate::cfg::scan::RegionInfo {
            vaddr: end,
            memsize: stop - end,
            filesize: None,
            name: None,
            is_executable: false,
            is_readable: true,
            is_writable: true,
            only_uninit: false,
        }];
        let mut sparse = SegmentList::new();
        sparse.occupy(start - 10, 9, None);
        sparse.occupy(end, 8, Some("data".into()));
        sparse.occupy(end + 16, 4, None);
        sparse.occupy(stop - 8, 16, Some("pointer".into()));
        let mut dense = sparse.clone();
        for _ in 0..2 {
            assert_eq!(dense.enable_dense(&regions, &segments), Some((start, end)));
            assert_eq!(dense.dense.as_ref().unwrap().end, stop);
            assert!(!dense.map.overlaps(&(start..stop)));
            for a in [
                start - 5,
                start,
                end - 1,
                end,
                end + 16,
                stop - 1,
                stop,
                stop + 9,
            ] {
                assert_eq!(dense.is_occupied(a), sparse.is_occupied(a));
                assert_eq!(dense.sort_at(a), sparse.sort_at(a));
                assert_eq!(dense.next_free_pos(a), sparse.next_free_pos(a));
                assert_eq!(dense.next_noncode(a, 2048), sparse.next_noncode(a, 2048));
            }
            assert_eq!(dense.occupied_size(), sparse.occupied_size());
            assert_eq!(dense.__getstate__(), sparse.__getstate__());
            for sl in [&mut sparse, &mut dense] {
                sl.occupy(end - 5, 5, Some("code".into()));
                sl.occupy(end + 3, 12, Some("other".into()));
            }
        }
        for sl in [&mut sparse, &mut dense] {
            sl.occupy(stop - 3, 7, Some("crossing".into()));
        }
        assert_eq!(dense.__getstate__(), sparse.__getstate__());
        assert_eq!(dense.occupied_size(), sparse.occupied_size());
    }

    #[test]
    fn code_masks_respect_partial_predictions_and_word_boundaries() {
        for (off, width) in [
            (0, 64),
            (4, 60),
            (4, 61),
            (63, 1),
            (63, 2),
            (64, 63),
            (127, 65),
        ] {
            for len in [1, width] {
                let mut actual = SegmentList::new();
                actual.dense = Some(super::Dense::new(101, 301));
                let mut expected = SegmentList::new();
                let at = 101 + off;
                // Dropping the prediction must leave the cached ranges unchanged.
                let _ = actual.code_span(at, width);
                assert!(actual.ranges().is_empty());
                actual.code_span(at, width).occupy(len);
                expected.occupy_borrowed(at, len, Some("code"));
                assert_eq!(actual.ranges(), expected.ranges());
                assert_eq!(actual.occupied_size(), len);
            }
        }
    }

    #[test]
    fn code_spans_match_ordinary_boundary_and_occupancy_checks() {
        let mut actual = SegmentList::new();
        actual.dense = Some(super::Dense::new(128, 4224));
        actual.occupy_borrowed(300, 4, Some("data"));
        let mut expected = actual.clone();
        let mut rng = Rng(0xc04e);
        for n in 0..2048 {
            let addr = match n {
                0 => 196,
                1 => 192,
                2 => 288,
                _ => 128 + rng.next(3904),
            };
            let width = if n < 3 { 32 } else { 1 + rng.next(80) };
            let limit = expected
                .next_noncode(addr, width)
                .map_or(width, |e| e - addr);
            let span = actual.code_span(addr, width);
            assert_eq!(span.limit, limit);
            if n % 7 != 3 && limit > 0 {
                let size = 1 + rng.next(limit);
                span.occupy(size);
                expected.occupy_borrowed(addr, size, Some("code"));
            }
            assert_eq!(actual.occupied_size(), expected.occupied_size());
            if n % 97 == 0 {
                assert_eq!(actual.ranges(), expected.ranges());
            }
        }
        actual.code_span(4230, 5).occupy(4);
        expected.occupy_borrowed(4230, 4, Some("code"));
        actual.code_span(126, 8).occupy(6);
        expected.occupy_borrowed(126, 6, Some("code"));
        assert_eq!(actual.occupied_size(), expected.occupied_size());
        assert_eq!(actual.ranges(), expected.ranges());
    }

    #[test]
    fn dense_matches_range_map() {
        let mut sparse = SegmentList::new();
        let mut dense = SegmentList::new();
        // Include adjacent segments that coalesce across the two boundaries.
        for s in [&mut sparse, &mut dense] {
            s.occupy(0, 128, Some("code".into()));
            s.occupy(4224, 12, Some("nodecode".into()));
        }
        dense.dense = Some(super::Dense::new(128, 4224));
        let mut rng = Rng(0x123456789abcdef);
        for i in 0..800 {
            let start = 128 + rng.next(4096);
            let size = (1 + rng.next(128)).min(4224 - start);
            let sort = [None, Some("code"), Some("nodecode"), Some("data")][rng.next(4) as usize]
                .map(str::to_owned);
            for s in [&mut sparse, &mut dense] {
                if i % 5 == 0 {
                    s.release(start, size);
                } else {
                    s.occupy(start, size, sort.clone());
                }
            }
            assert_eq!(dense.occupied_size(), sparse.occupied_size());
            for addr in [127, 128, 4223, 4224, rng.next(4300)] {
                assert_eq!(dense.sort_at(addr), sparse.sort_at(addr));
                assert_eq!(dense.is_occupied(addr), sparse.is_occupied(addr));
                assert_eq!(dense.next_free_pos(addr), sparse.next_free_pos(addr));
                let dist = 1 + rng.next(400);
                assert_eq!(
                    dense.next_noncode(addr, dist),
                    sparse.next_noncode(addr, dist)
                );
                assert_eq!(
                    dense.next_pos_with_sort_not_in(addr, Default::default(), Some(dist)),
                    sparse.next_pos_with_sort_not_in(addr, Default::default(), Some(dist))
                );
                assert_eq!(
                    dense.sort_ratio_backwards(addr, 40, sort.clone()),
                    sparse.sort_ratio_backwards(addr, 40, sort.clone())
                );
            }
            if i % 10 == 0 {
                assert_eq!(dense.__getstate__(), sparse.__getstate__());
            }
        }
        assert!(dense.dense.is_some());
        for s in [&mut sparse, &mut dense] {
            s.occupy(127, 64, Some("alignment".into()));
        }
        assert!(dense.dense.is_none());
        assert_eq!(dense.__getstate__(), sparse.__getstate__());
    }

    impl Rng {
        fn next(&mut self, bound: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % bound
        }
    }

    #[test]
    fn prev_segment_walks_backwards() {
        let mut sl = SegmentList::new();
        sl.occupy(10, 5, Some("a".to_string()));
        sl.occupy(1000, 5, Some("b".to_string()));
        sl.occupy(1005, 5, Some("c".to_string()));

        assert_eq!(sl.prev_segment(0), None);
        assert_eq!(sl.prev_segment(10), None);
        assert_eq!(sl.prev_segment(1005).unwrap().0, &(1000..1005));
        assert_eq!(sl.prev_segment(1000).unwrap().0, &(10..15));
        // an address in the middle of a gap
        assert_eq!(sl.prev_segment(500).unwrap().0, &(10..15));
        // past the end of every segment
        assert_eq!(sl.prev_segment(u64::MAX).unwrap().0, &(1005..1010));
    }

    #[test]
    fn prev_segment_matches_brute_force() {
        let mut rng = Rng(0x2545F4914F6CDD1D);
        for _ in 0..50 {
            let mut sl = SegmentList::new();
            let mut addr = 0;
            for i in 0..40 {
                addr += rng.next(64);
                let size = 1 + rng.next(16);
                sl.occupy(addr, size, Some(format!("s{}", i % 3)));
                addr += size;
            }
            let starts: Vec<u64> = sl.map.iter().map(|(r, _)| r.start).collect();
            for probe in 0..addr + 8 {
                let expected = starts.iter().rev().find(|&&s| s < probe);
                assert_eq!(
                    sl.prev_segment(probe).map(|(r, _)| r.start).as_ref(),
                    expected,
                    "probe {probe:#x}"
                );
            }
        }
    }

    #[test]
    fn sort_ratio_backwards_basics() {
        let mut sl = SegmentList::new();
        sl.occupy(0, 100, Some("code".to_string()));
        sl.occupy(100, 100, Some("nodecode".to_string()));
        sl.occupy(200, 100, Some("code".to_string()));
        sl.occupy(300, 100, Some("nodecode".to_string()));

        // the walk starts inside the last segment and covers the whole map
        assert_eq!(
            sl.sort_ratio_backwards(399, 400, Some("nodecode".into())),
            0.5
        );
        // ... and only the last two segments with a smaller window
        assert_eq!(
            sl.sort_ratio_backwards(399, 200, Some("nodecode".into())),
            0.5
        );
        assert_eq!(
            sl.sort_ratio_backwards(399, 100, Some("nodecode".into())),
            1.0
        );
        // the starting segment has the wrong sort
        assert_eq!(
            sl.sort_ratio_backwards(250, 100, Some("nodecode".into())),
            0.0
        );
        // not enough occupied bytes
        assert_eq!(
            sl.sort_ratio_backwards(399, 500, Some("nodecode".into())),
            0.0
        );
        // beyond every segment
        assert_eq!(
            sl.sort_ratio_backwards(500, 100, Some("nodecode".into())),
            0.0
        );
        // empty list
        assert_eq!(
            SegmentList::new().sort_ratio_backwards(0, 100, Some("nodecode".into())),
            0.0
        );
    }

    #[test]
    fn sort_ratio_backwards_skips_gaps() {
        let mut sl = SegmentList::new();
        sl.occupy(0, 40, Some("nodecode".to_string()));
        sl.occupy(60, 40, Some("code".to_string()));
        // a 900-byte gap, which the walk steps over without counting it
        sl.occupy(1000, 40, Some("nodecode".to_string()));

        assert_eq!(
            sl.sort_ratio_backwards(1039, 40, Some("nodecode".into())),
            1.0
        );
        assert_eq!(
            sl.sort_ratio_backwards(1039, 80, Some("nodecode".into())),
            0.5
        );
        // the gap contributes nothing, so all three segments fit in a 120-byte window
        assert_eq!(
            sl.sort_ratio_backwards(1039, 120, Some("nodecode".into())),
            2.0 / 3.0
        );
        // ... and there is nothing left to cover a larger one
        assert_eq!(
            sl.sort_ratio_backwards(1039, 121, Some("nodecode".into())),
            0.0
        );
    }

    #[test]
    fn sort_ratio_backwards_matches_reference() {
        let mut rng = Rng(0x9E3779B97F4A7C15);
        for _ in 0..50 {
            let mut sl = SegmentList::new();
            let mut addr = 0;
            for _ in 0..60 {
                // gaps and single-byte segments are both common in CFGFast's segment list
                addr += rng.next(4);
                let size = 1 + rng.next(8);
                let sort = if rng.next(2) == 0 { "nodecode" } else { "code" };
                sl.occupy(addr, size, Some(sort.to_string()));
                addr += size;
            }
            for probe in 0..addr + 4 {
                for window in [1u64, 7, 32, 4096] {
                    assert_eq!(
                        sl.sort_ratio_backwards(probe, window, Some("nodecode".into())),
                        ratio_reference(&sl, probe, window, Some("nodecode")),
                        "probe {probe:#x} window {window}"
                    );
                }
            }
        }
    }

    #[test]
    fn empty_list() {
        let mut sl = SegmentList::new();
        assert_eq!(sl.occupied_size(), 0);
        sl.release(0, 10);
        assert_eq!(sl.occupied_size(), 0);
    }

    #[test]
    fn single_range() {
        let mut sl = SegmentList::new();
        sl.occupy(10, 5, None);
        assert_eq!(sl.occupied_size(), 5);
        assert!(sl.is_occupied(10));
        assert!(!sl.is_occupied(9));
    }

    #[test]
    fn multi_non_overlapping() {
        let mut sl = SegmentList::new();
        sl.occupy(0, 10, None);
        sl.occupy(20, 5, Some("X".to_string()));
        assert_eq!(sl.occupied_size(), 15);
        sl.release(100, 5);
        assert_eq!(sl.occupied_size(), 15);
    }

    #[test]
    fn overlapping_inserts() {
        let mut sl = SegmentList::new();
        sl.occupy(0, 10, None);
        sl.occupy(5, 10, None);
        assert_eq!(sl.occupied_size(), 15);
    }

    #[test]
    fn release_past_the_end_of_the_address_space() {
        let mut sl = SegmentList::new();
        sl.occupy(u64::MAX - 4, 4, None);
        sl.release(u64::MAX, 1);
        sl.release(u64::MAX - 1, 2);
        sl.release(1, u64::MAX);
        assert_eq!(sl.occupied_size(), 4);
        // the non-overflowing range that ends exactly at u64::MAX still releases
        sl.release(u64::MAX - 4, 4);
        assert_eq!(sl.occupied_size(), 0);
    }

    #[test]
    fn full_and_partial_release() {
        let mut sl = SegmentList::new();
        sl.occupy(0, 10, None);
        // partial release [3..8)
        sl.release(3, 5);
        assert_eq!(sl.occupied_size(), 5);
        assert!(sl.is_occupied(2));
        assert!(!sl.is_occupied(4));
        assert!(sl.is_occupied(8));
        // full release
        sl.release(0, 10);
        assert_eq!(sl.occupied_size(), 0);
        assert!(sl.is_empty());
    }

    #[test]
    fn setstate_onto_a_populated_list() {
        let mut src = SegmentList::new();
        src.occupy(0, 10, Some("code".to_string()));
        src.occupy(100, 5, None);
        let state = src.__getstate__();

        let mut sl = SegmentList::new();
        sl.occupy(1000, 50, None);
        sl.__setstate__(state);
        assert_eq!(sl.len(), 2);
        assert!(!sl.is_occupied(1000));
        assert_eq!(sl.occupied_size(), 15);
    }

    #[test]
    fn search_half_open_boundary() {
        let mut sl = SegmentList::new();
        sl.occupy(0, 10, Some("a".to_string()));
        sl.occupy(10, 10, Some("b".to_string()));
        sl.occupy(30, 10, Some("a".to_string()));

        assert_eq!(sl.search(0), Some(0));
        assert_eq!(sl.search(9), Some(0));
        // segments are half-open: 10 is the first byte of [10, 20), not part of [0, 10)
        assert_eq!(sl.search(10), Some(1));
        assert_eq!(sl.search(19), Some(1));
        // an address in a gap maps to the next segment
        assert_eq!(sl.search(20), Some(2));
        assert_eq!(sl.search(25), Some(2));
        assert_eq!(sl.search(39), Some(2));
        assert_eq!(sl.search(40), None);
    }
}
