# pylint:disable=arguments-differ,unused-argument,no-member
from __future__ import annotations

from angr.rustylib import SegmentList
from angr.storage.memory_mixins.memory_mixin import MemoryMixin

from .refcount_mixin import RefcountMixin

MAX_HISTORY_DEPTH = 50
DUMMY_SORT = ""


class HistoryTrackingMixin(RefcountMixin, MemoryMixin):
    """
    Tracks the history of memory writes.
    """

    _before_fork: SegmentList | None = None
    _owner: object | None = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._parent = None
        self._history_depth = 0
        self._changed_offsets: SegmentList = SegmentList()

    def _record_store(self, addr, size):
        if size > 0:
            self._changed_offsets.occupy(addr, size, DUMMY_SORT)

    def store(self, addr, data, size=None, **kwargs):
        self._record_store(addr, size)
        return super().store(addr, data, **kwargs)

    def copy(self, memo):
        return super().copy(memo)

    def acquire_unique(self, *, owner=None):
        # An owner mismatch means a fork shared this page. It remains a
        # snapshot even if other branches have since been discarded.
        page = self.copy({}) if owner is not None and self._owner is not owner else super().acquire_unique()
        if page is not self:
            page._owner = owner
            page._history_depth = self._history_depth + 1
            if page._history_depth > MAX_HISTORY_DEPTH:
                # collapse
                page._changed_offsets = self.all_bytes_changed_in_history()
                page._parent = None
                page._history_depth = 0
            else:
                # The last owner can still write this page in place. Separate
                # earlier writes from those made after the first child split.
                if self._before_fork is None:
                    self._before_fork = self._changed_offsets
                    self._changed_offsets = SegmentList()
                page._parent = self
                page._changed_offsets = SegmentList()
        return page

    def parents(self):
        parent = self._parent
        while parent is not None:
            yield parent
            parent = parent._parent

    def _collect_offsets(self, offsets: SegmentList):
        if self._before_fork is not None:
            offsets.update(self._before_fork)
        offsets.update(self._changed_offsets)

    def changed_bytes(self, other, **kwargs) -> set[int] | None:
        if self is other:
            return set()
        candidates = SegmentList()

        self_history_list = [self, *list(self.parents())]
        other_history_list = [other, *list(other.parents())]
        if self_history_list and other_history_list and self_history_list[-1] is other_history_list[-1]:
            # two pages have the same root. we can get a list of candidate offsets this way

            # find the common ancestor
            i = len(self_history_list) - 1
            j = len(other_history_list) - 1
            while i >= 0 and j >= 0:
                if self_history_list[i] is not other_history_list[j]:
                    break
                i -= 1
                j -= 1

            # Only post-fork writes to the common ancestor can differ.
            # A page loaded from an older checkpoint has a single set of
            # offsets, so conservatively check that entire set.
            candidates.update(self_history_list[i + 1]._changed_offsets)
            for page in self_history_list[: i + 1]:
                page._collect_offsets(candidates)
            for page in other_history_list[: j + 1]:
                page._collect_offsets(candidates)

            # Convert to a set of indices. This can be super slow if the ranges are
            # large!
            candidate_set = set()

            for offset in candidates:
                candidate_set.update(range(offset.start, offset.end))

            return candidate_set

        return None

    def all_bytes_changed_in_history(self) -> SegmentList:
        changed_bytes = SegmentList()
        self._collect_offsets(changed_bytes)
        for parent in self.parents():
            parent._collect_offsets(changed_bytes)
        return changed_bytes
