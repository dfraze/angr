#!/usr/bin/env python3
# pylint:disable=missing-class-docstring,no-self-use,protected-access
"""MemoryData views over the Rust MemoryDataStore and the SortedDict API of CFGModel.memory_data."""

from __future__ import annotations

__package__ = __package__ or "tests.knowledge_plugins.cfg"  # pylint:disable=redefined-builtin

import unittest
from typing import Any

from angr.knowledge_plugins.cfg import MemoryData, MemoryDataSort
from angr.knowledge_plugins.cfg.memory_data import MemoryDataDict
from angr.rustylib import SegmentList


class TestMemoryDataDict(unittest.TestCase):
    def test_seed_metadata_respects_entry_occupancy_and_pointer_runs(self):
        data = MemoryDataDict()
        segments = SegmentList()
        segments.occupy(0x10, 3, "code")
        regions = [
            (0x11, 8, "integer"),
            (0x20, 16, "string"),
            (0x28, 2, "integer"),
            (0x60, 4, None),
        ]
        hints = [(0x20, 16), (0x30, 8), (0x40, 16), (0x45, 8), (0x33, 0), (0x30, 4)]
        seeded = data.store._seed_metadata(segments, regions, hints, 8, 0x28)
        assert seeded == ([0x20, 0x60, 0x40], [(0x30, 8), (0x33, 0), (0x30, 4)])
        assert list(data) == [0x20, 0x40, 0x60]
        assert data[0x20].size == 8
        assert data[0x40].sort == MemoryDataSort.PointerArray
        assert data[0x60].sort is None
        assert not segments.is_occupied(0x28)
        assert segments.is_occupied(0x4F)
        held = data[0x20]
        assert data.store._seed_metadata(segments, [(0x80, 2, None)], [], 8) is None
        assert not segments.is_occupied(0x80)
        assert data[0x20] is held

    def test_seed_metadata_rejects_overflow_before_mutating(self):
        data = MemoryDataDict()
        segments = SegmentList()
        assert data.store._seed_metadata(segments, [(0, 1, None)], [(2**64 - 1, 8)], 8) is None
        assert not segments.is_occupied(0)
        assert not data

    def test_sweep_preserves_replaced_views_and_request_order(self):
        d = MemoryDataDict()
        old = MemoryData(0x10, 8, MemoryDataSort.Integer, max_size=32)
        d[0x10] = old
        d.set_sweep_records(
            [(0x20, 4, MemoryDataSort.Integer), (0x10, 3, MemoryDataSort.Unknown), (0x20, 2, MemoryDataSort.Unknown)],
            None,
        )
        assert old._store is None and old.size == 8 and old.max_size == 32
        assert d.store.fields(0x10) == (3, None, MemoryDataSort.Unknown, None, None, None)
        assert d.store.fields(0x20) == (2, None, MemoryDataSort.Unknown, None, None, None)

    def test_sorted_dict_api(self):
        d = MemoryDataDict()
        for a in (0x30, 0x10, 0x20, 0x40):
            d[a] = MemoryData(a, 1, MemoryDataSort.Unknown)
        assert list(d) == d.keys() == [0x10, 0x20, 0x30, 0x40]
        assert [md.addr for md in d.values()] == [0x10, 0x20, 0x30, 0x40]
        assert list(d.irange(0x11)) == [0x20, 0x30, 0x40]
        assert list(d.irange(minimum=0x20, maximum=0x30)) == [0x20, 0x30]
        assert list(d.irange(0x20, 0x30, inclusive=(False, False))) == []
        assert list(d.irange(0x10, 0x30, reverse=True)) == [0x30, 0x20, 0x10]
        assert d.bisect_left(0x20) == 1 and d.bisect_right(0x20) == 2
        assert d.peekitem(-1)[0] == 0x40
        not_an_addr: Any = "x"
        assert d.get(0x99) is None and d.get(not_an_addr) is None and not_an_addr not in d
        assert d.pop(0x40).addr == 0x40 and d.pop(0x40, None) is None
        assert d.setdefault(0x50, MemoryData(0x50, 2, None)).size == 2


if __name__ == "__main__":
    unittest.main()
