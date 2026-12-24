#!/usr/bin/env python3
# pylint:disable=missing-class-docstring,no-self-use,protected-access
from __future__ import annotations

__package__ = __package__ or "tests.analyses.cfg"  # pylint:disable=redefined-builtin

import io
import struct
import unittest

import angr
from angr.analyses.cfg.loader_snapshot import build_loader_snapshot, object_index
from angr.rustylib import SegmentList
from angr.rustylib.cfg.scan import func_addrs_from_prologues
from angr.rustylib.memory_data import MemoryDataStore, tidy_data_references

BLOB_BASE = 0x400000


def _blob_project(data: bytes, arch: str) -> angr.Project:
    return angr.Project(
        io.BytesIO(data),
        main_opts={"backend": "blob", "arch": arch, "base_addr": BLOB_BASE, "entry_point": BLOB_BASE},
        auto_load_libs=False,
    )


class TestDataGuesses(unittest.TestCase):
    def test_parallel_data_guesses_preserve_ordered_gap_and_pointer_updates(self):
        count = 64 * 1024
        target = BLOB_BASE + 8 * count
        data = struct.pack("<Q", target) + b"abc\0def\0" + b"\xff" * 8 + b"example\0" * (count - 3) + b"tail\0"
        proj = _blob_project(data, "amd64")
        snapshot = build_loader_snapshot(proj.loader, proj.arch)
        store = MemoryDataStore()
        for addr in range(BLOB_BASE, target, 8):
            store.add_memory_data(addr, None)
        reference = store.copy()
        segments = SegmentList()
        segments.occupy(BLOB_BASE + 16, 8, "code")
        # An explicit subset always follows the serial implementation.
        expected = tidy_data_references(
            reference, snapshot, memory_data_addrs=reference.addrs(), seg_list=segments.copy(), has_xrefs=True
        )
        result = tidy_data_references(store, snapshot, seg_list=segments, has_xrefs=True)
        assert result == expected
        assert store.records() == reference.records()
        assert store.content(BLOB_BASE + 12) == b"def"
        assert store.pointer_addr(target) == BLOB_BASE


class TestPrologueRegexTranslation(unittest.TestCase):
    def test_large_scan_order_and_padding(self):
        data = bytearray(0x100000)
        data[0x80:0x83] = data[0x140:0x143] = data[0x1422:0x1425] = b"XYZ"
        data[0x20000:0x20003] = data[0xC0000:0xC0003] = b"ABC"
        proj = _blob_project(bytes(data), "ARMEL")
        proj.arch.function_prologs = {b"XYZ", b"ABC", b"AB"}
        proj.arch.thumb_prologs = {b"XYZ"}
        snap = build_loader_snapshot(proj.loader, proj.arch)
        idx = object_index(proj.loader, proj.loader.main_object)
        # The last ABC straddles the end of the executable region. Preserve duplicate
        # hits across patterns, then report the Thumb matches (including the halfword).
        regions = [(BLOB_BASE + 0x100, BLOB_BASE + 0xC0001)]
        hits = func_addrs_from_prologues(snap, idx, regions)
        assert [a - BLOB_BASE for a in hits] == [0x20000, 0xC0000, 0x20000, 0xC0000, 0x140, 0x141, 0x1423]

    def test_python_fallback_precedes_later_patterns(self):
        proj = _blob_project(b"X" + bytes(0x100000), "AMD64")
        proj.arch.function_prologs = {b"(?=X)", b"Y", b"Z"}
        snap = build_loader_snapshot(proj.loader, proj.arch)
        idx = object_index(proj.loader, proj.loader.main_object)

        def fallback(pattern, backer, lo, endpos):
            assert pattern == b"(?=X)" and lo == 0 and endpos == len(backer)
            backer[42] = ord("Y")
            return [0]

        regions = [(BLOB_BASE, BLOB_BASE + 0x100001)]
        assert func_addrs_from_prologues(snap, idx, regions, fallback=fallback) == [BLOB_BASE, BLOB_BASE + 42]
