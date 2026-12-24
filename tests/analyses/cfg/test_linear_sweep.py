"""Byte scans across region and loader backer boundaries."""

from __future__ import annotations

import unittest

import archinfo

from angr.analyses.cfg.loader_snapshot import arch_spec
from angr.rustylib.cfg.scan import LinearSweepState, LoaderSnapshot


class TestLinearSweep(unittest.TestCase):
    def test_adjacent_and_overlapping_regions(self):
        snapshot = LoaderSnapshot([], 0, [(0, b"A" * 151), (151, b"A" * 300)], arch_spec(archinfo.ArchAMD64()))
        regions = [(0, 100), (100, 300), (150, 200), (250, 400)]
        sweep = LinearSweepState(snapshot, regions, [], 2048, 0.6, 16483, False)
        assert sweep.scan_for_repeating_bytes(1, 65) == 199
        assert sweep.scan_for_repeating_bytes(200, 65) == 0
        assert sweep.scan_for_repeating_bytes(250, 65) == 150
        assert sweep.scan_for_printable_strings(1) == 400
        assert sweep.repeating_byte_run_length(100, 200) == 200
        assert sweep.repeating_byte_run_length(100, 200, ignore=65) == 0

    def test_backer_boundaries(self):
        data = [(0, b"abcdep"), (6, b"G1234"), (12, b"A" * 8193), (8205, b"A" * 2 + b"\x0b")]
        snap = LoaderSnapshot([], 0, data, arch_spec(archinfo.ArchARMEL()))
        sweep = LinearSweepState(snap, [(0, 9000)], [], 2048, 0.6, 16483, False)
        assert sweep.scan_for_printable_strings(0) == 5
        assert sweep.scan_for_printable_strings(0, 12, 12) == 0
        assert sweep.scan_for_printable_strings(6) == 6  # a gap is an implicit terminator
        assert sweep.scan_for_printable_strings(12) == 8195
        assert sweep.scan_for_printable_strings(12, 3, 8196) == 0
        assert sweep.scan_for_repeating_bytes(12, 65) == 8195
        assert sweep.scan_for_repeating_bytes(12, None) == 8194
        assert sweep.scan_for_repeating_bytes(12, None, 8195) == 0
        assert sweep.repeating_byte_run_length(12, 0) == 0
        assert sweep.repeating_byte_run_length(12, 8194) == 8195
        assert sweep.repeating_byte_run_length(12, 8196) == 0
        assert sweep.scan_for_repeating_bytes(11, None) == 0

    def test_shadowed_backers_and_base_state(self):
        # The earlier backer takes precedence as soon as its start is reached.
        snap = LoaderSnapshot([], 0, [(5, b"\0"), (0, b"X" * 30)], arch_spec(archinfo.ArchAMD64()))
        sweep = LinearSweepState(snap, [(0, 30)], [], 2048, 0.6, 16483, False)
        assert sweep.scan_for_repeating_bytes(0, ord("X")) == 5
        assert sweep.scan_for_printable_strings(0) == 6
        calls = []

        def load(addr):
            calls.append(addr)
            return ord("Y") if addr < 7 else 0

        assert sweep.scan_for_repeating_bytes(0, None, byte_loader=load) == 6
        assert calls == list(range(8))
        calls.clear()
        assert sweep.scan_for_printable_strings(0, byte_loader=load) == 8
        assert calls == list(range(8))
