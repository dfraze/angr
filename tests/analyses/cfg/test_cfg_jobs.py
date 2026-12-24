"""Completion and pending queue invariants used by the native scanner."""

from __future__ import annotations

import unittest

import angr
from angr.analyses.cfg.loader_snapshot import build_loader_snapshot
from angr.errors import SimEngineError, SimMemoryError
from angr.rustylib.cfg.graph import CfgGraph
from angr.rustylib.cfg.jobs import ScanState
from angr.rustylib.recovery_functions import RecoveryFunctions


class TestScanContainers(unittest.TestCase):
    def test_completion_manager_replacement(self):
        project = angr.load_shellcode(b"\xc3", arch="amd64")
        snapshot = build_loader_snapshot(project.loader, project.arch)
        kb = project.kb
        original = kb.functions
        scan = ScanState()
        scan.bind(CfgGraph(20), RecoveryFunctions(), original, kb, {}, (SimMemoryError, SimEngineError))
        assert scan.take_completed(snapshot, 0) == ([], [])
        kb.release_plugin("functions")
        assert scan.take_completed(snapshot, 0) is None
        assert kb.has_plugin("functions")
        assert kb.functions is not original
        kb.register_plugin("functions", original)
        assert scan.take_completed(snapshot, 0) == ([], [])

    def test_bulk_return_statuses_leave_pending_sites_untouched(self):
        scan = ScanState()
        other = ScanState()
        returns = {0x100, 0x1020, 0x1030, 0x1200}
        nonreturns = {0x2010, 0x2000}
        pending = scan.pending
        assert not pending.try_update_statuses(other, returns, nonreturns)
        scan.add_function_return(0x2000, 0x100, 0x123, 0x127)
        assert not pending.try_update_statuses(scan, returns, nonreturns)
        assert not pending.updated_functions()
        assert scan.take_function_returns(0x2000) == [(0x2000, 0x100, 0x123, 0x127)]
        assert pending.try_update_statuses(scan, returns, nonreturns)
        for addr in returns:
            other.pending.add_returning_function(addr)
        for addr in nonreturns:
            other.pending.add_nonreturning_function(addr)
        assert pending.updated_functions() == other.pending.updated_functions()
