#!/usr/bin/env python3
# pylint:disable=missing-class-docstring,no-self-use
from __future__ import annotations

__package__ = __package__ or "tests.analyses"  # pylint:disable=redefined-builtin

import contextlib
import gc
import os
import tempfile
import unittest
import weakref
from unittest import mock

import pyvex

import angr
from angr.analyses.cfg.cfg_vm_deobfuscation import CFGVMDeobfuscation
from angr.analyses.cfg.vm_cfg_model import VMCFGModel
from angr.analyses.cfg.vm_cfg_node import VMCFGENode
from angr.analyses.cfg.vm_exploration_memo import ExplorationMemo
from angr.analyses.symbolizer.symbolizer import Symbolizer
from angr.analyses.vm_deobfuscation import vm_deobfuscation as vm
from angr.analyses.vm_deobfuscation.vm_deobfuscation import VMDeobfuscation
from angr.engines.successors import SimSuccessors
from angr.knowledge_plugins.cfg.block_id import BlockID
from angr.utils.pushan_artifacts import ArtifactStore
from tests.common import bin_location

RESULT_ATTRS = ("function", "decompilation", "codegen", "decompiled_text")
# mov eax, 1; jmp +0 / ret
CODE = bytes.fromhex("b801000000eb00c3")


class _Stop(Exception):
    pass


def _deobfuscated_cfg(proj):
    model = VMCFGModel("test", cfg_manager=proj.kb.cfgs, addr_type="block_id")
    nodes = []
    for addr, size in ((0x1000, 7), (0x1007, 1)):
        irsb = pyvex.lift(CODE[addr - 0x1000 : addr - 0x1000 + size], addr, proj.arch)
        block_id = BlockID.new(addr, (), "normal", None)
        node = VMCFGENode(addr, size, model, irsb=irsb, block_id=block_id, function_address=0x1000)
        model.add_node(block_id, node)
        nodes.append(node)
    model.graph.add_edge(nodes[0], nodes[1], jumpkind="Ijk_Boring")
    return model


class TestVMDeobfuscationResults(unittest.TestCase):
    def test_full_collection_boundaries(self):
        memo = ExplorationMemo(min_available=100, max_growth=1000)
        memo._rss_base = 1000
        memo._read_rss = lambda: 1100
        memo._read_available = lambda: 200
        with (
            mock.patch.object(vm, "gc") as collector,
            mock.patch.object(vm, "sys") as system,
            mock.patch.object(vm.threading, "active_count", return_value=1) as threads,
            mock.patch.object(vm, "_return_freed_memory") as release,
        ):
            system.implementation.name = "cpython"
            collector.get_threshold.return_value = (7000, 10, 100)
            collector.isenabled.return_value = True
            for iteration in range(6):
                vm._collect_between_rounds((7000, 10, 100), memo, iteration)
            assert release.call_args_list == [mock.call(1), mock.call(1), mock.call()] * 2

            def full(expected=(7000, 10, 100), owner=memo):
                release.reset_mock()
                vm._collect_between_rounds(expected, owner, 0)
                release.assert_called_once_with()

            full(None)
            full(owner=None)
            full(owner=mock.Mock(spec=ExplorationMemo))
            full((700, 10, 10))
            threads.return_value = 2
            full()
            threads.return_value = 1
            collector.isenabled.return_value = False
            full()
            collector.isenabled.return_value = True
            system.implementation.name = "pypy"
            full()
            collector.freeze.assert_not_called()
            collector.set_threshold.assert_not_called()

    def test_memo_collection_headroom(self):
        memo = ExplorationMemo(min_available=100, max_growth=1000)
        memo._rss_base = 1000
        memo._read_available = lambda: 200
        memo._read_rss = lambda: 1100
        assert memo.can_defer_collection()
        memo.recording = False
        assert not memo.can_defer_collection()
        memo.recording = True
        memo._saturated = "budget"
        assert not memo.can_defer_collection()
        memo._saturated = None
        for available, rss in ((100, 1100), (99, 1100), (None, 1100), (200, None), (200, 1500), (200, 2001)):
            memo._read_available = lambda value=available: value
            memo._read_rss = lambda value=rss: value
            assert not memo.can_defer_collection()
        assert memo._saturated is None and memo._since_check == 0
        memo._rss_base = None
        assert not memo.can_defer_collection()
        assert ExplorationMemo(min_available=0, max_growth=0).can_defer_collection()

    def test_exploration_gc_restores_caller_policy(self):
        analysis = mock.Mock()
        analysis.project.vm_deob_gc_freeze_passes = True
        kwargs = {"exploration_memo": object()}
        seen = []

        def symbolify_exprs(_analysis, *, exploration_memo, fail=False):
            seen.append(vm.gc.get_threshold())
            if fail:
                raise _Stop
            return exploration_memo

        with (
            mock.patch.object(vm, "gc") as collector,
            mock.patch.object(vm, "sys") as system,
            mock.patch.object(vm.threading, "active_count") as threads,
        ):
            system.implementation.name = "cpython"
            threads.return_value = 1
            collector.get_freeze_count.return_value = 0
            collector.isenabled.return_value = True
            default = (700, 10, 10)
            collector.get_threshold.return_value = default

            def set_threshold(*levels):
                collector.get_threshold.return_value = levels

            collector.set_threshold.side_effect = set_threshold
            result = vm._call_with_frozen_heap(symbolify_exprs, (analysis,), kwargs)
            assert result is kwargs["exploration_memo"]
            assert collector.get_threshold() == default
            collector.get_freeze_count.return_value = 375
            with self.assertRaises(_Stop):
                vm._call_with_frozen_heap(symbolify_exprs, (analysis,), {**kwargs, "fail": True})
            assert collector.get_threshold() == default
            assert seen == [(7000, 10, 100)] * 2
            collector.freeze.assert_not_called()
            collector.unfreeze.assert_not_called()
            collector.set_threshold.reset_mock()

            vm._call_with_frozen_heap(symbolify_exprs, (analysis,), {"exploration_memo": None})
            for custom, workers, enabled, opt_in in (
                ((999, 9, 9), 1, True, True),
                (default, 2, True, True),
                (default, 1, False, True),
                (default, 1, True, False),
            ):
                collector.get_threshold.return_value = custom
                threads.return_value = workers
                collector.isenabled.return_value = enabled
                analysis.project.vm_deob_gc_freeze_passes = opt_in
                vm._call_with_frozen_heap(symbolify_exprs, (analysis,), kwargs)
                assert seen[-1] == custom
            collector.set_threshold.assert_not_called()

    def test_symbolizer_heap_lifetime(self):
        def symbolizer(changing_policy=False):
            assert vm.gc.get_threshold() == (7000, 10, 100)
            if changing_policy:
                vm.gc.set_threshold(1234, 5, 9)
                return
            raise _Stop

        with (
            mock.patch.object(vm, "gc") as collector,
            mock.patch.object(vm, "sys") as system,
            mock.patch.object(vm.threading, "active_count", return_value=1),
        ):
            system.implementation.name = "cpython"
            collector.isenabled.return_value = True
            default = (700, 10, 10)
            collector.get_threshold.return_value = default

            def set_threshold(*levels):
                collector.get_threshold.return_value = levels

            collector.set_threshold.side_effect = set_threshold
            for frozen in (0, 375):
                collector.get_freeze_count.return_value = frozen
                with self.assertRaises(_Stop):
                    vm._call_with_frozen_heap(symbolizer, (), {})
                assert collector.get_threshold() == default
            collector.freeze.assert_not_called()
            collector.unfreeze.assert_not_called()
            # A callback that changes the policy while the pass runs owns its change.
            vm._call_with_frozen_heap(symbolizer, (), {"changing_policy": True})
            assert collector.get_threshold() == (1234, 5, 9)

    def test_symbolizer_releases_last_step(self):
        proj = angr.load_shellcode(CODE, "AMD64", load_address=0x1000)
        cfg = _deobfuscated_cfg(proj)
        head, _ = cfg.nodes()
        states = []

        def finish_step(analysis):
            previous = proj.factory.blank_state(addr=0x1000)
            current = previous.copy()
            states.extend((weakref.ref(previous), weakref.ref(current)))
            analysis._engine.state = current
            analysis._engine.successors = SimSuccessors(0x1000, previous)

        with mock.patch.object(Symbolizer, "_analyze", finish_step):
            result = proj.analyses.Symbolizer(graph=cfg.graph, start=head)
        gc.collect()
        assert len(states) == 2 and all(ref() is None for ref in states)
        assert result._engine.project is proj

    def test_pre_frozen_analysis_keeps_one_collection_policy(self):
        analysis = mock.Mock()
        project = analysis.project
        project.vm_deob_gc_freeze_passes = True
        project.vm_deobfuscation = project.manage_callstack = False
        project.kb.cfgs.cfgs = {"original": 1}
        default = (700, 10, 10)
        spaced = (7000, 10, 100)

        @vm._restores_project_state
        def run(owner, expected, *, fail=False):
            assert vm.gc.get_threshold() == expected
            if expected == spaced:
                assert owner._round_gc_thresholds == spaced
            elif expected != default or not owner.project.vm_deob_gc_freeze_passes:
                assert owner._round_gc_thresholds is None
            owner.project.vm_deobfuscation = owner.project.manage_callstack = True
            owner.project.kb.cfgs.cfgs = {}

            def symbolizer():
                return vm.gc.get_threshold()

            if fail:
                raise _Stop
            return vm._call_with_frozen_heap(symbolizer, (), {})

        with (
            mock.patch.object(vm, "gc") as collector,
            mock.patch.object(vm, "sys") as system,
            mock.patch.object(vm.threading, "active_count", return_value=1),
        ):
            system.implementation.name = "cpython"
            collector.isenabled.return_value = True
            collector.get_freeze_count.return_value = 375
            collector.get_threshold.return_value = default

            def set_threshold(*levels):
                collector.get_threshold.return_value = levels

            collector.set_threshold.side_effect = set_threshold
            assert run(analysis, spaced) == spaced
            assert collector.set_threshold.call_args_list == [mock.call(*spaced), mock.call(*default)]
            with self.assertRaises(_Stop):
                run(analysis, spaced, fail=True)
            assert collector.get_threshold() == default
            assert project.kb.cfgs.cfgs == {"original": 1}
            assert not project.vm_deobfuscation and not project.manage_callstack
            collector.freeze.assert_not_called()
            collector.unfreeze.assert_not_called()

            for custom, frozen, enabled in ((default, 0, True), (default, 375, False), ((1234, 5, 9), 375, True)):
                collector.get_threshold.return_value = custom
                collector.get_freeze_count.return_value = frozen
                project.vm_deob_gc_freeze_passes = enabled
                with self.assertRaises(_Stop):
                    run(analysis, custom, fail=True)
                assert collector.get_threshold() == custom

    def test_transfer_private_successor(self):
        proj = angr.load_shellcode(CODE, "AMD64", load_address=0x1000)
        analysis = CFGVMDeobfuscation.__new__(CFGVMDeobfuscation)
        state = proj.factory.blank_state(addr=0x1000)
        result = proj.factory.successors(state)
        job = mock.Mock(state=state, sim_successors=result)
        (out,) = result.all_successors
        analysis._consume_successors = False
        expected = analysis._state_for_next_job(job, out, [out])
        assert expected is not out
        analysis._consume_successors = True
        assert analysis._state_for_next_job(job, out, [out, out]) is not out
        bp = out.inspect.b("reg_read", action=lambda _: None)
        assert analysis._state_for_next_job(job, out, [out]) is not out
        out.inspect.remove_breakpoint("reg_read", bp=bp)
        actual = analysis._state_for_next_job(job, out, [out])
        assert actual is out
        assert actual.addr == expected.addr == 0x1007
        assert actual.history.successor_ip is expected.history.successor_ip
        assert actual.scratch.num_insns == expected.scratch.num_insns == 0
        assert actual.regs.eax is expected.regs.eax
        assert state.addr == 0x1000

    def test_graph_can_edit_replayed_irsb(self):
        proj = angr.load_shellcode(CODE, "AMD64", load_address=0x1000)
        analysis = CFGVMDeobfuscation.__new__(CFGVMDeobfuscation)
        analysis.project = proj
        analysis._context_sensitivity_level = 0
        analysis._model = _deobfuscated_cfg(proj)
        irsb = proj.factory.block(0x1000).vex
        succ = SimSuccessors(0x1000, None)
        succ.sort = "IRSB"
        succ.artifacts = {"irsb": irsb, "irsb_size": irsb.size}
        memo = ExplorationMemo(min_available=0)
        memo.begin_pass()
        record = memo.record(1, "a", "a", "Ijk_Boring", None, (), succ, None, None)
        stack = mock.Mock()
        stack.stack_suffix.return_value = ()
        first = analysis._create_cfgnode(succ, stack, None, 0x1000)
        first.irsb.statements[0].addr = 0
        replay, _, _ = memo.replay(record)
        second = analysis._create_cfgnode(replay, stack, None, 0x1000)
        assert second.irsb.statements[0].addr == 0x1000
        second.irsb.statements.clear()
        assert irsb.statements and first.irsb.statements

    def test_prepare_explored_graph(self):
        proj = angr.load_shellcode(CODE, "AMD64", load_address=0x1000)
        analysis = VMDeobfuscation.__new__(VMDeobfuscation)
        analysis.project = proj
        analysis.start_addr = 0x1000
        cfg = _deobfuscated_cfg(proj)
        head, tail = cfg.nodes()
        end_id = BlockID.new(0x1008, (), "exit")
        end = VMCFGENode(0x1008, 0, cfg, name="PathTerminator", block_id=end_id)
        cfg.add_node(end_id, end)
        cfg.graph.add_edge(tail, end, jumpkind="Ijk_Exit")
        head.input_state = object()
        tail.final_states = [object()]
        original_stmts = head.irsb.statements

        prepared = analysis._prepare_explored_graph(cfg)

        first, last = prepared.nodes()
        assert cfg.get_node(head.block_id) is head and cfg.graph.has_edge(head, tail)
        assert head.input_state is None and tail.final_states is None
        assert prepared.get_node(end_id) is None
        assert prepared.get_node(head.block_id) is first
        assert prepared.get_any_node(last.addr) is last
        assert prepared.get_successors(first) == [last]
        assert prepared.get_successors(last) == []
        assert first.block_id is not head.block_id
        assert first.irsb.statements is original_stmts
        assert first.irsb.next.con.block_id == last.block_id
        assert not hasattr(head.irsb.next.con, "block_id")

    def test_release_exploration_indexes(self):
        proj = angr.load_shellcode(CODE, "AMD64", load_address=0x1000)
        analysis = VMDeobfuscation.__new__(VMDeobfuscation)
        analysis.project = proj
        analysis.start_addr = 0x1000
        for wrapped in (False, True):
            with self.subTest(wrapped=wrapped):
                cfg = _deobfuscated_cfg(proj)
                head, tail = cfg.nodes()
                cfg._nodes_by_addr[head.addr].append(head)
                cfg._nodes_by_addr[tail.addr].append(tail)
                old_id = head.block_id
                statements = head.irsb.statements
                old_head = weakref.ref(head)
                del head, tail
                source = cfg
                if wrapped:
                    source = CFGVMDeobfuscation.__new__(CFGVMDeobfuscation)
                    source._model = cfg

                prepared = analysis._prepare_explored_graph(source, consume=True)
                assert not cfg.graph
                assert cfg.get_node(old_id) is None and cfg.get_any_node(0x1000) is None
                gc.collect()
                assert old_head() is None
                first, last = prepared.nodes()
                assert prepared.get_node(old_id) is first
                assert prepared.get_any_node(0x1000) is first
                assert prepared.get_successors(first) == [last]
                assert first.irsb.statements is statements
                assert first.irsb.next.con.block_id == last.block_id

    def _decompile(self, tmpdir, write_result_files):
        proj = angr.load_shellcode(CODE, "AMD64", load_address=0x1000)
        analysis = VMDeobfuscation.__new__(VMDeobfuscation)
        analysis.project = proj
        analysis.kb = proj.kb
        analysis.vm_start_addr = analysis.start_addr = 0x1000
        analysis._synthetic_addrs = {}
        analysis._decompiler_fail_fast = True
        analysis._write_result_files = write_result_files
        analysis.artifacts = ArtifactStore(tmpdir)
        with contextlib.chdir(tmpdir):
            analysis.try_decompilation(_deobfuscated_cfg(proj))
        return analysis

    def test_results_without_files(self):
        with tempfile.TemporaryDirectory() as d:
            analysis = self._decompile(d, write_result_files=False)
            assert os.listdir(d) == []
        assert analysis.function.name == "VM_1"
        assert analysis.decompilation.func is analysis.function
        assert analysis.codegen is analysis.decompilation.codegen
        assert "return 1;" in analysis.decompiled_text

    def test_result_files_match_results(self):
        with tempfile.TemporaryDirectory() as d:
            analysis = self._decompile(d, write_result_files=True)
            assert sorted(os.listdir(d)) == ["ail_cfg.pickle", "last_decomp_result.c", "raw_ail_pickle.pickle"]
            with open(os.path.join(d, "last_decomp_result.c")) as f:
                assert f.read() == analysis.decompiled_text

    def _fauxware(self):
        path = os.path.join(bin_location, "tests", "x86_64", "windows", "fauxware.exe")
        return angr.Project(path, auto_load_libs=False)

    def test_results_are_none_after_failed_analysis(self):
        proj = self._fauxware()
        seen = {}

        def stop(analysis, *args, **kwargs):
            seen["analysis"] = analysis
            raise _Stop

        state = proj.factory.blank_state(addr=proj.entry)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(VMDeobfuscation, "data_sensitive_graph", stop):
            with self.assertRaises(_Stop):
                proj.analyses.VMDeobfuscation(None, start_addr=proj.entry, start_state=state, artifacts_dir=d)
        assert all(getattr(seen["analysis"], attr) is None for attr in RESULT_ATTRS)

    def test_results_are_none_after_verification_only(self):
        proj = self._fauxware()
        with (
            tempfile.TemporaryDirectory() as d,
            mock.patch.object(VMDeobfuscation, "pickle_dump_load_cfg", return_value=None),
            mock.patch.object(VMDeobfuscation, "perform_semantic_verification"),
        ):
            analysis = proj.analyses.VMDeobfuscation(
                None,
                start_addr=proj.entry,
                artifacts_dir=d,
                only_verification_test=True,
                verification_state=proj.factory.blank_state(),
            )
        assert all(getattr(analysis, attr) is None for attr in RESULT_ATTRS)


if __name__ == "__main__":
    unittest.main()
