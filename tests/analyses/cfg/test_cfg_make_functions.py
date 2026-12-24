#!/usr/bin/env python3
# pylint:disable=missing-class-docstring,no-self-use
"""CFGFast post-analysis in Rust (angr.rustylib.cfg.funcs, cfg_normalize, cfg_post) against the Python code."""

from __future__ import annotations

__package__ = __package__ or "tests.analyses.cfg"  # pylint:disable=redefined-builtin

import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from typing import Never
from unittest import mock

import networkx

import angr
from angr.knowledge_plugins.functions.callgraph import CallGraph
from angr.rustylib.cfg.funcs import FunctionEntry, FunctionsBuilder, FunctionStarts
from angr.rustylib.cfg.graph import PRESENT_INS_ADDR, PRESENT_JUMPKIND, PRESENT_STMT_IDX, CfgGraph
from angr.rustylib.cfg.post import eh_frame_candidates, tail_jump_candidates
from angr.rustylib.function_graph import EndpointKind, NodeKind, SiteKind
from angr.rustylib.recovery_functions import RecoveryFunctions


def _unexpected(*_args: object) -> Never:
    raise AssertionError("The builder requested a Python policy callback for a predetermined graph")


class TestEntryCandidates(unittest.TestCase):
    def test_confirmed_return_and_tail_edge_attributes(self):
        caller, ret, callee = 0x1000, 0x1005, 0x2000
        for jumpkind, target in (("Ijk_Boring", callee), ("Ijk_Exception", callee), ("Ijk_Boring", caller)):
            graph = CfgGraph()
            known = RecoveryFunctions()
            known.create(caller)
            known.create(callee)
            known.set_returning(callee, True)
            src, after, dst = (graph.add_node(addr, size)[0] for addr, size in ((caller, 5), (ret, 3), (callee, 1)))
            fields = PRESENT_JUMPKIND | PRESENT_INS_ADDR | PRESENT_STMT_IDX
            graph.add_edge(src, dst, fields, "Ijk_Call", caller, -2)
            graph.add_edge(src, after, PRESENT_JUMPKIND, "Ijk_FakeRet")
            graph.add_edge(after, dst if target == callee else src, fields, jumpkind, ret + 1, 7)
            builder = FunctionsBuilder(
                graph, known, {}, None, bool, _unexpected, _unexpected, None, _unexpected, False, False
            )
            builder.add_predetermined(caller)
            builder.add_predetermined(callee)
            builder.traverse([(caller, 5), (callee, 1)], {callee})
            funcs = builder.take_functions(2)
            fg = funcs[0][1]
            assert fg.call_sites() == [(caller, callee, ret)]
            assert builder.tail_calls() == [target]
            exception = jumpkind == "Ijk_Exception"
            assert [(fg.node_addr(u), fg.node_addr(v), fg.edge_data(u, v)) for u, v in fg.edges()] == [
                (caller, callee, {"type": "call", "ins_addr": caller, "stmt_idx": -2}),
                (caller, ret, {"type": "fake_return", "outside": False, "confirmed": True}),
                (
                    ret,
                    target,
                    {
                        "type": "exception" if exception else "transition",
                        "outside": target != caller,
                        "ins_addr": ret + 1,
                        "stmt_idx": 7,
                    },
                ),
            ]
            assert fg.endpoints(EndpointKind.TRANSITION) == [fg.block_node_at(ret)]
            assert fg.endpoints(EndpointKind.EXCEPTION) == ([fg.block_node_at(ret)] if exception else [])
            cg = CallGraph(builder.take_callgraph())
            expected = [(caller, callee, "call"), (caller, target, "transition")]
            if exception:
                expected.append((caller, target, "exception"))
            assert list(cg.edges(data="type")) == expected

    def test_adjacent_candidates_skip_special_heads(self):
        known = RecoveryFunctions()
        first, hook, syscall, second, third = range(0x1000, 0x6000, 0x1000)
        for addr in (third, first, second, syscall, hook):
            known.create(addr)
        for src, dst in ((first, second), (second, third)):
            known.add_outside_transition_to(src, (NodeKind.BLOCK, src, 4, False), (NodeKind.BLOCK, dst, 4, False), dst)
        builder = FunctionsBuilder(
            CfgGraph(),
            known,
            {hook: 0},
            syscall,
            lambda a: a == syscall,
            _unexpected,
            _unexpected,
            None,
            _unexpected,
            False,
            False,
        )
        assert builder.adjacent_candidates(set()) == [(first, second), (second, third)]
        assert builder.adjacent_candidates({second}) == [(second, third)]

    def test_nonreturning_call_cleanup(self):
        graph = CfgGraph()
        known = RecoveryFunctions()
        dead, live, caller, visible = 0x1000, 0x2000, 0x3000, 0x4000
        funcs = {addr: known.create(addr) for addr in (dead, live, caller, visible)}
        known.set_returning(dead, False)
        known.set_returning(live, True)
        targets = {addr: graph.add_node(addr, 4)[0] for addr in (dead, live)}
        sites = {}
        for owner, addr, callee in [(caller, caller, dead), (caller, caller + 8, live), (visible, visible, dead)]:
            src = graph.add_node(addr, 4)[0]
            ret = graph.add_node(addr + 4, 4)[0]
            sites[addr] = (src, ret)
            graph.add_edge(src, targets[callee], PRESENT_JUMPKIND, "Ijk_Call")
            graph.add_edge(src, ret, PRESENT_JUMPKIND, "Ijk_FakeRet")
            known.add_call_to(owner, (NodeKind.BLOCK, addr, 4, False), callee)
        # This site may still return through the other call target.
        graph.add_edge(sites[caller + 8][0], targets[dead], PRESENT_JUMPKIND, "Ijk_Call")
        builder = FunctionsBuilder(graph, known, {}, None, bool, tuple, tuple, None, bool, False, False)
        assert builder.prepare_nonreturning_calls({visible: object()}) == [visible]
        assert not graph.has_edge(*sites[caller])
        assert not graph.has_edge(*sites[visible])
        assert graph.has_edge(*sites[caller + 8])
        assert graph.has_edge(sites[caller][0], targets[dead])
        assert funcs[visible].sites(SiteKind.CALLOUT) == []
        block = funcs[caller].block_node_at(caller)
        assert block is not None
        assert funcs[caller].sites(SiteKind.CALLOUT) == [block]
        assert funcs[caller].endpoints(EndpointKind.CALL) == [block]

    def test_function_entry_identity(self):
        addr = 0xFFFFFFFF81000000
        heads = set()
        for name in (None, "syscall"):
            for size in (4, 8, 4):
                head = FunctionEntry(addr, size, name)
                assert hash(head) == hash((addr, name))
                heads.add(head)
        assert len(heads) == 4
        assert FunctionEntry(addr, 4, None) in heads
        assert FunctionEntry(addr, 5, None) not in heads

    def test_callgraph_order_and_mutation(self):
        # Two callers in reverse numeric order. Include a transition to the
        # same function to exercise parallel edge keys and predecessor order.
        base = 0xFFFFFFFF81000000
        starts = [(base + i * 16, 4) for i in (2, 1, 0)]
        g = CfgGraph()
        a, b, target = [g.add_node(*key)[0] for key in starts]
        branch = g.add_node(base + 36, 4)[0]
        g.add_edge(a, target, PRESENT_JUMPKIND, "Ijk_Call")
        g.add_edge(a, branch, PRESENT_JUMPKIND, "Ijk_FakeRet")
        g.add_edge(branch, target, PRESENT_JUMPKIND, "Ijk_Boring")
        g.add_edge(b, target, PRESENT_JUMPKIND, "Ijk_Call")
        builder = FunctionsBuilder(
            g, RecoveryFunctions(), {}, None, bool, _unexpected, _unexpected, None, _unexpected, False, False
        )
        for addr, _ in starts:
            builder.add_predetermined(addr)
        builder.traverse(starts, set())
        built = CallGraph(builder.take_callgraph())
        expected = built.to_networkx().copy()
        assert list(built.predecessors(base)) == list(expected.predecessors(base)) == [base + 32, base + 16]
        assert len(expected[base + 32][base]) == 2
        for graph in (expected, built):
            graph.remove_node(base + 16)
            graph.add_node(base + 16)
        actual = built.to_networkx()
        assert list(expected.nodes) == list(actual.nodes)
        assert list(expected.edges(keys=True, data=True)) == list(actual.edges(keys=True, data=True))
        assert list(actual.predecessors(base)) == [base + 32]

    def test_public_callgraph_is_shared(self):
        p = angr.load_shellcode(bytes.fromhex("e801000000c3c3"), arch="AMD64", load_address=0x400000)
        cfg = p.analyses.CFGFast()
        fm = cfg.kb.functions
        cg = fm.callgraph
        assert isinstance(cg, CallGraph)
        assert list(cg.predecessors(0x400006)) == [0x400000]
        nx_graph = cg.to_networkx()
        # NetworkX's two adjacency maps must share the same mutable key dictionary.
        assert nx_graph._succ[0x400000][0x400006] is nx_graph._pred[0x400006][0x400000]
        nx_graph[0x400000][0x400006][0]["site"] = 0x400000
        assert nx_graph.pred[0x400006][0x400000][0]["site"] == 0x400000
        cg.add_edge(0x400006, 0x400000, type="call")
        assert cg is fm.callgraph
        assert list(fm.callgraph.predecessors(0x400000)) == [0x400006]

    def test_concurrent_first_callgraph_read(self):
        p = angr.load_shellcode(bytes.fromhex("e801000000c3c3"), arch="AMD64", load_address=0x400000)
        fm = p.analyses.CFGFast().kb.functions
        assert fm.callgraph.is_native
        started = threading.Event()
        resume = threading.Event()
        constructor = networkx.MultiDiGraph

        def make_graph():
            # Let another reader enter while the first graph is being allocated.
            if not started.is_set():
                started.set()
                assert resume.wait(timeout=10)
            return constructor()

        with (
            mock.patch.object(networkx, "MultiDiGraph", side_effect=make_graph) as allocate,
            ThreadPoolExecutor(1) as pool,
        ):
            first = pool.submit(fm.callgraph.to_networkx)
            assert started.wait(timeout=10)
            resume.set()
            cg = fm.callgraph.to_networkx()
            assert first.result(timeout=10) is cg
            allocate.assert_called_once()
        assert list(cg.predecessors(0x400006)) == [0x400000]

    def test_ordered_function_graph_batches(self):
        # More than one batch. Each function crosses a call and has a diamond that
        # makes the walker query a destination registered by an earlier pending edge.
        graph = CfgGraph()
        # Leave a partial batch, with some callers on opposite sides of
        # the boundary targeting the same function.
        starts = [(0xFFFFFFFF81000000 + i * 32, 4) for i in range(8192 + 23)]
        ids = [[graph.add_node(a + j * 4, 4)[0] for j in range(5)] for a, _ in starts]
        for i, (a, b, c, d, e) in enumerate(ids):
            graph.add_edge(a, b, PRESENT_JUMPKIND, "Ijk_Boring")
            graph.add_edge(a, c, PRESENT_JUMPKIND, "Ijk_Boring")
            graph.add_edge(b, d, PRESENT_JUMPKIND, "Ijk_Boring")
            graph.add_edge(c, d, PRESENT_JUMPKIND, "Ijk_Exception")
            graph.add_edge(d, ids[i % 23][0], PRESENT_JUMPKIND, "Ijk_Call")
            graph.add_edge(d, e, PRESENT_JUMPKIND, "Ijk_FakeRet")
        returns = {a + 16 for a, _ in starts}

        def run(progress):
            builder = FunctionsBuilder(
                graph, RecoveryFunctions(), {}, None, bool, _unexpected, _unexpected, None, _unexpected, False, False
            )
            for addr, _ in starts:
                builder.add_predetermined(addr)
            builder.traverse(starts, returns, progress)
            funcs = builder.take_functions(len(starts))
            calls = CallGraph(builder.take_callgraph()).to_networkx()
            return (
                [(a, g.to_bytes()) for a, g, *_ in funcs],
                list(calls),
                list(calls.edges(keys=True, data=True)),
                [list(calls.predecessors(addr)) for addr, _ in starts[:23]],
            )

        # Progress callbacks force immediate application on the caller.
        assert run(None) == run(lambda _: None)

    def test_native_entry_order(self):
        builder = FunctionsBuilder(
            CfgGraph(), RecoveryFunctions(), {}, None, bool, _unexpected, _unexpected, None, _unexpected, False, False
        )
        native = FunctionStarts()
        direct = set()
        for i in range(57_000):
            addr = (0xFFFF_FFFF_FFFF_FFFF - 16 * i) if i % 2 else (i << 12)
            h = FunctionEntry(addr, 6, "hook" if i % 641 == 0 else None)
            native.add(h)
            direct.add(h)
            if i % 1101 == 0:
                native.add(h)
        assert list(native.addresses()) == list({h.addr for h in direct})
        assert list(native.as_set()) == list(direct)
        duplicate = native.unique_order(direct)
        assert duplicate is not None and len(duplicate) == len(direct)
        assert native.unique_order({FunctionEntry(0, 7, "hook")}) is None
        assert native.unique_order({FunctionEntry(0, 6, None)}) is None
        extra = {FunctionEntry(33, 1, None)}
        assert native.isdisjoint(extra)
        assert not native.isdisjoint(extra | {FunctionEntry(0, 6, "hook")})
        ordered = native.unique_order(extra)
        assert ordered is not None and len(ordered) == len(direct) + 1
        for other in (FunctionEntry(0, 5, None), FunctionEntry(0, 6, None)):
            native.add(other)
            direct.add(other)
        assert native.unique_order(extra) is None
        assert list(native.addresses()) == list({h.addr for h in direct})
        assert list(native.as_set()) == list(direct)
        assert builder.thunk_candidates(native) == builder.thunk_candidates(direct)

    def test_ordered_filters_and_paging(self):
        g = CfgGraph()
        low, high = 0x1000, 0x401000
        target, _ = g.add_node(low, 4)
        entry, _ = g.add_node(high, 4)
        other, _ = g.add_node(high, 8)
        fallthrough, _ = g.add_node(high + 4, 4)
        for idx in (entry, other):
            g.set_node_ins(idx, high, bytes([4]))
        g.add_edge(entry, target, PRESENT_JUMPKIND, "Ijk_Boring")
        g.add_edge(entry, fallthrough, PRESENT_JUMPKIND, "Ijk_FakeRet")
        g.add_edge(other, fallthrough, PRESENT_JUMPKIND, "Ijk_Call")
        builder = FunctionsBuilder(g, RecoveryFunctions(), {}, None, bool, tuple, tuple, None, bool, False, False)
        assert builder.call_destination_keys() == [(high + 4, 4, None)]
        assert builder.function_node_keys({high}) == [(high, 4, None), (high, 8, None)]
        entries = set()
        builder.update_entries(entries, {high})
        starts = FunctionStarts()
        builder.update_entries(starts, {high})
        builder.update_entries(starts, {high})
        assert starts.unique_order(set()) is None
        assert list(starts.as_set()) == list(entries)
        assert builder.thunk_candidates(starts) == builder.thunk_candidates(entries)
        assert entries == {FunctionEntry(high, 4, None), FunctionEntry(high, 8, None)}
        assert builder.thunk_candidates(entries) == [(n.addr, n.size) for n in entries]
        # Different sizes at the same address, a cross-segment edge and an
        # unresolved address that Python must still check for a Thumb alias.
        repeats = 8192
        unknown = high + 16
        addrs = [high, low, unknown, high + 4, high] * repeats
        keys = [(high, 8), (low, 4), (high, 4)] * repeats
        assert eh_frame_candidates(g, addrs) == [low, unknown] * repeats
        assert tail_jump_candidates(g, addrs) == [high, unknown, high] * repeats
        assert builder.thunk_candidates(keys) == [(high, 8), (high, 4)] * repeats

        known = RecoveryFunctions()
        known.create(unknown)
        known.create(high)
        assert tail_jump_candidates(g, known, set()) == [unknown]
        assert tail_jump_candidates(g, known, {high}) == [high, unknown]
        g.add_edge(fallthrough, entry, PRESENT_JUMPKIND, "Ijk_Call")
        assert tail_jump_candidates(g, known, set()) == [high, unknown]
        known.create(low)
        assert tail_jump_candidates(g, known, {high}) == [unknown]

        g.add_edge(entry, fallthrough, PRESENT_JUMPKIND, "Ijk_Boring")
        assert tail_jump_candidates(g, addrs) == [unknown] * repeats
        assert builder.thunk_candidates(keys) == [(high, 8)] * repeats
        g.attach_memory_backend(1)
        g.evict_all()
        assert eh_frame_candidates(g, addrs) == tail_jump_candidates(g, addrs) == addrs
        assert tail_jump_candidates(g, known, set()) == [low, high, unknown]
        assert builder.thunk_candidates(keys) == keys
