#!/usr/bin/env python3
# pylint: disable=missing-class-docstring,no-self-use,protected-access
"""FunctionCore (the Rust core of Function), bulk function construction, and the FunctionManager address index."""

from __future__ import annotations

import os
import pickle
import unittest
from collections import OrderedDict
from typing import Never
from unittest import mock

import lmdb

import angr
from angr.analyses.cfg.cfg_fast import CFGFast
from angr.knowledge_plugins.functions import Function, FunctionManager, FunctionRecord
from angr.knowledge_plugins.functions.function_index import FunctionIndex
from angr.knowledge_plugins.functions.function_manager import SpillingFunctionDict
from angr.knowledge_plugins.functions.function_parser import FunctionParser
from angr.rustylib.cfg.funcs import FunctionsBuilder
from angr.rustylib.cfg.graph import CfgGraph
from angr.rustylib.function_core import FunctionCore, FunctionRows
from angr.rustylib.function_graph import PRESENT_TYPE, EdgeKind, EndpointKind, FunctionGraph, NodeKind
from angr.rustylib.recovery_functions import RecoveryFunctions
from tests.common import bin_location

FAUXWARE = os.path.join(bin_location, "tests", "x86_64", "fauxware")


def _test_builder(graph: CfgGraph, known: RecoveryFunctions | None = None) -> FunctionsBuilder:
    def unexpected(*_args: object) -> Never:
        raise AssertionError("A predetermined block does not need an external callback")

    if known is None:
        known = RecoveryFunctions()
    return FunctionsBuilder(graph, known, {}, None, unexpected, unexpected, unexpected, None, unexpected, False, False)


class TestFunctionCore(unittest.TestCase):
    def test_recovered_binary_names_are_independent(self):
        proj = angr.Project(FAUXWARE, auto_load_libs=False)
        cfg = proj.analyses.CFGFast()
        first, second = (cfg.kb.functions[name] for name in ("main", "_start"))
        original = second.binary_name
        assert original and first.binary_name == original
        first.binary_name = "另一个.elf"
        assert first._core_state()["binary_name"] == "另一个.elf"
        assert second.binary_name == original
        first.binary_name = None
        assert first.binary_name is None
        assert second.binary_name == original

    def test_info_ownership_across_bulk_copy_and_spill(self):
        proj = angr.Project(FAUXWARE, auto_load_libs=False)
        fm = FunctionManager(proj.kb)
        (func,) = fm.bulk_add_functions([FunctionRecord(0x400580, info={"uses_x87_stack": False})])
        msg = func.serialize_to_cmessage()
        assert msg.info == b'{"uses_x87_stack": false}'
        for other in (func.copy(), pickle.loads(pickle.dumps(func)), Function.parse_from_cmessage(msg, project=proj)):
            other._dirty = False
            assert other.info["uses_x87_stack"] is False
            assert not other.dirty
            other.info["uses_x87_stack"] = True
            assert other.dirty
            assert other.info is other.info
            assert not func._info_data()["uses_x87_stack"]

    def test_cfgfast_flag_views_are_independent(self):
        proj = angr.Project(FAUXWARE, auto_load_libs=False)
        cfg = proj.analyses.CFGFast()
        first, second = [f for f in cfg.kb.functions.values() if f._info_data() == {"uses_x87_stack": False}][:2]
        assert first._info is second._info
        msg = first.serialize_to_cmessage()
        assert msg.info == b'{"uses_x87_stack": false}'
        for other in (first.copy(), pickle.loads(pickle.dumps(first)), first):
            other._dirty = False
            assert other.info["uses_x87_stack"] is False
            assert not other.dirty
            other.info["uses_x87_stack"] = True
            assert other.dirty
            assert other.info["uses_x87_stack"] is True
            assert second._info_data()["uses_x87_stack"] is False
            assert second.serialize_to_cmessage().info == msg.info

    def test_cfgfast_frame_and_x87_flags(self):
        proj = angr.Project(FAUXWARE, auto_load_libs=False)
        cfg = proj.analyses.CFGFast()
        flags = {"bp_as_gpr": True, "uses_x87_stack": False}
        first, second = [f for f in cfg.kb.functions.values() if f._info_data() == flags][:2]
        assert first._info is second._info
        cfg.kb.functions.index_key_func_addrs(first)
        encoded = b'{"bp_as_gpr": true, "uses_x87_stack": false}'
        assert first.serialize_to_cmessage().info == encoded
        assert list(first.info) == list(flags)
        first.info["bp_as_gpr"] = False
        first.info["is_example"] = True
        cfg.kb.functions.index_key_func_addrs(first)
        assert second._info_data() == flags
        assert second.serialize_to_cmessage().info == encoded
        assert first.addr in cfg.kb.functions.get_key_func_addrs("example")
        assert second.addr not in cfg.kb.functions.get_key_func_addrs("example")

    def test_spill_bytes_match_function_parser(self):
        proj = angr.Project(FAUXWARE, auto_load_libs=False)
        cfg = proj.analyses.CFGFast()
        functions = list(cfg.kb.functions.values())
        records = [
            FunctionRecord(
                0xFFFFFFFF81000000 + i * 16,
                name=f"func_{i}",
                syscall=False,
                is_plt=bool(i % 2),
                returning=(True, False, None)[i % 3],
                alignment=i % 4 == 0,
                binary_name="测试.elf",
                info={"uses_x87_stack": i % 2 == 0} if i % 5 else {"nested": [1, 2]},
                normalized=i % 3 == 1,
            )
            for i in range(512)
        ]
        funcs = FunctionManager(proj.kb).bulk_add_functions(records)
        funcs[0].tags = ("tag",)
        funcs[1].name = "changed"
        funcs[2].from_signature = "flirt"
        funcs[3].ran_cca = True
        funcs[4].prototype_libname = "libc.so.6"
        funcs[5].sp_delta = -16
        functions.extend(funcs)
        assert FunctionParser.serialize_batch(functions) == [
            f.serialize_to_cmessage().SerializeToString() for f in functions
        ]

    def test_graph_transfer_and_publication(self):
        project = angr.Project(FAUXWARE, auto_load_libs=False)
        fm = FunctionManager(project.kb)
        addresses = [0x400800, 0x400810]
        for expose in (False, True):
            graph = CfgGraph()
            builder = _test_builder(graph)
            for addr in addresses:
                graph.add_node(addr, 4)
                builder.add_predetermined(addr)
            builder.traverse([(a, 4) for a in addresses], set(addresses))
            previous = builder.functions()[0] if expose else []
            with self.assertRaisesRegex(ValueError, "subclass"):
                builder._take_functions(object, fm, set())
            funcs = builder._take_functions(Function, fm, set())
            with self.assertRaisesRegex(RuntimeError, "already transferred"):
                builder._take_functions(Function, fm, set())
            assert not builder.empty_functions()
            for f in funcs:
                f._init_py_slots(fm)
            before = FunctionParser.serialize_batch(funcs)
            for i, f in enumerate(funcs):
                assert f.addr == addresses[i]
                obj = f._graph
                assert obj is not None and obj is f._graph
                if expose:
                    assert previous[i][1] is obj
                assert obj.is_local(f.addr)
                assert before[i] == f.serialize_to_cmessage().SerializeToString()
                obj.add_node(NodeKind.BLOCK, f.addr + 4, 2, False)
                assert f._graph is obj
                assert f._core_state()["_graph"] is obj
            assert FunctionParser.serialize_batch(funcs) != before

    def test_shared_frame_info_matches_ordered_copies(self):
        graph, known = CfgGraph(), RecoveryFunctions()
        builder = _test_builder(graph, known)
        keys = [(0x5000 + i * 4, 4) for i in range(48)]
        for i, (addr, size) in enumerate(keys):
            known.create(addr)
            if i == 2:
                known.info_set(addr, "is_test", True)
                known.info_set(addr, "value", 123)
            elif i in (0, 1, 4, 5):
                known.info_set(addr, "bp_as_gpr", i % 2 == 0)
            if i != 3:  # A predetermined function without a node has no x87 verdict.
                node, _ = graph.add_node(addr, size)
                graph.set_node_uses_x87_stack(node, None if i == 5 else i < 2)
            builder.add_predetermined(addr)
        # A later metadata event replaces the copy, including when empty.
        known.info_set(keys[0][0], "bp_as_gpr", False)
        builder.add_predetermined(keys[0][0])
        known.info_replace(keys[4][0], {})
        builder.add_predetermined(keys[4][0])
        # Index custom markers even if a later copy replaces or removes them.
        for i in (6, 7):
            addr = keys[i][0]
            known.info_set(addr, "is_early", True)
            builder.add_predetermined(addr)
        known.info_replace(keys[6][0], {"bp_as_gpr": False})
        builder.add_predetermined(keys[6][0])
        known.info_replace(keys[7][0], {})
        builder.add_predetermined(keys[7][0])
        for i in (1, 7):
            known.info_replace(keys[i][0], {"is_late": True})
            builder.add_predetermined(keys[i][0])
        for tracks in (True, False):
            original, combined = FunctionIndex(), FunctionIndex()
            infos = builder.index_info_copies(original)
            x87 = builder.update_node_function_map(tracks)
            common, overrides = builder._final_metadata(combined, tracks, Function._X86_INFO)
            assert original.key_funcs() == combined.key_funcs()
            assert common is (Function._X86_INFO[None, False] if tracks else None)
            assert len(overrides) < len(keys) // 2
            for addr, _ in keys:
                copied = infos.get(addr)
                expected = {"bp_as_gpr": copied} if isinstance(copied, bool) else dict(copied or {})
                if addr in x87:
                    expected["uses_x87_stack"] = x87[addr]
                result = overrides.get(addr, common)
                assert dict(result or {}) == expected
                if isinstance(expected.get("bp_as_gpr"), bool):
                    assert result is Function._X86_INFO[expected["bp_as_gpr"], expected.get("uses_x87_stack")]

    def test_alignment_chunk_reads_staged_flags_in_order(self):
        class CustomCore(FunctionCore):
            pass

        data = {a: FunctionCore() for a in range(5)}
        for a, f in data.items():
            f.addr = a
        data[4]._is_plt = True
        data[1]._is_syscall = True
        data[2]._is_simprocedure = True
        chunk = FunctionIndex._alignment_chunk(data, [4, 3, 2, 0, 1], Function, None)
        assert chunk is not None
        skipped, candidates, graphs = chunk
        assert skipped == [4, 2, 1]
        assert candidates == [3, 0]
        assert graphs == [data[3], data[0]]
        assert FunctionIndex._alignment_chunk(data, [3, 5], Function, None) is None
        data[0] = CustomCore()
        assert FunctionIndex._alignment_chunk(data, [3, 0], Function, None) is None

    def test_staged_alignment_preserves_lru_and_rejects_mixed_input(self):
        index = FunctionIndex()
        data = {a: FunctionCore() for a in range(5)}
        order = dict.fromkeys(data)
        for addr, core in data.items():
            core.addr = addr
            core._dirty = False
            index.set_flags(addr, 1)
        for keys in ([2, 0, 2], [2, 99]):
            assert not index._mark_staged_alignments(data, order, keys, 4)
            assert list(order) == list(data)
            assert all(not f.dirty for f in data.values())
        assert index._mark_staged_alignments(data, order, [2, 0], 4)
        assert list(order) == [1, 3, 4, 2, 0]
        assert [index.flags(a) for a in data] == [5, 1, 5, 1, 1]
        assert [a for a, core in data.items() if core.dirty] == [0, 2]
        data[0]._dirty = False
        assert index._mark_staged_alignments(data, order, [0, 2], 4)
        assert list(order) == [1, 3, 4, 0, 2]
        assert not data[0].dirty

    def test_drop_private_stops_at_promoted_and_missing_entries(self):
        public = FunctionCore()
        data = {101: 0, 102: 1, 103: public, 105: 2, 106: 3}
        keys = [101, 102, 103, 104, 105]
        spilled = set()
        assert FunctionRows._drop_private(data, spilled, keys, 0) == 2
        assert data == {103: public, 105: 2, 106: 3}
        assert spilled == {101, 102}
        assert FunctionRows._drop_private(data, spilled, keys, 3) == 3
        assert FunctionRows._drop_private(data, spilled, keys, 4) == 5
        assert spilled == {101, 102, 105}
        assert data == {103: public, 106: 3}

    def test_checked_initial_victims(self):
        class CustomCore(FunctionCore):
            pass

        def core(key, cls=FunctionCore):
            f = cls()
            f.addr = key
            f._graph = FunctionGraph(key)
            return f

        index = FunctionIndex()
        order = OrderedDict.fromkeys([6, 9, 11, 7])
        order.move_to_end(9)
        data = {a: core(a) for a in order}
        probe = data[11]
        for alternate in (None, data[6], core(19), core(11, CustomCore), core(11)):
            if alternate is None:
                del data[11]
            else:
                data[11] = alternate
                if type(alternate) is FunctionCore and alternate.addr == 11:
                    alternate._dirty = False
            assert index._initial_victims(data, order, 3, Function) is None
            assert list(order) == [6, 11, 7, 9]
            assert not any(f.evicted for f in data.values())
            data[11] = probe
        result = index._initial_victims(data, order, 3, Function)
        assert result is not None
        addresses, functions, keys = result
        assert list(order) == [9]
        assert addresses == [6, 11, 7]
        if keys is None:
            assert functions == [data[a] for a in addresses]
        else:
            assert keys == [b"11", b"6", b"7"]
            assert functions == [data[int(k)] for k in keys]
        assert all(index.size_info(a) is not None for a in addresses)
        assert index.size_info(9) is None
        assert all(f.evicted for f in functions)
        assert not data[9].evicted

    def test_deferred_publication_keeps_graph_and_creation_order(self):
        project = angr.Project(FAUXWARE, auto_load_libs=False)
        for defer, count in ((True, 8200), (False, 3)):
            fm = FunctionManager(project.kb, cache_limit=500)
            graph = CfgGraph()
            builder = _test_builder(graph)
            addrs = [0x410000 + i * 4 for i in reversed(range(count))]
            for addr in addrs:
                graph.add_node(addr, 4)
                builder.add_predetermined(addr)
            builder.traverse([(a, 4) for a in addrs], {addrs[0]})
            fm._set_recovered_callgraph(builder)
            target = addrs[1]
            public, total = builder._defer_functions(Function, fm, {target})
            assert total == len(addrs)
            assert [f.addr for f in public] == [target]
            named = public[0]
            named._init_py_slots(fm)
            named._name = "after_init"
            named._returning = False
            if not defer:
                funcs = builder._materialize_staged()
                assert [f.addr for f in funcs] == addrs
                assert funcs[1] is named
                assert [type(f) for f in funcs] == [FunctionCore, Function, FunctionCore]
                continue
            with fm._batch_function_updates():
                batch = fm._function_batch(count, {}, None)
                assert batch is not None
                assert fm._add_recovered_functions(public, batch, staged=builder) == builder.empty_functions()
                assert list(batch) == addrs
                assert batch.raw[target] is named
                assert fm.is_func_nonreturning(target)
                assert fm.function(name="after_init") is named
                assert type(batch.record(addrs[0])) is FunctionCore
                assert fm.get_func_block_count(addrs[-1]) == 1
                row = batch.raw[addrs[-1]]
                assert type(row) is int
                # Reject a private ordinary reference while observing the
                # same LRU touch. Public objects need the normal matcher.
                order = dict.fromkeys([addrs[-1], target])
                assert batch.rows._skip_cookie_reader(batch.raw, order, addrs[-1])
                assert not batch.rows._skip_cookie_reader(batch.raw, order, target)
                assert list(order) == [target, addrs[-1]]
                assert batch.raw[addrs[-1]] is row
                with self.assertRaises(ValueError):
                    batch.rows.promote_into(row, named)
                direct = batch[addrs[-1]]
                assert direct is batch[addrs[-1]] and direct.addr == addrs[-1]
                assert direct._function_manager is fm
                with self.assertRaises(ValueError):
                    batch.rows.promote(row)
                # Both the raw rows and the ordinary records must support
                # the same reads, metadata updates and serialization.
                selected = addrs[-4:]
                batch.info[selected[1]] = {"immutable": True}
                before = [batch.raw[a] for a in selected]
                assert fm._finish_resident_returns(selected)
                assert fm._mark_resident_alignments(selected[1:2], touch=False)
                chunk = fm._resident_alignment_chunk(selected)
                assert chunk is not None and chunk[0] == selected and chunk[1] == before
                assert [batch.raw[a] for a in selected] == before
                encoded = FunctionParser.serialize_batch(before, batch)
                packed = FunctionParser.serialize_batch(before, batch, _spill=fm.function_map._spill)
                assert [fm.function_map._spill.read(item) for item in packed] == encoded
                for addr, message in zip(selected, encoded, strict=True):
                    f = batch[addr]
                    assert f.returning is False
                    assert f.is_alignment == (addr == selected[1])
                    assert f.serialize_to_cmessage().SerializeToString() == message
                store = fm.function_map
                held = []

                def interrupted(*args, batch=batch, addrs=addrs, held=held, **kwargs):
                    # Python lookups may publish a row during a spill.
                    current = batch[addrs[2]]
                    assert current.evicted
                    held.append(current)
                    raise KeyboardInterrupt

                with (
                    mock.patch.object(FunctionParser, "serialize_batch", side_effect=interrupted),
                    self.assertRaises(KeyboardInterrupt),
                ):
                    store._evict_n(5000, batch=True)
                assert batch[addrs[2]] is held[0] and held[0].dirty and not held[0].evicted
                assert list(store._lru_order)[:4] == [addrs[i] for i in (0, 2, 3, 4)]
            assert fm.get_by_addr(addrs[2]) is held[0]
            assert fm.get_by_addr(addrs[3]).addr == addrs[3]

    def test_private_records_survive_initial_spill(self):
        project = angr.Project(FAUXWARE, auto_load_libs=False)
        fm = FunctionManager(project.kb, cache_limit=500)
        store = fm.function_map
        assert isinstance(store, SpillingFunctionDict)
        graph = CfgGraph()
        builder = _test_builder(graph)
        keys = [(0x400000 + i * 4, 4) for i in range(5000)]
        for addr, size in keys:
            graph.add_node(addr, size)
            builder.add_predetermined(addr)
        first, second, third = (a for a, _ in keys[:3])
        builder.traverse(keys, {first, second, third})
        fm._set_recovered_callgraph(builder)
        with fm._batch_function_updates():
            assert isinstance(fm._index, FunctionIndex)
            common, overrides = builder._final_metadata(fm._index, True, Function._X86_INFO)
            assert common is Function._X86_INFO[None, True] and not overrides
            overrides[first] = Function._X86_INFO[False, None]
            overrides[second] = Function._X86_INFO[True, False]
            batch = fm._function_batch(len(keys), overrides, common)
            assert batch is not None
            funcs = builder._stage_functions(Function, fm, set())
            # Real PLT addresses still require Python initialization.
            for item in funcs:
                if type(item) is Function:
                    item._init_py_slots(fm)
            empty = fm._add_recovered_functions(funcs, batch)
            assert empty == builder.empty_functions()
            assert type(batch.raw[first]) is FunctionCore
            # A public read must make one mutable object and touch the LRU.
            func = fm.get_by_addr(first)
            assert type(func) is Function and func is fm.cached_function(first)
            func.info["owned"] = True
            assert fm._finish_resident_returns([first, second, third])
            # Confirming a fake return can grow a private graph. Keep
            # its block count and dirty bit in sync without publishing it.
            raw = batch.raw[second]
            assert type(raw) is FunctionCore
            g = raw._graph
            assert g is not None
            src, *_ = g.register_node(True, NodeKind.BLOCK, second, 4, False)
            dst, *_ = g.register_node(False, NodeKind.BLOCK, second + 4, 4, False)
            g.add_edge(src, dst, EdgeKind.FAKE_RETURN, PRESENT_TYPE)
            raw._dirty = False
            cfg = mock.Mock(functions=fm, _RTDB_RELEASE_READS=CFGFast._RTDB_RELEASE_READS)
            cfg._nonreturning_callers.return_value = (first, second)
            assert not list(CFGFast._finalize_caller_graphs(cfg))
            assert batch.raw[second] is raw and raw.dirty
            assert fm.get_func_block_count(second) == g.local_count() == 2
            # Native reads also update recency. Keep first and the last 499 records.
            assert fm._finish_resident_returns([addr for addr, _ in keys[-499:]] + [first])
            assert type(batch.raw[second]) is FunctionCore
            # The default and its overrides must produce the same wire
            # bytes as publication, including mutable custom metadata.
            default_record = batch.raw[third]
            assert type(default_record) is FunctionCore
            default_bytes = FunctionParser.serialize_batch([default_record], batch)
            overrides[third] = {"custom": 1}
            before = FunctionParser.serialize_batch([default_record], batch)
            overrides[third]["custom"] = 2
            assert before != FunctionParser.serialize_batch([default_record], batch)
            del overrides[third]
            assert default_bytes == FunctionParser.serialize_batch([batch[third]])
            expected = FunctionParser.serialize_batch([batch.raw[second]], batch)[0]
            packed = FunctionParser.serialize_batch([batch.raw[second]], batch, _spill=store._spill)[0]
            assert len(packed) < len(expected)
            assert store._spill.read(packed) == expected
            assert store._spill.read(expected) == expected
            for truncated in (packed[:4], packed[:-1]):
                with self.assertRaises(ValueError):
                    store._spill.read(truncated)
            # A later edit can supply metadata outside the initial dictionary.
            overrides[second] = {"custom": 42}
            custom = FunctionParser.serialize_batch([raw], batch, _spill=store._spill)[0]
            assert store._spill.read(custom) == FunctionParser.serialize_batch([raw], batch)[0]
            # Mix a public object, a private override, and an unmodified
            # private record. A later change must be visible on the next write.
            untouched = batch.raw[keys[3][0]]
            assert type(untouched) is FunctionCore
            mixed = [func, raw, untouched]
            for value in (False, True):
                overrides[second]["custom"] = value
                packed_batch = FunctionParser.serialize_batch(mixed, batch, _spill=store._spill)
                assert [store._spill.read(item) for item in packed_batch] == FunctionParser.serialize_batch(
                    mixed, batch
                )
            overrides[second] = Function._X86_INFO[True, False]
        assert type(store.data) is dict
        assert store.cached_count == 500 and store.spilled_count == 4500
        assert all(type(f) is Function for f in store.data.values())
        assert fm.cached_function(first) is func and func.info["owned"]
        # Reading blocks or exporting a copied store must work without
        # pulling the original record back into the LRU.
        store.local_block_source(second)
        store.local_block_specs(second)
        duplicate = store.copy()
        assert not duplicate.is_cached(second)
        wire, copied = next((data, copied) for a, data, copied in duplicate.export_serialized() if a == second)
        assert copied and wire == expected
        assert duplicate[second].serialize_to_cmessage().SerializeToString() == expected
        assert not fm.cached_function(second)
        loaded = fm.get_by_addr(second)
        assert type(loaded) is Function and loaded.returning
        assert dict(loaded.info) == {"bp_as_gpr": True, "uses_x87_stack": False}
        assert loaded.serialize_to_cmessage().SerializeToString() == expected

    def test_recovered_graph_survives_eviction(self):
        project = angr.Project(FAUXWARE, auto_load_libs=False)
        # Build a single native graph for a spilling test store.
        fm = FunctionManager(project.kb, cache_limit=500)
        cfg = CfgGraph()
        cfg.add_node(project.entry, 4)
        builder = _test_builder(cfg)
        builder.add_predetermined(project.entry)
        builder.traverse([(project.entry, 4)], {project.entry})
        (func,) = builder._take_functions(Function, fm, set())
        func._init_py_slots(fm)
        fm._add_recovered_functions([func])
        graph = func._graph
        assert graph is not None
        graph.add_node(NodeKind.BLOCK, 0xABCDEF, 2, False)
        func._dirty = True
        expected = graph.to_bytes()
        store = fm._function_map
        assert isinstance(store, SpillingFunctionDict)
        assert store._evict_n(len(fm)) == 1
        # Keep the public Function alive through a read and another
        # eviction. Editing that same instance must re-adopt it.
        assert fm.get_by_addr(project.entry) is func
        assert func._graph.to_bytes() == expected
        assert store._evict_n(1) == 1
        func.name = "after_eviction"
        assert fm.get_by_addr(project.entry) is func
        assert store._evict_n(1) == 1
        del func
        reloaded = fm.get_by_addr(project.entry)
        assert reloaded.name == "after_eviction"
        assert reloaded._graph is not None and reloaded._graph.to_bytes() == expected

    def test_bulk_spill_preserves_lru_order(self):
        proj = angr.Project(FAUXWARE, auto_load_libs=False)
        fm = FunctionManager(proj.kb, cache_limit=500)
        records = [FunctionRecord(0x600000 + i * 16, returning=bool(i % 2)) for i in range(1251)]
        with fm._batch_function_updates():
            fm.bulk_add_functions(records)
            fm.get_by_addr(records[5].addr)
        assert fm.spilled_function_count == 800
        assert fm.cached_function(records[5].addr) is not None
        assert fm.cached_function(records[800].addr) is None
        assert fm.cached_function(records[801].addr) is not None
        assert fm.get_by_addr(records[800].addr).returning is False
        assert fm.get_by_addr(records[3].addr).returning is True

    def test_large_initial_spill_in_key_order(self):
        project = angr.Project(FAUXWARE, auto_load_libs=False)
        fm = FunctionManager(project.kb, cache_limit=500)
        # The text keys cross a power of ten. Leave a partial final batch.
        records = [FunctionRecord(a, returning=bool(a % 2)) for a in range(1004500, 995599, -1)]
        with fm._batch_function_updates():
            fm.bulk_add_functions(records)
        assert fm.spilled_function_count == 8500
        assert list(fm._function_map._lru_order) == [r.addr for r in records[8500:]]
        for i in (0, 1, 4095, 4096, 4500, 4501, 8191, 8192, 8499):
            addr = records[i].addr
            assert fm.get_by_addr(addr).returning == bool(addr % 2)

    def test_spill_writer_failures(self):
        project = angr.Project(FAUXWARE, auto_load_libs=False)
        fm = FunctionManager(project.kb, cache_limit=500)
        store = fm._function_map
        func = fm.function(addr=0x600000, create=True)
        with (
            mock.patch.dict(os.environ, RAYON_NUM_THREADS="2"),
            mock.patch.object(store.rtdb, "begin_txn", side_effect=lmdb.MapFullError),
            mock.patch.object(store.rtdb, "increase_lmdb_map_size", return_value=False) as grow,
            self.assertRaises(lmdb.MapFullError),
        ):
            # A failed write must reach the caller before the next batch is committed.
            store._save_initial_batches([func] * 8192)
        grow.assert_called_once()

    def test_resident_recovery_lookup_preserves_eviction_order(self):
        proj = angr.Project(FAUXWARE, auto_load_libs=False)
        addresses = [0x600000 + i * 16 for i in range(1200)]

        def recover(fast):
            fm = FunctionManager(proj.kb, cache_limit=500)
            with fm._batch_function_updates():
                fs = fm.bulk_add_functions([FunctionRecord(addr) for addr in addresses])
                get = fm._recovery_lookup() if fast else fm.get_by_addr
                for i in (30, 12, 93, 12, 598, 1165, 93, 244):
                    assert get(addresses[i]) is fs[i]
                with self.assertRaises(KeyError):
                    get(0xDEAD)
            order = list(fm._function_map._lru_order)
            spilled = set(fm._spilled_addrs)
            assert fm._recovery_lookup()(addresses[0]).addr == addresses[0]
            return order, spilled

        assert recover(True) == recover(False)

    def test_resident_alignment_updates(self):
        project = angr.Project(FAUXWARE, auto_load_libs=False)
        fm = FunctionManager(project.kb, cache_limit=500)
        addresses = [0x600000, 0x600010, 0x600020]
        with fm._batch_function_updates():
            first, second, known = fm.bulk_add_functions([FunctionRecord(addr) for addr in addresses])
            known.is_alignment = True
            first._dirty = second._dirty = known._dirty = False
            assert not fm._mark_resident_alignments([second.addr, 0xDEAD])
            assert list(fm._function_map._lru_order) == addresses
            assert fm._mark_resident_alignments([known.addr, first.addr])
            assert list(fm._function_map._lru_order) == [second.addr, known.addr, first.addr]
            assert first.is_alignment and known.is_alignment and not second.is_alignment
            assert first.dirty and not known.dirty and not second.dirty
            assert [fm.is_alignment_cached(a) for a in addresses] == [True, False, True]
        assert not fm._mark_resident_alignments(addresses)

    def test_resident_final_returns(self):
        project = angr.Project(FAUXWARE, auto_load_libs=False)
        fm = FunctionManager(project.kb, cache_limit=500)
        addresses = [0x600000, 0x600010, 0x600020]
        with fm._batch_function_updates():
            first, second, known = fm.bulk_add_functions([FunctionRecord(addr) for addr in addresses])
            node, _ = first._graph.add_node(NodeKind.BLOCK, first.addr, 1, False)
            first._graph.add_endpoint(node, EndpointKind.RETURN)
            known.returning = True
            first._dirty = second._dirty = known._dirty = False
            order = [second.addr, known.addr, first.addr]
            assert fm._finish_resident_returns(order)
            assert list(fm._function_map._lru_order) == order
            assert first.returning is True and second.returning is False and known.returning is True
            assert first.dirty and second.dirty and not known.dirty
            assert not list(fm.unknown_returning_func_addrs())
            assert list(fm.nonreturning_func_addrs()) == [second.addr]
        assert not fm._finish_resident_returns(order)
