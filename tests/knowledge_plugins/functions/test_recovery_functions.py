from __future__ import annotations

import os
import unittest

import angr
from angr.knowledge_plugins.functions.recovery import RecoveryFunctionManager
from angr.rustylib.function_graph import NodeKind
from tests.common import bin_location

FAUXWARE = os.path.join(bin_location, "tests", "x86_64", "fauxware")


def _spec(addr, size):
    return NodeKind.BLOCK, addr, size, False


class TestRecoveryFunctions(unittest.TestCase):
    def test_import_matches_the_eager_view(self):
        from angr.procedures.stubs.ReturnUnconstrained import ReturnUnconstrained

        project = angr.Project(FAUXWARE, auto_load_libs=False)
        lazy = RecoveryFunctionManager(project.kb)
        eager = RecoveryFunctionManager(project.kb)
        eager._lazy_views = False

        class CustomStub(ReturnUnconstrained):
            pass

        for i, (cls, label) in enumerate(
            ((ReturnUnconstrained, None), (ReturnUnconstrained, "label"), (CustomStub, None))
        ):
            addr = 0x600100 + i * 16
            stub = cls(display_name=f"import_{i}", library_name="libtest")
            project.hook(addr, stub)
            if label:
                project.kb.labels[addr] = label
            eager._store_factory(addr, False)
            lazy._store_factory(addr, False)
            assert (addr in lazy._views) == (cls is CustomStub)
            assert addr in eager._views
            got = lazy.get_by_addr(addr)
            expected = eager.get_by_addr(addr)
            for attr in (
                "name",
                "is_default_name",
                "is_plt",
                "returning",
                "is_simprocedure",
                "is_syscall",
                "binary_name",
                "prototype",
                "calling_convention",
                "prototype_source",
                "from_signature",
                "dirty",
            ):
                assert getattr(got, attr) == getattr(expected, attr), attr
            assert got.name == (label or stub.display_name)
            assert lazy.get_by_addr(addr) is got
            assert list(lazy.get_by_name(got.name)) == [got]

    def test_plain_graph_stays_live_after_first_view(self):
        project = angr.Project(FAUXWARE, auto_load_libs=False)
        manager = RecoveryFunctionManager(project.kb)
        addr = 0x400903
        manager.add_node(0x4007E3, _spec(0x4007E3, 4))
        manager.add_node(addr, _spec(addr, 8))
        store = manager.store
        assert addr not in manager._views
        before = store.generation(addr)
        graph = store.graph(addr)
        assert graph.local_count() == 1
        assert store.generation(addr) == before
        store.add_node(addr, _spec(addr + 8, 4))
        assert graph.local_count() == 2
        assert manager.get_by_addr(addr)._graph is graph
        assert manager.to_function_manager().get_by_addr(addr)._graph is graph
        assert store.graph(addr) is graph

    def test_release_scan_graphs_keeps_view_generation_and_metadata(self):
        project = angr.Project(FAUXWARE, auto_load_libs=False)
        manager = RecoveryFunctionManager(project.kb)
        visible, private = 0x400903, 0x4007E3
        for addr in (visible, private):
            manager.add_node(addr, _spec(addr, 8))
            manager.add_node(addr, _spec(addr + 8, 4))
        store = manager.store
        store.set_name(visible, "visible")
        graph = store.graph(visible)
        before = store.generation(visible)
        assert private not in manager._views
        manager.release_graphs()
        assert store.name(visible) == "visible"
        assert store.generation(visible) == before + 1
        assert graph.local_count() == 2
        assert store.graph(visible).local_count() == store.graph(private).local_count() == 0

    def test_plain_function_name_and_log_are_independent(self):
        proj = angr.Project(FAUXWARE, auto_load_libs=False)
        manager = RecoveryFunctionManager(proj.kb)
        addr = 0x400903
        manager.add_node(0x4007E3, _spec(0x4007E3, 4))
        manager.add_node(addr, _spec(addr, 8))
        store = manager.store
        assert addr not in manager._views
        assert store.take_log(addr) == []
        store.enable_log(addr)
        store.add_node(addr, _spec(addr + 8, 4))
        store.enable_log(addr)
        assert store.take_log(addr)
        assert store.take_log(addr) == []
        store.add_node(addr, _spec(addr + 12, 4))
        store.disable_log(addr)
        assert store.take_log(addr) == []

        store.set_is_default_name(addr, False)
        assert store.name(addr) == "sub_400903"
        store.add_previous_name(addr, store.name(addr))
        store.set_name(addr, "")
        store.set_is_default_name(addr, True)
        assert store.name(addr) == ""
        assert store.previous_names(addr) == ["sub_400903"]
        other_binary = store.binary_name(0x4007E3)
        assert store.binary_name(addr) == other_binary
        store.set_binary_name(addr, None)
        assert store.binary_name(0x4007E3) == other_binary
        assert store.binary_name(addr) is None
