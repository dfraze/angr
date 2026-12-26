"""Typed data accesses made from the native VM loop."""

from __future__ import annotations

from contextlib import ExitStack
from unittest.mock import patch

import pytest

import angr
from angr import claripy
from angr import sim_options as o
from angr.analyses.symbolizer.symbolizer import PropagatorEmulatedEngine
from angr.analyses.vm_fastpath import VMInternalBreakpoint
from angr.storage.memory_mixins import TopListPagesMemory
from angr.storage.memory_mixins.address_concretization_mixin import AddressConcretizationMixin


@pytest.fixture(params=["list", "default"])
def engine(request):
    project = angr.load_shellcode(b"\x90", arch="x86")
    e = PropagatorEmulatedEngine(project=project)
    e.state = project.factory.blank_state(
        add_options={o.TOP_LIST_MEMORY_SYMBOLIZER} if request.param == "list" else set(),
        remove_options={o.SIMPLIFY_MEMORY_WRITES, o.AUTO_REFS},
    )
    e._native_block = True
    e.state.inspect.downsize()
    return e


@pytest.mark.parametrize("start", [0x2000, 0x2FFE])
@pytest.mark.parametrize("endness", ["Iend_LE", "Iend_BE"])
@pytest.mark.parametrize("as_bv", [False, True])
def test_regular_reads_and_writes(engine, start, endness, as_bv):
    st = engine.state
    st.memory.store(start, 0x11223344, size=4, endness=endness)
    sibling = st.copy()
    st.scratch.clear_dirty_addrs()
    st.inspect.downsize()
    addr = claripy.BVV(start, 32) if as_bv else start
    value = claripy.BVS("stored", 32)
    with ExitStack() as stack:
        if type(st.memory) is TopListPagesMemory:
            for op in ("load", "store"):
                stack.enter_context(
                    patch.object(AddressConcretizationMixin, op, side_effect=AssertionError("unexpected resolution"))
                )
        engine._store_vex_memory(addr, value, endness, None, True, None)
        assert engine._load_vex_memory(addr, "Ity_I32", endness, None, True, None) is value
    attrs = st.inspect.attrs
    assert attrs.mem_read_address is attrs.mem_write_address is addr
    assert attrs.mem_read_length == attrs.mem_write_length == 4
    assert attrs.mem_read_endness == attrs.mem_write_endness == endness
    assert attrs.mem_read_expr is attrs.mem_write_expr is value
    assert attrs.mem_read_condition is attrs.mem_write_condition is None
    assert st.scratch.is_dirty(start, 1) and st.scratch.is_dirty(start + 3, 1)
    assert not st.scratch.is_dirty(start + 4, 1)
    assert sibling.memory.load(start, 4, endness=endness).concrete_value == 0x11223344


def test_inspect_false_does_not_change_events(engine):
    st = engine.state
    old = vars(st.inspect.attrs).copy()
    word = claripy.BVV(7, 32)
    engine._store_vex_memory(0x2000, word, "Iend_BE", None, False, None)
    assert engine._load_vex_memory(0x2000, "Ity_I32", "Iend_BE", None, False, None) is word
    assert all(vars(st.inspect.attrs)[k] is v for k, v in old.items())


def test_listener_and_address_hooks(engine):
    st = engine.state
    addr = 0x1234
    word = claripy.BVV(9, 32)
    engine._store_vex_memory(addr, word, "Iend_BE", None, True, None)
    with patch.object(st.memory, "_load_one_addr", return_value=word + 1) as callback:
        assert engine._load_vex_memory(addr, "Ity_I32", "Iend_BE", None, True, None) is word + 1
        callback.assert_called_once()
    with patch.object(st.memory, "_store_one_addr") as callback:
        engine._store_vex_memory(addr, word + 2, "Iend_BE", None, True, None)
        callback.assert_called_once()
    st.inspect.add_breakpoint(
        "mem_read",
        VMInternalBreakpoint(
            when=angr.BP_BEFORE, action=lambda state: setattr(state.inspect.attrs, "mem_read_expr", word + 3)
        ),
    )
    assert engine._load_vex_memory(addr, "Ity_I32", "Iend_BE", None, True, None) is word + 3


def test_new_listener_installed_during_page_access(engine):
    st = engine.state
    word = claripy.BVV(3, 32)
    st.memory.store(0x2400, word, endness="Iend_LE")
    access = st.memory._page_for_access
    observed = []

    def rewrite(state):
        observed.append(state.inspect.attrs.mem_read_expr)
        state.inspect.attrs.mem_read_expr = word + 1

    def install(*args, **kw):
        st.inspect.b("mem_read", when=angr.BP_AFTER, action=rewrite)
        return access(*args, **kw)

    with patch.object(st.memory, "_page_for_access", side_effect=install):
        result = engine._load_vex_memory(0x2400, "Ity_I32", "Iend_LE", None, True, None)
    assert result is word + 1 and len(observed) == 1 and observed[0] is word


def test_symbolic_byte_map(engine):
    state = engine.state
    state.options.add(o.MEMORY_SYMBOLIC_BYTES_MAP)
    word = claripy.BVS("tracked", 32)
    engine._store_vex_memory(0x2100, word, "Iend_LE", None, True, None)
    assert set(range(0x2100, 0x2104)).issubset(state.memory._symbolic_addrs)
    engine._store_vex_memory(0x2100, claripy.BVV(0, 32), "Iend_LE", None, True, None)
    assert state.memory._symbolic_addrs.isdisjoint(range(0x2100, 0x2104))
