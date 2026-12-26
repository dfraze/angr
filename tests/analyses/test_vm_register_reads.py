"""Ordinary register reads used by VM analyses."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

import angr
from angr import claripy
from angr import sim_options as o
from angr.storage.memory_mixins.fast_register_store import load_register
from angr.storage.memory_mixins.paged_memory.paged_memory_mixin import PagedMemoryMixin


@pytest.fixture(params=["ordinary", "symbolizer"])
def state(request):
    project = angr.load_shellcode(b"\x90", arch="x86", load_address=0x1000)
    extra = {o.TOP_LIST_REGISTERS_SYMBOLIZER} if request.param == "symbolizer" else set()
    st = project.factory.blank_state(addr=0x1000, add_options=extra)
    st.regs.eax = 0x12345678
    st.regs.edx = claripy.BVS("value", 32)
    st.inspect.downsize()
    return st


def _event(st):
    attrs = st.inspect.attrs
    return (
        attrs.reg_read_expr,
        attrs.reg_read_offset,
        attrs.reg_read_length,
        attrs.reg_read_condition,
        attrs.reg_read_endness,
        st.inspect.action_attrs_set,
    )


@pytest.mark.parametrize("name", ["eax", "ah", "edx", "dx"])
def test_load_register_matches_public_read(state, name):
    off, size = state.arch.registers[name]
    reference = state.copy()
    expected = reference.registers.load(off, size)
    original = state.registers._read_register
    with patch.object(
        PagedMemoryMixin, "_read_register", autospec=True, side_effect=lambda _mem, *a, **kw: original(*a, **kw)
    ) as read:
        actual = load_register(state, off, size)
        assert read.called
    assert actual is expected
    assert _event(state)[0] is _event(reference)[0]
    assert _event(state)[1:] == _event(reference)[1:]


def test_read_register_observes_late_listener(state):
    off, size = state.arch.registers["eax"]
    assert load_register(state, off, size).concrete_value == 0x12345678
    seen = []

    def rewrite(st):
        seen.append(st.inspect.attrs.reg_read_expr.concrete_value)
        st.inspect.attrs.reg_read_expr = claripy.BVV(3, 32)

    state.inspect.b("reg_read", when=angr.BP_AFTER, action=rewrite)
    with patch("angr.storage.memory_mixins.fast_register_store.fast_register_load") as shortcut:
        assert load_register(state, off, size).concrete_value == 3
        shortcut.assert_not_called()
    assert seen == [0x12345678]


@pytest.mark.parametrize("option", [o.AUTO_REFS, o.AST_DEPS])
def test_load_register_preserves_instrumentation(state, option):
    from angr.storage.memory_mixins.unwrapper_mixin import UnwrapperMixin

    off, size = state.arch.registers["eax"]
    state.options.add(option)
    with patch.object(UnwrapperMixin, "load", autospec=True, side_effect=UnwrapperMixin.load) as normal:
        load_register(state, off, size)
        normal.assert_called_once()


def test_load_register_preserves_instance_overrides(state):
    off, size = state.arch.registers["eax"]
    sentinel = claripy.BVV(97, 32)
    with patch.object(state.registers, "load", return_value=sentinel) as normal:
        assert load_register(state, off, size) is sentinel
        normal.assert_called_once_with(off, size)
    with patch.object(state.registers, "_load_one_addr", return_value=sentinel):
        assert load_register(state, off, size) is sentinel
    with patch.object(state, "_inspect_getattr", wraps=state._inspect_getattr) as getter:
        assert load_register(state, off, size).concrete_value == 0x12345678
        assert getter.called


def test_load_register_preserves_custom_storage():
    custom = SimpleNamespace(registers=Mock())
    assert load_register(custom, 12, 4) is custom.registers.load.return_value
    custom.registers.load.assert_called_once_with(12, 4)
