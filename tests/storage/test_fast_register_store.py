#!/usr/bin/env python3
# pylint:disable=missing-class-docstring,no-self-use
from __future__ import annotations

import random
import re
import unittest
from unittest.mock import patch

import angr
from angr import claripy
from angr.state_plugins.inspect import BP_AFTER, BP_BEFORE
from angr.storage.memory_mixins import DefaultListPagesMemory, DefaultMemory, FastMemory, TopListPagesMemory
from angr.storage.memory_mixins.fast_register_store import NO_FAST_LOAD, fast_register_load, fast_register_store


def _state(memory_type=DefaultListPagesMemory):
    proj = angr.load_shellcode(b"\x90" * 16, arch="amd64")
    plugins = {"registers": memory_type(memory_id="reg", endness=proj.arch.register_endness)}
    return angr.SimState(project=proj, plugins=plugins)


def _norm(v):
    # fresh symbols for unset registers carry a global counter
    return re.sub(r"_\d+_(\d+)\b", r"_N_\1", str(v))


def _attrs(state, prefix):
    return {k: str(v) for k, v in vars(state.inspect.attrs).items() if k.startswith(prefix)}


class TestFastRegisterStore(unittest.TestCase):
    def test_split_reads_try_the_single_value_once(self):
        for memory_type in (DefaultListPagesMemory, DefaultMemory):
            with self.subTest(memory=memory_type):
                state = _state(memory_type)
                assert fast_register_store(state, 32, claripy.BVS("word", 32), inspect=False)
                assert fast_register_store(state, 34, claripy.BVV(0x1122, 16), inspect=False)
                expected = state.registers.load(32, 4, inspect=False)
                page = state.registers._pages[0]
                with patch.object(page, "load_single", wraps=page.load_single) as single:
                    result = fast_register_load(state, 32, 4, inspect=False, events=False)
                    assert single.call_count == 1
                assert result.identical(expected)

    def test_partial_register_overwrites_and_page_boundaries(self):
        for memory_type in (DefaultListPagesMemory, DefaultMemory):
            for endness in ("Iend_LE", "Iend_BE"):
                with self.subTest(memory=memory_type, endness=endness):
                    state = _state(memory_type)
                    state.registers.endness = endness
                    offset = state.registers.page_size
                    value = claripy.BVS("whole", 64)
                    middle = claripy.BVV(0x5678, 16)
                    assert fast_register_store(state, offset - 8, value, inspect=False)
                    assert fast_register_store(state, offset, value, inspect=False)
                    child = state.copy()
                    assert fast_register_store(child, offset - 5, middle, inspect=False)
                    assert fast_register_store(child, offset - 1, middle, inspect=False)
                    for start, size in ((-8, 8), (-5, 2), (-2, 4), (0, 8)):
                        expected = child.registers.load(offset + start, size, inspect=False)
                        assert fast_register_load(child, offset + start, size, inspect=False) is expected
                    assert fast_register_load(state, offset - 8, 8, inspect=False) is value
                    assert fast_register_load(state, offset, 8, inspect=False) is value

    def test_custom_register_address_translation(self):
        for memory_type in (DefaultListPagesMemory, DefaultMemory):
            state = _state(memory_type)
            first, second = claripy.BVV(1, 32), claripy.BVV(2, 32)
            state.registers.store(32, first)
            with patch.object(state.registers, "_divide_addr", wraps=state.registers._divide_addr) as divide:
                assert fast_register_load(state, 32, 4, inspect=False) is first
                assert fast_register_store(state, 32, second, inspect=False)
                assert [call.args for call in divide.call_args_list] == [(32,), (32,)]
            assert fast_register_load(state, 32, 4, inspect=False) is second

    def test_same_as_store_stack(self):
        for memory_type in (DefaultListPagesMemory, DefaultMemory):
            with self.subTest(memory_type=memory_type):
                self._compare_register_stacks(memory_type)

    def _compare_register_stacks(self, memory_type):
        rng = random.Random(1)
        x = claripy.BVS("x", 64)
        slow, fast = _state(memory_type), _state(memory_type)
        for i in range(300):
            off = rng.choice((16, 24, 32, 40, 184, 192))
            size = rng.choice((1, 2, 4, 8))
            data = (x + i)[size * 8 - 1 : 0] if i % 3 else claripy.BVV(i, size * 8)
            offset = claripy.BVV(off, 32) if i % 2 else off
            slow.registers.store(offset, data, action=None, inspect=True)
            assert fast_register_store(fast, offset, data, True)
            assert _attrs(slow, "reg_write") == _attrs(fast, "reg_write")
            r_slow = slow.registers.load(offset, size, action=None, inspect=True)
            r_fast = fast_register_load(fast, offset, size, True)
            assert r_fast is not NO_FAST_LOAD
            assert r_slow is r_fast or str(r_slow) == str(r_fast)
            assert _attrs(slow, "reg_read") == _attrs(fast, "reg_read")
        for off in (16, 24, 32, 40, 184, 192):
            assert _norm(slow.registers.load(off, 8, inspect=False)) == _norm(
                fast.registers.load(off, 8, inspect=False)
            )

    def test_pointer_names_instrumented_fallback(self):
        state = _state(DefaultMemory)
        state.options.add(angr.options.AUTO_REFS)
        result = claripy.BVS("read_value", 64)
        with patch.object(state.registers, "load", return_value=result) as load:
            for name in ("ip", "sp", "rax"):
                for prefix, inspect in (("", True), ("_", False)):
                    assert getattr(state.regs, prefix + name) is result
                    load.assert_called_with(name, inspect=inspect, disable_actions=not inspect, events=inspect)

    def test_pointer_views_preserve_inspection(self):
        for memory_type in (DefaultListPagesMemory, DefaultMemory, FastMemory, TopListPagesMemory):
            with self.subTest(memory_type=memory_type):
                state = _state(memory_type)
                state.ip = 0x401000
                state.regs.sp = 0x7FFF0000
                assert state.ip.concrete_value == 0x401000
                assert state.regs.sp.concrete_value == 0x7FFF0000
                before = _attrs(state, "reg_read")
                hits = []

                def rewrite(st, seen=hits):
                    seen.append(st.inspect.attrs.reg_read_offset)
                    st.inspect.attrs.reg_read_expr = claripy.BVV(42, 64)

                state.inspect.b("reg_read", when=BP_AFTER, action=rewrite)
                assert state._ip.concrete_value == 0x401000
                assert state.regs._sp.concrete_value == 0x7FFF0000
                assert not hits
                assert _attrs(state, "reg_read") == before
                assert state.ip.concrete_value == 42
                assert state.regs.sp.concrete_value == 42
                assert hits == [state.arch.ip_offset, state.arch.sp_offset]

    def test_private_ip_read_preserves_instrumented_loads(self):
        state = _state(FastMemory)
        with patch.object(state.registers, "load", return_value=None) as load:
            assert state._ip is None
            load.assert_called_once_with("ip", inspect=False, disable_actions=True, events=False)

        for option in (angr.options.AST_DEPS, angr.options.AUTO_REFS):
            with self.subTest(option=option):
                state = _state(TopListPagesMemory)
                state.options.add(option)
                result = claripy.BVS("ip", 64)
                with patch.object(state.registers, "load", return_value=result) as load:
                    assert state._ip is result
                    load.assert_called_once_with("ip", inspect=False, disable_actions=True, events=False)

    def test_private_ip_read_sees_overlapping_writes(self):
        state = _state(TopListPagesMemory)
        original = claripy.BVS("ip", 64)
        state._ip = original
        clone = state.copy()
        clone.registers.store(clone.arch.ip_offset + 1, claripy.BVV(7, 8))
        expected = clone.registers.load("ip", inspect=False, disable_actions=True, events=False)
        with patch.object(clone.registers, "_get_page", wraps=clone.registers._get_page) as get_page:
            assert clone._ip is expected and expected is not original
        get_page.assert_called_once()
        assert state._ip is original

    def test_page_hits_detach_on_the_first_write_after_a_fork(self):
        for memory_type in (DefaultListPagesMemory, DefaultMemory):
            with self.subTest(memory_type=memory_type):
                parent = _state(memory_type)
                first, second = claripy.BVV(0xAA, 32), claripy.BVS("word", 32)
                assert fast_register_store(parent, 16, first, inspect=False)
                child = parent.copy()
                shared = parent.registers._pages[0]
                assert fast_register_load(child, 16, 4, inspect=False) is first
                assert child.registers._pages[0] is shared
                assert fast_register_store(child, 16, second, inspect=False)
                assert child.registers._pages[0] is not shared
                assert fast_register_load(parent, 16, 4, inspect=False) is first
                assert fast_register_load(child, 16, 4, inspect=False) is second
                assert child.registers.changed_bytes(parent.registers) == set(range(16, 20))

    def test_register_page_lookups_still_reach_custom_handlers(self):
        class ObservedMemory(DefaultListPagesMemory):
            def _get_page(self, pageno, writing, **kwargs):
                events.append((writing, kwargs.get("inspect")))
                return super()._get_page(pageno, writing, **kwargs)

        events = []
        state = _state(ObservedMemory)
        value = claripy.BVV(0xAA, 32)
        state.registers.store(16, value)
        events.clear()
        assert fast_register_load(state, 16, 4, inspect=False) is value
        assert fast_register_store(state, 16, value, inspect=False)
        assert events == [(False, False), (True, False)]

        state = _state(DefaultMemory)
        state.registers.store(16, value)
        with patch.object(state.registers, "_get_page", wraps=state.registers._get_page) as get_page:
            assert fast_register_load(state, 16, 4, inspect=False) is value
            assert fast_register_store(state, 16, value, inspect=False)
            assert [call.args for call in get_page.call_args_list] == [(0, False), (0, True)]

    def test_custom_page_lookups_on_both_sides_of_boundary(self):
        state = _state(DefaultListPagesMemory)
        offset = state.registers.page_size - 2
        word = claripy.BVS("word", 32)
        assert fast_register_store(state, offset, word, inspect=False)
        with patch.object(state.registers, "_get_page", wraps=state.registers._get_page) as get_page:
            assert fast_register_store(state, offset, word, inspect=False)
            assert fast_register_load(state, offset, 4, inspect=False).identical(word)
            assert [call.args for call in get_page.call_args_list] == [(0, True), (1, True), (0, False), (1, False)]

    def test_tracking_falls_back(self):
        state = _state(DefaultMemory)
        state.options.add(angr.options.AUTO_REFS)
        assert fast_register_load(state, 16, 8) is NO_FAST_LOAD
        assert not fast_register_store(state, 16, claripy.BVV(1, 64))

    def test_pointer_writes_preserve_size_and_hooks(self):
        for memory_type in (DefaultListPagesMemory, DefaultMemory):
            with self.subTest(memory_type=memory_type):
                state = _state(memory_type)
                state.inspect.b("mem_write", action=lambda _: None)
                state.ip = claripy.BVV(0x401000, 64)
                assert state.inspect.attrs.reg_write_length == 8
                assert state.inspect.attrs.reg_write_offset == state.arch.ip_offset
                state.regs.sp = claripy.BVV(0x1234, 16)
                assert state.regs.sp.size() == 64
                assert state.regs.sp.concrete_value == 0x1234

                def rewrite(st):
                    st.inspect.attrs.reg_write_expr = claripy.BVV(42, 64)

                state.inspect.b("reg_write", when=BP_BEFORE, action=rewrite)
                state.ip = claripy.BVV(1, 64)
                assert state.ip.concrete_value == 42
                state._ip = claripy.BVV(2, 64)
                assert state.ip.concrete_value == 2

    def test_falls_back(self):
        state = _state()
        hits = []
        state.inspect.b("reg_write", when=BP_BEFORE, action=lambda s: hits.append(1))
        assert not fast_register_store(state, 16, claripy.BVV(1, 64), True)
        state.inspect.b("reg_read", when=BP_AFTER, action=lambda s: hits.append(2))
        assert fast_register_load(state, 16, 8, True) is NO_FAST_LOAD
        # symbolic offsets and non-default memories take the normal path
        assert not fast_register_store(_state(), claripy.BVS("o", 32), claripy.BVV(1, 64), True)
        proj = angr.load_shellcode(b"\x90" * 16, arch="amd64")
        fast_memory = proj.factory.blank_state(mode="fastpath")
        assert not fast_register_store(fast_memory, 16, claripy.BVV(1, 64), True)
        assert fast_register_load(fast_memory, 16, 8) is NO_FAST_LOAD


if __name__ == "__main__":
    unittest.main()
