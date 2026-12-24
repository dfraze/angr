from __future__ import annotations

import random
import unittest
from types import SimpleNamespace

import angr
from angr import claripy
from angr.analyses.symbolizer.symbolizer import PropagatorState, Symbolizer, _InputPages
from angr.storage import SimMemoryObject
from angr.storage.memory_mixins import DefaultListPagesMemory
from angr.storage.memory_mixins.paged_memory.pages.list_page import ListPage


class TestSymbolizerInputPages(unittest.TestCase):
    """The symbolizer only keeps the pages of the previous input of a node. Comparing against the pages must give the
    same answer as comparing against the whole state."""

    def _state(self):
        # the VM deobfuscation scripts run on list pages
        plugins = angr.SimState._presets["default"]._default_plugins
        old = plugins["sym_memory"]
        plugins["sym_memory"] = DefaultListPagesMemory
        try:
            proj = angr.load_shellcode(b"\xc3", arch="AMD64")
            return proj.factory.blank_state(addr=0)
        finally:
            plugins["sym_memory"] = old

    def test_same_verdicts_as_the_whole_state(self):
        sym = Symbolizer.__new__(Symbolizer)
        base = self._state()
        base.memory.store(0x1000, claripy.BVV(1, 32))
        base.regs.rbx = 5

        def compare_both(prev, new):
            whole = sym.compare_concrete_states(new, prev)
            pages = sym.compare_concrete_states(new, _InputPages(prev))
            self.assertEqual(whole, pages)
            return pages

        same = base.copy()
        self.assertFalse(compare_both(base, same))

        # a different non-TOP value counts as unchanged, a TOP value does not
        other_value = base.copy()
        other_value.memory.store(0x1000, claripy.BVV(2, 32))
        self.assertFalse(compare_both(base, other_value))
        top = base.copy()
        top.memory.store(0x1000, PropagatorState.top(32))
        self.assertTrue(compare_both(base, top))
        top_reg = base.copy()
        top_reg.regs.rbx = PropagatorState.top(64)
        self.assertTrue(compare_both(base, top_reg))

        # a page the previous input did not have
        new_page = base.copy()
        new_page.memory.store(0x80000, claripy.BVV(3, 32))
        self.assertTrue(compare_both(base, new_page))

    def test_snapshot_survives_in_place_writes(self):
        state = self._state()
        state.memory.store(0x1000, claripy.BVV(1, 32))
        state.regs.rax = 1
        snapshot = _InputPages(state)
        state.memory.store(0x1000, PropagatorState.top(32))
        state.regs.rax = PropagatorState.top(64)
        assert snapshot.plugins["memory"]._pages[1] is not state.memory._pages[1]
        assert snapshot.plugins["registers"]._pages[0] is not state.registers._pages[0]
        assert Symbolizer.__new__(Symbolizer).compare_concrete_states(state, snapshot)

    def test_convergence_matches_full_changes(self):
        sym = Symbolizer.__new__(Symbolizer)
        state = self._state()
        state.memory.store(0x4000, claripy.BVV(0, 64))
        snapshot = _InputPages(state)
        state.memory.store(0x4000, PropagatorState.top(64))
        state.memory.store(0x4002, claripy.BVV(0xAAAA, 16))
        state.memory.store(0x4010, claripy.BVV(123, 8))
        expected = {0, 1, 4, 5, 6, 7, 16}
        for left, right in ((state, snapshot), (snapshot, state)):
            a, b = left.plugins["memory"], right.plugins["memory"]
            assert sym.changed_pages(a, b) == {4: expected}
            assert sym.compare_concrete_states(left, right)

        # A custom predicate may give different answers for each byte of a word.
        sym._mo_cmp = lambda a, b, addr, size: addr % 2 == 0
        assert sym.changed_pages(state.memory, snapshot.plugins["memory"]) == {4: {1, 3, 5, 7, 16}}

    def test_against_independent_occupancy_and_top_map(self):
        rng = random.Random(3721)
        sym = Symbolizer.__new__(Symbolizer)
        state = self._state()
        # Include a dense page as well as two sparse pages.
        state.memory.store(0x4000, b"A" * 2304)
        data = dict.fromkeys(range(0x4000, 0x4900), False)
        before = _InputPages(state)
        previous = data.copy()
        for i in range(40):
            for _ in range(4):
                address = rng.randrange(0x3FF0, 0x4020) if i % 2 else rng.randrange(0x5FF0, 0x6020)
                size = rng.choice((1, 2, 4, 8))
                top = rng.choice((True, False))
                value = PropagatorState.top(size * 8) if top else claripy.BVV(i + 1, size * 8)
                state.memory.store(address, value)
                for offset in range(address, address + size):
                    data[offset] = top
            expected = {}
            for address in data.keys() | previous.keys():
                if data.get(address) is not previous.get(address):
                    page, offset = divmod(address, 4096)
                    if page not in before.plugins["memory"]._pages:
                        expected[page] = None
                    else:
                        expected.setdefault(page, set()).add(offset)
            for left, right in ((state, before), (before, state)):
                a, b = left.plugins["memory"], right.plugins["memory"]
                assert sym.changed_pages(a, b) == expected
                assert sym.compare_concrete_states(left, right) == bool(expected)
            previous = data.copy()
            before = _InputPages(state)

    def test_compares_implicit_values_and_explicit_overwrites(self):
        sym = Symbolizer.__new__(Symbolizer)
        memory = SimpleNamespace(page_size=16)
        default = SimMemoryObject(claripy.BVV(0, 128), 0, "Iend_BE")
        original = ListPage(memory=memory, sinkhole=default)
        altered = original.copy({})
        altered.content[3] = SimMemoryObject(PropagatorState.top(8), 3, "Iend_BE")
        altered.stored_offset.add(3)
        before = SimpleNamespace(plugins={"memory": SimpleNamespace(_pages={0: original}, page_size=16)})
        after = SimpleNamespace(plugins={"memory": SimpleNamespace(_pages={0: altered}, page_size=16)})
        assert sym.compare_concrete_states(after, before)
        assert sym.changed_bytes(original, altered, page_addr=0) == {3}
        assert all(original.content[i] is not None for i in range(16))
        assert all(altered.content[i] is not None for i in range(16))

    def test_same_keys_with_unmapped_pages(self):
        sym = Symbolizer.__new__(Symbolizer)
        state = self._state()
        state.memory.store(0x4000, claripy.BVV(1, 8))
        full = SimpleNamespace(plugins={"memory": state.memory})
        unmapped = SimpleNamespace(plugins={"memory": SimpleNamespace(_pages={4: None}, page_size=4096)})
        assert sym.compare_concrete_states(unmapped, full)
        assert sym.compare_concrete_states(full, unmapped)
        assert not sym.compare_concrete_states(unmapped, unmapped)


if __name__ == "__main__":
    unittest.main()
