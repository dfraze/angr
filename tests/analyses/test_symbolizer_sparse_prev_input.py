from __future__ import annotations

import unittest

import networkx

import angr
from angr import claripy
from angr.analyses.symbolizer.symbolizer import PropagatorState, PropagatorVEXState, Symbolizer
from angr.analyses.vm_deobfuscation.vm_deobfuscation import AndingSimSolver
from angr.storage.memory_mixins import DefaultListPagesMemory


class Node:
    # nodes are hashed by identity, so two nodes may share a block id
    def __init__(self, block_id):
        self.block_id = block_id


class TestSymbolizerSparsePrevInput(unittest.TestCase):
    """Previous inputs are kept only where a later visit compares against them."""

    def _state(self):
        plugins = angr.SimState._presets["default"]._default_plugins
        old = plugins["sym_memory"]
        plugins["sym_memory"] = DefaultListPagesMemory
        try:
            proj = angr.load_shellcode(b"\xc3", arch="AMD64")
            return proj.factory.blank_state(addr=0)
        finally:
            plugins["sym_memory"] = old

    def _sym(self):
        # start -> a -> head <-> body, head -> b, start -> b2
        # b2 shares the block id of b.
        start, a, head, body, b, b2 = (Node(i) for i in ("start", "a", "head", "body", "b", "b"))
        g = networkx.DiGraph([(start, a), (a, head), (head, body), (body, head), (head, b), (start, b2)])
        sym = Symbolizer.__new__(Symbolizer)
        sym._graph = g
        sym._prev_input_states = {}
        sym._input_taken = set()
        sym._once_only = set()
        sym._start_node = start
        sym._shared_block_ids = {"b"}
        return sym, start, a, head, body, b

    def test_keeps_only_readable_inputs(self):
        sym, start, a, head, body, b = self._sym()
        st = self._state()
        st.memory.store(0x1000, claripy.BVV(1, 32))
        for n in (start, a, head, body, b):
            sym._keep_input(n, [st])
        self.assertEqual(sym._input_taken, {"start", "a", "head", "body", "b"})
        # a and body have one predecessor, so nothing compares against them without a merged state
        self.assertEqual(set(sym._prev_input_states), {"start", "head", "b"})

        same = st.copy()
        top = st.copy()
        top.memory.store(0x1000, PropagatorState.top(32))
        self.assertFalse(sym._input_changed(head, same))
        self.assertTrue(sym._input_changed(head, top))
        # no pages are kept, so we re-run the node
        self.assertTrue(sym._input_changed(body, same))

    def test_once_only_takes_nothing(self):
        sym, start, a, head, body, b = self._sym()
        sym._once_only = {head}
        sym._keep_input(head, [self._state()])
        self.assertEqual(sym._input_taken, set())
        self.assertEqual(sym._prev_input_states, {})

    def test_loop_input_with_two_stack_heights_reaches_fixed_point(self):
        sym, _, _, head, _, _ = self._sym()
        head.is_simprocedure = False
        sym.graph.add_edge(head, head)
        first = self._state()
        first.register_plugin("partial_symbolic_constraint_solver", AndingSimSolver())
        first.globals["cur_block_id"] = head.block_id
        first.regs.sp = 0x4000
        first.regs.rax = 42
        second = first.copy()
        second.regs.sp = 0x4010
        second.regs.rax = PropagatorState.top(64)
        sym.project = first.project
        sym.project.loop_start_nodes = {head.block_id}

        def merge(*states):
            inputs = [PropagatorVEXState(first.arch, concrete_states=[s]) for s in states]
            merged, _ = inputs[0].merge(head, *inputs)
            return merged

        previous = merge(first, second)
        assert previous.merged_stack_pointers == (0x4000, 0x4010)
        sym._keep_input(head, previous.concrete_states, previous.merged_stack_pointers)
        same = merge(second.copy(), first.copy())
        # A stable loop stops before dispatching any engine. The order of the inputs may change.
        changed, _ = sym._run_on_node(head, same)
        assert not changed
        assert sym._input_changed(head, first)
        assert sym._merged_input_changed(head, (0x4000, 0x4020), [first, second])
        updated = first.copy()
        updated.regs.rax = PropagatorState.top(64)
        assert sym._merged_input_changed(head, (0x4000, 0x4010), [updated, second])
        # A new page in just the second partition must also trigger another visit.
        updated = second.copy()
        updated.memory.store(0x6000, claripy.BVV(23, 32))
        assert sym._merged_input_changed(head, (0x4000, 0x4010), [first, updated])
        sym._keep_input(head, [first, second])
        assert sym._merged_input_changed(head, (0x4000, 0x4010), [first, second])


if __name__ == "__main__":
    unittest.main()
