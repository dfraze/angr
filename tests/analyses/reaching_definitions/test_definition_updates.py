"""Regression tests for the reaching definitions hot paths."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import archinfo

from angr import claripy
from angr.analyses.reaching_definitions.rd_state import ReachingDefinitionsState
from angr.code_location import CodeLocation
from angr.knowledge_plugins.key_definitions.atoms import MemoryLocation, Register, Tmp
from angr.knowledge_plugins.key_definitions.live_definitions import LiveDefinitions
from angr.knowledge_plugins.key_definitions.rd_model import ReachingDefinitionsModel
from angr.storage.memory_mixins.paged_memory.pages.multi_values import MultiValues


def _state(*, liveness=False, track_tmps=True, model=None):
    arch = archinfo.ArchAMD64()
    defs = LiveDefinitions(arch, track_tmps=track_tmps)
    analysis = SimpleNamespace(
        model=ReachingDefinitionsModel(track_liveness=liveness) if model is None else model, _dep_graph=None
    )
    return ReachingDefinitionsState(
        CodeLocation(0x4000, 0), arch, None, analysis, live_definitions=defs, track_tmps=track_tmps
    )


class TestDefinitionUpdates(TestCase):
    def test_disabled_liveness_keeps_values_and_history_without_an_old_value_lookup(self):
        for location in (Register(16, 4), MemoryLocation(0x200, 4), Tmp(2, 4)):
            with self.subTest(atom=location):
                state = _state()
                with patch.object(LiveDefinitions, "get_definitions", side_effect=AssertionError):
                    _, first = state.kill_and_add_definition(location, MultiValues(claripy.BVV(1, 32)))
                    state.move_codelocs(CodeLocation(0x4000, 1))
                    _, second = state.kill_and_add_definition(location, MultiValues(claripy.BVV(2, 32)))
                self.assertEqual(len(state.all_definitions), 2)
                self.assertEqual(state.all_definitions, first | second)
                self.assertEqual(state.get_definitions(location), second)

    def test_enabled_liveness_observes_the_overwrite(self):
        state = _state(liveness=True)
        reg = Register(16, 4)
        _, first = state.kill_and_add_definition(reg, MultiValues(claripy.BVV(1, 32)))
        live = state.analysis.model.liveness
        self.assertEqual(live.curr_live_defs, first)
        state.move_codelocs(CodeLocation(0x4000, 1))
        _, second = state.kill_and_add_definition(reg, MultiValues(claripy.BVV(2, 32)))
        self.assertEqual(live.curr_live_defs, second)
        self.assertEqual(state.get_definitions(reg), second)
        self.assertEqual(state.all_definitions, first | second)

    def test_model_extensions_still_receive_callbacks(self):
        class Model(ReachingDefinitionsModel):
            def kill_def(self, d):
                observed.append(d)

        for cls in (Model, ReachingDefinitionsModel):
            with self.subTest(model=cls):
                observed = []
                model = cls(track_liveness=False)
                if cls is ReachingDefinitionsModel:
                    model.kill_def = observed.append
                state = _state(model=model)
                atom = Tmp(3, 4)
                _, first = state.kill_and_add_definition(atom, MultiValues(claripy.BVV(1, 32)))
                state.move_codelocs(CodeLocation(0x4000, 1))
                state.kill_and_add_definition(atom, MultiValues(claripy.BVV(2, 32)))
                self.assertEqual(observed, list(first))

    def test_class_level_observer_sees_the_added_definition(self):
        state = _state()
        with patch.object(ReachingDefinitionsModel, "add_def", autospec=True) as add:
            _, added = state.kill_and_add_definition(Tmp(1, 4), MultiValues(claripy.BVV(1, 32)))
        add.assert_called_once_with(state.analysis.model, next(iter(added)))

    def test_untracked_temporary_retains_underlying_uses(self):
        state = _state(track_tmps=False)
        value = MultiValues(claripy.BVV(1, 32))
        reg = Register(16, 4)
        _, first = state.kill_and_add_definition(reg, value)
        state.move_codelocs(CodeLocation(0x4000, 1))
        state.add_register_use(reg.reg_offset, reg.size)
        tmp = Tmp(0, 4)
        self.assertEqual(state.kill_and_add_definition(tmp, value), (None, set()))
        self.assertEqual(state.get_definitions(tmp), first)
        self.assertEqual(state.all_definitions, first)

    def test_empty_temporary_is_rejected(self):
        state = _state()
        for data in (MultiValues(), MultiValues({0: set(), 4: set()})):
            with self.assertRaisesRegex(AssertionError, "MV may not be empty"):
                state.kill_and_add_definition(Tmp(1, 4), data)
        with self.assertRaises(TypeError):
            state.kill_and_add_definition(Tmp(1, 4), None)

    def test_temporary_multiple_offsets_and_returned_set(self):
        state = _state()
        atom = Tmp(1, 4)
        data = MultiValues({1: {claripy.BVV(1, 8)}, 3: {claripy.BVV(2, 8)}})
        actual, defs = state.kill_and_add_definition(atom, data, dummy=True)
        self.assertIs(actual, data)
        self.assertTrue(next(iter(defs)).dummy)
        defs.clear()
        self.assertEqual(len(state.get_definitions(atom)), 1)

    def test_annotated_register_and_multiple_values(self):
        state = _state()
        reg = Register(16, 4)
        data = MultiValues(claripy.BVV(0x1234, 32))
        mv, first = state.kill_and_add_definition(reg, data)
        self.assertEqual(mv.one_value().concrete_value, 0x1234)
        self.assertEqual(set(state.live_definitions.extract_defs_from_mv(mv)), first)
        state.move_codelocs(CodeLocation(0x4000, 1))
        written, second = state.kill_and_add_definition(reg, mv)
        self.assertEqual(set(state.live_definitions.extract_defs_from_mv(written)), second)
        self.assertTrue(first.isdisjoint(second))
        value = MultiValues({0: {claripy.BVV(1, 32), claripy.BVV(2, 32)}})
        state.move_codelocs(CodeLocation(0x4000, 2))
        multiple, third = state.kill_and_add_definition(reg, value)
        self.assertEqual({v.concrete_value for v in multiple[0]}, {1, 2})
        self.assertEqual(set(state.live_definitions.extract_defs_from_mv(multiple)), third)

    def test_zero_width_vector_still_dropped(self):
        state = _state()
        mv, defs = state.kill_and_add_definition(Tmp(2, 0), MultiValues(claripy.BVV(b"")), tags=set())
        self.assertEqual(mv.count(), 0)
        self.assertFalse(defs)
