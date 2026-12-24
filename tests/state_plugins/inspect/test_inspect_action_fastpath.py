#!/usr/bin/env python3
# pylint:disable=missing-class-docstring,no-self-use
from __future__ import annotations

__package__ = __package__ or "tests.state_plugins.inspect"  # pylint:disable=redefined-builtin

from unittest import TestCase, main

import angr
from angr import claripy
from angr.state_plugins.inspect import BP_AFTER, BP_BEFORE, InspectAttrs, SimInspector
from angr.state_plugins.sim_action_object import SimActionObject, _raw_ast, ast_stripping_decorator


class TestInspectActionFastPath(TestCase):
    def _state(self):
        proj = angr.load_shellcode(b"\xc3", "amd64")
        s = proj.factory.blank_state()
        _ = s.inspect  # Install the plugin before the first event.
        return s

    def test_no_breakpoint_publishes_attrs(self):
        s = self._state()
        s.inspect.action_attrs_set = True
        s._inspect("expr", BP_BEFORE, expr=1, expr_result=2)
        assert s.inspect.attrs.expr == 1 and s.inspect.attrs.expr_result == 2
        assert s._inspect_getattr("expr_result", None) == 2
        assert s.inspect.action_attrs_set is False
        with self.assertRaises(ValueError):
            s._inspect("expr", BP_BEFORE, not_an_attr=1)

    def test_empty_events_and_inspector_subclasses(self):
        state = self._state()
        old = state.inspect.attrs
        old.statement = 3
        state.inspect.action_attrs_set = True
        state._inspect("instruction", BP_AFTER)
        assert state.inspect.attrs is old and old.statement == 3
        assert not state.inspect.action_attrs_set
        with self.assertRaises(KeyError):
            state._inspect("missing_event", BP_BEFORE)

        calls = []

        class Recorder(SimInspector):
            def action(self, event_type, when, **kwargs):
                calls.append((event_type, when, kwargs))
                return super().action(event_type, when, **kwargs)

        state.register_plugin("inspect", Recorder())
        state._inspect("instruction", BP_BEFORE)
        state._inspect("statement", BP_AFTER, statement=5)
        assert calls == [("instruction", BP_BEFORE, {}), ("statement", BP_AFTER, {"statement": 5})]
        assert state.inspect.attrs.statement == 5

    def test_breakpoint_still_fires_and_can_override(self):
        s = self._state()
        hits = []

        def bp(state):
            hits.append(state.inspect.attrs.expr_result)
            state.inspect.attrs.expr_result = 7

        s.inspect.b("expr", when=BP_AFTER, action=bp)
        s._inspect("expr", BP_AFTER, expr_result=3)
        assert hits == [3]
        assert s._inspect_getattr("expr_result", None) == 7
        assert s.inspect.action_attrs_set is False
        s._inspect("statement", BP_BEFORE, statement=4)
        assert hits == [3] and s.inspect.attrs.statement == 4

    def test_copy_preserves_values_and_isolates_events(self):
        s = self._state()
        hits = []
        bp = s.inspect.b("expr", when=BP_AFTER, action=lambda state: hits.append(state.inspect.attrs.expr))
        marker = object()
        s._inspect("expr", BP_BEFORE, expr=marker)
        s.inspect.action_attrs_set = True
        child = s.copy()
        assert child.inspect.attrs.expr is marker
        assert not child.inspect.action_attrs_set
        child._inspect("expr", BP_AFTER, expr=1)
        child.inspect.remove_breakpoint("expr", bp=bp)
        child._inspect("expr", BP_AFTER, expr=2)
        assert hits == [1]
        assert s.inspect.attrs.expr is marker
        s._inspect("expr", BP_AFTER, expr=3)
        assert hits == [1, 3]
        assert child.inspect.attrs.expr == 2

    def test_downsize_replaces_the_whole_record_and_preserves_the_parent(self):
        inspector = SimInspector()
        defaults = vars(InspectAttrs())
        assert vars(inspector.attrs) == defaults
        assert all(value is None for value in defaults.values())
        marker = object()
        inspector.attrs.mem_read_expr = marker
        child = inspector.copy({})
        previous = child.attrs
        child.downsize()
        assert previous.mem_read_expr is marker
        assert child.attrs is not previous
        assert vars(child.attrs) == defaults
        assert inspector.attrs.mem_read_expr is marker
        child.attrs.mem_read_expr = marker
        inspector.downsize()
        assert vars(inspector.attrs) == defaults
        assert child.attrs.mem_read_expr is marker

    def test_custom_event_record_copy(self):
        marker = object()

        class CustomAttrs(InspectAttrs):
            def __copy__(self):
                return CustomAttrs(expr=marker)

        inspector = SimInspector()
        inspector.attrs = CustomAttrs()
        child = inspector.copy({})
        assert isinstance(child.attrs, CustomAttrs)
        assert child.attrs.expr is marker
        assert inspector.attrs.expr is None

    def test_raw_ast_leaves_and_containers(self):
        x = claripy.BVS("x", 8)
        sao = SimActionObject(x)
        for v in (1, True, None, "s", b"b", 1.5, x, claripy.true(), claripy.FPV(1.0, claripy.FSORT_DOUBLE)):
            assert _raw_ast(v) is v
        assert _raw_ast(sao) is x
        assert _raw_ast((sao, 1)) == (x, 1) and type(_raw_ast([sao])) is list
        assert _raw_ast({"a": sao})["a"] is x

    def test_strip_action_arguments(self):
        @ast_stripping_decorator
        def capture(*args, **kwargs):
            return args, kwargs

        x = claripy.BVS("x", 8)
        wrapped = SimActionObject(x)
        constraints = [wrapped, {"x": (wrapped, 1)}]
        args, kwargs = capture(wrapped, constraints, extra=constraints, exact=True)
        assert args[0] is x and args[1][0] is x
        assert kwargs["extra"][1]["x"][0] is x and kwargs["exact"] is True
        assert constraints[0] is wrapped and constraints[1]["x"][0] is wrapped
        assert capture(wrapped)[0][0] is x
        assert capture() == ((), {})

        seen = []

        def produce(value):
            seen.append(value)
            return wrapped

        stream = map(produce, [0, 1])
        args, _ = capture(stream)
        assert not seen
        assert next(args[0]) is x and seen == [0]

    def test_simplify_strips_only_the_expression(self):
        state = self._state()
        solver = state.solver
        x = claripy.BVS("x", 32)
        literal = claripy.BVV(9, 32)
        for value in (0, True, 1.5, "text", [x], literal, SimActionObject(literal), claripy.true()):
            assert solver.simplify(value) is value

        for expr in (x, x + literal, x ^ literal):
            expected = claripy.simplify(expr)
            for arg in (expr, SimActionObject(expr, reg_deps=frozenset({8}))):
                result = solver.simplify(arg)
                assert not isinstance(result, SimActionObject)
                assert result.hash() == expected.hash()
                assert result.annotations == expected.annotations

    def test_copy_and_merge_unseen_events(self):
        state = self._state()
        with self.assertRaises(KeyError):
            state._inspect("unknown_event", BP_BEFORE)
        a, b = state.copy(), state.copy()
        hits = []
        a.inspect.b("expr", action=lambda _: hits.append("a"))
        b.inspect.b("expr", action=lambda _: hits.append("b"))
        b.inspect.b("reg_read", action=lambda _: hits.append("read"))
        state.inspect.merge([a.inspect, b.inspect, a.inspect], None)
        state._inspect("expr", BP_BEFORE)
        state._inspect("reg_read", BP_BEFORE)
        assert hits == ["a", "b", "read"]
        assert not a.inspect._breakpoints["reg_read"]


if __name__ == "__main__":
    main()
