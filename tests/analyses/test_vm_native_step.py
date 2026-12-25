"""Differential tests for block stepping on private VM states."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import pyvex
from pyvex.expr import Binop, Const, RdTmp, Unop
from pyvex.stmt import WrTmp

from angr import claripy
from angr.analyses.vm_fastpath import _executor
from angr.claripy.annotation import SimplificationAvoidanceAnnotation, UninitializedAnnotation
from angr.engines.vex.claripy.irop import vexop_to_simop
from angr.engines.vex.data_sensitive import DataSensitiveRdTmp, DataSensitiveU32
from angr.engines.vex.light.resilience import raiseme
from angr.errors import SimMissingTempError


def _engine(*temps):
    state = SimpleNamespace(scratch=SimpleNamespace(temps=list(temps)), registers=None)
    return SimpleNamespace(state=state)


def _compare(op, *values):
    engine = _engine(*values, None)
    args = [DataSensitiveRdTmp(i, 123) for i in range(len(values))]
    expr = (Unop if len(args) == 1 else Binop)(op, args)
    expected = vexop_to_simop(op).calculate(*values)
    # No Python fallback methods on this engine. All operations must run natively.
    _executor().run(engine, [WrTmp(len(values), expr)], None, None)
    assert engine.state.scratch.temps[-1] is expected


@pytest.mark.parametrize("width", [8, 16, 32, 64])
@pytest.mark.parametrize("kind", ["Add", "Sub", "Mul", "Xor", "Or", "And", "Shl", "Shr", "Sar"])
def test_binary(width, kind):
    rhs = 8 if kind in ("Shl", "Shr", "Sar") else width
    x, y = claripy.BVV(-3, width), claripy.BVV(3, rhs)
    for a, b in (
        (x, y),
        (x, claripy.BVV(255, rhs)),
        (x, claripy.BVS("other", rhs)),
        (claripy.BVS("operand", width), y),
        (x.annotate(UninitializedAnnotation()), y),
        (x, y.annotate(SimplificationAvoidanceAnnotation())),
    ):
        _compare(f"Iop_{kind}{width}", a, b)


@pytest.mark.parametrize(
    ("kind", "width"),
    [("Not1", 1), ("Not32", 32), ("1Uto32", 1), ("8Uto32", 8), ("16Sto64", 16), ("32to8", 32), ("64to32", 64)],
)
def test_conversion(kind, width):
    x = claripy.BVV(-1, width)
    for a in (x, x.annotate(SimplificationAvoidanceAnnotation()), claripy.BVS("operand", width)):
        _compare(f"Iop_{kind}", a)


def test_callbacks_and_block_mutation():
    engine = _engine(None, None)
    scratch = engine.state.scratch
    a = Const(DataSensitiveU32(3, 102))
    b = Const(pyvex.const.U32(4))
    read = RdTmp(0)
    expr = Binop("Iop_Add32", [read, b])
    statements = [WrTmp(0, a), WrTmp(1, expr)]
    seen = []

    def observe(node, value):
        seen.append((engine.stmt_idx, scratch.stmt_idx, node))
        return value + 1 if node is read else value

    def probe(idx):
        assert idx == 1 and engine.stmt_idx == 0
        assert scratch.temps[0] is claripy.BVV(3, 32)
        assert scratch.temps[1] is None

    _executor().run(engine, statements, observe, probe)
    assert seen == [(0, 0, a), (1, 1, read), (1, 1, b), (1, 1, expr)]
    assert scratch.temps[1] is claripy.BVV(8, 32)
    statements[0] = WrTmp(0, Const(pyvex.const.U32(2)))
    _executor().run(engine, statements, None, None)
    assert scratch.temps[1] is claripy.BVV(6, 32)


def test_fallback_consumes_operands_once():
    engine = _engine(None, None)
    read = RdTmp(0)
    small = claripy.BVV(3, 8)
    engine._handle_vex_expr = Mock(return_value=small)
    engine._perform_vex_expr_Op = Mock(return_value=claripy.BVV(7, 32))
    expr = Binop("Iop_Add32", [read, Const(pyvex.const.U32(4))])
    _executor().run(engine, [WrTmp(1, expr)], None, None)
    engine._handle_vex_expr.assert_called_once_with(read)
    engine._perform_vex_expr_Op.assert_called_once_with("Iop_Add32", [small, claripy.BVV(4, 32)])
    assert engine.state.scratch.temps[1] is engine._perform_vex_expr_Op.return_value


def test_statement_resilience():
    engine = _engine(None, None)
    engine._handle_vex_expr = Mock(side_effect=SimMissingTempError("missing"))
    engine._check_errored_stmt = Mock(return_value=raiseme)
    bad = WrTmp(0, RdTmp(5))
    statements = [bad, WrTmp(1, Const(pyvex.const.U8(8)))]
    with pytest.raises(SimMissingTempError):
        _executor().run(engine, statements, None, None)
    engine._check_errored_stmt.assert_called_once_with(bad)
    assert engine.stmt_idx == 0
    engine._check_errored_stmt.return_value = None
    _executor().run(engine, statements, None, None)
    assert engine.stmt_idx == 1
    assert engine.state.scratch.temps[1] is claripy.BVV(8, 8)
