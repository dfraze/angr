from __future__ import annotations

import pytest

from angr import claripy
from angr.claripy.annotation import SimplificationAvoidanceAnnotation, UninitializedAnnotation
from angr.engines.vex.claripy.irop import vexop_to_simop
from angr.errors import SimOperationError
from angr.state_plugins.sim_action_object import SimActionObject


@pytest.mark.parametrize("kind", ["Add", "Sub", "Mul", "Xor", "Or", "And"])
@pytest.mark.parametrize("width", [8, 16, 32, 64])
def test_scalar_binary_operands(kind, width):
    op = vexop_to_simop(f"Iop_{kind}{width}")
    value, other = claripy.BVV(-3, width), claripy.BVV(17, width)
    symbol = claripy.BVS("operand", width)
    for x, y in (
        (value, other),
        (symbol, other),
        (value, symbol),
        (symbol, symbol),
        (value.annotate(UninitializedAnnotation()), other),
        (value, other.annotate(SimplificationAvoidanceAnnotation())),
        (claripy.BVV(3, width // 2), symbol),
        (value, claripy.BVS("small", width // 2)),
    ):
        expected = op._op_mapped((x, y))
        assert op.calculate(x, y) is expected
        assert op.calculate(SimActionObject(x), SimActionObject(y)) is expected

    for args in ((value, claripy.BVV(1, width * 2)), (claripy.BVV(1, width * 2), value), (value,)):
        with pytest.raises(SimOperationError):
            op.calculate(*args)
