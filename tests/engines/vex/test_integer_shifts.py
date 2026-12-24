from __future__ import annotations

import pytest

from angr import claripy
from angr.claripy.annotation import SimplificationAvoidanceAnnotation, UninitializedAnnotation
from angr.engines.vex.claripy.irop import vexop_to_simop
from angr.errors import SimOperationError


@pytest.mark.parametrize("width", [8, 16, 32, 64])
def test_scalar_shift_boundaries(width):
    left, logical, arithmetic = (vexop_to_simop(f"Iop_{op}{width}") for op in ("Shl", "Shr", "Sar"))
    sign = 1 << (width - 1)
    for n in (0, 1, 3, sign - 1, sign, sign + 1, sign * 2 - 1):
        value = claripy.BVV(n, width)
        for count in (0, 1, 7, width - 1, width, width + 1, 255):
            amount = claripy.BVV(count, 8)
            assert left.calculate(value, amount) is claripy.BVV(n << count, width)
            assert logical.calculate(value, amount) is claripy.BVV(n >> count, width)
            signed = n - 2 * sign if n >= sign else n
            assert arithmetic.calculate(value, amount) is claripy.BVV(signed >> count, width)


@pytest.mark.parametrize("kind", ["Shl", "Shr", "Sar"])
def test_scalar_shift_fallback(kind):
    op = vexop_to_simop(f"Iop_{kind}32")
    value, count = claripy.BVV(0x80000001, 32), claripy.BVV(3, 8)
    for x, n in (
        (value, claripy.BVS("count", 8)),
        (claripy.BVS("source", 32), count),
        (value.annotate(UninitializedAnnotation()), count),
        (value, count.annotate(SimplificationAvoidanceAnnotation())),
        (value, claripy.BVV(2, 16)),
        (claripy.BVV(0x81, 8), count),
    ):
        assert op.calculate(x, n) is op._op_mapped((x, n))
    with pytest.raises(SimOperationError):
        op.calculate(value, claripy.BVV(2, 64))
