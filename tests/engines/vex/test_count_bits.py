from __future__ import annotations

import pytest

from angr import claripy
from angr.claripy.annotation import SimplificationAvoidanceAnnotation, UninitializedAnnotation
from angr.engines.vex.claripy.irop import vexop_to_simop
from angr.state_plugins.sim_action_object import SimActionObject


def _counts(value, width):
    bits = f"{value:0{width}b}"
    return width - len(bits.lstrip("0")), width - len(bits.rstrip("0")), bits.count("1")


@pytest.mark.parametrize("width", [32, 64])
def test_scalar_bit_counts(width):
    operations = [vexop_to_simop(f"Iop_{kind}{width}") for kind in ("ClzNat", "CtzNat", "PopCount")]
    for value in [0, (1 << width) - 1, 0x80800100, *(1 << i for i in range(width))]:
        arg = claripy.BVV(value, width)
        for op, count in zip(operations, _counts(value, width), strict=True):
            assert op.calculate(arg) is claripy.BVV(count, width)


def test_all_8_bit_lanes():
    operations = [vexop_to_simop(f"Iop_{kind}8x16") for kind in ("Clz", "Ctz", "PopCount")]
    for start in range(0, 256, 16):
        lanes = bytes(range(start, start + 16))
        arg = claripy.BVV(int.from_bytes(lanes, "big"), 128)
        counts = zip(*(_counts(value, 8) for value in lanes), strict=True)
        for op, result in zip(operations, counts, strict=True):
            assert op.calculate(arg) is claripy.BVV(int.from_bytes(bytes(result), "big"), 128)


@pytest.mark.parametrize("width", [32, 64])
def test_symbolic_and_annotated_counts_preserve_expressions(width):
    sym = claripy.BVS("count", width)
    for arg in (
        sym,
        (sym << 3) | 2,
        sym.annotate(UninitializedAnnotation()),
        claripy.BVV(0, width).annotate(SimplificationAvoidanceAnnotation()),
        claripy.BVV(0x500, width).annotate(UninitializedAnnotation()),
    ):
        leading = trailing = claripy.BVV(width, width)
        total = claripy.BVV(0, width)
        for i in range(width):
            j = width - i - 1
            count = claripy.BVV(j, width)
            leading = claripy.If(arg[i] == 1, count, leading)
            trailing = claripy.If(arg[j] == 1, count, trailing)
            total += arg[i].zero_extend(width - 1)
        for kind, expected in (("ClzNat", leading), ("CtzNat", trailing), ("PopCount", total)):
            op = vexop_to_simop(f"Iop_{kind}{width}")
            assert op.calculate(arg) is expected
            assert op.calculate(SimActionObject(arg)) is expected
