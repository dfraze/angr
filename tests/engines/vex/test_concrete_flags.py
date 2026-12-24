from __future__ import annotations

from itertools import product

from angr import claripy
from angr.claripy.annotation import SimplificationAvoidanceAnnotation, UninitializedAnnotation
from angr.engines.vex.claripy.ccall import _concat_flags, calc_paritybit


def test_concrete_parity():
    for n in range(256):
        expected = int(sum((n >> i) & 1 for i in range(8)) % 2 == 0)
        for p, bounds in (
            (claripy.BVV(n, 8), (7, 0)),
            (claripy.BVV(n << 4, 32), (11, 4)),
            (claripy.BVV(n, 32), (7, 0)),
        ):
            assert calc_paritybit(p, *bounds) is claripy.BVV(expected, 1)
    assert calc_paritybit(claripy.BVV(0b111, 3)).concrete_value == 0


def test_concrete_flag_positions():
    for offsets in ((11, 7, 6, 4, 2, 0), (31, 30, 29, 28)):
        for values in product(range(2), repeat=len(offsets)):
            pairs = list(zip(offsets, values, strict=True))
            expected = sum(v << i for i, v in pairs)
            flags = [(i, claripy.BVV(v, 1)) for i, v in pairs]
            for width in (32, 64):
                assert _concat_flags(width, flags) is claripy.BVV(expected, width)


def test_symbolic_and_annotated_flags_retain_the_original_expressions():
    symbolic = claripy.BVS("flags", 8)
    for value in (
        symbolic,
        claripy.BVV(3, 8).annotate(SimplificationAvoidanceAnnotation()),
        claripy.BVV(4, 8).annotate(UninitializedAnnotation()),
    ):
        parity = claripy.BVV(1, 1)
        part = value[7:0]
        for i in range(8):
            parity ^= part[i]
        assert calc_paritybit(value) is parity
        flags = [(11, claripy.BVV(0, 1)), (7, value[7]), (6, value[6]), (2, parity), (0, value[0])]
        # An iterator always uses the original incremental assembly.
        assert _concat_flags(32, flags) is _concat_flags(32, iter(flags))
