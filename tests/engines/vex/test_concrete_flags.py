from __future__ import annotations

import operator
from itertools import product
from unittest.mock import patch

from angr import claripy
from angr.claripy.annotation import SimplificationAvoidanceAnnotation, UninitializedAnnotation
from angr.engines.vex.claripy.ccall import (
    _concat_flags,
    calc_paritybit,
    pc_actions_ADD,
    pc_actions_DEC,
    pc_actions_INC,
    pc_actions_LOGIC,
    pc_actions_SHL,
    pc_actions_SHR,
    pc_actions_SUB,
)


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


def test_literal_arithmetic_flags():
    def signed(n, width):
        return n - (1 << width) if n >> (width - 1) else n

    for platform in ("X86", "AMD64"):
        for width in (8, 16, 32, 64):
            sign = 1 << (width - 1)
            limit = 1 << width
            values = (0, 1, 7, 15, 16, 0x55, sign - 1, sign, sign + 1, limit - 1)
            for left, right in product(values, repeat=2):
                x, y = claripy.BVV(left, width), claripy.BVV(right, width)
                for operation, combine in (
                    (pc_actions_ADD, operator.add),
                    (pc_actions_SUB, operator.sub),
                    (pc_actions_LOGIC, None),
                ):
                    if combine is None:
                        value = left
                        carry = auxiliary = overflow = False
                    else:
                        raw = combine(left, right)
                        value = raw % limit
                        carry = not 0 <= raw < limit
                        auxiliary = not 0 <= combine(left % 16, right % 16) < 16
                        overflow = not -sign <= combine(signed(left, width), signed(right, width)) < sign
                    even = sum((value >> i) & 1 for i in range(8)) % 2 == 0
                    expected = (carry, even, auxiliary, value == 0, value >= sign, overflow)
                    flags = operation(None, width, x, y, 0, platform)
                    for bit, want in zip(flags, expected, strict=True):
                        assert bit is claripy.BVV(int(want), 1)


def test_arithmetic_flags_preserve_symbolic_and_annotated_inputs():
    value = claripy.BVV(10, 8)
    for other in (
        claripy.BVS("operand", 8),
        value.annotate(SimplificationAvoidanceAnnotation()),
        value.annotate(UninitializedAnnotation()),
    ):
        for operation in (pc_actions_ADD, pc_actions_SUB, pc_actions_LOGIC):
            for left, right in ((other, value), (value, other)):
                flags = operation(None, 8, left, right, 0, "X86")
                with patch("angr.engines.vex.claripy.ccall._literal_flags", return_value=None):
                    reference = operation(None, 8, left, right, 0, "X86")
                assert all(a is b for a, b in zip(flags, reference, strict=True))


def test_increment_decrement_and_shift_flags():
    for width in (8, 16, 32, 64):
        sign = 1 << (width - 1)
        values = [claripy.BVV(n, width) for n in (0, 1, 15, 16, sign - 1, sign, sign + 1, 2 * sign - 1)]
        values += [claripy.BVS("source", width), values[1].annotate(UninitializedAnnotation())]
        for method in (pc_actions_INC, pc_actions_DEC, pc_actions_SHL, pc_actions_SHR):
            for left, right in product(values, repeat=2):
                args = None, width, left, right, right, "AMD64"
                flags = method(*args)
                with patch("angr.engines.vex.claripy.ccall._literal_flags", return_value=None):
                    reference = method(*args)
                assert all(a is b for a, b in zip(flags, reference, strict=True))
