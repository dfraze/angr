from __future__ import annotations

import operator
from itertools import product
from unittest.mock import patch

from angr import claripy
from angr.claripy.annotation import SimplificationAvoidanceAnnotation, UninitializedAnnotation
from angr.engines.vex.claripy import ccall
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


def test_symbolic_parity_keeps_the_original_xor_order():
    x = claripy.BVS("left", 64)
    y = claripy.BVS("right", 64)
    for value in (x, x ^ y, x + 1, (x & 0x55) | (y << 8), claripy.Concat(x[7:0], y[7:0])):
        for high, low in ((0, 0), (3, 1), (7, 0), (15, 8), (31, 0), (63, 0)):
            part = value[high:low] if len(value) > high else value
            parity = claripy.BVV(1, 1)
            for i in range(len(part)):
                parity ^= part[i]
            assert ccall._flag_parity(part) is parity
            assert calc_paritybit(value, high, low) is parity


def test_packed_symbolic_flags_match_incremental_concat():
    value = claripy.BVS("flags", 32)
    for offsets in ((11, 7, 6, 4, 2, 0), (31, 30, 29, 28), (16,), ()):
        for width in (32, 64):
            for mask in range(1 << len(offsets)):
                flags = [
                    (off, value[off] if mask & (1 << i) else claripy.BVV(i & 1, 1)) for i, off in enumerate(offsets)
                ]
                reference = _concat_flags(width, iter(flags))
                assert ccall._pack_flags(width, flags) is reference
                assert _concat_flags(width, flags) is reference
                assert _concat_flags(width, tuple(flags)) is reference


def test_packed_flags_decline_wrappers_annotations_and_invalid_layouts():
    bit = claripy.BVV(1, 1)
    annotated = bit.annotate(SimplificationAvoidanceAnnotation())
    assert ccall._flag_parity(annotated) is None
    for flags in (
        [(1, annotated)],
        [(1, claripy.BVV(1, 2))],
        [(1, 1)],
        [(1, bit), (2, bit)],
        [(1, bit), (1, bit)],
        [(32, bit)],
        [(-1, bit)],
    ):
        assert ccall._pack_flags(32, flags) is None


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


def test_full_width_helpers_match_individual_flag_formulas():
    for platform, bits in (("X86", 32), ("AMD64", 64)):
        for width, suffix in ((8, "B"), (16, "W"), (32, "L"), (64, "Q")):
            if width > bits:
                continue
            sign = 1 << (width - 1)
            high = (1 << bits) - (1 << width)
            # Include bits above the operation width and a previous carry different from dep2.
            inputs = ((0, 0), (0, 1), (15, 1), (sign - 1, 1), (sign, sign), (2 * sign - 1, 1))
            for op, (left, right) in product(("ADD", "SUB", "LOGIC", "INC", "DEC", "SHL", "SHR"), inputs):
                name = f"G_CC_OP_{op}{suffix}"
                code = ccall.data[platform]["OpTypes"][name]
                operands = tuple(claripy.BVV(v | high, bits) for v in (left, right, right ^ 1))
                args = None, code, *operands, platform
                with (
                    patch.object(ccall, "_vex_flag_word", return_value=None),
                    patch.object(ccall, "_literal_flags", return_value=None),
                ):
                    expected = ccall.pc_calculate_rdata_all(*args)
                    flags = ccall.pc_calculate_rdata_all_WRK(*args)
                assert ccall._vex_flag_word(name, *operands) == expected.concrete_value
                assert ccall.pc_calculate_rdata_all(*args) is expected
                actual = ccall.pc_calculate_rdata_all_WRK(*args)
                assert all(a is b for a, b in zip(actual, flags, strict=True))


def test_full_width_helpers_decline_nonstandard_inputs():
    plain = claripy.BVV(3, 32)
    for other in (
        claripy.BVS("input", 32),
        plain.annotate(SimplificationAvoidanceAnnotation()),
        plain.annotate(UninitializedAnnotation()),
        claripy.BVV(1, 64),
        3,
    ):
        for index in range(3):
            args = [plain] * 3
            args[index] = other
            assert ccall._vex_flag_word("G_CC_OP_ADDL", *args) is None
    for name in ("G_CC_OP_ADDQ", "G_CC_OP_ADCL", "G_CC_OP_COPY", "G_CC_OP_", ""):
        assert ccall._vex_flag_word(name, plain, plain, plain) is None
    assert ccall._literal_flag_word("ADD", 16, plain, plain) is None
    assert ccall._literal_flag_word("ADD", 32, plain, claripy.BVV(1, 8)) is None
    assert ccall._literal_flag_word("INC", 32, plain, claripy.BVV(1, 8)) == 5
