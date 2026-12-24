from __future__ import annotations

import gc
import operator
import unittest
import weakref
from array import array

from angr import claripy
from angr.claripy.annotation import SimplificationAvoidanceAnnotation, UninitializedAnnotation


class TestBVOperations(unittest.TestCase):
    def test_wrapper_cache_is_weak(self):
        word = claripy.BVV(0xBAD731, 32)
        symbol = claripy.BVS("wrapper", 32)
        for make in (lambda: symbol + word, lambda: symbol == word):
            expr = make()
            assert make() is expr
            expr_hash = expr.hash()
            old = weakref.ref(expr)
            del expr
            gc.collect()
            assert old() is None
            again = make()
            assert again.hash() == expr_hash and make() is again

    def test_unannotated_bvv(self):
        for value, width in ((0, 0), (0, 8), (255, 8), (2**64 - 1, 64), (42, 128), (2**127 + 3, 128)):
            with self.subTest(value=value, width=width):
                x = claripy.BVV(value, width)
                assert x._unannotated_bvv == value
                assert x._unannotated_bvv == x.args[0]

        literal = claripy.BVV(1234, 32)
        for annotation in (UninitializedAnnotation(), SimplificationAvoidanceAnnotation()):
            annotated = literal.annotate(annotation)
            assert annotated.op == "BVV" and annotated._unannotated_bvv is None
            assert literal._unannotated_bvv == 1234

        symbol = claripy.BVS("x", 32)
        assert symbol._unannotated_bvv is None
        assert (symbol + literal)._unannotated_bvv is None
        assert claripy.BoolV(True)._unannotated_bvv is None

    def test_bvv_byte_inputs(self):
        for size in (0, 1, 4, 7, 8, 9, 16, 17, 32, 129, 512):
            data = bytes(i % 256 for i in range(size))
            expected = int.from_bytes(data, "big")
            for seq in (data, memoryview(data), bytearray(data), list(data)):
                with self.subTest(size=size, kind=type(seq).__name__):
                    value = claripy.BVV(seq)
                    assert len(value) == size * 8
                    assert value.concrete_value == expected
                    # A size supplied with raw bytes is intentionally ignored.
                    assert len(claripy.BVV(seq, 13)) == size * 8
                    if size:
                        lhs = claripy.BVV(11, 8 * size)
                        assert (lhs ^ seq).concrete_value == 11 ^ expected
        for text in ("hello", "zero\x00byte", "λ雪🦊"):
            raw = text.encode()
            value = claripy.BVV(text)
            assert len(value) == 8 * len(raw)
            assert value.concrete_value == int.from_bytes(raw, "big")

    def test_byte_views_preserve_logical_order(self):
        raw = bytearray(range(256))
        view = memoryview(raw)
        for item in (view, view[1::3], view[::-1], view[-3:1:-7], view[:0], view.toreadonly()):
            with self.subTest(length=len(item), strides=item.strides):
                literal = claripy.BVV(item)
                expected = bytes(item)
                assert len(literal) == 8 * len(item)
                assert literal.concrete_value == int.from_bytes(expected, "big")
                if len(item):
                    left = claripy.BVV(255, 8 * len(item))
                    assert (left ^ item).concrete_value == int.from_bytes(expected, "big") ^ 255
        previous = claripy.BVV(view)
        raw[0] = 0xAB
        assert previous.concrete_value != claripy.BVV(view).concrete_value
        # Wider elements are converted as numbers, independent of host byte order.
        words = memoryview(array("H", [1, 2, 255]))
        value = claripy.BVV(words)
        assert len(value) == 24 and value.concrete_value == 0x0102FF
        assert (value ^ words).concrete_value == 0

    def test_literal_python_int_operands(self):
        for bits in (1, 7, 32, 63, 64, 65, 127, 129, 521):
            modulus = 1 << bits
            value = (modulus - 3) % modulus
            lhs = claripy.BVV(value, bits)
            for n in (0, 1, -1, -(1 << 4096) + 3, (1 << 257) - 1):
                for op in (operator.add, operator.sub, operator.mul, operator.or_, operator.xor, operator.and_):
                    with self.subTest(bits=bits, op=op.__name__, n=n):
                        assert op(lhs, n).concrete_value == op(value, n) % modulus
                        assert op(n, lhs).concrete_value == op(n, value) % modulus
                # Shift counts use the operand's width, including negative and oversized integers.
                word = claripy.BVV(n, bits)
                for op in (operator.lshift, operator.rshift):
                    assert op(lhs, n) is op(lhs, word)
                    assert op(n, lhs) is op(word, lhs)

    def test_python_integer_width_inference(self):
        # Two Python integers determine a width jointly before arithmetic.
        for a, b, expected in (
            (0, 0, 1),
            (15, 1, 4),
            (-15, 1, 8),
            (1 << 63, 3, 64),
            (-(1 << 63), 3, 128),
            (1 << 64, -(1 << 63) - 1, 128),
            (-1, 1 << 257, 512),
        ):
            result = claripy.Add(a, b)
            assert len(result) == expected
            assert result.concrete_value == (a + b) % (1 << expected)

    def test_python_integer_coercion_boundaries(self):
        class DerivedInt(int):
            pass

        limit = 1 << 63
        for bits in (7, 32, 64, 65, 129):
            symbol = claripy.BVS("operand", bits)
            for value in (-limit - 1, -limit, -1, 0, limit - 1, limit, 1 << 4096, DerivedInt(13), True):
                expected = claripy.BVV(int(value) % (1 << bits), bits)
                assert (symbol + value) is (symbol + expected)
                assert (symbol == value) is (symbol == expected)
                assert (value - symbol) is (expected - symbol)
                assert claripy.Add(symbol, value, 1) is claripy.Add(symbol, expected, claripy.BVV(1, bits))

    def test_python_int_subclass_conversion_order(self):
        events = []

        class Operand(int):
            def bit_length(self):
                events.append(int(self))
                return super().bit_length()

        # An int subclass may run conversion hooks. Extract the operand
        # before checking the other argument or inferring a result width.
        n = Operand(7)
        assert claripy.Add(n, claripy.BVV(1, 8)).concrete_value == 8
        expected = events.copy()
        events.clear()
        with self.assertRaises(claripy.ClaripyError):
            claripy.Add(n, object())
        assert events == expected
        events.clear()
        with self.assertRaises(claripy.ClaripyError):
            claripy.Concat(n)
        assert events == expected

    def test_literal_comparisons(self):
        for bits in (1, 8, 63, 64, 65, 129, 521):
            modulus = 1 << bits
            sign = modulus >> 1
            for x in (0, 1, sign - 1, sign, modulus - 1):
                lhs = claripy.BVV(x, bits)
                for n in (0, 1, sign, -1, modulus, -(1 << 2048) + 3):
                    y = n % modulus
                    sx = x if x < sign else x - modulus
                    sy = y if y < sign else y - modulus
                    for rhs in (n, claripy.BVV(y, bits)):
                        with self.subTest(bits=bits, x=x, y=y, rhs_type=type(rhs)):
                            assert (lhs == rhs) is claripy.BoolV(x == y)
                            assert (lhs != rhs) is claripy.BoolV(x != y)
                            assert (lhs < rhs) is lhs.ULT(rhs) is claripy.ULT(lhs, rhs) is claripy.BoolV(x < y)
                            assert (lhs <= rhs) is lhs.ULE(rhs) is claripy.ULE(lhs, rhs) is claripy.BoolV(x <= y)
                            assert (lhs > rhs) is lhs.UGT(rhs) is claripy.UGT(lhs, rhs) is claripy.BoolV(x > y)
                            assert (lhs >= rhs) is lhs.UGE(rhs) is claripy.UGE(lhs, rhs) is claripy.BoolV(x >= y)
                            assert lhs.SLT(rhs) is claripy.SLT(lhs, rhs) is claripy.BoolV(sx < sy)
                            assert lhs.SLE(rhs) is claripy.SLE(lhs, rhs) is claripy.BoolV(sx <= sy)
                            assert lhs.SGT(rhs) is claripy.SGT(lhs, rhs) is claripy.BoolV(sx > sy)
                            assert lhs.SGE(rhs) is claripy.SGE(lhs, rhs) is claripy.BoolV(sx >= sy)
                            assert claripy.Eq_(lhs, rhs) is claripy.BoolV(x == y)
                            assert claripy.Neq(lhs, rhs) is claripy.BoolV(x != y)

    def test_comparison_fallbacks(self):
        x = claripy.BVV(3, 8)
        y = claripy.BVV(4, 8)
        marked = x.annotate(SimplificationAvoidanceAnnotation())
        movable = UninitializedAnnotation()
        assert (marked < y).args[0] is marked
        assert claripy.SGE(y, marked).args[1] is marked
        assert movable in (x == y.annotate(movable)).annotations
        assert movable in claripy.ULT(x.annotate(movable), y).annotations
        with self.assertRaises(claripy.ClaripyError):
            _ = x < claripy.BVV(3, 16)
        with self.assertRaises(claripy.ClaripyTypeError):
            claripy.ULT(x, claripy.BVV(3, 16))

        # Build an unsimplified zero divisor. The operator and module function
        # use different error policies when simplifying a nested expression.
        divisor = claripy.BVS("divisor", 8)
        quotient = (x / divisor).replace(divisor, claripy.BVV(0, 8))
        assert (quotient < y).op == "ULT"
        with self.assertRaises(ZeroDivisionError):
            claripy.ULT(quotient, y)

    def test_literal_unsigned_division_and_remainder(self):
        for bits in (1, 7, 8, 32, 63, 64, 65, 129, 521):
            modulus = 1 << bits
            for x in (0, 1, modulus - 1):
                for y in (0, 1, 7, modulus, 2 * modulus - 1, -1):
                    with self.subTest(bits=bits, x=x, y=y):
                        lhs, rhs = claripy.BVV(x, bits), claripy.BVV(y, bits)
                        divisor = y % modulus
                        for a, b in ((lhs, rhs), (x, rhs), (lhs, y)):
                            if divisor == 0:
                                with self.assertRaises(ZeroDivisionError):
                                    _ = a / b
                                with self.assertRaises(ZeroDivisionError):
                                    _ = a // b
                                assert (a % b).concrete_value == x
                            else:
                                assert (a / b).concrete_value == x // divisor
                                assert (a // b).concrete_value == x // divisor
                                assert (a % b).concrete_value == x % divisor

    def test_bvv_word_boundaries(self):
        values = (
            -(1 << 4096) + 9,
            -(1 << 80),
            -(1 << 63) - 1,
            -(1 << 63),
            -1,
            0,
            1,
            (1 << 63) - 1,
            1 << 63,
            (1 << 64) - 1,
            (1 << 80) - 1,
            (1 << 4096) + 1,
        )
        for bits in (1, 8, 31, 32, 63, 64, 65, 128):
            for value in values:
                with self.subTest(bits=bits, value=value):
                    literal = claripy.BVV(value, bits)
                    assert len(literal) == bits
                    assert literal.concrete_value == value % (1 << bits)

    def test_literal_slices_and_extension_across_words(self):
        for width in (1, 7, 8, 32, 63, 64, 65, 129):
            for n in (1, (1 << (width - 1)) - 1, 1 << (width - 1), (1 << width) - 1):
                literal = claripy.BVV(n, width)
                for low, high in ((0, 0), (0, width - 1), (width // 3, width - 1)):
                    extracted = (n >> low) % (1 << (high - low + 1))
                    for v in (literal[high:low], literal.Extract(high, low), claripy.Extract(high, low, literal)):
                        assert len(v) == high - low + 1
                        assert v.concrete_value == extracted
                for extra in (0, 1, 32, 64, 65):
                    signed = n - (1 << width) if n >> (width - 1) else n
                    for v in (literal.zero_extend(extra), claripy.ZeroExt(extra, literal)):
                        assert len(v) == width + extra
                        assert v.concrete_value == n
                    for v in (literal.sign_extend(extra), claripy.SignExt(extra, literal)):
                        assert len(v) == width + extra
                        assert v.concrete_value == signed % (1 << (width + extra))

    def test_literal_operators_wrap_at_the_declared_width(self):
        for bits in (1, 7, 8, 16, 31, 32, 63, 64, 65, 127, 128, 193):
            mask = (1 << bits) - 1
            for a, b in ((0, 1), (mask, mask), (mask, 2), (mask // 3, mask // 5)):
                left = claripy.BVV(a, bits)
                right = claripy.BVV(b, bits)
                for fn in (operator.add, operator.sub, operator.mul, operator.and_, operator.or_, operator.xor):
                    with self.subTest(bits=bits, op=fn.__name__, a=a, b=b):
                        result = fn(left, right)
                        assert result.op == "BVV"
                        assert len(result) == bits
                        assert result.concrete_value == fn(a, b) & mask
                        assert fn(left, b).concrete_value == fn(a, b) & mask
                        assert fn(a, right).concrete_value == fn(a, b) & mask

    def test_literal_shifts_and_unary_ops(self):
        for bits in (1, 7, 8, 16, 32, 63, 64, 65, 127, 128, 193):
            mask = (1 << bits) - 1
            for number in (0, 1, mask // 3, 1 << (bits - 1), mask):
                word = claripy.BVV(number, bits)
                signed = number if number <= mask // 2 else number - (1 << bits)
                self.assertEqual(-number & mask, (-word).concrete_value)
                self.assertEqual(~number & mask, (~word).concrete_value)
                for count in (0, 1, bits - 1, bits, bits + 1, 63, 64, 65, mask):
                    shift = claripy.BVV(count, bits)
                    n = min(count & mask, bits)
                    left = claripy.BVV((number << n) & mask, bits)
                    logical = claripy.BVV(number >> n, bits)
                    arithmetic = claripy.BVV((signed >> n) & mask, bits)
                    for result in (word << shift, number << shift, word << count, claripy.ShL(word, shift)):
                        self.assertTrue(result.identical(left))
                    for result in (word >> shift, number >> shift, word >> count, claripy.AShR(word, shift)):
                        self.assertTrue(result.identical(arithmetic))
                    for result in (word.LShR(shift), claripy.LShR(word, shift), claripy.LShR(word, count)):
                        self.assertTrue(result.identical(logical))

    def test_shifts_keep_annotated_inputs(self):
        # A non-relocatable marker must remain on the original operand.
        marker = SimplificationAvoidanceAnnotation()
        left = claripy.BVV(0x9A, 8).annotate(marker)
        right = claripy.BVV(2, 8).annotate(marker)
        for result in (left << 2, left >> 2, claripy.LShR(left, 2), ~left, -left):
            self.assertIs(result.args[0], left)
        self.assertIs((claripy.BVV(8, 8) << right).args[1], right)

        # Relocatable markers move to the folded value.
        movable = UninitializedAnnotation()
        left = claripy.BVV(0x9A, 8).annotate(movable)
        for result in (left << 2, left >> 2, claripy.LShR(left, 2), ~left, -left):
            self.assertEqual(result.op, "BVV")
            self.assertIn(movable, result.annotations)

    def setUp(self):
        """Set up common test values and solvers."""
        # Create some common BVs for testing
        self.bv1 = claripy.BVV(10, 32)  # Value 10, 32 bits
        self.bv2 = claripy.BVV(5, 32)  # Value 5, 32 bits
        self.bv_neg = claripy.BVV(-5, 32)  # Negative value
        self.bv_max = claripy.BVV((1 << 32) - 1, 32)  # Maximum 32-bit value
        self.bv_zero = claripy.BVV(0, 32)  # Zero value
        self.bv_one = claripy.BVV(1, 32)  # Value 1

        # Add symbolic variables for testing
        self.sym_x = claripy.BVS("x", 8)  # Symbolic 8-bit value (changed from 32 for rotation)
        self.sym_y = claripy.BVS("y", 8)  # Another symbolic 8-bit value

        # Add more edge cases
        self.bv_int_max = claripy.BVV(0x7FFFFFFF, 32)  # Maximum signed 32-bit integer
        self.bv_int_min = claripy.BVV(-0x80000000, 32)  # Minimum signed 32-bit integer
        self.bv_pow2 = claripy.BVV(1 << 16, 32)  # Power of 2 for division tests

        self.z3 = claripy.SolverZ3()
        self.concrete = claripy.SolverConcrete()

    def test_integer_literals_at_machine_word_boundary(self):
        for width in (1, 8, 63, 64, 65, 129):
            for value in (0, -1, 1 << 63, (1 << 64) - 1, 1 << 64, (1 << 126) + 47):
                with self.subTest(width=width, value=value):
                    literal = claripy.BVV(value, width)
                    self.assertEqual(len(literal), width)
                    self.assertEqual(literal.concrete_value, value % (1 << width))

    def _check_equal(self, expr, expected):
        """
        Helper to check equality of BV expressions.

        Args:
            expr: The expression to evaluate
            expected: The expected result
        """
        z3_result = self.z3.eval(expr, 1)[0]
        self.assertEqual(z3_result, expected, "Z3 result does not match expected value")

        if expr.symbolic:
            with self.assertRaises(claripy.ClaripyOperationError):
                self.concrete.eval(expr, 1)[0]
        else:
            concrete_result = self.concrete.eval(expr, 1)[0]
            self.assertEqual(concrete_result, expected, "Concrete result does not match expected value")

    def _check_symbolic_evaluation(self, expr, solver_fn):
        """
        Helper to check properties of symbolic expressions.

        Args:
            expr: The symbolic expression to evaluate
            solver_fn: Function that takes the solver and returns True if property holds
        """
        self.assertTrue(expr.symbolic)  # Verify expression is symbolic
        self.assertTrue(solver_fn(self.z3))  # Verify property holds

    def test_add(self):
        """Test addition operation"""
        result = self.bv1 + self.bv2
        self._check_equal(result, 15)

        # Test overflow
        result = self.bv_max + self.bv_one
        self._check_equal(result, 0)

    def test_sub(self):
        """Test subtraction operation"""
        result = self.bv1 - self.bv2
        self._check_equal(result, 5)

        # Test underflow
        result = self.bv_zero - self.bv_one
        self._check_equal(result, (1 << 32) - 1)

    def test_mul(self):
        """Test multiplication operation"""
        result = self.bv1 * self.bv2
        self._check_equal(result, 50)

        # Test overflow
        big = claripy.BVV(1 << 31, 32)
        result = big * claripy.BVV(2, 32)
        self._check_equal(result, 0)

    def test_div(self):
        """Test division operations with various edge cases."""
        # Regular division
        result = self.bv1 // self.bv2
        self._check_equal(result, 2)

        # Division by power of 2
        result = self.bv_pow2 // self.bv_pow2
        self._check_equal(result, 1)

        # Division of max value
        result = self.bv_max // self.bv2
        self._check_equal(result, self.bv_max.concrete_value // 5)

        # Division with negative values
        result = self.bv_neg // self.bv2
        self._check_equal(result, ((-5) & ((1 << 32) - 1)) // 5)

        # Test division by zero raises exception
        with self.assertRaises(ZeroDivisionError):
            _ = (self.bv1 // self.bv_zero).concrete_value

        # Test symbolic division
        sym_div = self.sym_x // claripy.BVV(2, 8)
        self._check_symbolic_evaluation(sym_div, lambda solver: solver.satisfiable())

    def test_sdiv(self):
        """Test signed division"""
        result = self.bv1.SDiv(self.bv_neg)
        self._check_equal(result, 4294967294)

    def test_mod(self):
        """Test modulo operation"""
        result = self.bv1 % self.bv2
        self._check_equal(result, 0)

        # Test modulo with larger dividend
        result = claripy.BVV(7, 32) % claripy.BVV(3, 32)
        self._check_equal(result, 1)

    def test_smod(self):
        """Test signed modulo"""
        result = self.bv1.SMod(self.bv_neg)
        self._check_equal(result, 0)

    def test_symbolic_div_and_mod_eval(self):
        """Evaluate a symbolic quotient and remainder through z3.

        z3 rewrites bvudiv, bvsdiv, bvurem and bvsrem into its internal total
        forms bvudiv_i, bvsdiv_i, bvurem_i and bvsrem_i, so an expression read
        back out of the solver carries the _i spelling.
        """
        x = claripy.BVS("dividend", 32)
        divisor = claripy.BVV(7, 32)

        def value(expr):
            # A fresh solver each time: the first successful eval fills the
            # model cache, which then answers the rest without converting.
            solver = claripy.SolverZ3()
            solver.add(x == 100)
            return solver.eval(expr, 1)[0]

        self.assertEqual(value(x // divisor), 14)
        self.assertEqual(value(x % divisor), 2)
        self.assertEqual(value(x.SDiv(divisor)), 14)
        self.assertEqual(value(x.SMod(divisor)), 2)

    def test_and(self):
        """Test bitwise AND"""
        result = self.bv1 & self.bv2
        self._check_equal(result, 0)

        # Test with all bits set
        result = self.bv_max & self.bv1
        self._check_equal(result, 10)

    def test_or(self):
        """Test bitwise OR"""
        result = self.bv1 | self.bv2
        self._check_equal(result, 15)

        # Test with zero
        result = self.bv1 | self.bv_zero
        self._check_equal(result, 10)

    def test_xor(self):
        """Test bitwise XOR"""
        result = self.bv1 ^ self.bv2
        self._check_equal(result, 15)

        # Test with self (should be zero)
        result = self.bv1 ^ self.bv1
        self._check_equal(result, 0)

    def test_neg(self):
        """Test negation"""
        result = -self.bv1
        self._check_equal(result, (-10) & ((1 << 32) - 1))

    def test_comparisons(self):
        """Test all comparison operations with various edge cases."""
        # Unsigned comparisons
        # Less than
        result = self.bv2 < self.bv1
        self.assertTrue(result.is_true())
        result = self.bv1 < self.bv_neg  # Negative numbers are large in unsigned
        self.assertTrue(result.is_true())

        # Less than or equal
        result = self.bv2 <= self.bv2
        self.assertTrue(result.is_true())
        result = self.bv1 <= self.bv2
        self.assertFalse(result.is_true())

        # Greater than
        result = self.bv1 > self.bv2
        self.assertTrue(result.is_true())
        result = self.bv_neg > self.bv1  # Negative numbers are large in unsigned
        self.assertTrue(result.is_true())

        # Greater than or equal
        result = self.bv2 >= self.bv2
        self.assertTrue(result.is_true())
        result = self.bv2 >= self.bv1
        self.assertFalse(result.is_true())

        # Signed comparisons
        # Less than
        result = self.bv_neg.SLT(self.bv1)
        self.assertTrue(result.is_true())
        result = self.bv1.SLT(self.bv2)
        self.assertFalse(result.is_true())

        # Less than or equal
        result = self.bv_neg.SLE(self.bv1)
        self.assertTrue(result.is_true())
        result = self.bv2.SLE(self.bv2)
        self.assertTrue(result.is_true())

        # Greater than
        result = self.bv1.SGT(self.bv_neg)
        self.assertTrue(result.is_true())
        result = self.bv2.SGT(self.bv1)
        self.assertFalse(result.is_true())

        # Greater than or equal
        result = self.bv2.SGE(self.bv2)
        self.assertTrue(result.is_true())
        result = self.bv_neg.SGE(self.bv1)
        self.assertFalse(result.is_true())

        # Test with symbolic values
        sym_lt = self.sym_x.ULT(claripy.BVV(5, 8))
        self._check_symbolic_evaluation(sym_lt, lambda solver: solver.satisfiable())

        sym_slt = self.sym_x.SLT(claripy.BVV(5, 8))
        self._check_symbolic_evaluation(sym_slt, lambda solver: solver.satisfiable())

    def test_extract(self):
        """Test bit extraction with various ranges and edge cases."""
        # Create a value with known bit patterns
        val = claripy.BVV(0xDEADBEEF, 32)

        # Extract full width
        result = val[31:0]
        self._check_equal(result, 0xDEADBEEF)

        # Extract each byte
        result = val[31:24]
        self._check_equal(result, 0xDE)
        result = val[23:16]
        self._check_equal(result, 0xAD)
        result = val[15:8]
        self._check_equal(result, 0xBE)
        result = val[7:0]
        self._check_equal(result, 0xEF)

        # Extract across byte boundaries
        result = val[27:20]
        self._check_equal(result, 0xEA)  # Fixed: Correct value for bits 27:20

        # Extract single bits
        result = val[31]
        self._check_equal(result, 1)
        result = val[0]
        self._check_equal(result, 1)

        # Test with symbolic value
        sym_extract = self.sym_x[7:4]  # Extract middle bits
        self._check_symbolic_evaluation(sym_extract, lambda solver: solver.satisfiable())

        # Test invalid indices should raise
        with self.assertRaises(claripy.InvalidExtractBounds):
            _ = val[32:0].concrete_value  # Can't extract beyond size

        # Test negative indices (should work like Python slicing)
        result = val[-1:-1]  # Last bit
        self._check_equal(result, 1)  # 0xDEADBEEF ends in 1

    def test_concat(self):
        """Test concatenation with various combinations."""
        # Basic concatenation
        result = self.bv1.concat(self.bv2)
        self.assertEqual(result.length, 64)
        self._check_equal(result, (self.bv1.concrete_value << 32) | self.bv2.concrete_value)

        # Concatenate multiple values
        small1 = claripy.BVV(0xDE, 8)
        small2 = claripy.BVV(0xAD, 8)
        small3 = claripy.BVV(0xBE, 8)
        small4 = claripy.BVV(0xEF, 8)
        result = small1.concat(small2, small3, small4)
        self.assertEqual(result.length, 32)
        self._check_equal(result, 0xDEADBEEF)

        # Concatenate with zero
        result = self.bv1.concat(self.bv_zero)
        self.assertEqual(result.length, 64)
        self._check_equal(result, self.bv1.concrete_value << 32)

        # Concatenate with symbolic value
        sym_concat = small1.concat(self.sym_x)
        self.assertEqual(sym_concat.length, 16)
        self._check_symbolic_evaluation(sym_concat, lambda solver: solver.satisfiable())

    def test_extend_and_chop(self):
        """Test extension and chopping operations with various cases."""
        # Zero extension
        small = claripy.BVV(0xFF, 8)
        result = small.zero_extend(24)
        self.assertEqual(result.length, 32)
        self._check_equal(result, 0xFF)

        # Zero extend symbolic
        sym_extend = self.sym_x.zero_extend(8)
        self.assertEqual(sym_extend.length, 16)
        self._check_symbolic_evaluation(sym_extend, lambda solver: solver.satisfiable())

        # Sign extension
        # Extend positive number
        small_pos = claripy.BVV(0x7F, 8)
        result = small_pos.sign_extend(24)
        self.assertEqual(result.length, 32)
        self._check_equal(result, 0x7F)

        # Extend negative number
        small_neg = claripy.BVV(0x80, 8)  # -128 in 8 bits
        result = small_neg.sign_extend(24)
        self.assertEqual(result.length, 32)
        self._check_equal(result, 0xFFFFFF80)

        # Sign extend symbolic
        sym_sign_extend = self.sym_x.sign_extend(8)
        self.assertEqual(sym_sign_extend.length, 16)
        self._check_symbolic_evaluation(sym_sign_extend, lambda solver: solver.satisfiable())

        # Chop operation
        val = claripy.BVV(0xDEADBEEF, 32)
        # Chop into bytes
        pieces = val.chop(bits=8)
        self.assertEqual(len(pieces), 4)
        self._check_equal(pieces[0], 0xDE)
        self._check_equal(pieces[1], 0xAD)
        self._check_equal(pieces[2], 0xBE)
        self._check_equal(pieces[3], 0xEF)

        # Chop into 16-bit pieces
        pieces = val.chop(bits=16)
        self.assertEqual(len(pieces), 2)
        self._check_equal(pieces[0], 0xDEAD)
        self._check_equal(pieces[1], 0xBEEF)

        # Test invalid chop should raise
        with self.assertRaises(ValueError):
            val.chop(bits=3)  # Not a multiple of length

    def test_rotate(self):
        """Test rotation operations with various shifts."""
        # Create a value with a single bit set
        val = claripy.BVV(1, 8)

        # Rotate left by different amounts
        result = claripy.RotateLeft(val, claripy.BVV(1, 8))
        self._check_equal(result, 2)

        result = claripy.RotateLeft(val, claripy.BVV(4, 8))
        self._check_equal(result, 16)

        result = claripy.RotateLeft(val, claripy.BVV(8, 8))  # Full rotation
        self._check_equal(result, 1)

        # Rotate right by different amounts
        result = claripy.RotateRight(val, claripy.BVV(1, 8))
        self._check_equal(result, 128)

        result = claripy.RotateRight(val, claripy.BVV(4, 8))
        self._check_equal(result, 16)

        result = claripy.RotateRight(val, claripy.BVV(8, 8))  # Full rotation
        self._check_equal(result, 1)

        # Test with symbolic rotation
        sym_rotate = claripy.RotateLeft(val, self.sym_x)
        self._check_symbolic_evaluation(sym_rotate, lambda solver: solver.satisfiable())

    def test_reverse(self):
        """Test bit reversal with various patterns."""
        # Test alternating bits
        val = claripy.BVV(0b10101010, 8)
        result = val.reversed
        self._check_equal(result, 0b10101010)  # Bit pattern is preserved

        # Test single bit
        val = claripy.BVV(0b10000000, 8)
        result = val.reversed
        self._check_equal(result, 0b10000000)  # Bit pattern is preserved

        # Test all bits
        val = claripy.BVV(0b11111111, 8)
        result = val.reversed
        self._check_equal(result, 0b11111111)  # All 1s remain all 1s

        # Test 32-bit value
        val = claripy.BVV(0x12345678, 32)
        result = val.reversed
        self._check_equal(result, 0x78563412)  # Bytes are reversed

    def test_lshr(self):
        """Test logical shift right operation."""
        # Basic shift
        result = self.bv1.LShR(2)
        self._check_equal(result, 2)

        # Shift by width
        result = self.bv1.LShR(32)
        self._check_equal(result, 0)

        # Shift negative value
        result = self.bv_neg.LShR(1)
        self._check_equal(result, (self.bv_neg.concrete_value & ((1 << 32) - 1)) >> 1)

        # Test with symbolic shift amount
        sym_shift = claripy.BVV(8, 8).LShR(self.sym_x)
        self._check_symbolic_evaluation(sym_shift, lambda solver: solver.satisfiable())

    def test_chained_ops(self):
        """Test chaining multiple operations."""
        # Test (a + b) * c
        result = (self.bv1 + self.bv2) * self.bv2
        self._check_equal(result, 75)

        # Test complex expression
        result = (self.bv1 + self.bv2) * self.bv2 // self.bv2
        self._check_equal(result, 15)

        # Test with symbolic values
        sym_chain = (self.sym_x + claripy.BVV(1, 8)) * claripy.BVV(2, 8)
        self._check_symbolic_evaluation(sym_chain, lambda solver: solver.satisfiable())

    def test_mixed_symbolic_concrete(self):
        """Test operations mixing symbolic and concrete values."""
        # Addition
        result = self.sym_x + claripy.BVV(1, 8)
        self._check_symbolic_evaluation(result, lambda solver: solver.satisfiable())

        # Multiplication
        result = self.sym_x * claripy.BVV(2, 8)
        self._check_symbolic_evaluation(result, lambda solver: solver.satisfiable())

        # Complex expression
        result = (self.sym_x + claripy.BVV(1, 8)) * (self.sym_y + claripy.BVV(2, 8))
        self._check_symbolic_evaluation(result, lambda solver: solver.satisfiable())

    def test_pos(self):
        """Test positive operation."""
        # Test positive operation
        result = +self.bv1
        self._check_equal(result, 10)
        result = +self.bv_neg
        self._check_equal(result, ((-5) & ((1 << 32) - 1)))

        # Test with symbolic values
        sym_pos = +self.sym_x
        self._check_symbolic_evaluation(sym_pos, lambda solver: solver.satisfiable())


class TestZeroExtComparison(unittest.TestCase):
    """Comparing two ZeroExt values of equal width is legal whatever their inner
    widths are; the simplifier may compare the inner values only when those
    widths agree."""

    def setUp(self):
        self.x = claripy.BVS("x", 8)
        self.y = claripy.BVS("y", 32)
        self.a = claripy.ZeroExt(56, self.x)
        self.b = claripy.ZeroExt(32, self.y)
        self.cmps = [
            ("__eq__", lambda p, q: p == q),
            ("__ne__", lambda p, q: p != q),
            ("ULT", claripy.ULT),
            ("ULE", claripy.ULE),
            ("UGT", claripy.UGT),
            ("UGE", claripy.UGE),
        ]

    def test_unequal_inner_widths_are_not_rewritten(self):
        self.assertEqual(self.a.size(), self.b.size())
        for name, op in self.cmps:
            with self.subTest(op=name):
                self.assertEqual(tuple(op(self.a, self.b).args), (self.a, self.b))

    def test_equal_inner_widths_compare_the_inner_values(self):
        p, q = claripy.BVS("p", 8), claripy.BVS("q", 8)
        for name, op in self.cmps:
            with self.subTest(op=name):
                expr = op(claripy.ZeroExt(56, p), claripy.ZeroExt(56, q))
                self.assertEqual(tuple(expr.args), (p, q))

    def test_concat_written_zero_extension_is_the_same_case(self):
        # Concat(BVV(0, n), v) is normalised to ZeroExt, so it is the same case.
        a = claripy.Concat(claripy.BVV(0, 56), self.x)
        b = claripy.Concat(claripy.BVV(0, 32), self.y)
        self.assertEqual((a.op, b.op), ("ZeroExt", "ZeroExt"))
        for name, op in self.cmps:
            with self.subTest(op=name):
                self.assertEqual(tuple(op(a, b).args), (a, b))

    def test_unequal_inner_widths_solve_correctly(self):
        solver = claripy.SolverZ3()
        solver.add(self.a == self.b)
        self.assertTrue(solver.satisfiable())
        # the equality holds exactly when y's high bits are zero and its low byte is x
        self.assertTrue(solver.satisfiable(extra_constraints=(self.x == 0x41, self.y == 0x41)))
        self.assertFalse(solver.satisfiable(extra_constraints=(self.y == 0x141,)))
        self.assertFalse(solver.satisfiable(extra_constraints=(self.x == 0x41, self.y == 0x42)))
