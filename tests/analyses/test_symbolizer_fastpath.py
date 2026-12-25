from __future__ import annotations

import unittest
from unittest import mock

import pyvex

import angr
from angr import claripy
from angr import sim_options as o
from angr.analyses.symbolizer.symbolizer import PropagatorEmulatedEngine
from angr.analyses.vm_deobfuscation.vm_deobfuscation import AndingSimSolver
from angr.analyses.vm_fastpath import _BINARY, VMInternalBreakpoint
from angr.engines.vex.claripy.irop import vexop_to_simop
from angr.engines.vex.heavy.heavy import HeavyVEXMixin
from angr.storage.memory_mixins.unwrapper_mixin import UnwrapperMixin


class TestSymbolizerFastpath(unittest.TestCase):
    def setUp(self):
        # Add a symbolic byte to a partial register, spill, reload and branch.
        code = bytes.fromhex("00 d8 89 04 24 8b 14 24 83 fa 01 75 08")
        self.project = angr.load_shellcode(code, "x86", load_address=0x1000)
        self.project.symbolic_reads = {}
        self.irsb = self.project.factory.block(0x1000, opt_level=0).vex
        self.state = self.project.factory.blank_state(
            addr=0x1000,
            mode="fastpath",
            add_options={o.TOP_LIST_MEMORY_SYMBOLIZER, o.TOP_LIST_REGISTERS_SYMBOLIZER, o.DO_CCALLS},
        )
        self.state.register_plugin(
            "partial_symbolic_constraint_solver", AndingSimSolver(claripy.SolverReplacement(auto_replace=False))
        )
        self.state.globals["is_symbolizer"] = True
        self.state.regs.eax = 1
        self.state.regs.ebx = claripy.BVS("input", 32)
        self.engine = PropagatorEmulatedEngine(project=self.project)

    def _run(self, enabled, **kw):
        self.engine.private_state = enabled
        return self.engine.process(self.state, irsb=self.irsb, **kw)

    def test_load_only_enumerates_addresses_for_unconstrained_reads(self):
        self.engine.state = self.state
        solver = self.state.partial_symbolic_constraint_solver
        address = claripy.BVS("address", 32)
        stack = claripy.BVS("precon_sp", 32) + claripy.BVS("state_merge", 32)
        unknown = claripy.BVS("symbolic_read_unconstrained_value", 32)
        known = claripy.BVS("ordinary_load", 32)

        def load(addr, result):
            with mock.patch.object(HeavyVEXMixin, "_perform_vex_expr_Load", return_value=result):
                assert self.engine._perform_vex_expr_Load(addr, "Ity_I32", "Iend_LE") is result

        with mock.patch.object(solver, "eval_upto", return_value=[]) as choices:
            load(address, known)
            assert not self.project.symbolic_reads
            load(stack, unknown)
            assert self.project.symbolic_reads[unknown.args[0]] is stack
            load(claripy.BVV(42, 32), unknown)
            choices.assert_not_called()
            load(address, unknown)
            choices.assert_called_once_with(address, 3)
            choices.reset_mock()
            mixed = stack + address
            load(mixed, unknown)
            choices.assert_called_once_with(mixed, 3)
            assert self.project.symbolic_reads[unknown.args[0]] is stack

    def test_typed_memory_keeps_callbacks_and_replacements(self):
        state, engine = self.state, self.engine
        engine.state = state
        addr = claripy.BVV(0x2000, 32)
        data = claripy.BVS("stored", 32)
        events = []

        def change_write(s):
            events.append(("store", s.inspect.mem_write_length, s.inspect.mem_write_endness))
            assert s.inspect.mem_write_expr is data and s.inspect.mem_write_address is addr
            s.inspect.mem_write_expr = data + 1

        def change_read(s):
            events.append(("load", s.inspect.mem_read_length, s.inspect.mem_read_endness))
            assert s.inspect.mem_read_expr is data + 1 and s.inspect.mem_read_address is addr
            s.inspect.mem_read_expr = data + 2

        state.inspect.add_breakpoint("mem_write", VMInternalBreakpoint(when=angr.BP_BEFORE, action=change_write))
        state.inspect.add_breakpoint("mem_read", VMInternalBreakpoint(when=angr.BP_AFTER, action=change_read))
        for native in (False, True):
            engine._native_block = native
            with (
                mock.patch.object(UnwrapperMixin, "load", autospec=True, side_effect=UnwrapperMixin.load) as load,
                mock.patch.object(UnwrapperMixin, "store", autospec=True, side_effect=UnwrapperMixin.store) as store,
            ):
                engine._store_vex_memory(addr, data, "Iend_LE", None, True, None)
                assert engine._load_vex_memory(addr, "Ity_I32", "Iend_LE", None, True, None) is data + 2
                assert load.called is not native and store.called is not native
        assert events == [("store", 4, "Iend_LE"), ("load", 4, "Iend_LE")] * 2

    def test_typed_memory_respects_customization(self):
        state, engine = self.state, self.engine
        engine.state = state
        engine._native_block = True
        value = claripy.BVV(7, 32)
        mem = state.memory
        with mock.patch.object(mem, "store") as store, mock.patch.object(mem, "load", return_value=value) as load:
            engine._store_vex_memory(0, value, "Iend_BE", None, True, None)
            assert engine._load_vex_memory(0, "Ity_I32", "Iend_BE", None, True, None) is value
            load.assert_called_once()
            store.assert_called_once()
        state.options.add(o.SIMPLIFY_MEMORY_WRITES)
        with mock.patch.object(state.solver, "simplify", return_value=value) as simplify:
            engine._store_vex_memory(0x2000, value + 1, "Iend_BE", None, True, None)
            simplify.assert_called_once()
        assert mem.load(0x2000, 4, endness="Iend_BE") is value
        with mock.patch.object(engine, "_ty_to_bytes", return_value=2) as convert:
            assert engine._load_vex_memory(0x2000, "Ity_I32", "Iend_BE", None, True, None) is claripy.BVV(0, 16)
            convert.assert_called_once_with("Ity_I32")
        assert engine._typed_memory(0, None, claripy.false(), "load") is None
        assert engine._typed_memory(0, object(), None, "load") is None
        for option in (o.UNDER_CONSTRAINED_SYMEXEC, o.AUTO_REFS):
            state.options.add(option)
            assert engine._typed_memory(0, None, None, "load") is None
            state.options.discard(option)

    def test_match_every_temporary_and_exit(self):
        ordinary = self._run(False)
        with mock.patch.object(self.engine, "_fast_expr", wraps=self.engine._fast_expr) as fast:
            result = self._run(True)
        assert fast.called and not self.engine._fast_block
        assert ordinary.artifacts["insn_addrs"] == result.artifacts["insn_addrs"]
        assert len(ordinary.all_successors) == len(result.all_successors) == 2
        for a, b in zip(ordinary.all_successors, result.all_successors):
            assert a.addr == b.addr
            assert a.scratch.guard is b.scratch.guard
            assert a.scratch.num_insns == b.scratch.num_insns
            assert a.scratch.exit_stmt_idx == b.scratch.exit_stmt_idx
            assert a.regs.eax is b.regs.eax
            assert a.regs.edx is b.regs.edx
            assert a.memory.load(a.regs.sp, 4) is b.memory.load(b.regs.sp, 4)
            assert len(a.scratch.temps) == len(b.scratch.temps)
            assert all(x is y for x, y in zip(a.scratch.temps, b.scratch.temps))

    def test_callbacks_and_slicing_use_ordinary_engine(self):
        reads = []
        bp = self.state.inspect.b("tmp_read", action=lambda state: reads.append(state.inspect.tmp_read_num))
        with mock.patch.object(self.engine, "_fast_expr", side_effect=AssertionError):
            self._run(True)
            assert reads
            self.state.inspect.remove_breakpoint("tmp_read", bp=bp)
            self._run(True, last_stmt=len(self.irsb.statements))
            self.state.options.add(o.SIMPLIFY_REGISTER_WRITES)
            self._run(True)
            self.state.options.discard(o.SIMPLIFY_REGISTER_WRITES)
            self.state.options.add(o.TRACK_TMP_ACTIONS)
            self.engine.state = self.state
            assert not self.engine._can_run_fast()

    def test_expression_dispatch_preserves_fallbacks(self):
        self.engine.state = self.state
        zero = claripy.BVV(0, 32)
        self.state.scratch.temps = [zero, None]
        assert self.engine._fast_expr(pyvex.expr.RdTmp(0)) is zero
        assert self.engine._fast_expr(pyvex.expr.Const(pyvex.const.U32(0))) is zero

        # Floating constants can contain integer bit patterns. They still
        # belong to the floating-point handler, even on subsequent reads.
        for expr in (
            pyvex.expr.Const(pyvex.const.F32(0.0)),
            pyvex.expr.Const(pyvex.const.F32i(0)),
            pyvex.expr.Const(pyvex.const.F64i(0)),
            pyvex.expr.Get(8, "Ity_F32"),
            pyvex.expr.Get(-1, "Ity_I32"),
            pyvex.expr.RdTmp(-1),
            pyvex.expr.RdTmp(1),
            pyvex.expr.RdTmp(2),
        ):
            handler = mock.Mock()
            with self.subTest(expr=expr), mock.patch.object(self.engine, "_vex_expr_handlers", {expr.tag_int: handler}):
                assert self.engine._fast_expr(expr) is handler.return_value
                assert self.engine._fast_expr(expr) is handler.return_value
                assert handler.call_args_list == [mock.call(expr), mock.call(expr)]

    def test_mapped_integer_operations(self):
        for op, (width, _) in _BINARY.items():
            expr = pyvex.expr.Binop(op, [pyvex.expr.RdTmp(0), pyvex.expr.RdTmp(1)])
            high = claripy.BVV(-1, width)
            var = claripy.BVS("operand", width)
            for lhs, rhs in ((high, high), (var, high), (high, var), (var, var)):
                expected = vexop_to_simop(op).calculate(lhs, rhs)
                with (
                    self.subTest(op=op),
                    mock.patch.object(self.engine, "_handle_vex_expr", side_effect=(lhs, rhs)) as read,
                    mock.patch.object(self.engine, "_perform_vex_expr_Op", side_effect=AssertionError),
                ):
                    assert self.engine._fast_expr(expr) is expected
                    assert read.call_count == 2
        # A narrow operand needs the original operation's extension rules.
        small = claripy.BVS("small", 8)
        expr = pyvex.expr.Binop("Iop_Add64", [pyvex.expr.RdTmp(0), pyvex.expr.RdTmp(1)])
        self.engine.state = self.state
        with mock.patch.object(self.engine, "_handle_vex_expr", side_effect=(small, small)):
            assert self.engine._fast_expr(expr) is vexop_to_simop(expr.op).calculate(small, small)

    def test_internal_memory_callback_still_fires(self):
        events = []
        self.state.inspect.add_breakpoint(
            "mem_write", VMInternalBreakpoint(when="before", action=lambda s: events.append(s.inspect.mem_write_expr))
        )
        with mock.patch.object(self.engine, "_fast_expr", wraps=self.engine._fast_expr) as fast:
            result = self._run(True)
        assert fast.called
        assert len(events) == 1
        assert events[0] is result.all_successors[0].regs.edx
