from __future__ import annotations

import unittest
from unittest.mock import patch

import angr
from angr import claripy
from angr.analyses.cfg.cfg_vm_deobfuscation import VMProgramCounterAnnotation
from angr.analyses.vm_deobfuscation.vm_deobfuscation import AndingSimSolver
from angr.utils.solver_values import eval_for_cardinality


def _engine(arch="X86"):
    project = angr.load_shellcode(b"\x90", arch, load_address=0x1000)
    engine = project.factory.default_engine
    state = engine.state = project.factory.blank_state()
    solver = AndingSimSolver(claripy.SolverReplacement(auto_replace=False))
    state.register_plugin("partial_symbolic_constraint_solver", solver)
    # VM exploration installs memory breakpoints, even when it has no register breakpoints.
    state.inspect.b("mem_read", action=lambda _: None)
    return engine


class TestVipProbe(unittest.TestCase):
    def test_cardinality_only_at_the_limit(self):
        engine = _engine()
        solver = engine.state.partial_symbolic_constraint_solver
        x = claripy.BVS("addr", 32)
        assert eval_for_cardinality(solver, x ^ x, 2) == [0]
        for limit in (2, 3):
            witnesses = eval_for_cardinality(solver, x & 7, limit)
            assert len(witnesses) == len(set(witnesses)) == limit
            assert set(witnesses) <= set(range(8))
        pair = x & 1
        assert set(eval_for_cardinality(solver, pair, 3)) == {0, 1}
        solver.add(x == 3)
        assert eval_for_cardinality(solver, x, 2) == [3]
        solver.add(x == 4)
        with self.assertRaises(angr.errors.SimUnsatError):
            eval_for_cardinality(solver, x, 2)

    def test_custom_bounded_evaluations_receive_public_arguments(self):
        engine = _engine()
        solver = engine.state.partial_symbolic_constraint_solver
        probe = claripy.BVS("probe", 32)
        for name in ("_eval", "eval_upto"):
            with patch.object(solver, name, return_value=[2]) as hook:
                assert eval_for_cardinality(solver, probe, 3) == [2]
                hook.assert_called_once_with(probe, 3)

    def test_cardinality_probe_preserves_small_sets_and_solver_hooks(self):
        engine = _engine()
        solver = engine.state.partial_symbolic_constraint_solver
        x = claripy.BVS("candidate", 32)
        sig = solver.query_signature()
        assert sig is not None
        triple = engine._vip_eval_upto(x & 7, 3, sig)
        assert len(triple) == len(set(triple)) == 3
        assert set(triple) <= set(range(8))
        assert set(engine._vip_eval_upto(x & 1, 3, sig)) == {0, 1}
        assert engine._vip_eval_upto(x ^ x, 3, sig) == [0]
        solver.add(x == 6)
        assert engine._vip_eval_upto(x & 7, 3, solver.query_signature()) == [6]
        with patch.object(solver, "eval_upto", return_value=[2]) as evaluate:
            probe = x + 1
            assert engine._vip_eval_upto(probe, 3, solver.query_signature()) == [2]
            evaluate.assert_called_once_with(probe, 3)

    def test_concrete_register_matches_normal_path(self):
        for arch, reg, value in (("X86", "eax", 0xF1234567), ("AMD64", "r9", 0xFEDCBA9876543210)):
            with self.subTest(arch=arch):
                engine = _engine(arch)
                state = engine.state
                offset, size = state.arch.registers[reg]
                state.registers.store(offset, value, size)
                assert engine._vip_can_probe_concrete()
                expected = engine._vip_register_values(offset, size, None, False)
                before = vars(state.inspect.attrs).copy()
                state.inspect.downsize()
                with patch.object(state.registers, "store", side_effect=AssertionError("redundant write")):
                    assert engine._vip_register_values(offset, size, None, True) == expected == [value]
                for name, old in before.items():
                    if name.startswith(("reg_read_", "reg_write_")):
                        new = getattr(state.inspect.attrs, name)
                        if isinstance(old, claripy.ast.Base):
                            assert new.hash() == old.hash()
                        else:
                            assert new == old

    def test_preserve_symbolic_stack_and_concretize_other_unique_values(self):
        engine = _engine()
        state = engine.state
        offset, size = state.arch.registers["eax"]
        for name in ("precon_sp", "other"):
            sym = claripy.BVS(name, 32)
            state.registers.store(offset, sym, size)
            state.partial_symbolic_constraint_solver.add(sym == 42)
            assert engine._vip_register_values(offset, size, None, True) == [42]
            assert state.registers.load(offset, size).symbolic == (name == "precon_sp")

    def test_annotated_and_partly_symbolic_registers(self):
        engine = _engine()
        state = engine.state
        offset, size = state.arch.registers["eax"]
        state.regs.eax = claripy.BVV(1, 32).annotate(VMProgramCounterAnnotation(1))
        with patch.object(engine, "_vip_eval_upto", wraps=engine._vip_eval_upto) as evaluate:
            assert engine._vip_register_values(offset, size, None, True) == [1]
            assert evaluate.call_args.args[0].annotations
            state.regs.ah = claripy.BVS("high", 8)
            assert len(engine._vip_register_values(offset, size, None, True)) == 3
            assert evaluate.call_count == 2
            assert state.regs.eax.symbolic

    def test_register_breakpoints_and_tracking_disable_shortcut(self):
        engine = _engine()
        state = engine.state
        offset, size = state.arch.registers["eax"]
        state.regs.eax = 7
        for event in ("reg_read", "reg_write"):
            seen = []
            bp = state.inspect.b(event, when=angr.BP_AFTER, action=lambda _, calls=seen, kind=event: calls.append(kind))
            enabled = engine._vip_can_probe_concrete()
            assert not enabled
            assert engine._vip_register_values(offset, size, None, enabled) == [7]
            assert seen == [event]
            state.inspect.remove_breakpoint(event, bp=bp)
        state.options.add(angr.options.AUTO_REFS)
        assert not engine._vip_can_probe_concrete()
