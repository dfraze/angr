"""Differential tests for block stepping on private VM states."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import pyvex
from pyvex.enums import IRCallee
from pyvex.expr import ITE, Binop, CCall, Const, Get, Load, RdTmp, Unop
from pyvex.stmt import Exit, IMark, Put, Store, WrTmp

import angr
from angr import claripy
from angr import sim_options as o
from angr.analyses.symbolizer.symbolizer import PropagatorEmulatedEngine
from angr.analyses.vm_deobfuscation.vm_deobfuscation import InputConcretizeEngine
from angr.analyses.vm_fastpath import VMInternalBreakpoint, _executor
from angr.claripy.annotation import SimplificationAvoidanceAnnotation, UninitializedAnnotation
from angr.engines.successors import SimSuccessors
from angr.engines.vex.claripy import ccall, irop
from angr.engines.vex.claripy.datalayer import ClaripyDataMixin
from angr.engines.vex.claripy.irop import operations, vexop_to_simop
from angr.engines.vex.data_sensitive import DataSensitiveRdTmp, DataSensitiveU32
from angr.engines.vex.heavy.heavy import VEXEarlyExit
from angr.engines.vex.light.resilience import raiseme
from angr.errors import SimMissingTempError
from angr.rustylib.vexir import _VMFlagCache
from angr.storage.memory_object import SimMemoryObject
from angr.utils.constants import DEFAULT_STATEMENT
from angr.utils.dynamic_dictlist import LIST2DICT_THRESHOLD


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


def _unary_operations():
    widths = (1, 8, 16, 32, 64)
    for width in widths:
        yield f"Not{width}", width
        for out in widths:
            for suffix in ("S", "U") if width < out else ("",):
                name = f"{width}{suffix}to{out}"
                if width != out and f"Iop_{name}" in operations:
                    yield name, width


@pytest.mark.parametrize(("kind", "width"), list(_unary_operations()))
def test_conversion(kind, width):
    x = claripy.BVV(-1, width)
    y = claripy.BVS("operand", width)
    for a in (
        x,
        claripy.BVV(0, width),
        claripy.BVV(1 << (width - 1), width),
        x.annotate(SimplificationAvoidanceAnnotation()),
        y,
        y.annotate(UninitializedAnnotation()),
        y.annotate(SimplificationAvoidanceAnnotation()),
    ):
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


@pytest.mark.parametrize(("kind", "width"), [("1Uto16", 1), ("8to1", 8), ("16to1", 16)])
def test_unregistered_conversion_defers_before_reads(kind, width):
    engine = _engine(claripy.BVV(0, width), None)
    engine._handle_vex_expr = Mock(return_value=claripy.BVV(5, 32))
    expr = Unop(f"Iop_{kind}", [RdTmp(0)])
    _executor().run(engine, [WrTmp(1, expr)], None, None)
    engine._handle_vex_expr.assert_called_once_with(expr)
    assert engine.state.scratch.temps[1] is engine._handle_vex_expr.return_value


@pytest.mark.parametrize("replace_mapping", [False, True])
@pytest.mark.parametrize("binary", [False, True])
def test_respect_replaced_operations(binary, replace_mapping):
    engine, state = _vm()
    engine.state = state
    engine._fast_block = True
    state.scratch.temps = [claripy.BVV(42, 32), None]
    expr = Binop("Iop_Add32", [RdTmp(0), RdTmp(0)]) if binary else Unop("Iop_32to8", [RdTmp(0)])
    custom = Mock(_float=False)
    expected = custom.calculate.return_value = claripy.BVV(77, 32 if binary else 8)
    changes = {expr.op: custom}
    swap = (
        patch.object(irop, "operations", operations | changes) if replace_mapping else patch.dict(operations, changes)
    )
    with swap:
        _executor().run(engine, [WrTmp(1, expr)], None, None)
    custom.calculate.assert_called_once_with(*([state.scratch.temps[0]] * len(expr.args)))
    assert state.scratch.temps[1] is expected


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


@pytest.mark.parametrize("engine_cls", [PropagatorEmulatedEngine, InputConcretizeEngine])
def test_native_load_preserves_address_callbacks(engine_cls):
    engine = _engine(claripy.BVV(0x1000, 32), None)
    engine._native_load = engine_cls._native_load.__get__(engine)
    engine._perform_vex_expr_Load = Mock(return_value=claripy.BVV(7, 16))
    source, literal = RdTmp(0), Const(pyvex.const.U32(4))
    addr = Binop("Iop_Add32", [source, literal])
    expr = Load("Iend_BE", "Ity_I16", addr)
    seen = []

    def visit(node, value):
        seen.append(node)
        return value + 1 if node is source or node is expr else value

    _executor().run(engine, [WrTmp(1, expr)], visit, None)
    assert seen == [source, literal, addr, expr]
    kwargs = {"expr": expr} if engine_cls is InputConcretizeEngine else {}
    engine._perform_vex_expr_Load.assert_called_once_with(claripy.BVV(0x1005, 32), "Ity_I16", "Iend_BE", **kwargs)
    assert engine.state.scratch.temps[1] is claripy.BVV(8, 16)


def test_nested_helper_and_conditional_order():
    engine = _engine(claripy.BVV(1, 1), claripy.BVV(7, 32), None)
    engine._perform_vex_expr_CCall = Mock(return_value=claripy.BVV(11, 32))
    engine._perform_vex_expr_ITE = Mock(side_effect=lambda _c, a, _b: a)
    cond, arg = RdTmp(0), RdTmp(1)
    literal, other = Const(pyvex.const.U32(4)), Const(pyvex.const.U32(0))
    helper = CCall("Ity_I32", IRCallee(0, "helper", 0), [arg, literal])
    # The constructor takes the false arm first. VEX evaluates the true arm first.
    expr = ITE(cond, other, helper)
    seen = []

    def visit(node, value):
        seen.append(node)
        return value + 1 if node is arg else value

    _executor().run(engine, [WrTmp(2, expr)], visit, None)
    assert seen == [cond, arg, literal, helper, other, expr]
    engine._perform_vex_expr_CCall.assert_called_once_with(
        "helper", "Ity_I32", [claripy.BVV(8, 32), claripy.BVV(4, 32)]
    )
    engine._perform_vex_expr_ITE.assert_called_once_with(claripy.BVV(1, 1), claripy.BVV(11, 32), claripy.BVV(0, 32))
    assert engine.state.scratch.temps[2] is claripy.BVV(11, 32)


def test_helper_exception_stops_evaluation():
    engine = _engine(None)
    engine._perform_vex_expr_CCall = Mock(side_effect=RuntimeError("helper failed"))
    helper = CCall("Ity_I32", IRCallee(0, "helper", 0), [])
    expr = ITE(Const(pyvex.const.U1(0)), RdTmp(8), helper)
    with pytest.raises(RuntimeError, match="helper failed"):
        _executor().run(engine, [WrTmp(0, expr)], None, None)
    assert engine.state.scratch.temps == [None]


def test_flag_cache_requires_identical_inputs():
    cache = _VMFlagCache()
    literal = claripy.BVV(3, 32)
    variable = claripy.BVS("operand", 32)
    args = [literal, variable, literal, literal]
    cache.insert(1, args, variable)
    assert cache.get(1, args.copy()) is variable
    assert cache.get(2, args) is None
    for i in range(len(args)):
        other = args.copy()
        other[i] = claripy.BVV(4, 32)
        assert cache.get(1, other) is None
    assert _VMFlagCache().get(1, args) is None
    # Dynamic operation selectors can generate fresh state-dependent symbols.
    for inputs in (
        [variable, *args[1:]],
        [variable, *args],
        [literal, variable, *args[1:]],
        [literal, variable.annotate(UninitializedAnnotation()), *args[2:]],
        [literal, 2, *args[2:]],
        args[:-1],
    ):
        cache.insert(1, inputs, variable)
        assert cache.get(1, inputs) is None
    cache.insert(2, args, variable.annotate(SimplificationAvoidanceAnnotation()))
    assert cache.get(2, args) is None


def test_flag_cache_collisions_only_evict():
    cache = _VMFlagCache()
    words = [claripy.BVV(i, 32) for i in range(1500)]
    for word in words:
        cache.insert(1, [words[3], word, words[4], words[0]], word)
    found = 0
    for word in words:
        actual = cache.get(1, [words[3], word, words[4], words[0]])
        if actual is not None:
            assert actual is word
            found += 1
    assert 0 < found <= 1024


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


def _vm(arch="x86", *, inspect=True, sat=True):
    project = angr.load_shellcode(bytes.fromhex("89 d8 90"), arch, load_address=0x1000)
    project.manage_callstack = False
    state = project.factory.blank_state(
        addr=0x1000,
        mode="fastpath",
        add_options={o.TOP_LIST_MEMORY_SYMBOLIZER, o.TOP_LIST_REGISTERS_SYMBOLIZER, o.DO_CCALLS},
    )
    if inspect:
        _ = state.inspect  # lazy plugin registration
    state.globals["is_symbolizer"] = True
    state._satisfiable = sat
    state.regs.ebx = 123
    engine = PropagatorEmulatedEngine(project=project)
    engine.private_state = True
    return engine, state


def test_store_operands_and_write_callback_follow_statement_order():
    engine, state = _vm()
    engine.state = state
    engine._native_block = True
    state.scratch.temps = [claripy.BVV(0x2000, 32), claripy.BVV(1, 16)]
    addr, data = RdTmp(0), RdTmp(1)
    store = Store(addr, data, "Iend_BE")
    events = []

    def visit(expr, value):
        events.append(expr)
        if expr is addr:
            state.scratch.temps[1] = claripy.BVV(0xCAFE, 16)
        return value

    def redirect(s):
        events.append("write")
        assert s.inspect.statement == s.scratch.stmt_idx == 0
        assert s.inspect.mem_write_address is state.scratch.temps[0]
        assert s.inspect.mem_write_expr is state.scratch.temps[1]
        s.inspect.mem_write_address = claripy.BVV(0x2004, 32)

    state.inspect.add_breakpoint("mem_write", VMInternalBreakpoint(when=angr.BP_BEFORE, action=redirect))
    with patch.object(engine, "_ctf_observe_store") as observe:
        _executor().run(engine, [store], visit, None)
    assert events == [addr, data, "write"]
    observe.assert_called_once_with(*state.scratch.temps, store)
    assert state.memory.load(0x2004, 2, endness="Iend_BE") is claripy.BVV(0xCAFE, 16)


def test_store_declines_replaced_dispatch_or_late_statement_breakpoint():
    engine, state = _vm()
    engine.state = state
    store = Store(RdTmp(0), RdTmp(1), "Iend_LE")
    engine.stmt_idx = 0
    assert engine._prepare_native_store(store)
    handlers = list(engine._vex_stmt_handlers)
    handlers[store.tag_int] = Mock()
    with patch.object(engine, "_vex_stmt_handlers", handlers):
        assert not engine._prepare_native_store(store)
    state.inspect.b("statement", when=angr.BP_AFTER, action=Mock())
    assert not engine._prepare_native_store(store)


def test_store_errors_do_not_evaluate_the_next_operand_or_retry():
    engine, state = _vm()
    engine.state = state
    state.scratch.temps = [claripy.BVV(0x2000, 32)]
    store = Store(RdTmp(0), RdTmp(0), "Iend_LE")
    fail = Mock(side_effect=SimMissingTempError("address"))
    with (
        patch.object(engine, "_native_store") as write,
        patch.object(engine, "_check_errored_stmt", return_value=None) as recover,
    ):
        _executor().run(engine, [store], fail, None)
    fail.assert_called_once_with(store.addr, state.scratch.temps[0])
    recover.assert_called_once_with(store)
    write.assert_not_called()


@pytest.mark.parametrize("arch", ["x86", "amd64"])
def test_cached_flag_helpers(arch):
    engine, state = _vm(arch)
    engine.state = state
    engine._native_block = True
    width = state.arch.bits
    ty = f"Ity_I{width}"
    op = ccall.data[arch.upper()]["OpTypes"]["G_CC_OP_SUBL"]
    args = [claripy.BVV(op, width), claripy.BVS("operand", width), claripy.BVV(7, width), claripy.BVV(0, width)]
    stem = "x86g_calculate_" if arch == "x86" else "amd64g_calculate_"
    flags = "eflags" if arch == "x86" else "rflags"
    for name in (stem + flags + "_all", stem + flags + "_c", stem + "condition"):
        values = [claripy.BVV(4, width), *args] if name.endswith("condition") else args
        expected = getattr(ccall, name)(state, *values)
        with (
            patch.object(ccall.l, "isEnabledFor", return_value=False),
            patch.object(
                ClaripyDataMixin, "_call_vex_helper", autospec=True, side_effect=ClaripyDataMixin._call_vex_helper
            ) as original,
        ):
            for _ in range(2):
                assert engine._perform_vex_expr_CCall(name, ty, values) is expected
            original.assert_called_once()
            state.options.add(o.USE_SIMPLIFIED_CCALLS)
            engine._perform_vex_expr_CCall(name, ty, values)
            state.options.discard(o.USE_SIMPLIFIED_CCALLS)
            assert original.call_count == 2
        # A helper installed under the same name is still a different function.
        replacement = claripy.BVV(0x123, width)
        with patch.object(ccall, name, lambda *a, value=replacement: value):
            assert engine._perform_vex_expr_CCall(name, ty, values) is replacement


@pytest.mark.parametrize("arch", ["x86", "amd64"])
@pytest.mark.parametrize("inspect", [True, False])
@pytest.mark.parametrize("sat", [True, False])
def test_default_transition(arch, inspect, sat):
    engine, state = _vm(arch, sat=sat, inspect=inspect)
    block = engine.project.factory.block(0x1000, opt_level=0).vex
    engine.project.vm_deob_native_step = False
    expected = engine.process(state, irsb=block)
    engine.project.vm_deob_native_step = True
    with patch.object(SimSuccessors, "add_successor", side_effect=AssertionError("unexpected fallback")):
        actual = engine.process(state, irsb=block)
    assert not engine._fast_block and not engine._native_block
    assert actual.artifacts["insn_addrs"] == expected.artifacts["insn_addrs"] == [0x1000, 0x1002]
    assert len(actual.all_successors) == len(expected.all_successors) == 1
    assert len(actual.flat_successors) == len(expected.flat_successors) == int(sat)
    assert len(actual.unsat_successors) == len(expected.unsat_successors) == int(not sat)
    left, right = actual.all_successors[0], expected.all_successors[0]
    assert left.regs.eax is right.regs.eax
    assert left.regs.ip is right.regs.ip
    assert state.addr == 0x1000
    assert left.scratch.exit_stmt_idx == DEFAULT_STATEMENT
    assert left.scratch.ins_addr == right.scratch.ins_addr == 0x1002
    assert left.scratch.num_insns == right.scratch.num_insns
    assert left.history.recent_instruction_count == right.history.recent_instruction_count
    assert left.history.jumpkind == right.history.jumpkind
    assert left.history.jump_target is right.history.jump_target
    assert left.history.jump_guard is right.history.jump_guard
    assert left.history.jump_source == right.history.jump_source
    assert all(a is b for a, b in zip(left.scratch.temps, right.scratch.temps, strict=True))


@pytest.mark.parametrize("condition", [0, 1, None])
def test_exit_shares_registers_until_the_next_write(condition):
    engine, state = _vm()
    state.options.add(o.COPY_STATES)
    state.regs.ecx = claripy.BVS("condition", 32) if condition is None else condition
    arch = state.arch
    dst = arch.registers["ebx"][0]
    predicate = Binop("Iop_CmpEQ32", [Get(arch.registers["ecx"][0], "Ity_I32"), Const(pyvex.const.U32(1))])
    irsb = pyvex.IRSB.empty_block(
        arch,
        0x1000,
        statements=[
            IMark(0x1000, 2, 0),
            Put(Const(pyvex.const.U32(10)), dst),
            WrTmp(0, predicate),
            Exit(RdTmp(0), pyvex.const.U32(0x2000), "Ijk_Boring", arch.ip_offset),
            Put(Const(pyvex.const.U32(11)), dst),
        ],
        tyenv=pyvex.block.IRTypeEnv(arch, types=["Ity_I1"]),
        nxt=Const(pyvex.const.U32(0x1002)),
        jumpkind="Ijk_Boring",
        size=2,
    )
    engine.project.vm_deob_native_step = False
    expected = engine.process(state, irsb=irsb)
    engine.project.vm_deob_native_step = True
    with patch("angr.analyses.vm_fastpath._executor", wraps=_executor) as executor:
        actual = engine.process(state, irsb=irsb)
    assert executor.called
    for attr in ("all_successors", "flat_successors", "successors", "unsat_successors", "unconstrained_successors"):
        for a, b in zip(getattr(actual, attr), getattr(expected, attr), strict=True):
            assert a.regs.ip is b.regs.ip and a.regs.ebx is b.regs.ebx
            assert a.history.jump_guard is b.history.jump_guard
            assert a.scratch.exit_stmt_idx == b.scratch.exit_stmt_idx
    branch, fallthrough = actual.all_successors
    assert branch.regs.ebx is claripy.BVV(10, 32)
    assert fallthrough.regs.ebx is claripy.BVV(11, 32)
    assert state.regs.ebx is claripy.BVV(123, 32)


def test_exit_breakpoint_can_redirect():
    engine, state = _vm()
    seen = []

    def redirect(s):
        seen.append(s.inspect.exit_target)
        s.inspect.exit_target = claripy.BVV(0x2000, 32)

    state.inspect.b("exit", when=angr.BP_BEFORE, action=redirect)
    with patch("angr.analyses.vm_fastpath._executor", side_effect=AssertionError("should inspect")):
        result = engine.process(state, irsb=engine.project.factory.block(0x1000).vex)
    assert len(seen) == 1
    assert result.successors[0].addr == 0x2000


def test_late_exit_breakpoint_can_redirect():
    engine, state = _vm()
    engine.state = state
    engine.successors = SimSuccessors(0x1000, state)
    engine.stmt_idx = DEFAULT_STATEMENT
    engine._native_block = True
    # A memory callback can register a breakpoint after dispatch was chosen.
    state.inspect.b(
        "exit", when=angr.BP_BEFORE, action=lambda s: setattr(s.inspect, "exit_target", claripy.BVV(0x2000, 32))
    )
    engine._perform_vex_defaultexit(claripy.BVV(0x1003, 32), "Ijk_Boring")
    assert engine.successors.successors[0].addr == 0x2000


@pytest.mark.parametrize("hook", ["_preprocess_successor", "_categorize_successor"])
def test_preserve_successor_hooks(hook):
    engine, state = _vm()
    engine.state = state
    out = engine.successors = SimSuccessors(0x1000, state)
    engine.stmt_idx = DEFAULT_STATEMENT
    engine._native_block = True
    with patch.object(out, hook, wraps=getattr(out, hook)) as callback:
        engine._perform_vex_defaultexit(claripy.BVV(0x1003, 32), "Ijk_Boring")
    callback.assert_called_once()
    assert out.successors[0].addr == 0x1003


def test_exit_honors_late_register_simplification():
    engine, state = _vm()
    engine.state = state
    engine.successors = SimSuccessors(0x1000, state)
    engine.stmt_idx = DEFAULT_STATEMENT
    engine._native_block = True
    state.options.add(o.SIMPLIFY_REGISTER_WRITES)
    target = claripy.BVV(0x1003, 32)
    with patch.object(state.solver, "simplify", return_value=target) as simplify:
        engine._perform_vex_defaultexit(target, "Ijk_Boring")
    simplify.assert_called_once_with(target)
    assert engine.successors.successors[0].addr == 0x1003


def test_false_guard_stops_at_instruction_boundary():
    engine, state = _vm()
    engine.state = state
    engine.successors = SimSuccessors(0x1000, state)
    engine._fast_block = True
    state.scratch.guard = claripy.false()
    state.scratch.temps = [None]
    statements = [IMark(0x1000, 2, 0), WrTmp(0, Const(pyvex.const.U8(1)))]
    with pytest.raises(VEXEarlyExit):
        _executor().run(engine, statements, None, None)
    assert state.scratch.temps == [None]
    assert state.scratch.ins_addr == 0x1000
    assert engine.successors.unsat_successors == [state]


@pytest.mark.parametrize("hook", ["_handle_vex_stmt", "_handle_vex_expr", "_fast_expr"])
def test_instance_dispatch_hooks(hook):
    engine, state = _vm()
    with (
        patch.object(engine, hook, wraps=getattr(engine, hook)) as callback,
        patch("angr.analyses.vm_fastpath._executor", side_effect=AssertionError("should honor hook")),
    ):
        result = engine.process(state, irsb=engine.project.factory.block(0x1000).vex)
    assert callback.called
    assert result.successors[0].regs.eax is claripy.BVV(123, 32)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("kind", ["unary", "binary", "put"])
def test_replaced_dispatch_entries(native, kind):
    engine, state = _vm()
    engine.project.vm_deob_native_step = native
    block = engine.project.factory.block(0x1000).vex
    assert engine.process(state.copy(), irsb=block).successors[0].regs.eax is claripy.BVV(123, 32)
    write = next(s for s in block.statements if isinstance(s, Put) and s.offset == state.arch.registers["eax"][0])
    value = claripy.BVV(27, 32)
    if kind == "put":
        original = engine._vex_stmt_handlers[Put.tag_int]

        def handle(stmt):
            if stmt is write:
                stmt.data = Const(pyvex.const.U32(27))
            return original(stmt)

        handler = Mock(side_effect=handle)
        engine._vex_stmt_handlers[Put.tag_int] = handler
    else:
        arg = Const(pyvex.const.U32(0))
        write.data = Unop("Iop_Not32", [arg]) if kind == "unary" else Binop("Iop_Add32", [arg, arg])
        handler = Mock(return_value=value)
        engine._vex_expr_handlers[write.data.tag_int] = handler

    result = engine.process(state, irsb=block)
    assert handler.called
    assert result.successors[0].regs.eax is value


def test_transition_rejects_before_mutating():
    engine, state = _vm()
    engine.state = state
    engine.successors = SimSuccessors(0x1000, state)
    engine.stmt_idx = DEFAULT_STATEMENT
    ip = state.arch.registers["ip"]
    literal = claripy.BVV(0x1010, 32)
    attrs = state.inspect.attrs
    for target, guard in (
        (literal, claripy.false()),
        (literal, claripy.BoolS("branch")),
        (claripy.BVS("target", 32), claripy.true()),
        (claripy.BVV(1, 8), claripy.true()),
    ):
        state.scratch.guard = guard
        assert not _executor().finish(engine, target, "Ijk_Boring", ip)
        assert state.addr == 0x1000 and state.scratch.target is None
        assert attrs.exit_target is None
        assert not engine.successors.all_successors
    assert _executor().finish(engine, literal, "Ijk_Boring", ip)
    assert state.inspect.attrs is not attrs
    assert attrs.exit_target is literal and attrs.exit_guard is state.scratch.guard
    assert (attrs.reg_write_offset, attrs.reg_write_length) == ip
    assert attrs.reg_write_expr is literal and state.addr == 0x1010


@pytest.mark.parametrize("endness", ["Iend_LE", "Iend_BE"])
def test_overlapping_registers_and_history(endness):
    engine, state = _vm()
    offset = state.arch.registers["eax"][0]
    state.registers.endness = endness
    source = claripy.BVS("register", 32).annotate(UninitializedAnnotation())
    statements = [
        Put(RdTmp(0), offset),
        WrTmp(1, Get(offset + 1, "Ity_I8")),
        Put(Const(pyvex.const.U8(0xBE)), offset + 1),
        WrTmp(2, Get(offset, "Ity_I32")),
        Put(Const(pyvex.const.U16(0x1234)), offset + 2),
        WrTmp(3, Get(offset, "Ity_I32")),
        WrTmp(4, Get(offset + 2, "Ity_I16")),
    ]
    expected = state.copy()
    engine.state = expected
    engine._fast_block = True
    expected.scratch.temps = [source, None, None, None, None]
    for i, stmt in enumerate(statements):
        engine.stmt_idx = i
        engine._handle_vex_stmt(stmt)
    engine.state = state
    state.scratch.temps = [source, None, None, None, None]
    _executor().run(engine, statements, None, None)
    assert all(a is b for a, b in zip(state.scratch.temps, expected.scratch.temps, strict=True))
    assert state.regs.eax is expected.regs.eax
    left, right = state.registers._pages[0], expected.registers._pages[0]
    assert left.stored_offset == right.stored_offset
    assert all(left._changed_offsets.is_occupied(offset + i) for i in range(4))
    assert left.content[offset + 2] is left.content[offset + 3]
    assert left.content[offset + 1] is not left.content[offset + 2]


def test_midpoint_fork_revokes_write_access():
    engine, state = _vm()
    offset = state.arch.registers["eax"][0]
    engine.state = state
    copies = []
    statements = [Put(Const(pyvex.const.U32(n)), offset) for n in (12, 34)]
    _executor().run(engine, statements, None, lambda _: copies.append(state.copy()))
    assert len(copies) == 1
    assert copies[0].regs.eax is claripy.BVV(12, 32)
    assert state.regs.eax is claripy.BVV(34, 32)
    assert copies[0].registers._pages[0] is not state.registers._pages[0]


def test_fork_during_memory_object_creation():
    engine, state = _vm()
    engine.state = state
    offset = state.arch.registers["ebx"][0]
    original = SimMemoryObject.__init__
    copies = []

    def fork(obj, data, base, *args, **kwargs):
        original(obj, data, base, *args, **kwargs)
        if base == offset:
            copies.append(state.copy())

    with patch.object(SimMemoryObject, "__init__", fork):
        _executor().run(engine, [Put(Const(pyvex.const.U32(99)), offset)], None, None)
    assert len(copies) == 1
    assert copies[0].regs.ebx is claripy.BVV(123, 32)
    assert state.regs.ebx is claripy.BVV(99, 32)
    assert copies[0].registers._pages[0] is not state.registers._pages[0]


def test_external_page_lock_still_guards_writes():
    engine, state = _vm()
    engine.state = state
    page = state.registers._pages[0]
    lock = page.lock = Mock()
    lock.__enter__ = Mock(return_value=lock)
    lock.__exit__ = Mock(return_value=False)
    offset = state.arch.registers["ebx"][0]
    _executor().run(engine, [Put(Const(pyvex.const.U32(4)), offset)], None, None)
    lock.__enter__.assert_called_once()
    lock.__exit__.assert_called_once()
    assert state.regs.ebx is claripy.BVV(4, 32)


def test_register_page_custom_hooks():
    engine, state = _vm()
    engine.state = state
    state.scratch.temps = [None]
    offset = state.arch.registers["ebx"][0]
    page = state.registers._pages[0]
    with (
        patch.object(page, "load_single", wraps=page.load_single) as load,
        patch.object(page, "store", wraps=page.store) as store,
    ):
        statements = [WrTmp(0, Get(offset, "Ity_I32")), Put(Const(pyvex.const.U32(23)), offset)]
        _executor().run(engine, statements, None, None)
        load.assert_called_once()
        store.assert_called_once()
    assert state.scratch.temps[0] is claripy.BVV(123, 32)
    assert state.regs.ebx is claripy.BVV(23, 32)


def test_custom_register_lookup_receives_only_the_requested_range():
    engine, state = _vm()
    engine.state = state
    state.scratch.temps = [None]
    offset = state.arch.registers["ebx"][0]
    registers = state.registers
    with patch.object(registers, "_resident_register_page", wraps=registers._resident_register_page) as lookup:
        _executor().run(engine, [WrTmp(0, Get(offset, "Ity_I32"))], None, None)
    lookup.assert_called_once_with(offset, 4)
    assert state.scratch.temps[0] is claripy.BVV(123, 32)


def test_sparse_to_dense_transition():
    engine, state = _vm()
    engine.state = state
    state.scratch.temps = [None]
    page = state.registers._pages[0]
    offset = LIST2DICT_THRESHOLD
    page.content.fill_range(0, offset - 2, None)
    assert page.content.dict_content is not None
    statements = [Put(Const(pyvex.const.U32(45)), offset), WrTmp(0, Get(offset, "Ity_I32"))]
    _executor().run(engine, statements, None, None)
    assert page.content.dict_content is None and page.content.list_content is not None
    assert state.scratch.temps[0] is claripy.BVV(45, 32)
