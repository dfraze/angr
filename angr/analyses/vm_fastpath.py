"""VEX dispatch shared by the VM explorer and its symbolizer."""

from __future__ import annotations

import logging
from collections.abc import Callable
from functools import cache, lru_cache
from types import FunctionType, MethodType, NotImplementedType
from typing import Any

import pyvex
from pyvex.expr import Binop, Const, Get, RdTmp
from pyvex.stmt import IMark, Put, WrTmp

from angr import claripy
from angr import sim_options as o
from angr.claripy.ast import BV
from angr.engines.successors import SimSuccessors
from angr.engines.vex.claripy import ccall, irop
from angr.engines.vex.claripy.datalayer import _type_bits
from angr.engines.vex.data_sensitive import DataSensitiveRdTmp
from angr.engines.vex.heavy import heavy
from angr.engines.vex.heavy.actions import TrackActionsMixin
from angr.engines.vex.heavy.inspect import _idle_inspector
from angr.engines.vex.light import VEXMixin
from angr.engines.vex.light.resilience import raiseme
from angr.errors import SimError, SimValueError
from angr.sim_state import SimState
from angr.sim_state_options import SimStateOptions
from angr.state_plugins.history import SimStateHistory
from angr.state_plugins.inspect import BP, BP_AFTER, BP_BEFORE, SimInspector
from angr.state_plugins.scratch import SimStateScratch
from angr.state_plugins.solver import SimSolver
from angr.state_plugins.view import SimRegNameView
from angr.storage.memory_mixins import DefaultMemory, TopListPagesMemory
from angr.storage.memory_mixins.dirty_addrs_mixin import DirtyAddrsMixin
from angr.storage.memory_mixins.fast_register_store import _LOAD_OPTIONS_READ, _OPTIONS_READ, _register_chain
from angr.storage.memory_mixins.inspect_mixin import InspectMixin
from angr.storage.memory_mixins.paged_memory.paged_memory_mixin import PagedMemoryMixin
from angr.utils.constants import DEFAULT_STATEMENT

_INSTRUMENTED = (
    o.SYMBOLIC_TEMPS,
    o.TRACK_TMP_ACTIONS,
    o.TRACK_REGISTER_ACTIONS,
    o.SIMPLIFY_EXPRS,
    o.CONCRETIZE,
    o.SIMPLIFY_REGISTER_WRITES,
    o.SUPER_FASTPATH,
    *_LOAD_OPTIONS_READ,
    *_OPTIONS_READ,
)

_MEMORY_EVENTS = frozenset(("_inspect", "_inspect_getattr"))
_SOLVER_HOOKS = frozenset(("symbolic", "eval"))

# These scalar operations have identical input and output widths. For two
# correctly sized BVs, SimIROp._op_mapped dispatches directly to this method.
_BINARY = {
    f"Iop_{op}{width}": (width, getattr(BV, irop.operation_map[op]))
    for op in ("Add", "Sub", "Mul", "And", "Or", "Xor")
    for width in (8, 16, 32, 64)
}
_FAST_STATEMENTS = (WrTmp, Put, IMark)
_STMT_HANDLERS = tuple((t.tag_int, f"_handle_vex_stmt_{t.__name__}") for t in _FAST_STATEMENTS)
_EXPR_HANDLERS = tuple(
    (t.tag_int, f"_handle_vex_expr_{t.__name__}")
    for t in (
        RdTmp,
        DataSensitiveRdTmp,
        Const,
        Get,
        Binop,
        pyvex.expr.Unop,
        pyvex.expr.Load,
        pyvex.expr.ITE,
        pyvex.expr.CCall,
    )
)
_DISPATCH_HOOKS = frozenset(
    (
        "_handle_vex_stmt",
        "_handle_vex_expr",
        "_fast_expr",
        "_handle_vex_expr_Op",
        "_perform_vex_expr_Op",
        "_analyze_vex_expr_CCall_arg",
        "_analyze_vex_expr_Load_addr",
        "_analyze_vex_stmt_Store_address",
        "_analyze_vex_stmt_Store_data",
    )
)
_SLOW_EXIT = frozenset(
    (
        *_INSTRUMENTED,
        o.SIMPLIFY_EXIT_STATE,
        o.SIMPLIFY_EXIT_GUARD,
        o.SIMPLIFY_EXIT_TARGET,
        o.APPROXIMATE_GUARDS,
        o.APPROXIMATE_SATISFIABILITY,
        o.LAZY_SOLVES,
    )
)
_SUCCESSOR_HOOKS = frozenset(("add_successor", "_preprocess_successor", "_categorize_successor"))
# With concrete selectors and the ordinary condition model, only the input
# BVs affect these helpers. Match the function itself so replacements still run.
_FLAG_HELPERS = {
    helper: index
    for index, helper in enumerate(
        (
            ccall.x86g_calculate_condition,
            ccall.x86g_calculate_eflags_all,
            ccall.x86g_calculate_eflags_c,
            ccall.amd64g_calculate_condition,
            ccall.amd64g_calculate_rflags_all,
            ccall.amd64g_calculate_rflags_c,
        )
    )
}


@cache
def _executor():
    from angr.rustylib.vexir import _VMExecutor

    return _VMExecutor()


@lru_cache(maxsize=4096)
def _constant(ty: str, n: int) -> BV | None:
    # F32i and F64i store integer bits but still require floating-point dispatch.
    if ty.startswith("Ity_F"):
        return None
    return claripy.BVV(n, _type_bits(ty))


@cache
def _register_bytes(ty: str) -> int | None:
    return None if ty.startswith("Ity_F") else _type_bits(ty) // 8


class VMInternalBreakpoint(BP):
    """An internal memory or procedure callback that only reads its own event fields."""


def has_external_breakpoints(state):
    if not state.supports_inspect:
        return False
    inspector = state.inspect
    return type(inspector) is not SimInspector or any(
        bps
        and (
            kind not in ("mem_read", "mem_write", "simprocedure")
            or any(type(b) is not VMInternalBreakpoint for b in bps)
        )
        for kind, bps in inspector._breakpoints.items()
    )


class VMFastpath(heavy.HeavyVEXMixin):
    """
    Hoist the dispatch checks for temporary and register accesses out of the statement loop.

    Only the VM engines opt into the Rust statement loop. Keep temporaries
    and registers visible to Python as the block executes. The VEX engine
    handles memory, helper dispatch, forks and error recovery.
    Internal memory callbacks still fire. Other breakpoints require ordinary
    dispatch.
    """

    private_state = False
    _fast_block = False
    _native_block = False
    _flag_cache = None

    def _use_fast_dispatch(self):
        return self.private_state

    def _standard_handlers(self, table, expected, count):
        # Both fast loops bypass parts of the VEX dispatch tables. A client
        # can replace an entry in place, even after a previous block ran.
        if type(table) is not list or len(table) != count:
            return False
        cls = type(self)
        for tag, name in expected:
            handler = table[tag]
            if (
                type(handler) is not MethodType
                or handler.__self__ is not self
                or handler.__func__ is not getattr(cls, name, None)
            ):
                return False
        return True

    def _can_run_fast(self):
        state = self.state
        if (
            isinstance(self, TrackActionsMixin)
            or self._skip_stmts
            or self._last_stmt is not None
            or self._whitelist is not None
            or self.project.selfmodifying_code
            or state.globals.get("use_ctf_vpc_finder")
            or not heavy._FAST_REGISTER_STORE
            or type(state.registers) not in (TopListPagesMemory, DefaultMemory)
            or state.registers.category != "reg"
            or type(state.scratch) is not SimStateScratch
            or state.arch.byte_width != 8
            or not _register_chain(type(state.registers), "load")[0]
            or not _register_chain(type(state.registers), "store")[0]
            or any(opt in state.options for opt in _INSTRUMENTED)
            or not self._standard_handlers(self._vex_expr_handlers, _EXPR_HANDLERS, pyvex.expr.tag_count + 1)
            or not self._standard_handlers(self._vex_stmt_handlers, _STMT_HANDLERS, pyvex.stmt.tag_count)
        ):
            return False
        return not has_external_breakpoints(state)

    def handle_vex_block(self, irsb):
        if not self._use_fast_dispatch() or not self._can_run_fast():
            return super().handle_vex_block(irsb)
        self._fast_block = True
        try:
            return super().handle_vex_block(irsb)
        finally:
            self._fast_block = False
            self._native_block = False

    def _native_expr_callback(self) -> Callable[[pyvex.expr.IRExpr, Any], Any] | NotImplementedType | None:
        """Opt in only when native expression evaluation preserves the engine's hooks."""
        return NotImplemented

    def _native_load(self, expr, addr):
        return self._perform_vex_expr_Load(addr, expr.ty, expr.end)

    def _prepare_native_store(self, stmt):
        # Keep the normal statement events around both operands and the write.
        handler = self._vex_stmt_handlers[stmt.tag_int]
        if (
            type(handler) is not MethodType
            or handler.__self__ is not self
            or handler.__func__ is not VEXMixin._handle_vex_stmt_Store
        ):
            return False
        if self.state.supports_inspect:
            inspector = _idle_inspector(self.state, "statement")
            if inspector is None or inspector.action_attrs_set:
                return False
            inspector.attrs.statement = self.stmt_idx
        return True

    def _native_store(self, stmt, addr, data):
        self._perform_vex_stmt_Store(addr, data, stmt.end)
        self._ctf_observe_store(addr, data, stmt)

    def _call_vex_helper(self, func, args):
        if (
            not self._native_block
            or type(func) is not FunctionType
            or type(args) is not list
            or (helper := _FLAG_HELPERS.get(func)) is None
            or o.USE_SIMPLIFIED_CCALLS in self.state.options
            or ccall.l.isEnabledFor(logging.DEBUG)
        ):
            return super()._call_vex_helper(func, args)

        if self._flag_cache is None:
            from angr.rustylib.vexir import _VMFlagCache

            self._flag_cache = _VMFlagCache()
        result = self._flag_cache.get(helper, args)
        if result is None:
            result = super()._call_vex_helper(func, args)
            self._flag_cache.insert(helper, args, result)
        return result

    def _handle_vex_statements(self, irsb, ins_skip, bbl):
        if (
            self._fast_block
            and not ins_skip
            and not getattr(self.project, "enable_rep_movsb_shortcut", False)
            and getattr(self.project, "vm_deob_native_step", True)
            and not heavy.l.isEnabledFor(logging.DEBUG)
            and _DISPATCH_HOOKS.isdisjoint(vars(self))
            and type(self.state) is SimState
            and type(self.state.history) is SimStateHistory
            and type(irsb.statements) is list
            and type(self.state.scratch.temps) is list
            and (after_expr := self._native_expr_callback()) is not NotImplemented
        ):
            # Probe before the middle statement, as in the regular VEX loop.
            midpoint = self._probe_block_midpoint if bbl is not None else None
            self._native_block = True
            _executor().run(self, irsb.statements, after_expr, midpoint)
            return None
        return super()._handle_vex_statements(irsb, ins_skip, bbl)

    def _perform_vex_defaultexit(self, expr, jumpkind):
        # The VM engine has already added any exit constraints. Only use
        # the native transition when the default exit needs no extra hooks.
        state = self.state
        if (
            self._native_block
            and self.stmt_idx == DEFAULT_STATEMENT
            and jumpkind in ("Ijk_Boring", "Ijk_Ret", "Ijk_Call")
            and type(self.successors) is SimSuccessors
            and self.successors.initial_state is not None
            and not self.successors.successors
            and _SUCCESSOR_HOOKS.isdisjoint(vars(self.successors))
            and type(state) is SimState
            and "_inspect" not in vars(state)
            and "_inspect_getattr" not in vars(state)
            and type(state.registers) in (TopListPagesMemory, DefaultMemory)
            and type(state.scratch) is SimStateScratch
            and type(state.history) is SimStateHistory
            and type(state.regs) is SimRegNameView
            and type(state.solver) is SimSolver
            and type(state.options) is SimStateOptions
            and _SLOW_EXIT.isdisjoint(state.options._options)
            and not state._is_java_project
            and not (getattr(state.project, "manage_callstack", True) and state.has_plugin("callstack"))
            and not has_external_breakpoints(state)
            and (ip := state.arch.registers.get("ip")) is not None
            and _executor().finish(self, expr, jumpkind, ip)
        ):
            return None
        return super()._perform_vex_defaultexit(expr, jumpkind)

    def _typed_memory(self, addr, action, condition, op):
        # The ListPage stack calls InspectMixin immediately after normalizing
        # data, actions and sizes. Keep inspection and everything below it
        # when a callback can replace the address, size or value.
        if not self._native_block or action is not None or condition is not None or type(addr) not in (int, BV):
            return None
        mem = self.state.memory
        if (
            type(mem) is not TopListPagesMemory
            or mem.id != "mem"
            or not _register_chain(type(mem), op)[0]
            or op in vars(mem)
            or "_constrain_underconstrained_index" in vars(mem)
            or o.AUTO_REFS in self.state.options
            or o.UNDER_CONSTRAINED_SYMEXEC in self.state.options
        ):
            return None
        return mem

    def _direct_address(self, mem, addr, inspect, event):
        """A literal address needs no concretization. Keep the full path for listeners and overrides."""
        state = self.state
        if (
            (inspect and state.supports_inspect and _idle_inspector(state, event) is None)
            or type(state) is not SimState
            or not _MEMORY_EVENTS.isdisjoint(vars(state))
            or ("_load_one_addr" if event == "mem_read" else "_store_one_addr") in vars(mem)
        ):
            return None
        if type(addr) is int:
            return addr
        if type(addr) is BV and type(state.solver) is SimSolver and _SOLVER_HOOKS.isdisjoint(vars(state.solver)):
            return addr._unannotated_bvv
        return None

    def _load_vex_memory(self, addr, ty, endness, action, inspect, condition):
        if (
            "_ty_to_bytes" not in vars(self)
            and (mem := self._typed_memory(addr, action, condition, "load")) is not None
        ):
            size = _type_bits(ty) // 8
            concrete = self._direct_address(mem, addr, inspect, "mem_read")
            if concrete is not None:
                state = self.state
                notify = inspect and state.supports_inspect
                if notify:
                    state._inspect(
                        "mem_read",
                        BP_BEFORE,
                        mem_read_address=addr,
                        mem_read_length=size,
                        mem_read_condition=None,
                        mem_read_endness=endness,
                        mem_read_expr=None,
                    )
                result = PagedMemoryMixin.load(
                    mem, concrete, size, endness=endness, action=None, inspect=inspect, condition=None
                )
                if notify:
                    # A page miss may install a listener during the read.
                    state._inspect(
                        "mem_read",
                        BP_AFTER,
                        mem_read_expr=result,
                        mem_read_address=addr,
                        mem_read_length=size,
                        mem_read_condition=None,
                        mem_read_endness=endness,
                    )
                    return state._inspect_getattr("mem_read_expr", result)
                return result
            return InspectMixin.load(
                mem, addr, size, endness=endness, action=None, inspect=inspect, condition=None, fallback=None
            )
        return super()._load_vex_memory(addr, ty, endness, action, inspect, condition)

    def _store_vex_memory(self, addr, data, endness, action, inspect, condition):
        if (
            type(data) is BV
            and (bits := len(data)) > 0
            and bits % 8 == 0
            and (mem := self._typed_memory(addr, action, condition, "store")) is not None
            and "_convert_to_ast" not in vars(mem)
            and o.SIMPLIFY_MEMORY_WRITES not in self.state.options
        ):
            size = bits // 8
            state = self.state
            if (
                (concrete := self._direct_address(mem, addr, inspect, "mem_write")) is not None
                and o.MEMORY_SYMBOLIC_BYTES_MAP not in state.options
                and o.REVERSE_MEMORY_NAME_MAP not in state.options
                and o.REVERSE_MEMORY_HASH_MAP not in state.options
            ):
                notify = inspect and state.supports_inspect
                if notify:
                    state._inspect(
                        "mem_write",
                        BP_BEFORE,
                        mem_write_address=addr,
                        mem_write_length=size,
                        mem_write_expr=data,
                        mem_write_condition=None,
                        mem_write_endness=endness,
                    )
                # Preserve dirty ranges, write permissions and copy-on-write page ownership.
                DirtyAddrsMixin.store(mem, concrete, data, size, endness=endness, action=None, inspect=inspect)
                if notify:
                    state._inspect(
                        "mem_write",
                        BP_AFTER,
                        mem_write_address=addr,
                        mem_write_length=size,
                        mem_write_expr=data,
                        mem_write_condition=None,
                        mem_write_endness=endness,
                    )
                return None
            return InspectMixin.store(
                mem, addr, data, size, endness=endness, action=None, inspect=inspect, condition=None
            )
        return super()._store_vex_memory(addr, data, endness, action, inspect, condition)

    def _put_slow(self, offset, data):
        self._perform_vex_stmt_Put(self._handle_vex_const(pyvex.const.U32(offset)), data)

    def _fast_expr(self, expr):
        kind = type(expr)
        if kind is RdTmp or kind is DataSensitiveRdTmp:
            temps = self.state.scratch.temps
            tmp = expr.tmp
            if 0 <= tmp < len(temps) and (value := temps[tmp]) is not None:
                return value
            # Let scratch report missing temporaries as usual.
        elif kind is Const:
            con = expr.con
            value = con.value
            if type(value) is int and (literal := _constant(con.type, value)) is not None:
                return literal
        elif kind is Get and expr.offset >= 0:
            size = _register_bytes(expr.ty)
            if size is not None:
                return PagedMemoryMixin._read_register(self.state.registers, expr.offset, size)
        elif (
            kind is Binop
            and len(expr.args) == 2
            and (operation := _BINARY.get(expr.op)) is not None
            and (builtin := irop._builtin_operations.get(expr.op)) is not None
            and irop.operations.get(expr.op) is builtin
        ):
            width, method = operation
            # Keep the per-expression callbacks, including constant propagation.
            a = self._handle_vex_expr(expr.args[0])
            b = self._handle_vex_expr(expr.args[1])
            if type(a) is BV and type(b) is BV and len(a) == len(b) == width:
                try:
                    return method(a, b)
                except (TypeError, ValueError, SimValueError, claripy.ClaripyError):
                    pass
            return self._perform_vex_expr_Op(expr.op, [a, b])
        return self._vex_expr_handlers[expr.tag_int](expr)

    def _handle_vex_stmt(self, stmt):
        if not self._fast_block:
            return super()._handle_vex_stmt(stmt)
        kind = type(stmt)
        if kind not in _FAST_STATEMENTS:
            return super()._handle_vex_stmt(stmt)
        scratch = self.state.scratch
        scratch.stmt_idx = self.stmt_idx
        try:
            if kind is IMark:
                return heavy.HeavyVEXMixin._handle_vex_stmt_IMark(self, stmt)
            data = self._handle_vex_expr(stmt.data)
            if kind is WrTmp:
                scratch.temps[stmt.tmp] = data
            elif type(data) is BV and stmt.offset >= 0 and (bits := len(data)) and bits % 8 == 0:
                PagedMemoryMixin._write_register(self.state.registers, stmt.offset, data, bits // 8)
            else:
                self._put_slow(stmt.offset, data)
        except SimError:
            if self._check_errored_stmt(stmt) is raiseme:
                raise
        return None
