"""VEX dispatch shared by the VM explorer and its symbolizer."""

from __future__ import annotations

from functools import lru_cache

import pyvex

from angr import claripy
from angr import sim_options as o
from angr.engines.vex.claripy import irop
from angr.engines.vex.claripy.datalayer import _type_bits
from angr.engines.vex.data_sensitive import DataSensitiveRdTmp
from angr.engines.vex.heavy import heavy
from angr.engines.vex.heavy.actions import TrackActionsMixin
from angr.engines.vex.light.resilience import raiseme
from angr.errors import SimError, SimValueError
from angr.state_plugins.inspect import BP, SimInspector
from angr.state_plugins.scratch import SimStateScratch
from angr.storage.memory_mixins import DefaultMemory, TopListPagesMemory
from angr.storage.memory_mixins.fast_register_store import _LOAD_OPTIONS_READ, _OPTIONS_READ, _register_chain
from angr.storage.memory_mixins.paged_memory.paged_memory_mixin import PagedMemoryMixin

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

# These scalar operations have identical input and output widths. For two
# correctly sized BVs, SimIROp._op_mapped dispatches directly to this method.
_BINARY = {
    f"Iop_{op}{width}": (width, getattr(claripy.ast.BV, irop.operation_map[op]))
    for op in ("Add", "Sub", "Mul", "And", "Or", "Xor")
    for width in (8, 16, 32, 64)
}


@lru_cache(maxsize=4096)
def _constant(ty, n):
    return claripy.BVV(n, _type_bits(ty))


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


class VMFastpath:
    """
    Hoist the dispatch checks for temporary and register accesses out of the statement loop.

    Only the VM engines opt in. Memory operations, condition codes, exits
    and error handling still use the VEX engine. The analysis's own memory
    callbacks still fire. Any other breakpoint requires ordinary dispatch.
    """

    private_state = False
    _fast_block = False

    def _use_fast_dispatch(self):
        return self.private_state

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

    def _fast_expr(self, expr):
        kind = type(expr)
        if kind is pyvex.expr.RdTmp or kind is DataSensitiveRdTmp:
            temps = self.state.scratch.temps
            if 0 <= expr.tmp < len(temps) and (value := temps[expr.tmp]) is not None:
                return value
            # Let scratch report missing temporaries as usual.
        elif kind is pyvex.expr.Const:
            con = expr.con
            if type(con.value) is int and not con.type.startswith("Ity_F"):
                return _constant(con.type, con.value)
        elif kind is pyvex.expr.Get and expr.offset >= 0 and not expr.ty.startswith("Ity_F"):
            return PagedMemoryMixin.load(
                self.state.registers, expr.offset, _type_bits(expr.ty) // 8, condition=None, inspect=True, action=None
            )
        elif kind is pyvex.expr.Binop and len(expr.args) == 2 and (operation := _BINARY.get(expr.op)) is not None:
            width, method = operation
            # Keep the per-expression callbacks, including constant propagation.
            a = self._handle_vex_expr(expr.args[0])
            b = self._handle_vex_expr(expr.args[1])
            if type(a) is claripy.ast.BV and type(b) is claripy.ast.BV and len(a) == len(b) == width:
                try:
                    return method(a, b)
                except (TypeError, ValueError, SimValueError, claripy.ClaripyError):
                    pass
            return self._perform_vex_expr_Op(expr.op, [a, b])
        return self._vex_expr_handlers[expr.tag_int](expr)

    def _handle_vex_stmt(self, stmt):
        if not self._fast_block:
            return super()._handle_vex_stmt(stmt)
        if type(stmt) not in (pyvex.stmt.WrTmp, pyvex.stmt.Put, pyvex.stmt.IMark):
            return super()._handle_vex_stmt(stmt)
        scratch = self.state.scratch
        scratch.stmt_idx = self.stmt_idx
        try:
            if type(stmt) is pyvex.stmt.IMark:
                return heavy.HeavyVEXMixin._handle_vex_stmt_IMark(self, stmt)
            data = self._handle_vex_expr(stmt.data)
            if type(stmt) is pyvex.stmt.WrTmp:
                scratch.temps[stmt.tmp] = data
            elif type(data) is claripy.ast.BV and stmt.offset >= 0 and len(data) and len(data) % 8 == 0:
                PagedMemoryMixin.store(
                    self.state.registers, stmt.offset, data, size=len(data) // 8, inspect=True, action=None
                )
            else:
                self._perform_vex_stmt_Put(self._handle_vex_const(pyvex.const.U32(stmt.offset)), data)
        except SimError:
            if self._check_errored_stmt(stmt) is raiseme:
                raise
        return None
