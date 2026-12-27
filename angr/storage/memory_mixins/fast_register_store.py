"""
A shortcut for the register writes of the VEX engine through the default memory stack.

`fast_register_store` handles a Put of a BV to a concrete register offset, which most store mixins forward
unchanged.
`fast_register_store` returns False when any store mixin could act differently, and callers fall back to the
normal store.
"""

from __future__ import annotations

from functools import cache
from typing import cast

from angr import claripy
from angr import sim_options as o
from angr.sim_state import SimState
from angr.state_plugins.inspect import BP_AFTER, BP_BEFORE, EventType, SimInspector
from angr.storage.memory_mixins.paged_memory.paged_memory_mixin import (
    _DEFAULT_EVENTS,
    PagedMemoryMixin,
    _stock_register_files,
)

# the store implementations in MRO order that `fast_register_store` reproduces
_EXPECTED_STORE_CHAIN = (
    "UnwrapperMixin",
    "NameResolutionMixin",
    "DataNormalizationMixin",
    "SimplificationMixin",
    "ActionsMixinHigh",
    "UnderconstrainedMixin",
    "SizeConcretizationMixin",
    "SizeNormalizationMixin",
    "InspectMixin",
    "AddressConcretizationMixin",
    "ActionsMixinLow",
    "ConditionalMixin",
    "ConvenientMappingsMixin",
    "DirtyAddrsMixin",
    "PagedMemoryMixin",
    "MemoryMixin",
)

# options that a layer above PagedMemoryMixin reads on a register store, except SIMPLIFY_REGISTER_WRITES
_OPTIONS_READ = (
    o.AUTO_REFS,
    o.MEMORY_SYMBOLIC_BYTES_MAP,
    o.REVERSE_MEMORY_NAME_MAP,
    o.REVERSE_MEMORY_HASH_MAP,
)


_EXPECTED_LOAD_CHAIN = (
    "UnwrapperMixin",
    "NameResolutionMixin",
    "DataNormalizationMixin",
    "ActionsMixinHigh",
    "UnderconstrainedMixin",
    "SizeConcretizationMixin",
    "SizeNormalizationMixin",
    "InspectMixin",
    "AddressConcretizationMixin",
    "ActionsMixinLow",
    "ConditionalMixin",
    "PagedMemoryMixin",
    "MemoryMixin",
)


@cache
def _register_chain(cls, operation):
    """Check the mixin order once per class and report whether inspect sees the original size."""
    from angr.storage.memory_mixins import DefaultMemory

    chain = tuple(k.__name__ for k in cls.__mro__ if operation in k.__dict__)
    expected = _EXPECTED_LOAD_CHAIN if operation == "load" else _EXPECTED_STORE_CHAIN
    early_inspect = cls is DefaultMemory
    if early_inspect:
        # DefaultMemory runs InspectMixin before size normalization. The list-page
        # stacks run it afterwards. Keep rejecting any other changes to the chain.
        expected = list(expected)
        expected.remove("InspectMixin")
        expected.insert(expected.index("ActionsMixinHigh"), "InspectMixin")
        expected = tuple(expected)
    return chain == expected and PagedMemoryMixin in cls.__mro__, early_inspect


def fast_register_store(state, offset, data, inspect=True, *, size=None) -> bool:
    """
    Run `state.registers.store(offset, data, size=size, action=None, inspect=inspect)` for an int or BVV offset and a BV.
    Return False and do nothing when the shortcut does not apply.
    """
    mem = state.registers
    if type(offset) is int:
        concrete_offset = offset
    elif type(offset) is claripy.ast.BV and offset.op == "BVV":
        # the inspect events still receive the AST of the offset
        concrete_offset = offset.args[0]
    else:
        return False
    if concrete_offset < 0 or type(data) is not claripy.ast.BV:
        return False
    supported, early_inspect = _register_chain(type(mem), "store")
    if not supported or mem.category != "reg":
        return False
    bits = len(data)
    byte_width = state.arch.byte_width
    if (
        bits == 0
        or bits % byte_width != 0
        or (size is not None and (type(size) is not int or size * byte_width != bits))
    ):
        return False
    options = state.options
    for opt in _OPTIONS_READ:
        if opt in options:
            return False

    if o.SIMPLIFY_REGISTER_WRITES in options:
        # we simplify the value here because the size and inspect layers must see the simplified value
        data = state.solver.simplify(data)
        if type(data) is not claripy.ast.BV:
            return False
        bits = len(data)
        if bits == 0 or bits % byte_width != 0:
            return False
    length = size if early_inspect else bits // byte_width
    size = bits // byte_width
    events = inspect and state.supports_inspect
    if events:
        inspector = state.inspect

        # a breakpoint may rewrite the store, so we leave this case to InspectMixin
        if type(inspector) is not SimInspector or inspector._breakpoints.get("reg_write"):
            return False
        state._inspect(
            "reg_write",
            BP_BEFORE,
            reg_write_offset=offset,
            reg_write_length=length,
            reg_write_expr=data,
            reg_write_condition=None,
            reg_write_endness=None,
        )

    # DirtyAddrsMixin passes these arguments to PagedMemoryMixin
    PagedMemoryMixin._write_register(mem, concrete_offset, data, size, inspect)

    if events:
        state._inspect(
            "reg_write",
            BP_AFTER,
            reg_write_offset=offset,
            reg_write_length=length,
            reg_write_expr=data,
            reg_write_condition=None,
            reg_write_endness=None,
        )
    return True


# options a layer above PagedMemoryMixin reads on a register load
_LOAD_OPTIONS_READ = (o.AUTO_REFS, o.AST_DEPS)

NO_FAST_LOAD = object()

_REGISTER_READ_HOOKS = frozenset(("load", "_load_one_addr", "_constrain_underconstrained_index"))


def load_register(state, offset, size) -> claripy.ast.BV:
    """Read exactly as `state.registers.load(offset, size)`, including the default event policy."""
    mem = state.registers
    if (
        type(state) is SimState
        and type(offset) is int
        and type(size) is int
        and size > 0
        and type(mem) in _stock_register_files()
        # A listener always needs the full mixin chain. Check it before
        # scanning instance overrides, options and the storage layout.
        and (
            not state.supports_inspect
            or (type(inspector := state.inspect) is SimInspector and not inspector._breakpoints.get(EventType.REG_READ))
        )
        and _REGISTER_READ_HOOKS.isdisjoint(vars(mem))
        and "_inspect" not in vars(state)
        and "_inspect_getattr" not in vars(state)
    ):
        value = fast_register_load(state, offset, size, events=_DEFAULT_EVENTS)
        if value is not NO_FAST_LOAD:
            return cast("claripy.ast.BV", value)
    return mem.load(offset, size)


def fast_register_load(state, offset, size, inspect=True, *, events: object = True):
    """
    Run `state.registers.load(offset, size, action=None, inspect=inspect)` for an int or BVV offset and an int
    size. Return NO_FAST_LOAD and do nothing when the shortcut does not apply.
    """
    mem = state.registers
    if type(offset) is int:
        concrete_offset = offset
    elif type(offset) is claripy.ast.BV and offset.op == "BVV":
        concrete_offset = offset.args[0]
    else:
        return NO_FAST_LOAD
    if (
        type(size) is not int
        or concrete_offset < 0
        or not _register_chain(type(mem), "load")[0]
        or mem.category != "reg"
    ):
        return NO_FAST_LOAD
    options = state.options
    for opt in _LOAD_OPTIONS_READ:
        if opt in options:
            return NO_FAST_LOAD

    notify = inspect and state.supports_inspect
    if notify:
        inspector = state.inspect

        # a breakpoint may supply or rewrite the value, so we leave this case to InspectMixin
        if type(inspector) is not SimInspector or inspector._breakpoints.get("reg_read"):
            return NO_FAST_LOAD
        state._inspect(
            "reg_read",
            BP_BEFORE,
            reg_read_offset=offset,
            reg_read_length=size,
            reg_read_condition=None,
            reg_read_endness=None,
            reg_read_expr=None,
        )

    # ConditionalMixin passes these arguments to PagedMemoryMixin
    r = PagedMemoryMixin._read_register(mem, concrete_offset, size, inspect, events)

    if notify:
        state._inspect(
            "reg_read",
            BP_AFTER,
            reg_read_expr=r,
            reg_read_offset=offset,
            reg_read_length=size,
            reg_read_condition=None,
            reg_read_endness=None,
        )
    return r
