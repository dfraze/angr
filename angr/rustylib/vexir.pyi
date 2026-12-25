from collections.abc import Callable
from typing import Any

def _literal_flag_word(op: str, width: int, left: Any, right: Any) -> int | None: ...
def _vex_flag_word(name: str, left: Any, right: Any, previous: Any) -> int | None: ...
def _flag_parity(value: Any) -> Any | None: ...
def _pack_flags(width: int, flags: list[Any]) -> Any | None: ...

class _VMFlagCache:
    def get(self, helper: int, args: list[Any]) -> Any | None: ...
    def insert(self, helper: int, args: list[Any], result: Any) -> None: ...

class _VMExecutor:
    def finish(self, engine: Any, target: Any, jumpkind: str, ip: tuple[int, int]) -> bool:
        """Commit an unconditional concrete default exit or return False before changing state."""

    def run(
        self,
        engine: Any,
        statements: list[Any],
        after_expr: Callable[[Any, Any], Any] | None,
        midpoint: Callable[[int], None] | None,
    ) -> None:
        """Step the statement list of a private VM engine with optional expression postprocessing."""

def syntactically_dead_batch(blocks: list[Any], sp_offset: int, sp_size: int) -> list[tuple[list[int], bool] | None]:
    """Return dead indices and the live-out proof for each reduced body. None requests Python for one block."""

class IrBlock:
    """
    An owned, statement-level copy of a lifted VEX IRSB: statements 1:1 with ``pyvex.IRSB.statements``.
    """

    addr: int
    size: int
    jumpkind: str
    instructions: int
    instruction_addresses: list[int]

    def to_tuple(self) -> tuple[list[tuple[Any, ...]], Any, list[str]]:
        """``(statements, next, tyenv)`` as nested tuples; floats are given as their IEEE bits."""
