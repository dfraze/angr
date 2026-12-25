from typing import Any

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
