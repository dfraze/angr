from typing import Any

def syntactically_dead_batch(blocks: list[Any], sp_offset: int, sp_size: int) -> list[list[int] | None]:
    """Return dead statement indices per block in input order. None requests the Python fallback for one block."""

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
