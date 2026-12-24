from collections.abc import Callable, Sequence
from typing import Any

from angr.rustylib import SegmentList
from angr.rustylib.function_core import FunctionCore, FunctionRows
from angr.rustylib.function_graph import FunctionGraph
from angr.rustylib.memory_data import MemoryDataStore
from angr.rustylib.recovery_functions import RecoveryFunctions
from angr.rustylib.vexlift import VexLifter

from .block import BlockScanner
from .graph import CfgGraph
from .scan import LoaderSnapshot

type BlockKey = tuple[int, int]

def bad_function_candidates(
    graph: CfgGraph,
    functions: RecoveryFunctions,
    prologues: set[int],
    symbols: set[int] | frozenset[int],
    limit: int,
    checks: tuple[BlockScanner, MemoryDataStore, SegmentList, set[int]] | None = None,
) -> tuple[list[int], list[tuple[int, list[tuple[BlockKey, int]]]]]:
    """Misaligned prologues and small function blocks to inspect for jumps to data."""

def add_alignment_prefix(graph: CfgGraph, old: int, size: int, unresolved: tuple[int, int]) -> int | None:
    """Insert and connect an alignment prefix, or return None for Python to handle the split."""

def eh_frame_candidates(graph: CfgGraph, addrs: list[int]) -> list[int]:
    """Keep potential exception-frame chunks in input order."""

def tail_jump_candidates(
    graph: CfgGraph, addrs: list[int] | RecoveryFunctions, seeds: set[int] | None = None
) -> list[int]:
    """Keep potential backward entry jumps in input order."""

class OverlapScan:
    """
    The two walks of CFGFast._remove_redundant_overlapping_blocks over the sorted node keys of a CfgGraph. Filters are
    evaluated against the graph when the walk reaches a key, so Python may mutate the graph between calls.
    """

    def __init__(
        self,
        graph: CfgGraph,
        hooked: set[int],
        plt_stubs: set[int],
        syscall_from: int | None,
        is_syscall_addr: Callable[[int], bool] | None,
        is_arm: bool,
        function_alignment: int = 16,
        x86_snapshot: LoaderSnapshot | None = None,
        x86_64: bool = False,
    ) -> None: ...
    def prepare_heads(
        self, scanner: BlockScanner, graph: CfgGraph, functions: RecoveryFunctions, stop_points: set[int]
    ) -> None: ...
    def next_head(self, graph: CfgGraph, functions: Any) -> tuple[int, int, int | None] | None:
        """
        The next function head that is not a PLT stub, hook or syscall and has no incoming call edge: (addr, node id,
        length of the leading nops). The length is None if the block must be lifted to find it.
        `functions` is a RecoveryFunctions store or any container of function addresses.
        """

    def next_split(
        self,
        graph: CfgGraph,
        functions: RecoveryFunctions,
        lifter: VexLifter,
        hooks: dict,
        appended: dict[int, BlockKey],
    ) -> tuple[int, int, int | None] | None:
        """Apply ordinary x86 suffix edits up to the next head that needs Python."""

    def aligned_suffix(
        self,
        graph: CfgGraph,
        functions: RecoveryFunctions,
        lifter: VexLifter,
        hooks: dict,
        head: tuple[int, int, int | None],
    ) -> BlockKey | None:
        """Duplicate a known padded head's suffix, or defer to the Python splitter."""

    def replace_padding(
        self, graph: CfgGraph, views: dict, a: BlockKey, b: BlockKey, unresolved: tuple[int, int]
    ) -> bool | None:
        """Shrink a head without live views. Return its x87 contribution or None for the general path."""

    def append_keys(self, keys: list[BlockKey]) -> None:
        """Add the keys of the nodes created during the first walk."""

    def next_unhandled_overlap(
        self,
        graph: CfgGraph,
        model: Any,
        manager: Any,
        jumps: dict,
        views: dict,
        unresolved: tuple[int, int],
        tracks_x87: bool,
    ) -> tuple[BlockKey, BlockKey, bool | None] | None:
        """Apply ordinary prefix edits up to the next overlap that needs Python."""

    def next_overlap(self, graph: CfgGraph) -> tuple[BlockKey, BlockKey, bool | None] | None:
        """
        The next pair of overlapping blocks (a, b, big_nop) that needs Python; call resolve() before asking for the
        next one. big_nop tells whether the bytes between a and b are all nops (None: lift them to find out).
        """

    def resolve(self, b_removed: bool) -> None:
        """b was removed (a stays the current block), or a moves on to b."""

X86_NOPS: list[bytes]
"""The x86 nop encodings on which pyvex and capstone agree; the overlap pass classifies them without lifting."""

def x86_leading_nop_len(bytes: bytes, max_size: int, is_64: bool) -> int | None:
    """The nop length the overlap pass computes for a block of at most max_size bytes, if the bytes decide it."""

def x86_all_nops(bytes: bytes, is_64: bool) -> bool | None:
    """Whether capstone decodes the bytes into nothing but nops, if the bytes decide it."""

def x86_alignment_verdicts(
    snapshot: LoaderSnapshot,
    cfg_graph: CfgGraph,
    graphs: Sequence[FunctionGraph | FunctionCore | int],
    is_64: bool,
    scanner: BlockScanner | None = None,
    hooks: set[int] | None = None,
    rows: FunctionRows | None = None,
) -> list[bool | None]:
    """
    The verdicts of CFGBase.mark_function_alignments() for single-block x86 functions, from the bytes, the
    CFG nodes and the function graphs: True (an alignment), False (not one), or None when only lifting can tell.
    """

def release_freed_heap() -> bool:
    """
    Ask the allocator to return freed heap memory to the operating system. Returns whether it did anything. Only
    glibc has this; elsewhere the function does nothing and returns False.
    """
