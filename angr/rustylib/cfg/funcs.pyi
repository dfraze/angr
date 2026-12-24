from collections.abc import Callable, Container, Sequence
from typing import Any

from angr.rustylib.function_core import FunctionCore, FunctionIndex, FunctionRows
from angr.rustylib.function_graph import FunctionGraph, NodeKind
from angr.rustylib.recovery_functions import CallGraph, RecoveryFunctions

from .block import BlockScanner
from .graph import CfgGraph
from .scan import LoaderSnapshot

type BlockKey = tuple[int, int]
type NodeSpec = tuple[NodeKind, int, int, bool]

class TraversalKeys:
    def __len__(self) -> int: ...

class FunctionStarts:
    def add(self, item: FunctionEntry) -> None: ...
    def addresses(self) -> set[int]: ...
    def isdisjoint(self, adjusted: set[FunctionEntry]) -> bool: ...
    def as_set(self) -> set[FunctionEntry]: ...
    def unique_order(self, extra: set[FunctionEntry]) -> TraversalKeys | None: ...

class FunctionEntry:
    def __init__(self, addr: int, size: int, simprocedure_name: str | None) -> None: ...
    @property
    def addr(self) -> int: ...
    @property
    def size(self) -> int: ...
    @property
    def simprocedure_name(self) -> str | None: ...

class FunctionsBuilder:
    """
    CFGBase.make_functions() in Rust: blockaddr_to_funcaddr, _addr_to_funcaddr, and the traversal of
    _graph_bfs_custom/_graph_traversal_handler with the FunctionManager._add_* calls it makes. The new functions are
    kept in a private RecoveryFunctions store until functions() hands them over. The builder is also the
    blockaddr_to_funcaddr mapping that the Python helpers of make_functions() read and write.
    """

    def __init__(
        self,
        graph: CfgGraph,
        known: RecoveryFunctions,
        hooks: dict[int, int],
        syscall_from: int | None,
        is_syscall_addr: Callable[[int], bool],
        new_function: Callable[[int], tuple[bool, bool, bool | None, str]],
        snippet: Callable[[int, int | None, bool, int], NodeSpec | None],
        snapshot: LoaderSnapshot | None,
        same_section: Callable[[int, int], bool],
        is_arm: bool,
        skip_unmapped_addrs: bool,
    ) -> None: ...
    def __contains__(self, addr: int) -> bool: ...
    def __getitem__(self, addr: int) -> int: ...
    def __setitem__(self, addr: int, func: int) -> None: ...
    def __delitem__(self, addr: int) -> None: ...
    def __len__(self) -> int: ...
    def prepare_nonreturning_calls(self, views: dict[int, Any]) -> list[int]: ...
    def get(self, addr: int, default: int | None = None) -> int | None: ...
    def addr_to_funcaddr(self, addr: int) -> int:
        """CFGBase._addr_to_funcaddr()"""

    def add_predetermined(self, addr: int) -> None:
        """One iteration of the loop over predetermined_function_addrs in make_functions()."""

    def register_predetermined(self, addrs: set[int]) -> None: ...
    def add_predetermined_all(self, addrs: list[int]) -> None:
        """The loop over predetermined_function_addrs in make_functions()."""

    def call_destination_keys(self) -> list[tuple[int, int, str | None]]:
        """(addr, size, SimProcedure name) of the call destination nodes, in node order."""

    def map_thunk_targets(self, keys: list[BlockKey]) -> list[tuple[int, int, str | None]]:
        """
        The thunk loop of make_functions() over the function nodes with the given keys. A function node is a thunk
        as CFGBase._is_likely_function_thunk() decides. The jump target of each thunk is mapped to its known function
        when it is not mapped yet. Returns (addr, size, SimProcedure name) of the targets that were mapped.
        """

    def begin_irrational_starts(self, predetermined: set[int]) -> None:
        """Collect the function addresses that CFGBase._process_irrational_function_starts() walks in pairs."""

    def next_irrational_start(self, pos: int) -> tuple[int, int, int] | None:
        """
        The next pair of adjacent function addresses, at or after index ``pos``, that passes the checks of
        CFGBase._process_irrational_function_starts() before the first function is looked at as a Function: (index,
        first address, second address). The checks read the current CFG. None when no pair is left.
        """

    def traverse(
        self,
        starts: list[BlockKey] | set[FunctionEntry] | TraversalKeys,
        has_return: set[int],
        progress: Callable[[int], Any] | None = None,
    ) -> None:
        """_graph_bfs_custom() from each start in turn; progress(i) is called before each start."""

    def secondary_starts(self) -> tuple[list[BlockKey], bool]:
        """The secondary start nodes, sorted by address, and whether two of them share an address."""

    def function_node_keys(self, removed: set[int]) -> list[tuple[int, int, str | None]]:
        """
        (addr, size, SimProcedure name) of the CFG nodes, in node order, whose address is a known function or in
        removed.
        """

    def adjacent_candidates(self, predetermined: set[int]) -> list[tuple[int, int]]:
        """Filter merge candidates in the sorted sequence of non-hook, non-syscall functions."""

    def merge_candidates(self, pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """Adjacent functions whose first graph has one jump-out site transitioning to the second."""

    def merge_plans(
        self, scanner: BlockScanner, pairs: list[tuple[int, int]]
    ) -> dict[int, tuple[int, int, bool] | None]: ...
    def merge_blocks(self, first: int, second: int, joined: bool) -> None: ...
    def merge_predecessors(self, first: int, second: int) -> int:
        """Count qualifying live predecessors or return zero if any prevent the merge."""

    def update_entries(self, entries: set[FunctionEntry] | FunctionStarts, removed: set[int] | None = None) -> None: ...
    def register_thunk_targets(
        self, heads: set[FunctionEntry] | FunctionStarts, discovered: set[FunctionEntry]
    ) -> bool: ...
    def thunk_candidates(self, keys: list[BlockKey] | set[FunctionEntry] | FunctionStarts) -> list[BlockKey]:
        """Keep potential single-instruction thunks in input order."""

    def empty_functions(self) -> list[int]:
        """Addresses of the new functions without a startpoint."""

    def traversed_keys(self) -> list[BlockKey]: ...
    def updated_nonreturning(self) -> list[int]: ...
    def tail_calls(self) -> list[int]: ...
    def function_infos(self, start: int, count: int) -> list[tuple[int, dict[str, Any]]]:
        """Up to ``count`` of the info copies, in the order they were made and beginning with copy ``start``."""

    def take_functions(
        self, count: int
    ) -> list[tuple[int, FunctionGraph, bool, bool, bool | None, bool | None, dict[str, Any] | None]]:
        """
        Move the next ``count`` new functions out of the builder, in creation order: (addr, graph, is_syscall,
        is_simprocedure, is_plt or None, returning, last info copy or None). The list is empty when all are taken.
        The builder cannot traverse or map blocks after the first call.
        """

    def take_records(
        self,
        count: int,
        index: FunctionIndex,
        labels: dict[int, str],
        x87_funcs: dict[int, bool],
        prenormalize: bool,
        binary_name_of: Callable[[int], str | None],
        is_plt_of: Callable[[int], bool],
    ) -> (
        tuple[
            list[tuple[bytes, bytes]],
            list[int],
            list[tuple[int, FunctionGraph, bool, bool, bool | None, bool | None, dict[str, Any] | None]],
            list[int],
            list[int],
        ]
        | None
    ):
        """
        Like take_functions(), but the functions that are not hooked, not syscalls, and only have bool, int and str
        info values are returned as serialized records: (records as (LMDB key, serialized function), their addresses,
        the other functions as take_functions() returns them, the addresses of the records that are normalized, the
        addresses of the records that are PLT stubs). None when all are taken.

        The first call indexes the key functions of all info copies in ``index``. ``labels`` is ``dict(kb.labels)``
        and ``x87_funcs`` the dict of update_node_functions(). With ``prenormalize``, a record without blocks sharing
        an end address is stored as normalized. ``binary_name_of`` and ``is_plt_of`` are
        FunctionManager.get_binary_name_cached and FunctionManager.is_plt_cached.

        register_records() must be called before the next call.
        """

    def register_records(self, index: FunctionIndex, others: Sequence[FunctionCore]) -> None:
        """
        Register the functions of the last take_records() call in ``index``, in creation order, as
        FunctionManager._function_added() does. The addresses of the records are also added to the index.
        ``others`` are the Function objects of the functions that were not returned as records.
        """
    def new_functions[T](self, cls: type[T], manager: Any, labels: Container[int] | None = None) -> list[T]:
        """Build functions sharing their graphs with the builder."""

    def _take_functions[T](self, cls: type[T], manager: Any, labels: Container[int] | None = None) -> list[T]:
        """Transfer the builder's records to their final owners, consuming the records."""

    def _defer_functions(self, cls: type, manager: Any, labels: Container[int]) -> tuple[list[Any], int]: ...
    def _materialize_staged(self) -> list[Any]: ...
    def _stage_functions(self, cls: type, manager: Any, labels: Container[int]) -> list[Any]: ...
    def info_copies(self, skip_empty: bool = False) -> list[tuple[int, dict[str, Any]]]:
        """Return info copies in order, optionally omitting empty copies that have no effect."""

    def index_info_copies(self, index: FunctionIndex) -> dict[int, dict[str, Any] | bool]:
        """Index copies in order and return the last per address. A boolean represents a lone bp_as_gpr flag."""

    def _final_metadata(self, index: FunctionIndex, tracks_x87: bool, shared: dict) -> tuple[Any, dict[int, Any]]:
        """Assign node owners and return a shared default plus per-function overrides."""

    @staticmethod
    def register_functions(
        callgraph: CallGraph, index: FunctionIndex, data: dict, funcs: list, *, collect_empty: bool = False
    ) -> list[int] | None: ...
    @staticmethod
    def _register_staged(
        callgraph: CallGraph,
        index: FunctionIndex,
        data: dict,
        builder: FunctionsBuilder,
        cache: FunctionRows | None = None,
    ) -> list[int]: ...
    def take_callgraph(self) -> CallGraph:
        """Give up the callgraph of the new functions."""

    def update_node_function_map(self, tracks_x87: bool) -> dict[int, bool]:
        """Assign node owners as in update_node_functions and return x87 flags keyed by function address."""

    def update_node_functions(self, tracks_x87: bool = False) -> list[tuple[int, bool]]:
        """Set the function address of every CFG node whose address is mapped. With tracks_x87, return
        (function address, uses_x87_stack) of every function that has a node."""
