from collections.abc import Callable
from typing import Any

from angr.rustylib.function_core import FunctionIndex, FunctionRows
from angr.rustylib.recovery_functions import CallGraph, RecoveryFunctions

from .jobs import ScanState
from .scan import LinearSweepState

class ReturnFacts:
    """Evaluate function exit sites with current callee statuses during the final returning pass."""

    def analyze(
        self,
        seeds: set[int],
        graph: CallGraph,
        get_function: Callable[[int], Any],
        determine: Callable[[Any, bool], bool | None],
        manager_and_class: tuple[Any, type] | None = None,
        *,
        get_record: Callable[[int], Any] | None = None,
        staged: tuple[dict, dict, FunctionRows] | None = None,
    ) -> tuple[list[int], list[int]]: ...

class ReturningAnalyzer:
    """
    CFGBase._analyze_function_features and _determine_function_returning over a RecoveryFunctions store, for the
    scan-time calls of CFGFast.
    """

    def __init__(
        self,
        scan: ScanState,
        store: RecoveryFunctions,
        sweep: LinearSweepState,
        sim_procedures: dict[int, Any],
        unresolvable_jump_target: int,
        unresolvable_call_target: int,
        syscall: tuple,
        syscall_returning: Callable[[int], bool | None],
    ) -> None:
        """
        :param unresolvable_jump_target: The address of UnresolvableJumpTarget.
        :param unresolvable_call_target: The address of UnresolvableCallTarget.
        :param syscall: How to tell which addresses syscall_from_addr can return a procedure for: ("never",),
                        ("userland", kernel_base, align, max_number), ("dict", handlers), ("callback",
                        is_syscall_addr) or ("always",).
        :param syscall_returning: `not NO_RET` of the syscall procedure at an address, or None.
        """

    def analyze(self, seeds: list[int], all_completed: bool) -> tuple[list[int], list[int]]:
        """
        One _analyze_function_features pass. Returning statuses are written to the store as they are determined.

        :return: (functions_return, functions_do_not_return)
        """
    def prepare_final(self, index: FunctionIndex) -> ReturnFacts | None: ...
