"""Bounded solver queries for callers that discard the values at the limit."""

from __future__ import annotations


def eval_for_cardinality(solver, expr, limit):
    """Return the usual solutions below the limit, or arbitrary distinct witnesses at the limit."""
    from angr.state_plugins.solver import SimSolver

    # Preserve custom solvers and patched evaluation methods, including
    # overrides that do not accept the private keyword.
    if (
        getattr(solver.eval_upto, "__func__", None) is SimSolver.eval_upto
        and getattr(solver._eval, "__func__", None) is SimSolver._eval
    ):
        return solver.eval_upto(expr, limit, _cardinality_only=True)
    return solver.eval_upto(expr, limit)
