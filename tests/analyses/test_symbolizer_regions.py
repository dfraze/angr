"""The native symbolizer scans must match the original NetworkX traversals."""

from __future__ import annotations

import random

import networkx
import pytest

from angr.analyses.symbolizer.symbolizer import Symbolizer
from angr.rustylib.graph_utils import symbolizer_regions


def _compare(graph, start):
    analysis = Symbolizer.__new__(Symbolizer)
    expected_edges = analysis.back_edges_from_start(graph, start)
    expected_once = analysis._nodes_visited_once(graph)
    edges, once = symbolizer_regions(graph._succ, start, True)
    assert edges == expected_edges
    assert set(once) == expected_once
    assert len(once) == len(expected_once)
    assert symbolizer_regions(graph._succ, start, False) == (expected_edges, [])


def test_loop_entries():
    # The first child of 0 determines the back edge. Component 9 is
    # unreachable from the start but its descendants still need inputs.
    graph = networkx.DiGraph()
    graph.add_edges_from([(0, 3), (0, 1), (1, 3), (3, 1), (3, 5), (9, 9), (9, 10)])
    graph.add_node(8)
    edges, once = symbolizer_regions(graph._succ, 0, True)
    assert edges == [(1, 3)]
    assert set(once) == {0, 8}
    for start in graph:
        _compare(graph, start)


def test_randomized_regions():
    rng = random.Random(0xB10C)
    for size in range(1, 81):
        graph = networkx.DiGraph()
        graph.add_nodes_from(range(size))
        graph.add_edges_from((rng.randrange(size), rng.randrange(size)) for _ in range(rng.randrange(3 * size)))
        _compare(graph, rng.randrange(size))


def test_large_regions():
    # Above the worker threshold, also long enough to detect recursive DFS.
    graph = networkx.path_graph(10_000, create_using=networkx.DiGraph)
    _compare(graph, 0)
    graph.add_edges_from([(4095, 4095), (8192, 512), (6400, 2048)])
    _compare(graph, 0)
    _compare(graph, 6000)


def test_invalid_region_inputs():
    with pytest.raises(KeyError):
        symbolizer_regions({0: {}}, 1, True)
    with pytest.raises(KeyError):
        symbolizer_regions({0: {1: None}}, 0, True)
