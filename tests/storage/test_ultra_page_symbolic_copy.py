"""Symbolic object ownership after copying a page for a concrete write."""

from __future__ import annotations

import pickle

from angr import SimState, claripy
from angr.storage.memory_mixins.paged_memory.pages.ultra_page import UltraPage
from tests.common import minimal_project


def _fork():
    original = SimState(project=minimal_project("AMD64"), mode="symbolic")
    x = claripy.BVS("original", 32)
    original.memory.store(0x4000, x)
    child = original.copy()
    child.memory.store(0x4020, b"A")
    assert original.memory._pages[4] is not child.memory._pages[4]
    return original, child, x


def test_writes_to_either_branch_and_siblings_are_private():
    parent, child, x = _fork()
    other = child.copy()
    other.memory.store(0x4020, b"B")
    a, b, c = (s.memory._pages[4] for s in (parent, child, other))
    assert a._symbolic_data is b._symbolic_data is c._symbolic_data

    first = claripy.BVS("first", 32)
    parent.memory.store(0x4000, first)
    assert parent.memory.load(0x4000, 4) is first
    assert child.memory.load(0x4000, 4) is x
    assert other.memory.load(0x4000, 4) is x
    assert a._symbolic_data is not b._symbolic_data

    middle = claripy.BVS("middle", 16)
    child.memory.store(0x4001, middle)
    assert child.memory.load(0x4001, 2) is middle
    assert b._get_object(3, 0x4000).object is x
    assert other.memory.load(0x4000, 4) is x
    assert set(child.memory.changed_bytes(other.memory)) == {0x4001, 0x4002, 0x4020}


def test_filling_an_uninitialized_read_is_a_symbolic_write():
    parent, child, x = _fork()
    before, after = (s.memory._pages[4] for s in (parent, child))
    assert before._get_object(0x40, 0x4000) is None
    child.memory.load(0x4040, 4)
    assert after._get_object(0x40, 0x4000) is not None
    assert before._get_object(0x40, 0x4000) is None
    assert parent.memory.load(0x4000, 4) is x


def test_public_mapping_cannot_mutate_siblings_or_future_copies():
    parent, child, x = _fork()
    exposed = parent.memory._pages[4].symbolic_data
    assert exposed is parent.memory._pages[4].symbolic_data
    saved = parent.memory._pages[4].copy({})
    exposed.clear()
    assert saved.symbolic_data[0].object is x
    assert child.memory.load(0x4000, 4) is x
    empty = UltraPage()
    empty.symbolic_data.update(saved.symbolic_data)
    assert not UltraPage().symbolic_data


def test_copy_and_pickle_preserve_shared_index_isolation():
    parent, child, x = _fork()
    a, b = (s.memory._pages[4] for s in (parent, child))
    first, second = pickle.loads(pickle.dumps((a, b)))
    assert first._symbolic_data is second._symbolic_data
    second.symbolic_data.clear()
    assert first.symbolic_data[0].object.hash() == x.hash()
    assert a._get_object(0, 0x4000).object is x
    # Restore the format used before lazy copies.
    old = UltraPage()
    old.__setstate__({"symbolic_data": first.symbolic_data})
    assert old.symbolic_data is first.symbolic_data
    assert old._get_object(0, 0x4000).object.hash() == x.hash()


def test_replacement_detaches_the_symbolic_index():
    parent, child, x = _fork()
    replacement = claripy.BVS("replacement", 32)
    page = child.memory._pages[4]
    page.replace_all_with_offsets([0, 1, 2, 3], x, replacement, memory=child.memory)
    assert child.memory.load(0x4000, 4) is replacement
    assert parent.memory.load(0x4000, 4) is x
    assert set(child.memory.changed_bytes(parent.memory)) == {0x4000, 0x4001, 0x4002, 0x4003, 0x4020}
