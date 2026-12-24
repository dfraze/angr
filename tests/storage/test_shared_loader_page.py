from __future__ import annotations

import gc
import pickle
import weakref
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from unittest.mock import MagicMock, patch

import pytest

import angr
from angr.misc import PicklableLock
from angr.rustylib import _SharedPageTable
from angr.storage.memory_mixins.paged_memory.pages import UltraPage


def test_loader_page_detaches_on_every_first_write():
    project = angr.load_shellcode(b"\x90" * 0x1000, arch="amd64", load_address=0x1000)
    state = project.factory.blank_state()
    assert state.memory.load(0x1000, 1).concrete_value == 0x90
    page = state.memory._pages[1]

    # This page always has an external owner. Taking a lock per state copy is unnecessary.
    with patch.object(page, "lock", MagicMock()) as lock:
        left, right = state.copy(), state.copy()
        assert left.memory._pages[1] is right.memory._pages[1] is page
        right.memory.unmap_region(0x1000, 0x1000)
        left.memory.store(0x1000, b"A")
        state.memory.store(0x1001, b"B")
        lock.__enter__.assert_not_called()

    assert project.loader.memory.load(0x1000, 2) == b"\x90\x90"
    assert state.memory.load(0x1000, 2).concrete_value == 0x9042
    assert left.memory.load(0x1000, 2).concrete_value == 0x4190
    assert set(left.memory.changed_bytes(state.memory)) == {0x1000, 0x1001}

    # A detached page is writable in place again until its state branches.
    private = left.memory._pages[1]
    left.memory.store(0x1001, b"C")
    assert left.memory._pages[1] is private
    fork = left.copy()
    fork.memory.store(0x1001, b"D")
    assert fork.memory._pages[1] is not private
    assert left.memory.load(0x1000, 2).concrete_value == 0x4143
    assert fork.memory.load(0x1000, 2).concrete_value == 0x4144


def test_short_literals_track_current_bytes_width_and_byte_order():
    project = angr.load_shellcode(b"\x01" + bytes(31), arch="amd64", load_address=0x1000)
    state = project.factory.blank_state()
    child = state.copy()
    for width in (1, 2, 3, 4, 8, 16, 17):
        value = state.memory.load(0x1000, width, endness="Iend_LE")
        assert len(value) == width * 8 and value.concrete_value == 1
        assert state.memory.load(0x1000, width, endness="Iend_BE").concrete_value == 1 << (8 * (width - 1))

    for value in (2, 0xFF, 0x100, 1, 0):
        child.memory.store(0x1000, value, size=4, endness="Iend_LE")
        assert child.memory.load(0x1000, 4, endness="Iend_LE").concrete_value == value
        assert state.memory.load(0x1000, 4, endness="Iend_LE").concrete_value == 1


def test_shared_page_subclasses_keep_ownership_hooks():
    calls = []

    class TrackedPage(UltraPage):
        def acquire_shared(self):
            calls.append("acquire")
            super().acquire_shared()

        def release_shared(self):
            calls.append("release")
            super().release_shared()

    project = angr.load_shellcode(b"\x90", arch="amd64", load_address=0x1000)
    state = project.factory.blank_state()
    page = TrackedPage.new_from_shared(bytes(0x1000), memory=state.memory)
    state.memory._pages[2] = page
    clone = state.memory.copy({})
    assert clone._pages[2] is page
    assert calls == ["acquire"]
    del clone
    gc.collect()
    assert calls == ["acquire", "release"]


def test_private_page_lock_round_trip_and_hooks():
    project = angr.load_shellcode(b"X", arch="amd64")
    state = project.factory.blank_state()
    state.memory.store(0x2000, b"A")
    page = state.memory._pages[2]
    lock = pickle.loads(pickle.dumps(page.lock))
    assert type(lock) is PicklableLock
    page.lock = lock
    page.acquire_shared()
    assert page.refcount == 2
    page.release_shared()
    assert page.acquire_unique() is page
    assert page.refcount == 1 and not lock.locked()

    counts = []

    class TrackedLock(PicklableLock):
        def __enter__(self):
            counts.append(page.refcount)
            return super().__enter__()

    page.lock = TrackedLock()
    page.acquire_shared()
    page.release_shared()
    assert page.acquire_unique() is page
    assert counts == [1, 2, 1]


def _loaded_state(count=64):
    project = angr.load_shellcode(b"A" * (96 * 0x1000), arch="X86", load_address=0x400000)
    state = project.factory.blank_state()
    for i in range(count):
        assert state.memory.load(0x400000 + 0x1000 * i, 1).concrete_value == 65
    return state


def test_page_table_forks_preserve_ownership_and_unmaps():
    parent = _loaded_state()
    parent.memory.store(0x800000, b"B")
    shared = parent.memory._pages[0x400]
    private = parent.memory._pages[0x800]
    child = parent.copy()
    assert isinstance(child.memory._page_table, _SharedPageTable)
    assert child.memory._get_page(0x400, False) is shared and shared.refcount is None
    assert child.memory._get_page(0x800, False) is private and private.refcount == 2
    child.memory.unmap_region(0x401000, 0x1000)
    child.memory.unmap_region(0x800000, 0x1000)
    assert private.refcount == 1
    grandchild = child.copy()
    assert grandchild.memory._page_table[0x401] is None
    assert 0x401000 not in grandchild.memory and 0x800000 not in grandchild.memory
    assert grandchild.memory.load(0x444000, 1).concrete_value == 65  # absent, still consult the loader
    grandchild.memory.map_region(0x401000, 0x1000, 3, init_zero=True)
    grandchild.memory.store(0x400000, b"C")
    assert grandchild.memory.load(0x401000, 1).concrete_value == 0
    assert grandchild.memory.load(0x400000, 1).concrete_value == 67
    assert child.memory._get_page(0x400, False) is shared
    assert child.memory._page_table[0x401] is None
    assert parent.memory.load(0x401000, 1).concrete_value == 65
    assert parent.memory.load(0x800000, 1).concrete_value == 66


def test_page_table_growth_preserves_key_order_and_dictionary_aliases():
    parent = _loaded_state()
    original = parent.memory._pages
    original[0x401] = None
    child = parent.copy()
    original.pop(0x400)
    assert child.memory._get_page(0x400, False).refcount is None
    child.memory.store(0x402000, b"X")
    for number in range(0x44F, 0x43F, -1):
        child.memory.load(number * 0x1000, 1)
    # This fork can fold the newly loaded read-only pages into its backing.
    grandchild = child.copy()
    table = grandchild.memory._page_table
    assert isinstance(table, _SharedPageTable)
    assert table.private_values() == [None, child.memory._get_page(0x402, False)]
    pages = grandchild.memory._pages
    assert type(pages) is dict and pages is grandchild.memory._pages
    assert list(pages) == [*range(0x400, 0x440), *range(0x44F, 0x43F, -1)]
    assert pages[0x401] is None and pages[0x402].refcount == 2
    del pages[0x401]
    assert grandchild.memory.load(0x401000, 1).concrete_value == 65
    grandchild.memory.store(0x402000, b"Y")
    assert pages[0x402] is grandchild.memory._get_page(0x402, False)
    assert child.memory._page_table[0x401] is None
    assert child.memory.load(0x402000, 1).concrete_value == 88
    assert child.memory._get_page(0x402, False).refcount == 1


def test_page_table_serializes_as_a_plain_dictionary():
    state = _loaded_state().copy()
    state.memory.store(0x420000, b"X")
    state.memory.unmap_region(0x410000, 0x1000)
    snapshot = state.memory.__getstate__()
    assert "_page_table" not in snapshot and type(snapshot["_pages"]) is dict
    assert snapshot["_pages"][0x410] is None
    restored = pickle.loads(pickle.dumps(state))
    assert isinstance(state.memory._page_table, _SharedPageTable)
    assert type(restored.memory._page_table) is dict
    assert 0x410000 not in restored.memory
    assert restored.memory.load(0x420000, 1).concrete_value == 88
    assert restored.memory.load(0x400000, 1).concrete_value == 65
    assert isinstance(restored.copy().memory._page_table, _SharedPageTable)


def test_page_table_keeps_custom_pages_and_small_or_private_maps_on_dict_path():
    class CustomPage(UltraPage):
        def acquire_shared(self):
            acquired.append(self)
            super().acquire_shared()

    acquired = []
    state = _loaded_state(63)
    assert type(state.memory.copy({})._page_table) is dict
    custom = CustomPage.new_from_shared(bytes(0x1000), memory=state.memory)
    state.memory._pages[0x800] = custom
    clone = state.memory.copy({})
    assert type(clone._page_table) is dict and acquired == [custom]
    for i in range(63):
        state.memory.store(0x400000 + i * 0x1000, b"B")
    assert type(state.memory.copy({})._page_table) is dict
    assert acquired == [custom, custom]


def test_page_table_cycle_collection_preserves_live_siblings():
    state = _loaded_state().copy()
    memory = state.memory.copy({})
    memory.set_state(state)
    page = memory._get_page(0x400, True)
    page.owner = memory
    owner = weakref.ref(memory)
    assert gc.is_tracked(memory._page_table)
    del memory, page
    gc.collect()
    assert owner() is None
    assert state.memory.load(0x400000, 1).concrete_value == 65


def test_page_ownership_pickle_uses_original_fields_without_publishing_a_lock():
    state = _loaded_state(1)
    state.memory.store(0x800000, b"X")
    for page in state.memory._pages.values():
        assert "lock" not in vars(page)
        snapshot = page.__getstate__()
        assert snapshot["refcount"] == page.refcount
        assert type(snapshot["lock"]) is PicklableLock
        assert "_owners" not in snapshot
        restored = pickle.loads(pickle.dumps(page))
        assert restored.refcount == page.refcount
        assert "lock" not in vars(page)
        assert not restored.lock.locked()
        with restored.lock, pytest.raises(TypeError, match="locked lock"):
            pickle.dumps(restored)

    original = state.memory._pages[0x800]
    original.acquire_shared()
    assert original.refcount == 2 and "lock" not in vars(original)
    detached = original.acquire_unique()
    assert original.refcount == detached.refcount == 1
    assert original is not detached and "lock" not in vars(detached)


def test_reading_page_lock_switches_all_owners_to_one_public_lock():
    state = _loaded_state(0)
    state.memory.store(0x800000, b"X")
    page = state.memory._pages[0x800]
    rendezvous = Barrier(8)

    def get_lock(_):
        page.acquire_shared()
        rendezvous.wait(timeout=10)
        lock = page.lock
        page.release_shared()
        return lock

    with ThreadPoolExecutor(max_workers=8) as workers:
        locks = list(workers.map(get_lock, range(8)))
    assert all(lock is page.lock for lock in locks)
    assert page.refcount == 1

    entered = Event()

    class ObservedLock(PicklableLock):
        def __enter__(self):
            entered.set()
            return super().__enter__()

    page.lock = ObservedLock()
    with ThreadPoolExecutor(max_workers=1) as workers:
        with page.lock._lock:
            future = workers.submit(page.acquire_shared)
            assert entered.wait(timeout=10)
            assert page.refcount == 1 and not future.done()
        future.result(timeout=10)
    assert page.refcount == 2
    page.release_shared()
    assert page.acquire_unique() is page
