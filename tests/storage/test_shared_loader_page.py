from __future__ import annotations

import gc
import pickle
from unittest.mock import MagicMock, patch

import angr
from angr.misc import PicklableLock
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
