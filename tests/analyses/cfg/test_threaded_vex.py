"""Concurrency at the boundary between the Rust lifter and pyvex."""

from __future__ import annotations

import importlib.resources
import multiprocessing
import struct
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType
from unittest import mock

import pytest
import pyvex
from archinfo.arch_amd64 import ArchAMD64
from pyvex.lifting.libvex import _libvex_lock

import angr
from angr.rustylib.vexlift import VexLifter, deregister_all_readonly_regions, register_readonly_region

THREADED = hasattr(pyvex.pvc, "_vex_api_v1")


def _concurrent_lifter_startup():
    # Pause the first caller inside the one-time symbol lookup. The second
    # caller must release the GIL while waiting for the first to finish.
    files = importlib.resources.files
    rendezvous = threading.Barrier(2, timeout=10)

    class DelayedVex(ModuleType):
        def __getattr__(self, name):
            if THREADED and name == "_vex_api_v1":
                rendezvous.wait()
            return getattr(pyvex.pvc, name)

    def lookup(package, *args, **kwargs):
        if package == "pyvex":
            assert not THREADED, "the threaded API must use the already loaded library"
            rendezvous.wait()
        return files(package, *args, **kwargs)

    with (
        mock.patch.dict(sys.modules, {"pyvex._pyvex": DelayedVex("pyvex._pyvex")}),
        mock.patch.object(importlib.resources, "files", lookup),
        ThreadPoolExecutor(1) as pool,
    ):
        first = pool.submit(deregister_all_readonly_regions)
        rendezvous.wait()
        deregister_all_readonly_regions()
        first.result()


def test_concurrent_lifter_startup():
    # The resolver runs once per process. Use a fresh interpreter so the
    # parent can also detect a deadlock involving the GIL.
    proc = multiprocessing.get_context("spawn").Process(target=_concurrent_lifter_startup)
    proc.start()
    proc.join(timeout=30)
    if proc.is_alive():
        proc.terminate()
        proc.join()
        pytest.fail("concurrent libpyvex initialization stalled")
    assert proc.exitcode == 0


@pytest.mark.skipif(not THREADED, reason="requires a threaded pyvex build")
def test_rust_and_python_lifters_share_only_the_current_threads_regions():
    # The same indirect call reads a different pointer in each image.
    entry = 0x140001000
    code = bytes.fromhex("ff15fa000000")
    targets = (0x140F00020, 0x140A00010)
    images = [bytearray(struct.pack("<Q", target)) for target in targets]
    barrier = threading.Barrier(2, timeout=15)

    def lift(index):
        data = images[index]
        info = ArchAMD64().vex_archinfo
        assert info is not None
        lifter = VexLifter("VexArchAMD64", info, False, [(entry, code)], _libvex_lock)
        assert register_readonly_region(entry + 0x100, len(data), data)
        barrier.wait()
        result = lifter.lift(entry, len(code), const_prop=True)
        assert result is not None
        summary, _ = result
        assert [cv.value for cv in summary.const_vals if cv.tmp == summary.next_tmp] == [targets[index]]
        barrier.wait()
        if index == 0:
            # Releasing through Python must also drop the Rust registration.
            pyvex.pvc.deregister_all_readonly_regions()
            data.append(0)
        barrier.wait()
        if index == 1:
            with pytest.raises(BufferError):
                data.append(0)
            block = pyvex.lift(
                code, entry, pyvex.ARCH_AMD64, const_prop=True, collect_data_refs=True, load_from_ro_regions=True
            )
            assert isinstance(block.next, pyvex.expr.RdTmp)
            assert {cv.tmp: cv.value for cv in block.const_vals or []}[block.next.tmp] == targets[index]
            # Leave this buffer pinned until the translating thread exits.

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lift, (0, 1)))
    images[1].append(0)


def test_interrupted_scan_releases_registered_buffers():
    project = angr.load_shellcode(bytes.fromhex("1eff2fe1") * 5, "armel", load_address=0x400000)
    data = bytearray(20)

    def interrupt(start, size, _content):
        assert register_readonly_region(start, size, data)
        raise RuntimeError("interrupted during registration")

    try:
        with (
            mock.patch("angr.analyses.cfg.cfg_fast.register_readonly_region", side_effect=interrupt),
            pytest.raises(RuntimeError, match="interrupted during registration"),
        ):
            project.analyses.CFGFast()
        # An outstanding buffer export would prevent a resize.
        data.append(0)
    finally:
        deregister_all_readonly_regions()
