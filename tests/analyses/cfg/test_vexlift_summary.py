#!/usr/bin/env python3
# pylint:disable=missing-class-docstring,no-self-use,protected-access
from __future__ import annotations

__package__ = __package__ or "tests.analyses.cfg"  # pylint:disable=redefined-builtin

import os
import unittest
from unittest import mock

import pyvex
from archinfo.arch_arm import ArchARM
from pyvex.lifting.libvex import _libvex_lock

import angr
from angr.analyses.cfg.cfg_fast import CFGFast
from angr.rustylib.vexlift import VexLifter
from tests.common import bin_location

test_location = os.path.join(bin_location, "tests")


def _make_lifter(proj: angr.Project) -> VexLifter:
    proj.loader.gen_ro_memview()
    memory = proj.loader.memory_ro_view
    assert memory is not None
    return VexLifter(
        proj.arch.vex_arch,
        proj.arch.vex_archinfo,
        isinstance(proj.arch, ArchARM),
        memory._flattened_backers,
        _libvex_lock,
    )


class TestVexLiftSummary(unittest.TestCase):
    def test_snippet_size_fallbacks(self):
        project = angr.load_shellcode(b"\x90\x90\xcc\xc3", "amd64", load_address=0x400000)
        lifter = _make_lifter(project)
        cfg = object.__new__(CFGFast)
        cfg.project = project
        cfg._rust_lifter = lifter
        cfg._base_state = object()
        assert cfg._return_site_lifter() is None
        cfg._base_state = None
        assert cfg._return_site_lifter() is lifter
        assert cfg._factory_block_info(0x400000, 2)[0] == 2
        with mock.patch.object(project.factory.default_engine, "default_strict_block_end", True):
            assert cfg._factory_block_info(0x400000, 2) is None
            assert cfg._return_site_lifter() is None
        with mock.patch.object(project.factory.default_engine, "_default_opt_level", 0):
            assert cfg._factory_block_info(0x400000, 2) is None
            assert cfg._return_site_lifter() is None
        project.kb.patches.add_patch(0x400000, b"\xc3")
        assert cfg._factory_block_info(0x400000, 2) is None
        assert cfg._return_site_lifter() is None

    def test_default_block_info(self):
        for name in ("x86_64/fauxware", "i386/fauxware"):
            proj = angr.Project(os.path.join(test_location, name), auto_load_libs=False)
            lifter = _make_lifter(proj)
            block = proj.factory.block(proj.entry)
            expected = (
                block.size,
                block.vex.jumpkind,
                block.vex.is_noop_block,
                all(isinstance(stmt, pyvex.stmt.IMark) for stmt in block.vex.statements),
                None,
            )
            assert lifter.block_info(proj.entry, 400, {}) == expected
            assert lifter.block_info(proj.entry, block.size, {}) == expected
            assert lifter.block_info(proj.entry, 400, {block.instruction_addrs[1]: object()}) is None
            assert lifter.block_info(0x10, 400, {}) is None

    def test_trivial_jump_block_info(self):
        for code, target in (("eb02", 0x400004), ("90eb02", None), ("ffe0", None), ("c3", None)):
            proj = angr.load_shellcode(bytes.fromhex(code), "AMD64", load_address=0x400000)
            info = _make_lifter(proj).block_info(0x400000, 400, {})
            assert info is not None and info[4] == target
