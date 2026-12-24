#!/usr/bin/env python3
from __future__ import annotations

__package__ = __package__ or "tests.factory.block"  # pylint:disable=redefined-builtin

import logging
import os
import unittest

import angr
from tests.common import bin_location

test_location = os.path.join(bin_location, "tests")
l = logging.getLogger("angr.tests")


# pylint: disable=missing-class-docstring
# pylint: disable=no-self-use
class TestBlockCache(unittest.TestCase):
    def test_disassembly_cache_can_be_rebuilt(self):
        p = angr.load_shellcode(b"\x90\x90\x90\x90", arch="AMD64", load_address=0x1000)
        block = p.factory.block(0x1000, size=3)
        ir = block.vex
        old = block.disassembly
        saved = block.bytes
        assert old is block.capstone
        assert len(old.insns) == 3
        block._release_cached_disassembly()
        block._release_cached_disassembly()
        assert block._capstone is None
        assert block._disassembly is None
        assert block.bytes is saved
        assert block.vex is ir
        assert block.disassembly is block.capstone
        assert block.disassembly is not old
        assert str(block.disassembly) == str(old)
        assert [i.address for i in block.capstone.insns] == [0x1000, 0x1001, 0x1002]

    def test_disassembly_cache_respects_other_views(self):
        p = angr.load_shellcode(b"\x90", arch="AMD64", load_address=0x1000)
        block = p.factory.block(0x1000, size=1)
        assert block.capstone.insns
        view = object()
        block._disassembly = view
        block._release_cached_disassembly()
        assert block.disassembly is view
        assert block._capstone is None

    def test_block_cache(self):
        p = angr.Project(
            os.path.join(test_location, "x86_64", "fauxware"), translation_cache=True, auto_load_libs=False
        )
        b = p.factory.block(p.entry)
        assert p.factory.block(p.entry).vex is b.vex

        p = angr.Project(os.path.join(test_location, "x86_64", "fauxware"), translation_cache=False)
        b = p.factory.block(p.entry)
        assert p.factory.block(p.entry).vex is not b.vex


if __name__ == "__main__":
    unittest.main()
