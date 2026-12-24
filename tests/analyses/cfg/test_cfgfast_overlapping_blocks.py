#!/usr/bin/env python3
# pylint:disable=missing-class-docstring,no-self-use
"""CFGFast._remove_redundant_overlapping_blocks on a crafted blob with alignment nops between functions."""

from __future__ import annotations

__package__ = __package__ or "tests.analyses.cfg"  # pylint:disable=redefined-builtin

import io
import random
import struct
import unittest

import archinfo
import capstone
import pyvex

import angr
from angr.analyses.cfg.cfg_base import CFGBase
from angr.knowledge_plugins.cfg import CFGNode
from angr.rustylib.cfg.graph import BYTES_MANUAL, PRESENT_INS_ADDR, PRESENT_JUMPKIND, PRESENT_STMT_IDX, CfgGraph
from angr.rustylib.cfg.post import X86_NOPS, add_alignment_prefix, x86_all_nops, x86_leading_nop_len

BLOB_BASE = 0x400000


def _blob() -> bytes:
    b = bytearray()
    b += bytes.fromhex("554889e531c05dc3")  # 0x00 A: push rbp; mov rbp, rsp; xor eax, eax; pop rbp; ret
    b += bytes.fromhex("0f1f840000000000")  # 0x08 nopl 0(%rax,%rax,1)
    b += bytes.fromhex("554889e5b8010000005dc3")  # 0x10 B
    b += bytes.fromhex("6690") + b"\x90" * 3  # 0x1b xchg ax, ax; nop * 3
    b += b"\xe8" + struct.pack("<i", 0x10 - (0x20 + 5))  # 0x20 C: call B
    b += b"\xc3"
    b += b"\xcc" * 10  # 0x26
    b += b"\x90" * 8  # 0x30 nops, then D
    b += bytes.fromhex("31c0c3")  # 0x38 D: xor eax, eax; ret
    b += b"\x00" * 5
    return bytes(b)


# recorded with the Python implementation (angr 4efdbc573): the linear sweep starts functions at 0x08 and 0x30;
# the leading nops of those blocks are split off (0x30 -> 0x38) or the nop block is shrunk in front of B (0x08)
EXPECTED_NODES = [(0, 8, 0), (8, 8, 8), (16, 11, 16), (27, 5, 27), (32, 5, 32), (37, 1, 32), (48, 8, 48), (56, 3, 56)]
EXPECTED_EDGES = [
    (8, 16, "Ijk_Boring"),
    (27, 32, "Ijk_Boring"),
    (32, 16, "Ijk_Call"),
    (32, 37, "Ijk_FakeRet"),
    (48, 56, "Ijk_Boring"),
]
EXPECTED_FUNCS = [(0, [0]), (8, [8]), (16, [16]), (27, [27]), (32, [32, 37]), (48, [48]), (56, [56])]


def _offset(node: CFGNode) -> int:
    assert isinstance(node.addr, int)
    return node.addr - BLOB_BASE


class TestOverlappingBlocks(unittest.TestCase):
    def test_native_prefix_preserves_edges(self):
        g = CfgGraph()
        src, _ = g.add_node(0x400000, 4)
        old, _ = g.add_node(0x1000, 8)
        succ, _ = g.add_node(0x1003, 5)
        target, _ = g.add_node(0x2000, 4)
        unresolved, _ = g.add_node(0x3000, 0)
        g.set_node_ins(old, 0x1000, bytes([2, 1, 3, 0]))
        g.set_node_func(old, 0x1000)
        g.set_node_uses_x87_stack(old, True)
        all_fields = PRESENT_JUMPKIND | PRESENT_INS_ADDR | PRESENT_STMT_IDX
        g.add_edge(src, old, all_fields, "Ijk_Call", 0x400000, -2)
        g.add_edge(succ, target, PRESENT_JUMPKIND, "Ijk_Boring")
        g.add_edge(old, target, all_fields, "Ijk_Boring", 0x1006, 3)
        g.add_edge(old, unresolved, PRESENT_JUMPKIND, "Ijk_Boring")
        prefix = add_alignment_prefix(g, old, 3, (0x3000, 0x3010))
        assert prefix is not None
        assert g.node_ins(prefix) == (0x1000, bytes([2, 0]))
        assert g.node_func(prefix) == 0x1000 and g.node_uses_x87_stack(prefix)
        assert g.edge_data(src, prefix) == g.edge_data(src, old)
        assert g.edge_data(prefix, succ) == {"jumpkind": "Ijk_Boring"}
        assert g.edge_data(succ, target) == g.edge_data(old, target)
        assert not g.has_edge(succ, unresolved)
        # Existing records and manual bytes require Python view/loader handling.
        before = g.to_bytes()
        assert add_alignment_prefix(g, old, 3, (0x3000, 0x3010)) is None
        assert g.to_bytes() == before
        g.remove_node(prefix)
        g.set_node_bytes(old, BYTES_MANUAL, bytes(8))
        before = g.to_bytes()
        assert add_alignment_prefix(g, old, 3, (0x3000, 0x3010)) is None
        assert g.to_bytes() == before

    def test_alignment_nops_complete_scan(self):
        proj = angr.Project(
            io.BytesIO(_blob()),
            main_opts={"backend": "blob", "arch": "AMD64", "base_addr": BLOB_BASE, "entry_point": BLOB_BASE + 0x20},
            auto_load_libs=False,
        )
        cfg = proj.analyses.CFGFast(normalize=False, force_complete_scan=True)
        nodes = sorted(
            (_offset(n), n.size, None if n.function_address is None else n.function_address - BLOB_BASE)
            for n in cfg.graph.nodes()
        )
        edges = sorted((_offset(s), _offset(d), data["jumpkind"]) for s, d, data in cfg.graph.edges(data=True))
        funcs = sorted(
            (f.addr - BLOB_BASE, sorted(b - BLOB_BASE for b in f.block_addrs)) for f in proj.kb.functions.values()
        )
        assert nodes == EXPECTED_NODES
        assert edges == EXPECTED_EDGES
        assert funcs == EXPECTED_FUNCS


# instruction snippets mixed with the nops of X86_NOPS: effectful instructions, nop look-alikes, cut-off nops
_SNIPPETS = [
    bytes.fromhex(h)
    for h in (
        "55",
        "4157",
        "4889e5",
        "31c0",
        "c3",
        "cc",
        "e800000000",
        "eb00",
        "e900000000",
        "f30f1efa",
        "488d7600",
        "8d7600",
        "8d742600",
        "488d442404",
        "488d642400",
        "4a8d642400",
        "4d8d642400",
        "4c8d7c2410",
        "0f1f44000048639708000000",
        "0f1f4400004889d8",
        "0f1f4400004889db",
        "66904c89db",
        "66904d89db",
        "66908ac8",
        "66908ac0",
        "0f1f44000031c0",
        "0f1f44000031",
        "0f1f440000c3",
        "89ff",
        "4889ff",
        "88c0",
        "8bc0",
        "87db",
        "4887db",
        "4190",
        "f390",
        "d9d0",
        "0f0b",
        "0fb9c0",
        "0fffc0",
        "0f0d00",
        "0f1840",
        "0f19c0",
        "0fb6c0",
        "c5f877",
        "b801000000",
        "c7c001000000",
        "a1",
        "66",
        "0f1f",
        "0f1f44",
        "660f1f8400",
        "2e",
        "06",
        "f4",
        "9b",
        "0f05",
        "7400",
        "ff25",
        "488d3d00000000",
    )
]


def _random_code(rng: random.Random) -> bytes:
    parts = [rng.choice(X86_NOPS) if rng.random() < 0.6 else rng.choice(_SNIPPETS) for _ in range(rng.randint(1, 6))]
    return b"".join(parts) + bytes(rng.randrange(256) for _ in range(4))


class TestX86NopClassification(unittest.TestCase):
    """The byte-level shortcuts of the overlap pass agree with lifting and disassembling."""

    def test_nop_table_agrees_with_pyvex_and_capstone(self):
        for arch, mode in ((archinfo.ArchX86(), capstone.CS_MODE_32), (archinfo.ArchAMD64(), capstone.CS_MODE_64)):
            md = capstone.Cs(capstone.CS_ARCH_X86, mode)
            for nop in X86_NOPS:
                irsb = pyvex.lift(nop + b"\x55", 0x1000, arch, max_bytes=len(nop), opt_level=1, skip_stmts=True)
                assert irsb.size == len(nop) and irsb.is_noop_block, (arch.name, nop.hex())
                assert [(i.mnemonic, i.size) for i in md.disasm(nop, 0x1000)] == [("nop", len(nop))]

    def test_byte_shortcuts_agree_with_lifting(self):
        rng = random.Random(0x5EED)
        codes = [_random_code(rng) for _ in range(300)]
        # VEX can lift ENDBR64 alone as a no-op if the byte limit cuts
        # through the following instruction. Include complete and partial calls.
        codes.extend(bytes.fromhex("f30f1efa" + tail) for tail in ("e800010000", "55", "4154", "c3", "e900000000"))
        for prefix in ("89c9", "89d2", "88d2", "4589c0", "4189c0", "4489c0", "488bff"):
            for tail in ("", "90", "0fb6c1", "0fb7042500000000", "eb03", "89d2c3"):
                codes.append(bytes.fromhex(prefix + tail))
        for prefix in (b"", b"\x90", b"\x66\x90"):
            for seq in ("f30f1efa", "f30f1efb", "f390", "cc", "e900000000", "e901000000", "e9fbffffff", "eb00", "ebfe"):
                codes.append(prefix + bytes.fromhex(seq))
        # Long multi-byte padding sequences can exceed 64 bytes. Keep
        # every sample aligned to the same stride used for its lookup.
        stride = max(64, max(map(len, codes)))
        blob = b"".join(c.ljust(stride, b"\xc3") for c in codes)
        for arch_name in ("AMD64", "X86"):
            proj = angr.Project(
                io.BytesIO(blob),
                main_opts={"backend": "blob", "arch": arch_name, "base_addr": BLOB_BASE, "entry_point": BLOB_BASE},
                auto_load_libs=False,
            )
            is_64 = arch_name == "AMD64"
            for idx, code in enumerate(codes):
                addr = BLOB_BASE + idx * stride
                padded = code.ljust(stride, b"\xc3")
                for max_size in (1, 2, 3, 4, 5, 7, 8, 9, 16):
                    expected = x86_leading_nop_len(padded, max_size, is_64)
                    if expected is None:
                        continue
                    block = proj.factory.block(addr, size=max_size, opt_level=1, cross_insn_opt=False)
                    if CFGBase._is_noop_block(proj.arch, block):
                        nop_length = block.size
                    else:
                        insns = block.capstone.insns
                        nop_length = CFGBase._get_nop_length(insns) if insns else 0
                    assert nop_length == expected, (arch_name, code.hex(), max_size)
                for n in (1, 2, 4, 5, 9, len(code)):
                    expected = x86_all_nops(padded[:n], is_64)
                    if expected is None:
                        continue
                    insns = proj.factory.fresh_block(addr, n).capstone.insns
                    assert (bool(insns) and all(CFGBase._is_noop_insn(i) for i in insns)) == expected, (
                        arch_name,
                        padded[:n].hex(),
                    )


if __name__ == "__main__":
    unittest.main()
