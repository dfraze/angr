"""Differential tests for Pushan's block-local syntactic prepass."""

from __future__ import annotations

import random
from types import SimpleNamespace

import archinfo
import pyvex

from angr.analyses.vm_deobfuscation.vex_dead import all_assignments_live, syntactically_dead_statements
from angr.analyses.vm_deobfuscation.vm_deobfuscation import VMDeobfuscation
from angr.engines.vex.data_sensitive import DataSensitiveRdTmp
from angr.rustylib.vexir import syntactically_dead_batch

_ARCH = archinfo.ArchAMD64()
_SP = _ARCH.sp_offset
_SIZE = _ARCH.bytes


def _literal(value=0):
    return pyvex.expr.Const(pyvex.const.U64(value))


def _block(stmts, nxt=None, tyenv=None):
    if tyenv is None:
        tyenv = pyvex.block.IRTypeEnv(_ARCH, types=["Ity_I64"] * len(stmts))
    return pyvex.IRSB.empty_block(
        _ARCH,
        0x1000,
        statements=stmts,
        tyenv=tyenv,
        nxt=nxt if nxt is not None else _literal(0x1010),
        jumpkind="Ijk_Boring",
        size=16,
    )


def _compare(blocks):
    answers = syntactically_dead_batch(blocks, _SP, _SIZE)
    for block, answer in zip(blocks, answers, strict=True):
        assert answer is not None
        expected = syntactically_dead_statements(block, _SP, _SIZE)
        dead, proof = answer
        assert len(dead) == len(expected)
        assert set(dead) == expected
        reduced = _block([s for i, s in enumerate(block.statements) if i not in expected], block.next, block.tyenv)
        reduced.jumpkind = block.jumpkind
        for hooked in (False, True):
            project = SimpleNamespace(is_hooked=lambda _, hooked=hooked: hooked)
            assert all_assignments_live(reduced, project, body_proof=proof) == all_assignments_live(reduced, project)


def test_native_liveness_order():
    r = 16
    t = pyvex.expr.RdTmp
    block = _block(
        [
            pyvex.stmt.Put(_literal(), r),
            pyvex.stmt.WrTmp(0, pyvex.expr.Get(r, "Ity_I64")),
            pyvex.stmt.Put(t(0), r),
            pyvex.stmt.Put(_literal(1), r),
            pyvex.stmt.Put(_literal(2), _SP),
            pyvex.stmt.Put(_literal(3), _SP),
        ]
    )
    used = _block(block.statements, DataSensitiveRdTmp(0, 0))
    assert syntactically_dead_batch([block, used], _SP, _SIZE) == [([2, 1, 0], False), ([2], False)]
    _compare([block, used])


def test_native_liveness_random():
    rng = random.Random(78127)
    blocks = []

    def operand(n):
        if n and rng.randrange(3):
            return pyvex.expr.RdTmp(rng.randrange(n))
        return _literal(rng.randrange(256))

    for _ in range(256):
        stmts = []
        n = 0

        for i in range(rng.randrange(20, 80)):
            reg = rng.choice([16, 17, 20, 24, _SP, _SP - 3, _SP + 7])
            kind = rng.randrange(10)
            if kind == 0:
                stmts.append(pyvex.stmt.IMark(0x1000 + i, 1, 0))
            elif kind == 1:
                stmts.append(pyvex.stmt.Store(operand(n), operand(n), "Iend_LE"))
            elif kind == 2:
                stmts.append(pyvex.stmt.AbiHint(operand(n), 8, operand(n)))
            elif kind < 6:
                data = operand(n) if kind != 3 else pyvex.expr.Const(pyvex.const.U32(0))
                stmts.append(pyvex.stmt.Put(data, reg))
            else:
                val = {
                    6: pyvex.expr.Get(reg, "Ity_I64"),
                    7: pyvex.expr.Load("Iend_LE", "Ity_I64", operand(n)),
                    8: pyvex.expr.Binop("Iop_Add64", [operand(n), operand(n)]),
                    9: pyvex.expr.ITE(pyvex.expr.Const(pyvex.const.U1(1)), operand(n), operand(n)),
                }[kind]
                stmts.append(pyvex.stmt.WrTmp(n, val))
                n += 1
        blocks.append(_block(stmts, operand(n)))
    _compare(blocks)


def test_invalid_or_unsupported_rows_only_fall_back_locally():
    write = pyvex.stmt.WrTmp(0, _literal())
    use = pyvex.stmt.Put(pyvex.expr.RdTmp(0), 16)
    recursive = pyvex.stmt.WrTmp(0, pyvex.expr.RdTmp(0))
    barrier = pyvex.stmt.PutI(None, _literal(), _literal(), 0)
    blocks = [
        _block([write]),
        _block([write, write]),
        _block([use, write]),
        _block([recursive]),
        _block([barrier]),
        _block([write, use]),
    ]
    assert syntactically_dead_batch(blocks, _SP, _SIZE) == [([0], True), None, None, None, None, ([], True)]


def test_changed_predecessor_rejects_snapshot():
    class Node:
        is_simprocedure = False

        def __init__(self):
            self.irsb = _block([pyvex.stmt.WrTmp(0, _literal())])

    p = SimpleNamespace(arch=_ARCH)
    a = VMDeobfuscation.__new__(VMDeobfuscation)
    a.project = p
    a._node_dirty = {}
    a._node_seen = {}
    a._change_counter = a._coarse_epoch = 0
    first, dirty, alias, last = Node(), Node(), Node(), Node()
    batches = a._dae_prepass([first, dirty, alias, last], p)
    assert next(batches) == (first, {0}, True)
    a._note_change(dirty)
    alias.irsb.next = pyvex.expr.RdTmp(0)
    assert list(batches) == [(dirty, None, None), (alias, None, None), (last, {0}, True)]
    batches = a._dae_prepass([first, last], p)
    assert next(batches) == (first, {0}, True)
    a._note_change()
    assert list(batches) == [(last, None, None)]
    p.vm_deob_dae_native_prepass = False
    assert list(a._dae_prepass([first, last], p)) == [(first, None, None), (last, None, None)]


def test_native_live_proof():
    get = pyvex.expr.Get(16, "Ity_I64")
    write = pyvex.stmt.WrTmp(0, get)
    target = _block([write], DataSensitiveRdTmp(0, 0))
    target.jumpkind = "Ijk_Ret"
    store = pyvex.stmt.Store(_literal(4), _literal(), "Iend_LE")
    put = pyvex.stmt.Put(_literal(), 16)
    partly_overwritten = _block([put, pyvex.stmt.Put(_literal(), 20)])
    alias_read = _block([put, write, put, pyvex.stmt.Put(pyvex.expr.RdTmp(0), 32)])
    nested = _block([pyvex.stmt.Put(pyvex.expr.Binop("Iop_Add64", [get, _literal(1)]), 32)])
    blocks = [target, _block([store]), _block([store, store]), partly_overwritten, alias_read, nested]
    _compare(blocks)
    answers = syntactically_dead_batch(blocks, _SP, _SIZE)
    assert [proof for _, proof in answers] == [True, True, False, False, True, False]


def test_proof_only_counts_surviving_reads():
    nonflat = pyvex.expr.Binop("Iop_Add64", [pyvex.expr.Get(16, "Ity_I64"), _literal(1)])
    removed = _block([pyvex.stmt.WrTmp(0, nonflat)])
    used = _block([pyvex.stmt.WrTmp(0, nonflat), pyvex.stmt.Put(pyvex.expr.RdTmp(0), 24)])
    unresolved = _block([pyvex.stmt.Put(pyvex.expr.RdTmp(0), 16)])
    sensitive = _block([pyvex.stmt.WrTmp(0, _literal()), pyvex.stmt.Put(DataSensitiveRdTmp(0, 0), 16)])
    blocks = [removed, used, unresolved, sensitive]
    _compare(blocks)
    assert syntactically_dead_batch(blocks, _SP, _SIZE) == [([0], True), ([], False), ([], False), ([], False)]
