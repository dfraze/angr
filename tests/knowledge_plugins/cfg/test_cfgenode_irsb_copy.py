#!/usr/bin/env python3
# pylint:disable=missing-class-docstring
from __future__ import annotations

__package__ = __package__ or "tests.knowledge_plugins.cfg"  # pylint:disable=redefined-builtin

import copy
import gc
import pickle
import unittest
import weakref

import archinfo
import pyvex

import angr
from angr.analyses.cfg.vm_cfg_node import VMCFGENode
from angr.block import Block
from angr.engines.vex.data_sensitive import DataSensitiveRdTmp, DataSensitiveU64
from angr.knowledge_plugins.cfg.block_id import BlockID
from angr.knowledge_plugins.cfg.cfg_node import CFGENode, _ir_cloner, clone_irsb
from angr.rustylib import _IRCloner

# mov rax, 1; add rax, rbx; ret
STRAIGHT = b"\x48\xc7\xc0\x01\x00\x00\x00\x48\x01\xd8\xc3"
# mov rax, 1; add rax, rbx; cmp rax, 2; je +2
BRANCH = b"\x48\xc7\xc0\x01\x00\x00\x00\x48\x01\xd8\x48\x83\xf8\x02\x74\x02"


def _lift(code):
    return pyvex.lift(code, 0x401000, archinfo.ArchAMD64(), opt_level=0)


def _put_index(irsb, data_type, value=None):
    return next(
        i
        for i, s in enumerate(irsb.statements)
        if isinstance(s, pyvex.stmt.Put)
        and isinstance(s.data, data_type)
        and (value is None or s.data.con.value == value)
    )


class TestCFGENodeIRSBCopy(unittest.TestCase):
    def test_node_owns_a_copy_that_shares_the_arch(self):
        irsb = _lift(STRAIGHT)
        node = VMCFGENode(0x401000, irsb.size, None, irsb=irsb, instruction_addrs=list(irsb.instruction_addresses))

        assert node.irsb is not irsb
        assert node.irsb.arch is irsb.arch
        assert str(node.irsb) == str(irsb)
        assert all(a is not b for a, b in zip(node.irsb.statements, irsb.statements))

        # rewriting the node must not touch the source
        node.irsb.statements = node.irsb.statements[:1]
        node.irsb.jumpkind = "Ijk_Boring"
        assert len(irsb.statements) > 1
        assert irsb.jumpkind == "Ijk_Ret"

    def test_stock_node_does_not_keep_the_irsb(self):
        irsb = _lift(STRAIGHT)
        node = CFGENode(0x401000, irsb.size, None, irsb=irsb, vm_vpc=7)

        assert node.irsb is None
        assert list(node.instruction_addrs) == list(irsb.instruction_addresses)
        assert "irsb" not in node.__getstate__()
        loaded = pickle.loads(pickle.dumps(node))
        assert type(loaded) is CFGENode
        assert loaded.irsb is None
        assert loaded.vm_vpc == 7

    def test_owned_irsb_is_not_cloned(self):
        irsb = _lift(STRAIGHT)
        node = VMCFGENode(0x401000, irsb.size, None, irsb=irsb, irsb_owned=True)
        assert node.irsb is irsb

    def test_block_wraps_the_irsb_of_the_node(self):
        proj = angr.load_shellcode(STRAIGHT, "amd64", load_address=0x401000)
        model = proj.kb.cfgs.new_model("vm")
        node = VMCFGENode(0x401000, len(STRAIGHT), model, irsb=_lift(STRAIGHT))
        node.irsb.statements = node.irsb.statements[:1]

        block = node.block
        assert isinstance(block, Block)
        assert block.vex is node.irsb

    def test_pickle_and_copy_keep_the_class_the_irsb_and_the_vpc(self):
        irsb = _lift(STRAIGHT)
        bid = BlockID(0x401000, None, "normal", 7)
        node = VMCFGENode(0x401000, irsb.size, None, irsb=irsb, block_id=bid, vm_vpc=7)

        for other in (pickle.loads(pickle.dumps(node)), node.copy(), copy.copy(node)):
            assert type(other) is VMCFGENode
            assert other.vm_vpc == 7
            assert other.irsb is not node.irsb
            assert str(other.irsb) == str(irsb)
            assert other == node and hash(other) == hash(node)

        # a node of the base class with the same key is the same graph node
        stock = CFGENode(0x401000, irsb.size, None, block_id=bid, vm_vpc=7)
        assert stock == node and node == stock and hash(stock) == hash(node)

    def test_clone_inherited_slots_and_dynamic_fields(self):
        class DynamicPut(pyvex.stmt.Put):
            pass

        class TaggedPut(DynamicPut):
            __slots__ = "tagged_data"  # noqa: PLC0205 - exercise the legal single-slot spelling

        irsb = _lift(STRAIGHT)
        data = pyvex.expr.Const(pyvex.const.U64(4))
        stmt = TaggedPut(data, 8)
        stmt.tagged_data = [data]
        stmt.dynamic_data = data
        irsb.statements.append(stmt)
        cloned = clone_irsb(irsb).statements[-1]
        assert cloned.offset == stmt.offset
        assert cloned.data is not data
        assert cloned.tagged_data is not stmt.tagged_data
        assert cloned.tagged_data[0] is cloned.data is cloned.dynamic_data

    def test_native_copy_preserves_cached_exits_and_cycles(self):
        block = _lift(BRANCH)
        exits = list(block.exit_statements)
        self.assertTrue(exits)
        loop = pyvex.expr.Unop("Iop_Not64", [pyvex.expr.RdTmp(7)])
        loop.args[0] = loop
        block.next = loop

        duplicate = _ir_cloner().try_clone(block, object.__new__, archinfo.Arch)
        self.assertIsNotNone(duplicate)
        self.assertIs(duplicate.arch, block.arch)
        self.assertIsNot(duplicate.next, loop)
        self.assertIs(duplicate.next.args[0], duplicate.next)
        for _, index, stmt in duplicate.exit_statements:
            self.assertIs(stmt, duplicate.statements[index])
            self.assertIsNot(stmt, block.statements[index])

    def test_native_copy_restarts_with_a_complete_python_memo(self):
        block = _lift(STRAIGHT)
        source = pyvex.expr.RdTmp(2)
        block.statements.append(pyvex.stmt.WrTmp(4, source))
        visits = []

        class Reference:
            def __deepcopy__(self, memo):
                visits.append(self)
                return memo[id(source)]

        marker = Reference()
        block.next = marker
        self.assertIsNone(_ir_cloner().try_clone(block, object.__new__, archinfo.Arch))
        self.assertEqual(visits, [])
        duplicate = clone_irsb(block)
        self.assertEqual(visits, [marker])
        self.assertIs(duplicate.next, duplicate.statements[-1].data)
        self.assertIsNot(duplicate.next, source)

    def test_deep_ir_uses_python_recursion_limit(self):
        block = _lift(STRAIGHT)
        expr = pyvex.expr.RdTmp(7)
        for _ in range(90):
            expr = pyvex.expr.Unop("Iop_Not64", [expr])
        block.next = expr
        self.assertIsNone(_ir_cloner().try_clone(block, object.__new__, archinfo.Arch))
        cloned = clone_irsb(block).next
        for _ in range(90):
            self.assertIsNot(cloned, expr)
            expr, cloned = expr.args[0], cloned.args[0]
        self.assertEqual(cloned.tmp, 7)

    def test_native_layout_cycle_is_collectible(self):
        class Node:
            __slots__ = ("field",)

        Node.copier = _IRCloner([(Node, ("field",))])
        ref = weakref.ref(Node)
        del Node
        gc.collect()
        self.assertIsNone(ref())

    def test_copy_partial_slots_and_repeated_reads(self):
        irsb = _lift(STRAIGHT)
        read = pyvex.expr.RdTmp(3)
        first = pyvex.stmt.WrTmp(4, read)
        second = pyvex.stmt.Put(read, 8)
        partial = pyvex.stmt.WrTmp(5, read)
        del partial.data
        irsb.statements.extend((first, second, partial))

        a, b, c = clone_irsb(irsb).statements[-3:]
        assert a.data is b.data and a.data is not read
        assert c.tmp == 5 and not hasattr(c, "data")
        a.tmp = 7
        assert first.tmp == 4

    def test_copy_propagates_nested_attribute_errors(self):
        class MarkedRead(pyvex.expr.RdTmp):
            pass

        class Marker:
            def __deepcopy__(self, memo):
                raise AttributeError("failed to copy marker")

        irsb = _lift(STRAIGHT)
        read = MarkedRead(2)
        read.marker = Marker()
        irsb.statements.append(pyvex.stmt.WrTmp(4, read))
        with self.assertRaisesRegex(AttributeError, "failed to copy marker"):
            clone_irsb(irsb)

    def test_clone_keeps_lazy_operator_and_operand_aliases(self):
        block = _lift(STRAIGHT)
        address = pyvex.expr.RdTmp(3)
        load = pyvex.expr.Load("Iend_LE", "Ity_I32", address)
        unary = pyvex.expr.Unop("Iop_Not32", [load])
        binary = pyvex.expr.Binop(None, [unary, unary], op_int=pyvex.irop_enums_to_ints["Iop_Add32"])
        block.statements.append(pyvex.stmt.Store(address, binary, "Iend_LE"))

        store = clone_irsb(block).statements[-1]
        assert store.data._op is None and binary._op is None
        assert store.data.op == "Iop_Add32" and binary._op is None
        assert store.data.args is not binary.args
        assert store.data.args[0] is store.data.args[1] and store.data.args[0] is not unary
        assert store.data.args[0].args is not unary.args
        assert store.addr is not address
        assert store.data.args[0].args[0].addr is store.addr

    def test_clone_unusual_operator_arguments(self):
        block = _lift(STRAIGHT)
        first = pyvex.expr.RdTmp(1)
        block.next = pyvex.expr.Binop("Iop_Add64", (first, first))
        copied = clone_irsb(block).next
        assert isinstance(copied.args, tuple)
        assert copied.args[0] is copied.args[1] and copied.args[0] is not first
        block.next = pyvex.expr.Unop("Iop_Not64", [])
        assert clone_irsb(block).next.args == []

    def test_clone_matches_deepcopy(self):
        irsb = _lift(BRANCH)
        assert irsb.exit_statements  # populate the lazy cache so that the clone must remap the cache
        bid = BlockID(0x401000, None, "normal", 0x1234)
        const_idx = _put_index(irsb, pyvex.expr.Const, value=1)  # mov rax, 1
        tmp_idx = _put_index(irsb, pyvex.expr.RdTmp)
        irsb.statements[tmp_idx].data = DataSensitiveRdTmp(irsb.statements[tmp_idx].data.tmp, bid)
        irsb.next = pyvex.expr.Const(DataSensitiveU64(0x401010, bid))

        clone = clone_irsb(irsb)
        ref = copy.deepcopy(irsb)
        assert str(clone) == str(ref)
        assert clone.tyenv is not irsb.tyenv and clone.tyenv.types == irsb.tyenv.types
        assert clone.instruction_addresses == irsb.instruction_addresses

        # `exit_statements` refer to the statements of the clone, as with deepcopy
        assert clone.exit_statements
        for _, idx, stmt in clone.exit_statements:
            assert stmt is clone.statements[idx]

        # data-sensitive extras survive and are independent objects
        assert isinstance(clone.statements[tmp_idx].data, DataSensitiveRdTmp)
        assert clone.statements[tmp_idx].data.block_id == bid
        assert clone.statements[tmp_idx].data is not irsb.statements[tmp_idx].data
        assert isinstance(clone.next.con, DataSensitiveU64)
        assert clone.next.con.block_id == bid
        assert clone.next.con is not irsb.next.con

        # in-place statement rewrites stay local to the clone
        clone.statements[const_idx].data = pyvex.expr.Const(pyvex.const.U64(7))
        assert irsb.statements[const_idx].data.con.value == 1


if __name__ == "__main__":
    unittest.main()
