from __future__ import annotations

import tempfile
import unittest
from unittest.mock import patch

import angr
from angr.analyses.cfg.vm_cfg_model import VMCFGModel
from angr.analyses.cfg.vm_cfg_node import VMCFGENode
from angr.analyses.symbolizer.symbolizer import PropagatorEmulatedEngine, Symbolizer
from angr.analyses.vm_deobfuscation.vm_deobfuscation import VMDeobfuscation
from angr.knowledge_plugins.cfg.block_id import BlockID


class _Stop(Exception):
    pass


def _chain():
    # mov eax, 1 / add eax, 2 / add eax, 3, each followed by jmp +0. Stop before ret.
    blocks = [bytes.fromhex(h) for h in ("b801000000eb00", "83c002eb00", "83c003eb00", "c3")]
    proj = angr.load_shellcode(b"".join(blocks), "AMD64", load_address=0x1000)
    proj.vm_deob_draw_graphs = False
    proj.vip_at_block_entry = {}
    proj.same_ip_split_guards = {}
    proj.updated_block_id_map = {}
    cfg = VMCFGModel("test", cfg_manager=proj.kb.cfgs, addr_type="block_id")
    previous = None
    addr = 0x1000
    for data in blocks:
        irsb = proj.factory.block(addr, size=len(data)).vex
        key = BlockID.new(addr, (), "normal", None)
        node = VMCFGENode(addr, len(data), cfg, irsb=irsb, block_id=key, function_address=0x1000)
        cfg.add_node(key, node)
        if previous is not None:
            cfg.graph.add_edge(previous, node, jumpkind="Ijk_Boring")
        previous = node
        addr += len(data)
    return proj, cfg


class TestSymbolizerLinearState(unittest.TestCase):
    def _run_chain(self, enabled):
        proj, cfg = _chain()
        proj.vm_deob_symbolizer_inline = enabled
        observations = []
        process = PropagatorEmulatedEngine.process

        def observe(engine, state, **kwargs):
            if kwargs["irsb"].jumpkind == "Ijk_Ret":
                raise _Stop
            result = process(engine, state, **kwargs)
            (out,) = result.all_successors
            observations.append((state is out, out.regs._rax.concrete_value, out.scratch.num_insns))
            return result

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch.object(VMDeobfuscation, "data_sensitive_graph", return_value=(cfg, proj)),
            patch.object(PropagatorEmulatedEngine, "process", observe),
            self.assertRaises(_Stop),
        ):
            proj.analyses.VMDeobfuscation(
                None, start_addr=0x1000, start_state=proj.factory.blank_state(addr=0x1000), artifacts_dir=tmpdir
            )
        return observations

    def test_block_bookkeeping_and_values(self):
        assert self._run_chain(False) == [(False, 1, 2), (False, 3, 2), (False, 6, 2)]
        assert self._run_chain(True) == [(False, 1, 2), (True, 3, 2), (True, 6, 2)]

    def test_keep_inputs_with_other_readers(self):
        proj, cfg = _chain()
        start, mid, last, end = cfg.nodes()
        state = proj.factory.blank_state(addr=mid.addr)
        state.history.jumpkind = "Ijk_Boring"
        sym = Symbolizer.__new__(Symbolizer)
        sym.project = proj
        sym._graph = cfg.graph
        sym._start_node = start
        sym._shared_block_ids = set()
        sym._reuse_linear_states = True
        proj.loop_start_nodes = set()
        assert sym._can_reuse_input(mid, state)
        proj.loop_start_nodes.add(mid.block_id)
        assert not sym._can_reuse_input(mid, state)
        proj.loop_start_nodes.clear()
        cfg.graph.add_edge(start, end)
        assert not sym._can_reuse_input(mid, state)
        cfg.graph.remove_edge(start, end)
        cfg.graph.add_edge(last, mid)
        assert not sym._can_reuse_input(mid, state)
        cfg.graph.remove_edge(last, mid)
        assert sym._can_reuse_input(mid, state)
        state.inspect.b("engine_process", action=lambda _: None)
        assert not sym._can_reuse_input(mid, state)
