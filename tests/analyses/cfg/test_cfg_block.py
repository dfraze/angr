#!/usr/bin/env python3
# pylint:disable=missing-class-docstring,no-self-use
"""CFGFast's Rust per-block scan (angr.rustylib.cfg.block) against the Python per-block code."""

from __future__ import annotations

__package__ = __package__ or "tests.analyses.cfg"  # pylint:disable=redefined-builtin

import io
import json
import os
import struct
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from unittest import mock

import pyvex
from pyvex.lifting.libvex import _libvex_lock

import angr
from angr.analyses.cfg.cfg_fast import CFGFast
from angr.engines.vex.lifter import VEXLifter
from angr.rustylib import SegmentList
from angr.rustylib.cfg.scan import LinearSweepState
from tests.common import bin_location

test_location = os.path.join(bin_location, "tests")


def _scan_time_functions(cfg) -> list:
    """Every scan-time function with its transition graph edges and info, in graph order."""
    out = []
    for func in cfg.kb.functions.values():
        edges = [
            (type(s).__name__, s.addr, s.size, type(d).__name__, d.addr, d.size, sorted(data.items(), key=str))
            for s, d, data in func.transition_graph.edges(data=True)
        ]
        out.append(
            (
                func.addr,
                func.name,
                func.returning,
                func.is_plt,
                json.dumps(dict(func.info), sort_keys=True, default=str),
                sorted(func.block_addrs_set),
                edges,
            )
        )
    return out


def _digest(cfg) -> tuple:
    nodes = [
        (
            n.addr,
            n.size,
            n.function_address,
            tuple(n.instruction_addrs),
            n.thumb,
            n.byte_string,
            n.simprocedure_name,
            n._raw_name,
            n.is_syscall,
            n.no_ret,
        )
        for n in cfg.model.graph
    ]
    edges = [
        (s.addr, d.addr, data["jumpkind"], data.get("ins_addr"), str(data.get("stmt_idx")))
        for s, d, data in cfg.model.graph.edges(data=True)
    ]
    funcs = sorted(
        (f.addr, f.name, f.returning, sorted(f.block_addrs_set), sorted(map(str, f.graph.edges())))
        for f in cfg.kb.functions.values()
    )
    memory_data = [(a, m.size, str(m.sort)) for a, m in cfg.model.memory_data.items()]
    insn_to_md = sorted((k, v.addr) for k, v in cfg.model.insn_addr_to_memory_data.items())
    xrefs = sorted(
        (x.ins_addr, x.block_addr, str(x.stmt_idx), x.dst) for xs in cfg.kb.xrefs.xrefs_by_ins_addr.values() for x in xs
    )
    return nodes, edges, funcs, memory_data, insn_to_md, xrefs


def _pe_image(target, code):
    base = 0x140000000
    size = 0x101000
    data = bytearray(size + 0x400)
    struct.pack_into("<2s58xI", data, 0, b"MZ", 0x80)
    struct.pack_into("<4sHH12xHH", data, 0x80, b"PE", 0x8664, 2, 240, 0x22)
    struct.pack_into("<H14xIIQII", data, 0x98, 0x20B, 0x1000, 0x1000, base, 0x1000, 0x200)
    struct.pack_into("<II4xH", data, 0x98 + 56, size + 0x2000, 0x200, 3)
    struct.pack_into("<I", data, 0x98 + 108, 16)
    struct.pack_into("<8sIIII12xI", data, 0x188, b".text", size, 0x1000, size, 0x200, 0x60000020)
    struct.pack_into("<8sIIII12xI", data, 0x1B0, b".rdata", 512, size + 0x1000, 512, size + 512, 0x40000040)
    data[0x200 : 0x200 + len(code)] = code
    data[0x200 + target] = 0xC3
    struct.pack_into("<Q", data, 0x200 + size, base + 0x1000 + target)
    return io.BytesIO(data)


class TestCFGFastBlockScan(unittest.TestCase):
    def test_factory_policy_checked_after_engine_replacement(self):
        cfg = CFGFast.__new__(CFGFast)
        cfg.project = angr.load_shellcode(b"\xc3", arch="AMD64", load_address=0x400000)
        cfg._rust_lifter = mock.sentinel.lifter
        assert cfg._factory_block_lifter() is cfg._rust_lifter
        # Custom engines need not implement any VEX optimization flags.
        with mock.patch.object(cfg.project.factory._tls, "default_engine", object()):
            assert cfg._factory_block_lifter() is None
        assert cfg._factory_block_lifter() is cfg._rust_lifter

    def test_large_backer_thunk_addresses(self):
        codes = CFGFast.SPECIAL_THUNKS["AMD64"]
        first, second = codes
        base = 0x400000
        gap = bytes(1024 * 1024)
        image = second + gap + first + first + b"\x00"
        cfg = CFGFast.__new__(CFGFast)
        cfg.project = angr.load_shellcode(image, arch="amd64", load_address=base)
        cfg._exec_mem_regions = [(base, base + len(image) - len(first) - 1)]
        assert list(cfg._find_thunks().items()) == [
            (base + len(second) + len(gap), codes[first]),
            (base, codes[second]),
        ]
        cfg.project = angr.load_shellcode(gap, arch="amd64", load_address=base)
        assert cfg._find_thunks() == {}

    def _run(self, binary: str, **kwargs):
        snapshots = []
        make_functions = CFGFast.make_functions

        def recording_make_functions(cfg):
            snapshots.append(_scan_time_functions(cfg))
            return make_functions(cfg)

        proj = angr.Project(os.path.join(test_location, binary), auto_load_libs=False)
        with mock.patch.object(CFGFast, "make_functions", recording_make_functions):
            cfg = proj.analyses.CFGFast(show_progressbar=False, **kwargs)
        assert cfg._block_scanner is None
        return cfg, _digest(cfg), snapshots

    def test_pe_lifting_switches_the_main_lifter_between_projects(self):
        # Interleave both ways of lifting the same call instruction. This
        # reproduces a worker miss during another scan without a timing race.
        scans = []
        try:
            for target in (0x8100, 0x8234):
                cfg = CFGFast.__new__(CFGFast)
                cfg.project = angr.Project(_pe_image(target, bytes.fromhex("ff15fa0f1000c3")), auto_load_libs=False)
                cfg.project.loader.gen_ro_memview()
                cfg._base_state = None
                cfg._lifter_register_readonly_regions()
                scans.append((cfg, target))
                cfg._rust_lifter = cfg._init_rust_lifter()

            for native in (True, False):
                for cfg, target in scans:
                    entry = cfg.project.entry
                    if native:
                        summary, _ = cfg._rust_lifter.lift(entry, 400, None, True)
                        dest = summary.next_tmp
                    else:
                        summary = cfg.project.factory.block(
                            entry,
                            collect_data_refs=True,
                            strict_block_end=True,
                            load_from_ro_regions=True,
                            const_prop=True,
                            cross_insn_opt=False,
                        ).vex_nostmt
                        dest = summary.next.tmp
                    assert [c.value for c in summary.const_vals if c.tmp == dest] == [entry + target]
        finally:
            for cfg, _ in reversed(scans):
                cfg._lifter_deregister_readonly_regions()

    def test_pe_lifting_concurrent_readonly_regions(self):
        # Both scanners use the same IAT address. Close the second scanner
        # before reusing the first to check that cleanup is thread-local.
        barrier = threading.Barrier(2, timeout=30)

        def scan(index):
            target = (0x8100, 0x8234)[index]
            cfg = CFGFast.__new__(CFGFast)
            cfg.project = angr.Project(_pe_image(target, bytes.fromhex("ff15fa0f1000c3")), auto_load_libs=False)
            cfg.project.loader.gen_ro_memview()
            cfg._base_state = None
            cfg._lifter_register_readonly_regions()
            try:
                lifter = cfg._init_rust_lifter()
                entry = cfg.project.entry

                def check_target():
                    summary, _ = lifter.lift(entry, 400, None, True)
                    assert [c.value for c in summary.const_vals if c.tmp == summary.next_tmp] == [entry + target]

                check_target()
                barrier.wait()
                if index == 0:
                    barrier.wait()
                    check_target()
            finally:
                cfg._lifter_deregister_readonly_regions()
            if index == 1:
                barrier.wait()

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(scan, (0, 1)))

    def test_pe_lifting_releases_regions_on_error(self):
        project = angr.Project(_pe_image(0x8100, bytes.fromhex("ff15fa0f1000c3")), auto_load_libs=False)
        engine = project.factory.default_engine
        assert isinstance(engine, VEXLifter)
        with (
            mock.patch("angr.analyses.cfg.cfg_fast.register_readonly_region", side_effect=RuntimeError("test failure")),
            self.assertRaisesRegex(RuntimeError, "test failure"),
        ):
            project.analyses.CFGFast(force_smart_scan=False, force_complete_scan=False)
        assert engine.readonly_regions is None
        assert not _libvex_lock.locked()

    def test_pe_lifting_reuses_workers_without_reusing_imports(self):
        # The same PE32+ addresses and call instructions in both projects,
        # with a different destination in the read-only slot each time.
        count = 2048

        code = bytearray(6 * count + 1)
        for offset in range(0, 6 * count, 6):
            struct.pack_into("<2si", code, offset, b"\xff\x15", 0x101000 - offset - 6)
        code[-1] = 0xC3
        for target in (0x8100, 0x8234):
            project = angr.Project(_pe_image(target, code), auto_load_libs=False)
            cfg = project.analyses.CFGFast()
            sites = {
                src.addr
                for src, dst, data in cfg.graph.edges(data=True)
                if dst.addr == project.entry + target and data["jumpkind"] == "Ijk_Call"
            }
            assert sites == set(range(project.entry, project.entry + 6 * count, 6))
            assert cfg._block_scan_stats["lift:rust"] >= count
            # A worker is optional on single-core hosts, after fork, and on
            # pyvex builds without the thread-safe API.
            stats = cfg._block_scan_stats
            if not hasattr(pyvex.pvc, "_vex_api_v1"):
                assert not stats.get("lift:predictions", 0)
            if "lift:predictions" in stats:
                if stats["lift:predictions"]:
                    assert 1 <= stats["lift:peak_producers"] <= stats["lift:peak_workers"]
                assert stats["lift:projected"] <= stats["lift:prefetched"]
                assert stats["lift:prefetched"] <= stats["lift:predictions"] + stats.get("gap:hits", 0)

    def test_pe_lifting_repeated_external_call(self):
        # Same readonly indirect call repeated with a stock stub and
        # then a subclass. Custom hooks keep the general policy checks.
        from angr.procedures.stubs.ReturnUnconstrained import ReturnUnconstrained

        class CustomStub(ReturnUnconstrained):
            pass

        code = bytearray(6 * 64)
        for i in range(0, len(code), 6):
            struct.pack_into("<2si", code, i, b"\xff\x15", 0x101000 - i - 6)
        code.append(0xC3)
        for hook in (ReturnUnconstrained(), CustomStub(), ReturnUnconstrained(length=2)):
            project = angr.Project(_pe_image(0x8100, code), auto_load_libs=False)
            target = project.loader.extern_object.make_extern("test_external").rebased_addr
            project.loader.memory.store(project.entry + 0x101000, struct.pack("<Q", target))
            project.hook(target, hook)
            cfg = project.analyses.CFGFast()
            sites = [
                src.addr
                for src, dst, data in cfg.graph.edges(data=True)
                if dst.addr == target and data["jumpkind"] == "Ijk_Call"
            ]
            assert sorted(sites) == list(range(project.entry, project.entry + 6 * 64, 6))
            stats = cfg._block_scan_stats
            assert stats.get("hook:revisit", 0) + stats.get("extern:known", 0) == 63
            if type(hook) is not ReturnUnconstrained or hook.kwargs:
                assert not stats.get("hook:batch", 0)
            elif stats.get("lift:peak_workers"):
                assert stats.get("hook:batch", 0) == 63

    def test_pe_lifting_bounded_padding(self):
        # Calls mark each RET as a function. The subsequent sweep sees
        # one-byte NOPs up to the next entry, with varying exact bounds.
        count = 33
        code = bytearray(5 * count)
        code.append(0xC3)
        for n in range(count):
            code.extend(b"\x90" * n)
            struct.pack_into("<Bi", code, 5 * n, 0xE8, len(code) - 5 * n - 5)
            code.append(0xC3)

        def analyze(rust):
            project = angr.Project(_pe_image(0x8100, code), auto_load_libs=False)
            with nullcontext() if rust else mock.patch.object(CFGFast, "_init_block_scanner", lambda self: None):
                cfg = project.analyses.CFGFast()
            return _digest(cfg)

        assert analyze(True) == analyze(False)

    def test_pe_lifting_matches_python_scan(self):
        # Distinct condition-code producers, a RIP-relative reference, a
        # folded call, and instructions that require an ordinary VEX lift.
        code = bytearray()
        for i in range(128):
            code.extend(bytes.fromhex("4883ec28 31d2 4885c9 7401 90"))
            if i % 8 == 3:
                # Flag consumers in front of an unconditional jump.
                code.extend(bytes.fromhex("4885c0 480f45da 48c1fb03 481bc9 eb01 90"))
            elif i % 8 == 7:
                # The same operands with a side exit require VEX statement indices.
                code.extend(bytes.fromhex("4885c0 480f45da 48c1fb03 481bc9 7401 90"))
            if i % 4 == 0:
                # A move between a flag producer and its branch.
                code.extend(bytes.fromhex("4823ca 408bc1 7501 90"))
            elif i % 4 == 1:
                # A reference in the same position must keep VEX's statement number.
                code.extend(bytes.fromhex("837b08ff 4c8d2d") + struct.pack("<i", 0x101000 - len(code) - 11))
                code.extend(bytes.fromhex("7401 90"))
            elif i % 4 == 2:
                code.extend(bytes.fromhex("f2440f10442410 66450f57c0 09d1 7501 90"))
            if i % 5 == 0:
                # A 32-bit LEA can expose a full-width intermediate as
                # an xref before VEX truncates the result to 32 bits.
                code.extend(b"\x48\x8d\x05" + struct.pack("<i", 0x101000 - len(code) - 7))
                code.extend(bytes.fromhex("8d4808"))
            elif i % 5 == 1:
                code.extend(bytes.fromhex("0f57c0 0f110424 0f10442410 31c0 8d4808 8bc8"))
            elif i % 5 == 2:
                code.extend(bytes.fromhex("84e4 0f95c1"))
            elif i % 5 == 3:
                code.extend(bytes.fromhex("660fefc0 f30f7f442410 4883caff"))
            elif i % 5 == 4:
                # A full-width pointer and a comparison that can fold a
                # read-only reference must retain the original data xrefs.
                code.extend(bytes.fromhex("48b80020104001000000 4883f800"))
                code.extend(b"\x48\x8b\x0d" + struct.pack("<i", 0x101000 - len(code) - 7))
                code.extend(bytes.fromhex("4883f900"))
            code.extend(b"\x48\x8d\x0d" + struct.pack("<i", 0x101000 - len(code) - 7))
            code.extend(b"\xff\x15" + struct.pack("<i", 0x101000 - len(code) - 6))
            code.extend(bytes.fromhex("4883c428"))
        code.append(0xC3)

        def analyze(rust):
            project = angr.Project(_pe_image(0x8100, code), auto_load_libs=False)
            with nullcontext() if rust else mock.patch.object(CFGFast, "_init_block_scanner", lambda self: None):
                cfg = project.analyses.CFGFast()
            return _digest(cfg)

        assert analyze(True) == analyze(False)

    def test_windows_nonreturning_interrupt(self):
        # The first interrupt establishes the handler. A later one can
        # use the native resolver without losing the syscall flag, return
        # address or statement location on the scan-time call edge.
        cfg, _, _ = self._run("x86_64/windows/fastfail.exe")
        stats = cfg._block_scan_stats
        assert stats.get("callback:syscall", 0) == 1
        assert stats.get("ijr:nonreturning_interrupt", 0) > 0

    def test_pending_job_resumption(self):
        for binary in ("x86_64/fauxware", "x86_64/windows/cancel.sys"):
            with mock.patch.object(CFGFast, "_queue_empty_in_rust", return_value=False):
                _, expected, before = self._run(binary)
            _, actual, after = self._run(binary)
            assert before == after
            assert expected == actual

    def test_smart_scan_kernel_addresses(self):
        code = bytes.fromhex("554889e531c05dc3")
        for base in (0x400000, 0xFFFFFFFF81000000):
            project = angr.load_shellcode(code, arch="AMD64", load_address=base)
            regions = [(base, base + len(code))]
            sweep = LinearSweepState(project.loader_snapshot(), regions, regions, 512, 0.6, 16384, False)
            segments = SegmentList()
            assert sweep.next_code_addr_smart(segments) == (base, [])
            assert sweep.next_addr == base
            sweep.next_addr = base + 2
            assert sweep.next_unscanned_addr(segments) == base + 3
            segments.occupy(base, 4, "nodecode")
            assert sweep.nodecode_bytes_ratio(segments, base + 4, 4) == 1.0
            sweep.next_addr = -1
            assert sweep.next_addr == -1

    def test_empty_amd64_lift_preserves_spotters(self):
        from pyvex.lifting.lift_function import lifters

        # Undecodable bytes followed by a return, a spotter instruction,
        # and UD2. Each address is allowed to reach the regular lifters.
        code = bytes.fromhex("06070ec3d50ac30f0bc30fb9ccc30fffccc3")

        def analyze():
            project = angr.load_shellcode(code, arch="AMD64", load_address=0x400000)
            return project.analyses.CFGFast(force_complete_scan=True)

        fast = analyze()
        assert fast._empty_amd64_lift(0x06, 0x07)
        assert fast._empty_amd64_lift(0x0F, 0xB9)
        assert fast._empty_amd64_lift(0x0F, 0xFF)
        assert fast._empty_amd64_lift(0x0F, 0x01, 0xF9)
        assert fast._empty_amd64_lift(0x48, 0x0F, 0x08)
        for prefix in ((0x0F, 0x01, 0xF8), (0x0F, 0x01, 0xD0), (0x48, 0x0F, 0x07)):
            assert not fast._empty_amd64_lift(*prefix)
        for first, second in ((0x0F, 0x0B), (0x0F, 0x01), (0x48, 0xCF), (0xD5, 0x0A)):
            assert not fast._empty_amd64_lift(first, second)
        with mock.patch.dict(lifters, AMD64=[*lifters["AMD64"], object]):
            assert not fast._empty_amd64_lift(0x06, 0x07)
        with mock.patch.object(CFGFast, "_empty_amd64_lift", return_value=False):
            fallback = analyze()
        assert _digest(fast) == _digest(fallback)
        assert fallback._block_scan_stats.get("escape:lift:no_instructions", 0) > fast._block_scan_stats.get(
            "escape:lift:no_instructions", 0
        )

    def test_partial_entry_keeps_data_and_stops_at_unsupported_instruction(self):
        # RIP-relative LEA, then an unsupported opcode. The normal scan
        # retains this partial block, including its reference to the string.
        code = bytes.fromhex("488d05390000000607c3").ljust(64, b"\xcc") + b"string\0" + b"\xcc" * 640

        def analyze():
            project = angr.load_shellcode(code, arch="AMD64", load_address=0x400000, start_offset=0x400000)
            # Keep the partial entry through the final bad-function cleanup for inspection.
            cfg = project.analyses.CFGFast(drop_bad_funcs=False)
            assert cfg.model.get_any_node(0x400000).size == 7
            assert 0x400040 in cfg.model.memory_data
            return _digest(cfg), [(s.start, s.end, s.sort) for s in cfg._seg_list], cfg._block_scan_stats

        graph, ranges, stats = analyze()
        with mock.patch.object(CFGFast, "_empty_amd64_lift", return_value=False):
            original, expected_ranges, fallback = analyze()
        assert original == graph
        assert expected_ranges == ranges
        assert stats.get("escape:lift:partial_nodecode", 0) < fallback["escape:lift:partial_nodecode"]

    def test_partial_sweep_preserves_spotter_and_nodecode_ranges(self):
        # The entry returns before the sweep visits each partial block.
        # Mix rejected suffixes with a spotter instruction, UD2 and UD0.
        code = bytes.fromhex("c331c00607c331c0d50ac331c00f0bc331c00fffccc3580607c3") + b"\xcc" * 640

        def analyze():
            p = angr.load_shellcode(code, arch="AMD64", load_address=0x400000)
            cfg = p.analyses.CFGFast(force_complete_scan=True)
            return _digest(cfg), [(s.start, s.end, s.sort) for s in cfg._seg_list], cfg._block_scan_stats

        graph, ranges, stats = analyze()
        with mock.patch.object(CFGFast, "_empty_amd64_lift", return_value=False):
            original, expected_ranges, fallback = analyze()
        assert original == graph
        assert expected_ranges == ranges
        assert 0 < stats["escape:lift:partial_nodecode"] < fallback["escape:lift:partial_nodecode"]

    def test_large_sweep_with_pointer_targets(self):
        # A high mapping large enough to enable the dense scan and, on
        # supported platforms, VEX prefetch. The repeated call/return blocks
        # have unvisited gaps that reference a string in the same region.
        base = 0xFFFFFFFF81000000
        code = bytearray(b"\xcc" * (1024 * 1024 + 0x4000))
        # Include return sites where strict and ordinary VEX blocks end at
        # different instructions (JRCXZ, JECXZ and LOOP).
        returns = ("c3", "31c0c3", "e300c3", "67e300c3", "e200c3", "7500c3", "0f0b")
        for i in range(0, 0x8000, 0x40):
            body = bytes.fromhex(returns[(i // 0x40) % len(returns)])
            code[i : i + 5] = bytes.fromhex("e81b000000")
            code[i + 5 : i + 5 + len(body)] = body
            code[i + 32 : i + 35] = bytes.fromhex("31c0c3")
            code[i + 16 : i + 24] = b"\x48\x8d\x05" + (0x9000 - i - 23).to_bytes(4, "little") + b"\xc3"
        code[0x9000:0x900C] = b"hello world\x00"
        # Independently discovered entries may be lifted ahead of the
        # sweep. Only the main scan can decide which ones to visit.
        for off in range(0xA000, 0xB000, 0x20):
            code[off : off + 9] = bytes.fromhex("4883ec284883c428c3")

        def analyze(resume):
            project = angr.load_shellcode(bytes(code), arch="AMD64", load_address=base)
            with mock.patch.object(CFGFast, "_queue_empty_in_rust", return_value=resume):
                return project.analyses.CFGFast()

        fast = analyze(True)
        assert fast._block_scan_stats["qe:J.force_job"] > 0
        assert fast._block_scan_stats["qe:I.prolog_job"] > 0
        assert base + 0x9000 in fast.model.memory_data
        assert _digest(fast) == _digest(analyze(False))

    def test_scan_graph_publication(self):
        # Mix long branch chains with short functions and pending returns.
        # Read the temporary graphs before make_functions replaces them.
        base = 0xFFFFFFFF81000000
        code = bytearray(b"\xcc" * (1024 * 1024 + 0x4000))
        for i in range(32):
            off = i * 5
            target = 0x1000 + i * 0x200
            code[off : off + 5] = b"\xe8" + (target - off - 5).to_bytes(4, "little")
            body = b"\x75\x01\x90" * (2 if i % 2 else 48) + b"\xc3"
            code[target : target + len(body)] = body
        code[32 * 5] = 0xC3
        post_analysis = CFGFast._post_analysis

        def analyze(progress):
            project = angr.load_shellcode(bytes(code), arch="AMD64", load_address=base)
            scan = {}

            def snapshot(cfg):
                store = cfg.kb.functions._store
                for addr in cfg.kb.functions:
                    count = store.block_count(addr)
                    generation = store.generation(addr)
                    graph = store.graph(addr)
                    assert count == graph.local_count()
                    assert store.generation(addr) == generation
                    scan[addr] = generation, graph.to_bytes()
                return post_analysis(cfg)

            with mock.patch.object(CFGFast, "_post_analysis", snapshot):
                cfg = project.analyses.CFGFast(progress_callback=progress)
            assert len(scan) >= 33
            return scan, _digest(cfg)

        # A progress observer can inspect the scan after any job.
        assert analyze(None) == analyze(lambda *args, **kwargs: None)
