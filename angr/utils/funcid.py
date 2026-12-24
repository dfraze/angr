# pylint:disable=too-many-boolean-expressions
from __future__ import annotations

import struct
from typing import Any

import capstone

from angr.codenode import FuncNode
from angr.knowledge_plugins.functions import Function
from angr.rustylib.function_graph import SiteKind


def is_function_security_check_cookie(func, project, security_cookie_addr: int) -> bool:
    # disassemble the first instruction
    if func.is_plt or func.is_syscall or func.is_simprocedure:
        return False
    block = project.factory.block(func.addr)
    if block.instructions != 2:
        return False
    if not block.capstone.insns or len(block.capstone.insns) != 2:
        return False
    ins0 = block.capstone.insns[0]
    if (
        project.arch.name == "AMD64"
        and ins0.mnemonic == "cmp"
        and len(ins0.operands) == 2
        and ins0.operands[0].type == capstone.x86.X86_OP_REG
        and ins0.operands[0].reg == capstone.x86.X86_REG_RCX
        and ins0.operands[1].type == capstone.x86.X86_OP_MEM
        and ins0.operands[1].mem.base == capstone.x86.X86_REG_RIP
        and ins0.operands[1].mem.index == 0
        and ins0.operands[1].mem.disp + ins0.address + ins0.size == security_cookie_addr
    ):
        ins1 = block.capstone.insns[1]
        if ins1.mnemonic == "jne":
            return True
    if (
        project.arch.name == "X86"
        and ins0.mnemonic == "cmp"
        and len(ins0.operands) == 2
        and ins0.operands[0].type == capstone.x86.X86_OP_REG
        and ins0.operands[0].reg == capstone.x86.X86_REG_ECX
        and ins0.operands[1].type == capstone.x86.X86_OP_MEM
        and ins0.operands[1].mem.base == 0
        and ins0.operands[1].mem.disp == security_cookie_addr
        and ins0.operands[1].mem.index == 0
    ):
        ins1 = block.capstone.insns[1]
        if ins1.mnemonic == "jne":
            return True
    return False


def is_function_security_check_cookie_strict(func: Function, project) -> tuple[bool, int | None]:
    # security_cookie_addr is unavailable; we examine all bytes in this function
    if func.is_plt or func.is_syscall or func.is_simprocedure:
        return False, None
    if len(func.block_addrs_set) not in {5, 6}:
        return False, None
    block_bytes: list[tuple[int, Any, bytes]] = [
        (b.addr, b, b.bytes)
        for b in sorted(func.blocks, key=lambda b: b.addr)
        if isinstance(b.addr, int) and b.bytes is not None
    ]
    if block_bytes[0][0] != func.addr:
        # the first block is probably the BugCheck function - skip it
        block_bytes = block_bytes[1:]
    elif len(block_bytes) == 6:
        # skip the last block, which is probably the BugCheck function
        block_bytes = block_bytes[:-1]
    if len(block_bytes) != 5:
        return False, None

    # check the first block
    # cmp  rcx, [xxx]
    # jnz  xxx
    first_block = block_bytes[0][1]
    if len(first_block.capstone.insns) != 2:
        return False, None
    ins0 = first_block.capstone.insns[0]
    security_cookie_addr = None
    if (
        project.arch.name == "AMD64"
        and ins0.mnemonic == "cmp"
        and len(ins0.operands) == 2
        and ins0.operands[0].type == capstone.x86.X86_OP_REG
        and ins0.operands[0].reg == capstone.x86.X86_REG_RCX
        and ins0.operands[1].type == capstone.x86.X86_OP_MEM
        and ins0.operands[1].mem.base == capstone.x86.X86_REG_RIP
        and ins0.operands[1].mem.index == 0
    ):
        ins1 = first_block.capstone.insns[1]
        if ins1.mnemonic == "jne":
            security_cookie_addr = ins0.operands[1].mem.disp + ins0.address + ins0.size
    if (
        project.arch.name == "X86"
        and ins0.mnemonic == "cmp"
        and len(ins0.operands) == 2
        and ins0.operands[0].type == capstone.x86.X86_OP_REG
        and ins0.operands[0].reg == capstone.x86.X86_REG_ECX
        and ins0.operands[1].type == capstone.x86.X86_OP_MEM
        and ins0.operands[1].mem.base == 0
        and ins0.operands[1].mem.index == 0
    ):
        ins1 = first_block.capstone.insns[1]
        if ins1.mnemonic == "jne":
            security_cookie_addr = ins0.operands[1].mem.disp

    if security_cookie_addr is None:
        return False, None

    # the last block should be a jump
    last_block = block_bytes[-1][1]
    if len(last_block.capstone.insns) != 1:
        return False, None
    last_insn = last_block.capstone.insns[-1]
    if last_insn.mnemonic != "jmp":
        return False, None

    # check the bytes of the remaining three blocks
    if project.arch.name == "AMD64":
        expected_bytes = [b"\x48\xc1\xc1\x10\x66\xf7\xc1\xff\xff\x75\x01", b"\xc3", b"\x48\xc1\xc9\x10"]
    else:
        # TODO: x86 bytes
        expected_bytes = []

    existing_bytes = []
    for i, b in enumerate(block_bytes[1:-1]):
        block = b[2]
        max_block_size = block_bytes[1 + i + 1][0] - b[0]
        existing_bytes.append(block[:max_block_size])
    # normalize the block bytes if needed
    if existing_bytes == expected_bytes:
        return True, security_cookie_addr
    return False, None


def is_function_security_init_cookie(func: Function, project, security_cookie_addr: int | None) -> bool:
    if func.is_plt or func.is_syscall or func.is_simprocedure:
        return False
    # Most functions simply read the cookie. Check the shape of their
    # return sites before materializing endpoint sets and CodeNode objects.
    graph = func._graph
    if graph is None:
        return False
    sites = graph.sites(SiteKind.RET)
    if len(sites) not in (1, 2):
        return False
    incoming = graph.local_predecessors(sites[0]) if len(sites) == 1 else None
    if incoming is not None and len(incoming) != 2:
        return False
    # Only the number and extent of endpoints matter. Aliases, hooks
    # and existing Python node views retain normal CodeNode semantics.
    endpoints = graph._block_endpoints() if type(func) is Function and func._node_objs is None else None
    if endpoints is None:
        endpoints = [(node.addr, node.size) for node in func.endpoints]
    if len(endpoints) != len(sites):
        return False
    if incoming is not None:
        preds = [graph.node(pred)[1:3] for pred in incoming]
    else:
        (a, size_a), (b, size_b) = sorted(endpoints)
        if a == b or a + size_a != b + size_b:
            return False
        preds = [(a, b - a)]
    for node_addr, node_size in preds:
        # lift the block and check the last instruction
        block = project.factory.block(node_addr, size=node_size)
        # Every RIP-relative mov from a register ends with disp32. Search
        # the entire slice since disassembly can stop before its end.
        if (
            project.arch.name == "AMD64"
            and (data := block.bytes) is not None
            and not any(
                data[i - 1] & 0xC7 == 0x05
                and struct.unpack_from("<i", data, i)[0] + node_addr + i + 4 == security_cookie_addr
                for i in range(2, len(data) - 3)
            )
        ):
            continue
        if not block.instructions:
            continue
        if not block.capstone.insns:
            continue
        last_insn = block.capstone.insns[-1]
        if (
            project.arch.name == "AMD64"
            and last_insn.mnemonic == "mov"
            and len(last_insn.operands) == 2
            and last_insn.operands[0].type == capstone.x86.X86_OP_MEM
            and last_insn.operands[0].mem.base == capstone.x86.X86_REG_RIP
            and last_insn.operands[0].mem.index == 0
            and last_insn.operands[0].mem.disp + last_insn.address + last_insn.size == security_cookie_addr
            and last_insn.operands[1].type == capstone.x86.X86_OP_REG
        ) or (
            project.arch.name == "X86"
            and last_insn.mnemonic == "mov"
            and len(last_insn.operands) == 2
            and last_insn.operands[0].type == capstone.x86.X86_OP_MEM
            and last_insn.operands[0].mem.base == 0
            and last_insn.operands[0].mem.index == 0
            and last_insn.operands[0].mem.disp == security_cookie_addr
            and last_insn.operands[1].type == capstone.x86.X86_OP_REG
        ):
            return True
    return False


def is_function_security_init_cookie_win8(func: Function, project, security_cookie_addr: int) -> bool:
    # disassemble the first instruction
    if func.is_plt or func.is_syscall or func.is_simprocedure:
        return False
    block = project.factory.block(func.addr)
    if block.instructions != 3:
        return False
    if not block.capstone.insns or len(block.capstone.insns) != 3:
        return False
    ins0 = block.capstone.insns[0]
    if (
        ins0.mnemonic == "mov"
        and len(ins0.operands) == 2
        and ins0.operands[0].type == capstone.x86.X86_OP_REG
        and ins0.operands[0].reg == capstone.x86.X86_REG_RAX
        and ins0.operands[1].type == capstone.x86.X86_OP_MEM
        and ins0.operands[1].mem.base == capstone.x86.X86_REG_RIP
        and ins0.operands[1].mem.index == 0
        and ins0.operands[1].mem.disp + ins0.address + ins0.size == security_cookie_addr
    ):
        ins1 = block.capstone.insns[-1]
        if ins1.mnemonic == "je":
            succs = list(func.graph.successors(func.get_node(block.addr)))
            if len(succs) > 2:
                return False
            for succ in succs:
                succ_block = project.factory.block(succ.addr)
                if succ_block.instructions:
                    first_insn = succ_block.capstone.insns[0]
                    if (
                        first_insn.mnemonic == "movabs"
                        and len(first_insn.operands) == 2
                        and first_insn.operands[1].type == capstone.x86.X86_OP_IMM
                        and first_insn.operands[1].imm == 0x2B992DDFA232
                    ):
                        return True
    return False


def is_function_likely_security_init_cookie(func: Function) -> bool:
    """
    Conducts a fuzzy match for security_init_cookie function.
    """

    callees = {node.addr for node in func.transition_graph if isinstance(node, FuncNode)}
    callee_funcs = [
        func.project.kb.functions.get_by_addr(addr) for addr in callees if func.project.kb.functions.contains_addr(addr)
    ]
    callee_names = {callee.name for callee in callee_funcs}
    return bool(
        callee_names.issuperset(
            {
                "GetSystemTimeAsFileTime",
                "GetCurrentProcessId",
                "GetCurrentThreadId",
                "GetTickCount",
                "QueryPerformanceCounter",
            }
        )
    )
