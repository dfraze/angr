//! Drivers for CFGFast post-analysis passes.
//!
//! `OverlapScan` (`angr.rustylib.cfg.post.OverlapScan`) runs the two walks of
//! `CFGFast._remove_redundant_overlapping_blocks` over the sorted node keys of a `CfgGraph`: it picks the
//! function heads that may start with alignment nops, then yields the pairs of overlapping blocks in the order the
//! Python loop visits them. Straightforward x86 padding edits run here and unusual cases go back to Python.
//! Each filter reads the live graph at its original position in the walk.

use std::collections::HashSet;
use std::sync::Arc;

use pyo3::exceptions::PyRuntimeError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::cfg::block::BlockScanner;
use crate::cfg::graph::{CfgGraph, NodeFields, PRESENT_JUMPKIND};
use crate::cfg::scan::{LoaderSnapshot, Snapshot};
use crate::function_core::{CoreRef, FunctionIndex, FunctionRows};
use crate::function_graph::{FunctionGraph, NodeKind};
use crate::memory_data::{MemoryDataStore, SORT_UNKNOWN, SORT_UNSPECIFIED};
use crate::recovery_functions::RecoveryFunctions;
use crate::segmentlist::SegmentList;
use crate::shared_borrow::SharedBorrow;
use crate::vexlift::{IJK_NODECODE, VEX_IRSB_MAX_SIZE, VexLifter};

/// Candidate blocks of one small function, in reverse address order.
/// The pair stores the block key and the number of outgoing edges.
type Suspect = (u64, Vec<(Key, usize)>);

type BlockChecks = (
    Py<BlockScanner>,
    Py<MemoryDataStore>,
    Py<SegmentList>,
    FxHashSet<u64>,
);

/// Ordinary VEX lifts and end-of-block checks usually clear an entire
/// function. Only create Python tuples for functions that need another
/// look. Never skip part of the ordered fallback for a suspect function.
fn clear_decoded(py: Python<'_>, suspects: &mut Vec<Suspect>, checks: BlockChecks) {
    let (scanner, data, segments, hooks) = checks;
    let Ok(scanner) = scanner.bind(py).try_borrow() else {
        return;
    };
    if !scanner.has_worker_lifters() {
        return;
    }
    let mut requests = Vec::new();
    let mut pending = Vec::new();
    let mut decoded = Vec::new();
    for &((a, _), _) in suspects.iter().flat_map(|(_, blocks)| blocks) {
        if hooks.contains(&a) {
            decoded.push(None);
        } else if scanner.decoded_boundary(a).is_some() {
            decoded.push(Some(a));
        } else {
            requests.push((a, VEX_IRSB_MAX_SIZE));
            pending.push(decoded.len());
            decoded.push(None);
        }
    }
    if let Some(fresh) = scanner.post_lifts(py, &requests, false, |s| {
        (s.jumpkind != IJK_NODECODE).then_some(s.addr)
    }) {
        for (i, value) in pending.into_iter().zip(fresh) {
            decoded[i] = value;
        }
    }
    let Ok(data) = data.bind(py).try_borrow() else {
        return;
    };
    let Ok(segments) = segments.bind(py).try_borrow() else {
        return;
    };
    let mut offset = 0;
    suspects.retain(|(_, blocks)| {
        let check = &decoded[offset..offset + blocks.len()];
        offset += blocks.len();
        blocks
            .iter()
            .zip(check)
            .any(|(&((addr, size), degree), &decoded)| {
                if decoded != Some(addr) {
                    return true;
                }
                if degree != 0 {
                    return false;
                }
                let Some(end) = addr.checked_add(size as u64) else {
                    return true;
                };
                segments.sort_at(end) == Some("nodecode")
                    || data.inner.recs.get(&end).is_some_and(|md| {
                        md.size.unwrap_or(0) != 0
                            && !matches!(md.sort, SORT_UNKNOWN | SORT_UNSPECIFIED)
                    })
            })
    });
}

/// Read the scan-time graphs before drop_bad_functions starts mutating them.
/// Preserve the order of all VEX checks and leave the actual deletions in
/// Python. ARM uses additional Thumb aliases and takes the Python path.
#[pyfunction]
#[pyo3(signature = (graph, functions, prologues, symbols, limit, checks=None))]
fn bad_function_candidates(
    py: Python<'_>,
    graph: &CfgGraph,
    functions: &RecoveryFunctions,
    prologues: FxHashSet<u64>,
    symbols: FxHashSet<u64>,
    limit: usize,
    checks: Option<BlockChecks>,
) -> PyResult<(Vec<u64>, Vec<Suspect>)> {
    let mut nodes = Vec::new();
    let mut suspects = Vec::new();
    graph.with_store(|s| {
        let mut addrs = if prologues.is_empty() {
            Vec::new()
        } else {
            s.block_starts()?
        };
        if let Some(pool) = crate::cfg::parallel::node_pool(addrs.len()) {
            pool.install(|| addrs.par_sort_unstable());
        } else {
            addrs.sort_unstable();
        }
        for addr in functions.addrs() {
            if prologues.contains(&addr)
                && let Some(i) = addrs.partition_point(|&a| a < addr).checked_sub(1)
                && let Some(id) = s.first_node_at_addr(addrs[i])?
            {
                let (start, size) = s.node_key(id)?;
                if (addr as i128) < start as i128 + size as i128 {
                    let (base, ins) = s.node_ins_slice(id)?;
                    let mut at = base as u128;
                    if !ins.iter().any(|&len| {
                        let hit = at == addr as u128;
                        at += len as u128;
                        hit
                    }) {
                        nodes.push(addr);
                        continue;
                    }
                }
            }
            let record = functions.lookup(addr).expect("indexed function");
            if record.returning == Some(true) || symbols.contains(&addr) {
                continue;
            }
            let addrs;
            let prefix = record.graph.short_locals();
            if prefix.as_ref().is_some_and(|p| p.count() >= limit) {
                continue;
            }
            let locals = if let Some(locals) = prefix.as_ref().and_then(|p| p.complete()) {
                locals
            } else {
                let graph = record.graph.borrow(py);
                if graph.local_count() >= limit {
                    continue;
                }
                addrs = graph.local_addrs();
                &addrs
            };
            if locals.len() >= limit {
                continue;
            }
            let mut blocks = Vec::new();
            for &block in locals {
                if let Some(id) = s.first_node_at_addr(block)? {
                    let key = s.node_key(id)?;
                    let degree = s.out_degree(id)?;
                    if key.1 > 0 && degree < 2 {
                        blocks.push((key, degree));
                    }
                }
            }
            if !blocks.is_empty() {
                blocks.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
                suspects.push((addr, blocks));
            }
        }
        Ok(())
    })?;
    if let Some(checks) = checks {
        clear_decoded(py, &mut suspects, checks);
    }
    Ok((nodes, suspects))
}

type Key = (u64, i64);

/// Necessary graph conditions for CFGFast._absorb_eh_frame_chunks. The membership and
/// ownership checks still run in Python, in order, as earlier chunks can disappear.
#[pyfunction]
fn eh_frame_candidates(graph: &CfgGraph, addrs: Vec<u64>) -> PyResult<Vec<u64>> {
    graph.with_store(|s| {
        Ok(s.filter_entries(
            addrs,
            |&a| (a, None),
            |node| {
                let addr = node.key().0;
                let mut jumped_to = false;
                for (src, jk) in node.predecessors() {
                    match jk {
                        Some("Ijk_FakeRet") => continue,
                        Some("Ijk_Boring") => {
                            let (start, size) = src.key();
                            jumped_to |= size == -1 || start as i128 + size as i128 != addr as i128;
                        }
                        _ => return false,
                    }
                }
                jumped_to
            },
        ))
    })
}

/// An entry tail jump must have just one non-fakeret edge, to a lower address.
/// With a recovery store, test known targets and confirmation in the same
/// pass. Functions may be added while Python consumes the result, so it
/// still checks each surviving candidate in the original address order.
#[pyfunction]
#[pyo3(signature = (graph, addrs, seeds=None))]
fn tail_jump_candidates(
    graph: &CfgGraph,
    addrs: &Bound<'_, PyAny>,
    seeds: Option<FxHashSet<u64>>,
) -> PyResult<Vec<u64>> {
    let store = addrs.cast::<RecoveryFunctions>().ok().map(|fm| fm.borrow());
    let known = store.as_deref();
    let addrs = match known {
        Some(fm) => fm.addrs(),
        None => addrs.extract()?,
    };
    graph.with_store(|s| {
        Ok(s.filter_entries(
            addrs,
            |&a| (a, None),
            |node| {
                let mut edges = node
                    .successors()
                    .filter(|&(_, jk)| jk != Some("Ijk_FakeRet"));
                let Some((dst, Some("Ijk_Boring"))) = edges.next() else {
                    return false;
                };
                let target = dst.key().0;
                let addr = node.key().0;
                target < addr
                    && edges.next().is_none()
                    && known.is_none_or(|fm| !fm.contains(target))
                    && seeds.as_ref().is_none_or(|set| {
                        set.contains(&addr)
                            || node.predecessors().any(|(_, jk)| jk == Some("Ijk_Call"))
                    })
            },
        ))
    })
}

// ---------------------------------------------------------------------------------------------------------------
// x86 first-instruction classification
// ---------------------------------------------------------------------------------------------------------------

/// What the first x86 instruction of some bytes can be, as far as the overlap pass cares.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum X86Head {
    /// May be what `CFGBase._is_noop_insn` calls a nop (capstone `nop`, `lea r, [r]`, `mov r, r`, `ud0/1/2`), or
    /// may start a block that `CFGBase._is_noop_block` accepts; only lifting can tell.
    Unknown,
    /// Certainly not a nop in the `_is_noop_insn` sense, but the block might still lift to a VEX no-op block.
    NotNopInsn,
    /// Certainly not a nop, and it writes a register other than the PC, writes memory or leaves the block, so no
    /// block starting with it is a no-op block.
    Effectful,
}

pub(crate) fn is_legacy_prefix(b: u8) -> bool {
    matches!(
        b,
        0xF0 | 0xF2 | 0xF3 | 0x2E | 0x36 | 0x3E | 0x26 | 0x64 | 0x65 | 0x66 | 0x67
    )
}

/// Classify the first instruction in `bytes` (decoded in 64-bit mode if `is_64`). Conservative: anything not
/// recognized is `Unknown`.
pub fn classify_x86_head(bytes: &[u8], is_64: bool) -> X86Head {
    // Capstone emits ENDBR or PAUSE. VEX can still lift a no-op block.
    if matches!(
        bytes,
        [0xf3, 0x0f, 0x1e, 0xfa | 0xfb, ..] | [0xf3, 0x90, ..]
    ) {
        return X86Head::NotNopInsn;
    }
    // A direct jump with a nonzero displacement cannot fall through.
    if matches!(bytes, [0xe9, _, _, _, _, ..] if bytes[1..5] != [0; 4])
        || matches!(bytes, [0xeb, 1..=255, ..])
    {
        return X86Head::Effectful;
    }
    let mut i = 0usize;
    let mut rex = 0u8;
    let mut opsize_or_addrsize = false;
    loop {
        let Some(&b) = bytes.get(i) else {
            return X86Head::Unknown;
        };
        if is_legacy_prefix(b) {
            // a REX prefix that is not right before the opcode is ignored
            rex = 0;
            opsize_or_addrsize |= b == 0x66 || b == 0x67;
        } else if is_64 && (0x40..=0x4F).contains(&b) {
            rex = b;
        } else {
            break;
        }
        i += 1;
        if i >= 15 {
            return X86Head::Unknown;
        }
    }
    let op = bytes[i];
    let modrm = bytes.get(i + 1).copied();
    match op {
        // nop, xchg r8, rax, pause; int3 (an int3 run is accepted by _is_noop_block)
        0x90 | 0xCC => X86Head::Unknown,
        0x0F => match modrm {
            // ud2, prefetch, hint nops, ud1, ud0
            Some(0x0B | 0x0D | 0x18..=0x1F | 0xB9 | 0xFF) | None => X86Head::Unknown,
            // endbr, prefetch-like encodings and SSE nops lift to nothing; jumps may go to the next instruction
            Some(_) => X86Head::NotNopInsn,
        },
        // mov r/m, r and mov r, r/m: a nop only between one register and itself
        0x88..=0x8B => match modrm {
            Some(m) if m >> 6 == 3 => {
                let reg = ((m >> 3) & 7) | ((rex & 4) << 1);
                let rm = (m & 7) | ((rex & 1) << 3);
                if reg == rm {
                    X86Head::Unknown
                } else {
                    X86Head::Effectful
                }
            }
            Some(_) => X86Head::Effectful,
            None => X86Head::Unknown,
        },
        // lea: a nop only for lea r, [r + 0]
        0x8D => match modrm {
            Some(m) if opsize_or_addrsize || m >> 6 == 3 => X86Head::Unknown,
            Some(m) => {
                let mode = m >> 6;
                let reg = ((m >> 3) & 7) | ((rex & 4) << 1);
                let (base, disp) = if m & 7 == 4 {
                    let Some(&sib) = bytes.get(i + 2) else {
                        return X86Head::Unknown;
                    };
                    // Only an absent index can match lea r, [r + 0].
                    if (sib >> 3) & 7 != 4 || rex & 2 != 0 {
                        return X86Head::Effectful;
                    }
                    (sib & 7, i + 3)
                } else {
                    (m & 7, i + 2)
                };
                if mode == 0 && base == 5 {
                    // rip-relative or absolute
                    return X86Head::Effectful;
                }
                if reg != (base | ((rex & 1) << 3)) {
                    return X86Head::Effectful;
                }
                let zero_disp = match mode {
                    0 => true,
                    1 => bytes.get(disp).map(|&d| d == 0).unwrap_or(true),
                    _ => bytes
                        .get(disp..disp + 4)
                        .map(|d| d.iter().all(|&x| x == 0))
                        .unwrap_or(true),
                };
                if zero_disp {
                    X86Head::Unknown
                } else {
                    X86Head::Effectful
                }
            }
            None => X86Head::Unknown,
        },
        // xchg r, r may lift to nothing; fwait and x87 (fnop) may too; hlt; jmp may go to the next instruction
        0x86 | 0x87 | 0x91..=0x97 | 0x9B | 0xD8..=0xDF | 0xF4 | 0xE9 | 0xEB => X86Head::NotNopInsn,
        // VEX/EVEX encodings never decode to `nop`, `lea` or `mov`, but may lift to nothing
        0xC4 | 0xC5 | 0x62 => X86Head::NotNopInsn,
        // These opcodes are not valid in 64-bit mode. capstone does not decode them, and a block without capstone
        // instructions is an alignment, so we return `X86Head::Unknown` for these opcodes.
        0x06 | 0x07 | 0x0E | 0x16 | 0x17 | 0x1E | 0x1F | 0x27 | 0x2F | 0x37 | 0x3F | 0x60
        | 0x61 | 0x82 | 0x9A | 0xCE | 0xD4 | 0xD5 | 0xD6 | 0xEA
            if is_64 =>
        {
            X86Head::Unknown
        }
        _ => X86Head::Effectful,
    }
}

/// The nop encodings compilers pad with, on which pyvex (a no-op block) and capstone (`nop`) agree in both x86
/// modes; `tests/analyses/cfg/test_cfgfast_overlapping_blocks.py` checks that they still do.
pub const X86_NOPS: [&[u8]; 17] = [
    b"\x90",
    b"\x66\x90",
    b"\x0f\x1f\x00",
    b"\x0f\x1f\x40\x00",
    b"\x0f\x1f\x44\x00\x00",
    b"\x66\x0f\x1f\x44\x00\x00",
    b"\x0f\x1f\x80\x00\x00\x00\x00",
    b"\x0f\x1f\x84\x00\x00\x00\x00\x00",
    b"\x66\x0f\x1f\x84\x00\x00\x00\x00\x00",
    b"\x2e\x0f\x1f\x84\x00\x00\x00\x00\x00",
    b"\x66\x66\x0f\x1f\x84\x00\x00\x00\x00\x00",
    b"\x66\x2e\x0f\x1f\x84\x00\x00\x00\x00\x00",
    b"\x66\x66\x2e\x0f\x1f\x84\x00\x00\x00\x00\x00",
    b"\x66\x66\x66\x2e\x0f\x1f\x84\x00\x00\x00\x00\x00",
    b"\x66\x66\x66\x66\x2e\x0f\x1f\x84\x00\x00\x00\x00\x00",
    b"\x66\x66\x66\x66\x66\x2e\x0f\x1f\x84\x00\x00\x00\x00\x00",
    b"\x66\x66\x66\x66\x66\x66\x2e\x0f\x1f\x84\x00\x00\x00\x00\x00",
];

/// The length of the nop from `X86_NOPS` that `bytes` starts with.
pub fn x86_nop_len(bytes: &[u8]) -> Option<usize> {
    match bytes.first()? {
        0x90 => return Some(1),
        0x66 | 0x0f | 0x2e => {}
        _ => return None,
    }
    X86_NOPS
        .iter()
        .find(|n| bytes.starts_with(n))
        .map(|n| n.len())
}

/// The nop length `_remove_redundant_overlapping_blocks` computes for a block lifted at `addr` with at most
/// `max_size` bytes (`_lift`, `_is_noop_block`, `_get_nop_length`), when the bytes alone decide it: the leading
/// nops from `X86_NOPS`, followed by an effectful instruction or by the end of the block. None otherwise.
pub fn x86_leading_nop_len(bytes: &[u8], max_size: usize, is_64: bool) -> Option<usize> {
    let mut pos = 0usize;
    while pos < max_size {
        let rest = bytes.get(pos..)?;
        match x86_nop_len(rest) {
            // VEX lifts only whole instructions that fit; the block then is nops only
            Some(len) if pos + len > max_size => return Some(pos),
            Some(len) => pos += len,
            None => {
                // Capstone doesn't count ENDBR64 as padding, but VEX treats it
                // as a no-op. Only decide when the next instruction also fits
                // and makes the block effectful (call, return or push).
                if is_64 && let Some(body) = rest.strip_prefix(b"\xf3\x0f\x1e\xfa") {
                    let n = match body {
                        [0xe8, _, _, _, _, ..] => 5,
                        [0xc3 | 0x50..=0x57, ..] => 1,
                        [0x41, 0x50..=0x57, ..] => 2,
                        _ => return None,
                    };
                    return (pos + 4 + n <= max_size).then_some(pos);
                }
                return (classify_x86_head(rest, is_64) == X86Head::Effectful).then_some(pos);
            }
        }
    }
    Some(pos)
}

/// CFGBase._is_noop_insn counts register self-moves as padding. Restrict
/// this rule to Capstone checks: a 32-bit write in 64-bit mode can clear
/// the high bits and VEX may correctly report a non-empty block.
fn capstone_padding_len(bytes: &[u8], is_64: bool) -> Option<usize> {
    let (rex, body) = match bytes {
        [rex @ 0x40..=0x4f, rest @ ..] if is_64 => (*rex, rest),
        _ => (0, bytes),
    };
    if let [0x88..=0x8b, m @ 0xc0..=0xff, ..] = body
        && (m >> 3) & 7 == m & 7
        && (rex >> 2) & 1 == rex & 1
    {
        return Some(2 + usize::from(rex != 0));
    }
    x86_nop_len(bytes)
}

/// A cut-off instruction after padding is invisible to Capstone. Reject
/// padding only when we have a complete, known non-nop encoding.
fn follows_padding(bytes: &[u8], is_64: bool) -> bool {
    if matches!(
        bytes,
        [0xf3, 0x0f, 0x1e, 0xfa | 0xfb, ..] | [0xf3, 0x90, ..] | [0xcc, ..]
    ) {
        return true;
    }
    let body = match bytes {
        [0x40..=0x4f, rest @ ..] if is_64 => rest,
        _ => bytes,
    };
    match body {
        [b, ..] if is_complete_one_byte_insn(*b) => true,
        [0xe8 | 0xe9, _, _, _, _, ..] | [0x70..=0x7f | 0xeb, _, ..] => true,
        [0x31 | 0x33 | 0x39 | 0x3b | 0x85, 0xc0..=0xff, ..] => true,
        [0x0f, 0xb6 | 0xb7 | 0xbe | 0xbf, m, ..] => *m >= 0xc0 || body.len() >= 8,
        [0x88..=0x8b, 0xc0..=0xff, ..] => classify_x86_head(bytes, is_64) == X86Head::Effectful,
        [0x63 | 0x89 | 0x8b, m, ..] if m >> 6 < 3 => body.len() >= 7,
        _ => false,
    }
}

/// Whether capstone decodes `bytes` into nothing but nops (`block.capstone.insns and all(_is_noop_insn(...))`):
/// true for a sequence of nops from `X86_NOPS`, false when the first instruction is not a nop. None if unknown.
pub fn x86_all_nops(bytes: &[u8], is_64: bool) -> Option<bool> {
    if bytes.is_empty() {
        return Some(false);
    }
    if capstone_padding_len(bytes, is_64).is_none() {
        // capstone decodes a non-nop first instruction, or nothing at all when it is cut off
        return match classify_x86_head(bytes, is_64) {
            X86Head::Unknown => None,
            _ => Some(false),
        };
    }
    let mut pos = 0usize;
    while pos < bytes.len() {
        match capstone_padding_len(&bytes[pos..], is_64) {
            Some(len) if pos + len <= bytes.len() => pos += len,
            None if follows_padding(&bytes[pos..], is_64) => return Some(false),
            // a cut-off or unknown instruction after the first nop: capstone may or may not decode it
            _ => return None,
        }
    }
    Some(true)
}

/// What `_split_leading_nops` does with a function head.
enum Head {
    /// It leaves the head alone.
    Untouched,
    /// The head starts with this many bytes of nops, and no node starts after them.
    Split(u64),
    /// Only lifting can tell.
    Unknown,
}

/// Does this wrapping half-open address range contain a stop point?
/// The first candidate at or above the start and the first after wrapping
/// are the only possibilities. Most ranges end before the first hook.
fn has_stop(sorted: &[u64], addr: u64, len: u64) -> bool {
    let Some(&first) = sorted.first() else {
        return false;
    };
    if first.wrapping_sub(addr) < len {
        return true;
    }
    if addr <= first || addr > sorted[sorted.len() - 1] {
        return false;
    }
    let i = sorted.partition_point(|&a| a < addr);
    sorted[i] - addr < len
}

#[pyclass(module = "angr.rustylib.cfg.post")]
pub struct OverlapScan {
    /// Sorted node keys; `append_keys` adds the nodes created by the first walk.
    keys: Vec<Key>,
    head_pos: usize,
    hooked: FxHashSet<u64>,
    sorted_hooks: Vec<u64>,
    plt_stubs: FxHashSet<u64>,
    /// Addresses at or above this one may be syscall addresses; `is_syscall_addr` decides.
    syscall_from: Option<u64>,
    is_syscall_addr: Option<Py<PyAny>>,
    /// True for ARM binaries. In the second walk, we only compare a block with blocks of the same decoding mode.
    is_arm: bool,
    /// x86 only (64-bit mode flag), when blocks are lifted from the loader's bytes: skip the lifting for blocks
    /// whose first instruction decides the outcome.
    x86: Option<(Arc<Snapshot>, bool)>,
    /// VEX decisions for ambiguous x86 heads. Existence, incoming edges
    /// and membership are still checked when the walk reaches each head.
    no_padding: crate::cfg::jobs::ScanAddresses,
    lifted_prefixes: FxHashMap<u64, usize>,
    suffix_targets: FxHashMap<u64, u32>,
    split: NodeFields,
    /// First walk: blocks are lifted up to the next multiple of this.
    function_alignment: u64,
    pair_pos: usize,
    /// The most recent block that was not removed, one per mode. THUMB blocks use index 1 and all other blocks use
    /// index 0.
    a_keys: [Option<Key>; 2],
    pending_b: Option<Key>,
    removed: FxHashSet<Key>,
    /// An out-of-order append must not let a bulk advance cross a deleted key.
    removed_through: Option<Key>,
}

/// Starting at a surviving key, count consecutive pairs that cannot
/// overlap. A hook or syscall can drop the right endpoint, so stop before
/// either and let the ordered walk choose the next surviving key.
fn disjoint_run(keys: &[Key], hooks: &[u64], syscall_from: Option<u64>) -> usize {
    const LANES: usize = 16;
    if keys.len() <= LANES {
        return 0;
    }
    let first = keys[1].0;
    let hook = if hooks.first().is_some_and(|&h| h < first) {
        hooks.partition_point(|&h| h < first)
    } else {
        0
    };
    let stop = hooks
        .get(hook)
        .copied()
        .unwrap_or(u64::MAX)
        .min(syscall_from.unwrap_or(u64::MAX));
    let mut n = 0;
    while let Some(group) = keys[n..].first_chunk::<{ LANES + 1 }>() {
        if group[LANES].0 >= stop {
            break;
        }
        // Sorted starts make the distance exact. A real overlap produces
        // a deficit in 1..=i64::MAX, so the high bit must be set, even
        // across u64::MAX. A very large gap or a negative size can give a
        // false positive. The scalar i128 check decides all such cases.
        // Keep one bit per pair so the ordered walk can resume at the
        // first candidate instead of rechecking the whole group.
        let candidates: [u32; LANES] = std::array::from_fn(|i| {
            let gap = group[i + 1]
                .0
                .wrapping_sub(group[i].0)
                .wrapping_sub(group[i].1 as u64);
            ((gap as i64 >> 63) as u32) & (1 << i)
        });
        let mask = candidates.into_iter().fold(0, |a, b| a | b);
        if mask != 0 {
            return n + mask.trailing_zeros() as usize;
        }
        n += LANES;
    }
    n
}

/// Merge new heads into the already sorted CFG without sorting the
/// entire graph a second time. The reverse merge can stop as soon as
/// the original prefix is in place. Equal keys remain distinct.
fn merge_keys(current: &mut Vec<Key>, mut added: Vec<Key>) {
    if added.is_empty() {
        return;
    }
    added.sort_unstable();
    let mut i = current.len();
    let mut j = added.len();
    if i == 0 || current[i - 1] <= added[0] {
        current.append(&mut added);
        return;
    }
    current.reserve_exact(j);
    current.resize(i + j, (0, 0));
    while i != 0 && j != 0 {
        let dst = i + j - 1;
        if current[i - 1] > added[j - 1] {
            i -= 1;
            current[dst] = current[i];
        } else {
            j -= 1;
            current[dst] = added[j];
        }
    }
    current[..j].copy_from_slice(&added[..j]);
}

impl OverlapScan {
    /// `CFGBase._addr_hooked_or_syscall`
    fn hooked_or_syscall(&self, py: Python<'_>, addr: u64) -> PyResult<bool> {
        if self
            .sorted_hooks
            .first()
            .is_some_and(|&first| addr >= first)
            && self.hooked.contains(&addr)
        {
            return Ok(true);
        }
        match (&self.syscall_from, &self.is_syscall_addr) {
            (Some(from), Some(check)) if addr >= *from => check.call1(py, (addr,))?.extract(py),
            _ => Ok(false),
        }
    }

    fn x86_bytes(&self, addr: u64, n: usize) -> Option<(std::borrow::Cow<'_, [u8]>, bool)> {
        let (snap, is_64) = self.x86.as_ref()?;
        Some((snap.window(addr, n)?, *is_64))
    }

    /// What `_split_leading_nops` does with the head at `addr` (first node `id`), as far as the bytes tell.
    fn classify_head(&self, graph: &CfgGraph, addr: u64, id: u64) -> PyResult<Head> {
        let max_size = (self.function_alignment - addr % self.function_alignment) as usize;
        // prepare_heads validated the same immutable byte window, hooks
        // and stop points for every known prefix.
        let lifted = self.lifted_prefixes.get(&addr).copied();
        let nop_length = if let Some(length) = lifted {
            length
        } else {
            if has_stop(
                &self.sorted_hooks,
                addr.wrapping_add(1),
                (max_size as u64).saturating_sub(1),
            ) {
                return Ok(Head::Unknown);
            }
            let Some((bytes, is_64)) = self.x86_bytes(addr, max_size + 16) else {
                return Ok(Head::Unknown);
            };
            let Some(length) = x86_leading_nop_len(&bytes, max_size, is_64) else {
                return Ok(Head::Unknown);
            };
            length
        };
        if nop_length == 0 {
            return Ok(Head::Untouched);
        }
        let untouched = graph.with_store(|s| {
            let (_, a_size) = s.node_key(id)?;
            if nop_length as i64 >= a_size {
                return Ok(true);
            }
            s.has_addr(addr + nop_length as u64)
        })?;
        Ok(if untouched {
            Head::Untouched
        } else {
            Head::Split(nop_length as u64)
        })
    }

    /// `block.capstone.insns and all(_is_noop_insn(...))` for the bytes between a and b, if the bytes tell.
    fn big_nop(&self, a_addr: u64, len: u64) -> Option<bool> {
        let (bytes, is_64) = self.x86_bytes(a_addr, len as usize)?;
        if bytes.len() as u64 != len {
            return None;
        }
        x86_all_nops(&bytes, is_64)
    }

    /// Returns the index into `a_keys` for a block
    fn mode_of(&self, key: Key) -> usize {
        if self.is_arm { (key.0 & 1) as usize } else { 0 }
    }

    /// Whether `_resolve_overlapping_blocks` would leave a and b alone, given that the bytes between them are not
    /// all nops. None when it would change the graph (or cannot find the nodes), so Python must handle the pair.
    fn pair_is_untouched(graph: &CfgGraph, a: Key, b: Key) -> PyResult<Option<()>> {
        graph.with_store(|s| {
            let same_end = a.0 as i128 + a.1 as i128 == b.0 as i128 + b.1 as i128;
            let Some((a_base, a_sizes, b_base)) = s.overlap_instructions(a, b, same_end)? else {
                return Ok(None);
            };
            // InsAddrList.__contains__
            let mut cur = a_base;
            for &size in a_sizes {
                if cur == b_base {
                    return Ok(Some(()));
                }
                cur = cur.wrapping_add(size as u64);
            }
            Ok(None)
        })
    }
}

#[pymethods]
impl OverlapScan {
    #[new]
    #[pyo3(signature = (graph, hooked, plt_stubs, syscall_from, is_syscall_addr, is_arm, function_alignment=16,
                        x86_snapshot=None, x86_64=false))]
    #[expect(clippy::too_many_arguments)]
    fn new(
        graph: &CfgGraph,
        hooked: FxHashSet<u64>,
        plt_stubs: FxHashSet<u64>,
        syscall_from: Option<u64>,
        is_syscall_addr: Option<Py<PyAny>>,
        is_arm: bool,
        function_alignment: u64,
        x86_snapshot: Option<&Bound<'_, LoaderSnapshot>>,
        x86_64: bool,
    ) -> PyResult<Self> {
        let keys = graph.with_store(|s| s.sorted_node_keys())?;
        let mut sorted_hooks: Vec<_> = hooked.iter().copied().collect();
        sorted_hooks.sort_unstable();
        Ok(OverlapScan {
            keys,
            head_pos: 0,
            hooked,
            sorted_hooks,
            plt_stubs,
            syscall_from,
            is_syscall_addr,
            is_arm,
            x86: x86_snapshot.map(|snap| (snap.get().inner.clone(), x86_64)),
            no_padding: crate::cfg::jobs::ScanAddresses::default(),
            lifted_prefixes: FxHashMap::default(),
            suffix_targets: FxHashMap::default(),
            split: NodeFields::default(),
            function_alignment: function_alignment.max(1),
            pair_pos: 0,
            a_keys: [None; 2],
            pending_b: None,
            removed: FxHashSet::default(),
            removed_through: None,
        })
    }

    /// When the first instruction after a run of known nops is not
    /// itself a Capstone nop, the split depends only on VEX's verdict
    /// and actual lifted size. This includes runs of length zero.
    fn prepare_heads(
        &mut self,
        py: Python<'_>,
        scanner: &BlockScanner,
        graph: &CfgGraph,
        functions: &RecoveryFunctions,
        stop_points: FxHashSet<u64>,
    ) -> PyResult<()> {
        let Some((snapshot, true)) = &self.x86 else {
            return Ok(());
        };
        if !scanner.has_worker_lifters() || self.function_alignment > VEX_IRSB_MAX_SIZE as u64 {
            return Ok(());
        }
        let mut requests = Vec::new();
        let mut prefixes = Vec::new();
        let mut padded = Vec::new();
        // The snapshot and stop sets are immutable. Only the ordered walk
        // below can decide whether a head is still present and can be split.
        enum Prefix {
            Known(usize),
            Lift(usize, u32),
        }
        let align = self.function_alignment;
        let mut stops: Vec<_> = stop_points
            .into_iter()
            .chain(self.sorted_hooks.iter().copied())
            .collect();
        stops.sort_unstable();
        let classify = |addr: u64| {
            let limit = (align - addr % align) as usize;
            let bytes = snapshot.window(addr, limit + 16)?;
            if has_stop(&stops, addr, limit as u64) {
                return None;
            }
            if let Some(len) = x86_leading_nop_len(&bytes, limit, true) {
                return Some((addr, Prefix::Known(len)));
            }
            let mut prefix = 0;
            while prefix < limit
                && let Some(len) = x86_nop_len(&bytes[prefix..])
            {
                prefix += len;
            }
            // Register self-moves, UD2 and INT3 require the original
            // disassembler. All other ambiguities concern VEX no-op blocks.
            if prefix >= limit || classify_x86_head(&bytes[prefix..], true) == X86Head::Unknown {
                return None;
            }
            Some((addr, Prefix::Lift(prefix, limit as u32)))
        };
        let heads: Vec<_> =
            if let Some(pool) = crate::cfg::parallel::node_pool(functions.funcs.len()) {
                let addrs = functions.head_keys();
                pool.install(|| {
                    addrs
                        .par_iter()
                        .copied()
                        .with_min_len(1024)
                        .filter_map(classify)
                        .collect()
                })
            } else {
                functions
                    .head_keys()
                    .iter()
                    .copied()
                    .filter_map(classify)
                    .collect()
            };
        // Most heads have no padding. A bit per byte lets the ordered
        // pass reject those addresses without a second full hash table.
        let code = &snapshot.hot_code;
        if code.end.saturating_sub(code.start)
            <= (heads.len() as u64).saturating_mul(192).min(64 << 20)
        {
            self.no_padding.enable_dense(code.start, code.end);
        }
        let mut record = |addr: u64, len: usize| {
            if len == 0 {
                self.no_padding.insert(addr);
                return;
            }
            self.no_padding.remove(&addr);
            self.lifted_prefixes.insert(addr, len);
            if addr
                .checked_add(len as u64)
                .is_some_and(|a| !functions.contains(a))
            {
                padded.push((addr, len));
            }
        };
        for (addr, decision) in heads {
            match decision {
                Prefix::Known(len) => record(addr, len),
                Prefix::Lift(prefix, limit) => {
                    requests.push((addr, limit));
                    prefixes.push(prefix);
                }
            }
        }
        if let Some(lengths) =
            scanner.post_lifts(py, &requests, false, |s| Some((s.size, s.is_noop_block)))
        {
            for (((addr, limit), prefix), result) in requests.into_iter().zip(prefixes).zip(lengths)
            {
                if let Some((size, noop)) = result
                    && size <= limit
                    && size as usize >= prefix
                {
                    let n = if noop { size as usize } else { prefix };
                    record(addr, n);
                }
            }
        }

        // A split creates snippets for the old head's outgoing edges. Lift
        // each distinct target with factory.block's options. Only the size
        // is reused. The walk reads live edges and owners.
        let mut targets = FxHashSet::default();
        graph.with_store(|s| {
            if s.resident_segments() != s.segment_count() {
                return Ok(());
            }
            for (addr, limit) in padded {
                let Some(id) = s.first_node_at_addr(addr)? else {
                    continue;
                };
                if s.node_key(id)?.1 > limit as i64 {
                    s.walk_block(id, |_, block, _, _| {
                        targets.insert(block.addr);
                    })?;
                }
            }
            Ok(())
        })?;
        let hooks = &self.hooked;
        let mut requests = Vec::new();
        for addr in targets {
            if let Some((size, _)) = scanner.decoded_boundary(addr)
                && !has_stop(&self.sorted_hooks, addr, u64::from(size))
            {
                self.suffix_targets.insert(addr, size);
            } else {
                requests.push((addr, VEX_IRSB_MAX_SIZE));
            }
        }
        if let Some(results) = scanner.post_lifts(py, &requests, true, |s| {
            (!s.instruction_addresses.iter().any(|a| hooks.contains(a))).then_some(s.size)
        }) {
            for ((addr, _), size) in requests.into_iter().zip(results) {
                if let Some(size) = size {
                    self.suffix_targets.insert(addr, size);
                }
            }
        }
        Ok(())
    }

    /// The next function head (in key order) that is not a PLT stub, hook or syscall and has no incoming call edge:
    /// `(addr, id of model.get_any_node(addr), length of the leading nops)`. The length is None if the block must
    /// be lifted to find it. Heads that `_split_leading_nops` would leave alone are skipped on x86.
    /// `functions` is the scan-time function store or any object supporting `in`.
    fn next_head(
        &mut self,
        py: Python<'_>,
        graph: &CfgGraph,
        functions: &Bound<'_, PyAny>,
    ) -> PyResult<Option<(u64, u64, Option<u64>)>> {
        let store = functions.cast::<RecoveryFunctions>().ok();
        while self.head_pos < self.keys.len() {
            // Skip each run of interior blocks with a single borrow. A
            // split or a syscall callback can change the next function,
            // so don't carry membership decisions past a candidate.
            if let Some(store) = store {
                let known = store.shared()?;
                let Some(offset) = self.keys[self.head_pos..]
                    .iter()
                    .position(|key| known.contains(key.0))
                else {
                    self.head_pos = self.keys.len();
                    break;
                };
                self.head_pos += offset;
            }
            let addr = self.keys[self.head_pos].0;
            self.head_pos += 1;
            if (store.is_none() && !functions.contains(addr)?)
                || self.plt_stubs.contains(&addr)
                || self.hooked_or_syscall(py, addr)?
                || self.no_padding.contains(&addr)
            {
                continue;
            }
            let found = graph.with_store(|s| {
                let Some(id) = s.first_node_at_addr(addr)? else {
                    return Ok(None);
                };
                // A positive nop prefix must be strictly shorter than
                // the head to create a new node in _split_leading_nops.
                if self.x86.is_some() && s.node_key(id)?.1 == 1 {
                    return Ok(None);
                }
                Ok((!s.has_in_edge_with_jumpkind(id, "Ijk_Call")?).then_some(id))
            })?;
            let Some(id) = found else {
                continue;
            };
            let head = if self.x86.is_some() {
                self.classify_head(graph, addr, id)?
            } else {
                Head::Unknown
            };
            match head {
                Head::Untouched => continue,
                Head::Split(nop_length) => return Ok(Some((addr, id, Some(nop_length)))),
                Head::Unknown => return Ok(Some((addr, id, None))),
            }
        }
        Ok(None)
    }

    /// Run the first walk up to the next head needing the Python splitter.
    fn next_split(
        &mut self,
        py: Python<'_>,
        graph: &CfgGraph,
        functions: &Bound<'_, RecoveryFunctions>,
        lifter: &VexLifter,
        hooks: &Bound<'_, PyDict>,
        appended: &Bound<'_, PyDict>,
    ) -> PyResult<Option<(u64, u64, Option<u64>)>> {
        while let Some(head) = self.next_head(py, graph, functions.as_any())? {
            let Some(key) = self.aligned_suffix(py, graph, functions, lifter, hooks, head)? else {
                return Ok(Some(head));
            };
            appended.set_item(key.0, key)?;
        }
        Ok(None)
    }

    /// The first walk duplicates the suffix of a padded head, leaving the
    /// original intact until the second walk. Resolve each destination as
    /// factory.snippet(addr) would, before making any change to the CFG.
    fn aligned_suffix(
        &mut self,
        py: Python<'_>,
        graph: &CfgGraph,
        functions: &Bound<'_, RecoveryFunctions>,
        lifter: &VexLifter,
        hooks: &Bound<'_, PyDict>,
        head: (u64, u64, Option<u64>),
    ) -> PyResult<Option<Key>> {
        let Some(prefix) = head.2.and_then(|n| usize::try_from(n).ok()) else {
            return Ok(None);
        };
        let (base, old, _) = head;
        let Some(addr) = base.checked_add(prefix as u64) else {
            return Ok(None);
        };
        if self.hooked_or_syscall(py, addr)? {
            return Ok(None);
        }
        let plan = graph.with_store(|s| {
            let (start, len) = s.node_key(old)?;
            if start != base || len <= prefix as i64 || len > u32::MAX as i64 || s.has_addr(addr)? {
                return Ok(None);
            }
            if !s.split_fields(old, base, false, &mut self.split, |sizes| {
                let mut offset = 0;
                let i = sizes.iter().position(|&n| {
                    let at = offset;
                    offset += n as usize;
                    at == prefix
                })?;
                Some(&sizes[i..])
            })? || self.split.thumb
            {
                return Ok(None);
            }
            let sizes = &self.split.ins_sizes;
            let last = sizes.iter().map(|&n| u64::from(n)).sum::<u64>();
            let size = len - prefix as i64;
            if sizes.last() != Some(&0) || last >= size as u64 {
                return Ok(None);
            }
            self.split.func = Some(addr);
            self.split.ins_base = addr;
            let edges = s.out_edges_rec(old)?;
            let mut targets = Vec::with_capacity(edges.len());
            for &(dst, _) in &edges {
                targets.push((s.node_key(dst)?.0, s.node_func(dst)?));
            }
            Ok(Some((size, edges, targets, addr + last)))
        })?;
        let Some((size, edges, targets, last)) = plan else {
            return Ok(None);
        };
        let create = !functions.shared()?.contains(addr);
        let mut dests = Vec::new();
        if create {
            for (dst, owner) in targets {
                if self.hooked_or_syscall(py, dst)? {
                    return Ok(None);
                }
                let dst_size = if let Some(&size) = self.suffix_targets.get(&dst) {
                    size
                } else {
                    let Some(info) =
                        lifter.block_info(py, dst, i64::from(VEX_IRSB_MAX_SIZE), hooks)?
                    else {
                        return Ok(None);
                    };
                    info.0
                };
                dests.push(((NodeKind::Block, dst, dst_size, false), owner));
            }
        }
        graph.with_store(|s| {
            let (new, _) = s.add_node_rec(addr, size, &self.split)?;
            for (dst, edge) in edges {
                s.add_edge_like(new, dst, &edge)?;
            }
            Ok(())
        })?;
        if create {
            let source = (NodeKind::Block, addr, size as u32, false);
            // This newly split prefix is still a scan-time function. Keep
            // it private until a consumer needs the actual graph.
            RecoveryFunctions::add_scanned_node(functions, addr, source, None)?;
            for (dst, owner) in dests {
                RecoveryFunctions::add_outside_transition_to(
                    functions,
                    addr,
                    source,
                    Some(dst),
                    owner,
                    Some(last),
                    Some(-2),
                    false,
                )?;
            }
        }
        Ok(Some((addr, size)))
    }

    /// Replace a padded head in the second walk. A detached CFGNode must
    /// retain its old fields, so leave live views to the usual Python path.
    /// A successful split returns the *old* block's x87 contribution.
    fn replace_padding(
        &mut self,
        py: Python<'_>,
        graph: &CfgGraph,
        views: &Bound<'_, PyDict>,
        a: Key,
        b: Key,
        unresolved: (u64, u64),
    ) -> PyResult<Option<bool>> {
        if self.x86.is_none() || a.1 > u32::MAX as i64 || self.hooked_or_syscall(py, a.0)? {
            return Ok(None);
        }
        let Some(len) = b.0.checked_sub(a.0).and_then(|n| i64::try_from(n).ok()) else {
            return Ok(None);
        };
        let Some(id) = graph.with_store(|s| s.find_node(a.0, a.1))? else {
            return Ok(None);
        };
        if views.contains(id)? {
            return Ok(None);
        }
        graph.with_edge_updates(py, |s| {
            let Some((prefix, x87)) =
                insert_prefix(s, id, len, unresolved, Some(b), &mut self.split)?
            else {
                return Ok(None);
            };
            s.set_block_id_node(prefix)?;
            Ok(Some(x87))
        })
    }

    /// Adds the keys of the nodes created by the first walk; the second walk visits all keys in order.
    fn append_keys(&mut self, keys: Vec<Key>) {
        merge_keys(&mut self.keys, keys);
    }

    /// Keep both model indexes in step with a run of padding edits. A live
    /// function view needs its previous names, and a materialized address
    /// index needs Python SortedList updates. Leave those to the caller.
    #[expect(clippy::too_many_arguments)]
    fn next_unhandled_overlap(
        &mut self,
        py: Python<'_>,
        graph: &CfgGraph,
        model: &Bound<'_, PyAny>,
        manager: &Bound<'_, PyAny>,
        jumps: &Bound<'_, PyDict>,
        views: &Bound<'_, PyDict>,
        unresolved: (u64, u64),
        tracks_x87: bool,
    ) -> PyResult<Option<(Key, Key, Option<bool>)>> {
        let keys = model
            .getattr(intern!(py, "_blockid_to_blockkey"))?
            .cast_into::<PyDict>()?;
        let jump_tables = model
            .getattr(intern!(py, "jump_tables"))?
            .cast_into::<PyDict>()?;
        let functions = manager
            .getattr(intern!(py, "_store"))?
            .cast_into::<RecoveryFunctions>()?;
        let index = manager
            .getattr(intern!(py, "_index"))?
            .cast_into::<FunctionIndex>()?;
        let func_views = manager
            .getattr(intern!(py, "_views"))?
            .cast_into::<PyDict>()?;
        while let Some(pair @ (a, b, big_nop)) = self.next_overlap(py, graph)? {
            if big_nop != Some(true)
                || func_views.contains(a.0)?
                || jumps.contains(a.0)?
                || jump_tables.contains(a.0)?
                || keys.contains(a.0)?
                || keys.contains(b.0)?
                || !model.getattr(intern!(py, "_node_addrs"))?.is_none()
            {
                return Ok(Some(pair));
            }
            let Some(x87) = self.replace_padding(py, graph, views, a, b, unresolved)? else {
                return Ok(Some(pair));
            };
            let removed = functions.shared_mut()?.remove(a.0);
            if removed {
                index.try_borrow_mut()?.function_removed(a.0, Vec::new());
                // _index_alignment_prefix registers the original node size.
                let spec = (NodeKind::Block, a.0, a.1 as u32, false);
                RecoveryFunctions::add_scanned_node(
                    &functions,
                    a.0,
                    spec,
                    tracks_x87.then_some(Some(x87)),
                )?;
            }
            self.resolve(false)?;
        }
        Ok(None)
    }

    /// The next overlapping `(a_key, b_key, big_nop)` that Python must handle; `resolve` must be called before
    /// asking for the next one. `big_nop` tells whether the bytes between a and b are all nops, None if they must be
    /// lifted to find out. Pairs that the Python code would leave alone are skipped here. On ARM, we only pair a
    /// block with a block of the same decoding mode.
    fn next_overlap(
        &mut self,
        py: Python<'_>,
        graph: &CfgGraph,
    ) -> PyResult<Option<(Key, Key, Option<bool>)>> {
        if self.pending_b.is_some() {
            return Err(PyRuntimeError::new_err("resolve() the previous pair first"));
        }
        while self.pair_pos < self.keys.len() {
            let b = self.keys[self.pair_pos];
            self.pair_pos += 1;
            let mode = self.mode_of(b);
            let Some(a) = self.a_keys[mode] else {
                self.a_keys[mode] = Some(b);
                continue;
            };
            if self.hooked_or_syscall(py, b.0)? || self.removed.contains(&b) {
                continue;
            }
            let (a_real, b_real) = if self.is_arm {
                (a.0 & 0xFFFF_FFFE, b.0 & 0xFFFF_FFFE)
            } else {
                (a.0, b.0)
            };
            if a_real <= b_real && (b_real as i128) < a_real as i128 + a.1 as i128 {
                let big_nop = if b_real > a_real {
                    self.big_nop(a.0, b_real - a_real)
                } else {
                    None
                };
                if big_nop == Some(false) && Self::pair_is_untouched(graph, a, b)?.is_some() {
                    self.a_keys[mode] = Some(b);
                    continue;
                }
                self.pending_b = Some(b);
                return Ok(Some((a, b, big_nop)));
            }
            // We have accepted b. In the absence of skips every following
            // comparison then depends only on two adjacent sorted keys.
            if !self.is_arm && self.removed_through.is_none_or(|key| b > key) {
                self.pair_pos += disjoint_run(
                    &self.keys[self.pair_pos - 1..],
                    &self.sorted_hooks,
                    self.syscall_from,
                );
            }
            self.a_keys[mode] = Some(self.keys[self.pair_pos - 1]);
        }
        Ok(None)
    }

    /// The outcome of the last pair: b was removed (a stays the current block), or a moves on to b.
    fn resolve(&mut self, b_removed: bool) -> PyResult<()> {
        let b = self
            .pending_b
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("no pending pair"))?;
        if b_removed {
            self.removed.insert(b);
            self.removed_through = Some(self.removed_through.map_or(b, |last| last.max(b)));
        } else {
            self.a_keys[self.mode_of(b)] = Some(b);
        }
        Ok(())
    }
}

/// The graph part of CFGFast._shrink_node for alignment padding before an existing
/// successor. Keep the old record alive for Python to detach its views and update
/// the model and function manager. Return None before any writes for the general case.
#[pyfunction]
fn add_alignment_prefix(
    py: Python<'_>,
    graph: &CfgGraph,
    old: u64,
    size: i64,
    unresolved: (u64, u64),
) -> PyResult<Option<u64>> {
    graph.with_edge_updates(py, |s| {
        Ok(
            insert_prefix(s, old, size, unresolved, None, &mut NodeFields::default())?
                .map(|(new, _)| new),
        )
    })
}

/// The second walk can detach a plain block without a live Python view.
/// Validate the successor and read the old node fields just once under
/// the same graph lock used to redirect its edges.
fn insert_prefix(
    s: &mut crate::cfg::graph::Store,
    old: u64,
    size: i64,
    unresolved: (u64, u64),
    expected: Option<Key>,
    fields: &mut NodeFields,
) -> PyResult<Option<(u64, bool)>> {
    if s.is_paged() && s.resident_segments() != s.segment_count() {
        return Ok(None);
    }
    let (addr, old_size) = s.node_key(old)?;
    if size <= 0 || size >= old_size || s.find_node(addr, size)?.is_some() {
        return Ok(None);
    }
    let Some(end) = addr.checked_add(size as u64) else {
        return Ok(None);
    };
    let Some(succ) = s.first_node_at_addr(end)? else {
        return Ok(None);
    };
    let valid = s.split_fields(old, addr, expected.is_some(), fields, |sizes| {
        let mut offset = 0;
        let end = sizes
            .iter()
            .position(|&len| {
                offset += i64::from(len);
                offset >= size
            })
            .map_or(sizes.len(), |i| i + 1);
        Some(&sizes[..end])
    })?;
    if let Some(key) = expected
        && s.node_key(succ)? != key
    {
        return Ok(None);
    }
    if !valid {
        return Ok(None);
    }
    // InsAddrList.from_addr_list stores the last instruction's size as zero.
    let Some(last) = fields.ins_sizes.last_mut() else {
        return Ok(None);
    };
    *last = 0;
    let x87 = fields.uses_x87_stack != Some(false);
    let (new, _) = s.add_node_rec(addr, size, fields)?;
    for (src, edge) in s.in_edges_rec(old)? {
        s.add_edge_like(src, new, &edge)?;
    }
    s.add_edge(new, succ, PRESENT_JUMPKIND, Some("Ijk_Boring"), None, None)?;
    let resolved = |addr| addr != unresolved.0 && addr != unresolved.1;
    let has_resolved = s.has_resolved_successor(succ, unresolved)?;
    let mut copied = true;
    for (dst, edge) in s.out_edges_rec(old)? {
        if !has_resolved || resolved(s.node_key(dst)?.0) {
            s.add_edge_like(succ, dst, &edge)?;
            copied &= edge.jumpkind_code().is_some();
        } else {
            copied = false;
        }
    }
    if expected.is_some() {
        s.set_block_id_node(succ)?;
        // Only the second walk owns the removal. No intervening caller
        // can invalidate the edges copied above under this graph lock.
        s.remove_split_node(old, copied)?;
    }
    Ok(Some((new, x87)))
}

/// Borrow a private function graph without allocating its Python view.
/// Explicit graphs remain supported for callers outside CFGFast.
fn with_alignment_graph<T>(
    item: &Bound<'_, PyAny>,
    rows: Option<&FunctionRows>,
    read: impl FnOnce(&FunctionGraph) -> PyResult<T>,
) -> PyResult<T> {
    if let Ok(graph) = item.cast::<FunctionGraph>() {
        read(&*graph.try_borrow()?)
    } else {
        let f = CoreRef::read(item, rows)?;
        let graph = f
            .graph
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("missing function graph"))?;
        let g = graph.read(item.py())?;
        read(&g)
    }
}

// More complete instructions Capstone cannot classify as padding.
// This only qualifies the block for a bounded *VEX* check below.
// It does not rule out a VEX no-op, a self-loop or an interior hook.
fn non_padding_head(bytes: &[u8], is_64: bool) -> bool {
    // A REX prefix doesn't change the displacement length. No operand
    // or address-size override is allowed here.
    let body = match bytes {
        [0x40..=0x4f, rest @ ..] if is_64 => rest,
        _ => bytes,
    };
    match body {
        // JMP through a RIP-relative (or absolute 32-bit) memory slot.
        [0xff, 0x25, _, _, _, _, ..] | [0xc2, _, _, ..] => true,
        // MOVUPS, MOVZX. Even with a SIB and disp32 the complete
        // instruction is at most eight bytes following any REX.
        [0x0f, 0x10 | 0xb6 | 0xb7, m, ..] => *m >= 0xc0 || body.len() >= 8,
        _ => false,
    }
}

/// The verdicts of `CFGBase.mark_function_alignments` for single-block x86 functions, from the bytes, the CFG nodes
/// and the function graphs: True (an alignment), False (not one), or None when only lifting can tell.
#[pyfunction]
#[pyo3(signature = (snapshot, cfg_graph, graphs, is_64, scanner=None, hooks=None, rows=None))]
#[expect(clippy::too_many_arguments)]
fn x86_alignment_verdicts(
    py: Python<'_>,
    snapshot: &Bound<'_, LoaderSnapshot>,
    cfg_graph: &Bound<'_, CfgGraph>,
    graphs: Vec<Py<PyAny>>,
    is_64: bool,
    scanner: Option<&BlockScanner>,
    hooks: Option<HashSet<u64>>,
    rows: Option<&FunctionRows>,
) -> PyResult<Vec<Option<bool>>> {
    let snap = &snapshot.get().inner;
    let cfg_graph = cfg_graph.get();
    let mut out = Vec::with_capacity(graphs.len());
    let mut requests = Vec::new();
    let mut positions = Vec::new();
    for (i, g) in graphs.iter().enumerate() {
        with_alignment_graph(g.bind(py), rows, |g| {
            let verdict = x86_alignment_verdict(snap, cfg_graph, g, is_64)?;
            out.push(verdict);
            if verdict.is_none() && scanner.is_some() {
                let Some((addr, id)) = g.single_local() else {
                    return Ok(());
                };
                let (kind, _, size, _) = g.node(id)?;
                if kind != NodeKind::Block
                    || g.has_node_bytes(id)
                    || size == 0
                    || size > VEX_IRSB_MAX_SIZE
                {
                    return Ok(());
                }
                let Some(bytes) = snap.window(addr, size as usize) else {
                    return Ok(());
                };
                // Capstone decodes a complete non-nop, possibly after padding.
                // Only VEX's whole-block no-op check and the self-loop test remain.
                if matches!(
                    bytes.as_ref(),
                    [0xe8 | 0xe9, _, _, _, _, ..]
                        | [0xeb | 0x70..=0x7f, _, ..]
                        | [0x0f, 0x80..=0x8f, _, _, _, _, ..]
                        | [0xf3, 0x0f, 0x1e, 0xfa | 0xfb, ..]
                ) || follows_padding(&bytes, is_64)
                    || non_padding_head(&bytes, is_64)
                    || (capstone_padding_len(&bytes, is_64).is_some()
                        && x86_all_nops(&bytes, is_64) == Some(false))
                {
                    positions.push(i);
                    requests.push((addr, size));
                }
            }
            Ok(())
        })?;
    }
    if let Some(scanner) = scanner
        && let Some(results) = scanner.post_lifts(py, &requests, true, |s| {
            if let Some(hooks) = &hooks
                && s.instruction_addresses
                    .iter()
                    .skip(1)
                    .any(|a| hooks.contains(a))
            {
                return None;
            }
            Some((s.size, s.is_noop_block))
        })
    {
        for ((i, (addr, size)), result) in positions.into_iter().zip(requests).zip(results) {
            if let Some((lifted, noop)) = result
                && lifted == size
            {
                out[i] = if noop {
                    Some(true)
                } else {
                    with_alignment_graph(graphs[i].bind(py), rows, |g| self_loop(g, addr))?
                };
            }
        }
    }
    Ok(out)
}

/// push/pop reg, cwde/cdq, leave, ret: one byte, no operands, never a nop.
fn is_complete_one_byte_insn(b: u8) -> bool {
    matches!(b, 0x50..=0x5F | 0x98 | 0x99 | 0xC9 | 0xC3)
}

/// The length of the first instruction of the CFG node `(addr, size)`, from its instruction list.
fn first_insn_len(cfg_graph: &CfgGraph, addr: u64, size: u32) -> PyResult<Option<usize>> {
    cfg_graph.with_block_ins(addr, size, |result| {
        let (base, sizes) = result?;
        // The last instruction's size is not recorded, and a node may end inside it.
        if base != addr || sizes.len() < 2 {
            return None;
        }
        let len = sizes[0] as usize;
        (len >= 1 && len < size as usize).then_some(len)
    })
}

/// A complete unprefixed JMP rel8/rel32 ends the AMD64 block in both
/// factory and strict mode, with a constant default destination.
pub(crate) fn amd64_jump(bytes: &[u8]) -> Option<(usize, i64)> {
    match *bytes {
        [0xeb, d, ..] => Some((2, d as i8 as i64)),
        [0xe9, a, b, c, d, ..] => Some((5, i32::from_le_bytes([a, b, c, d]) as i64)),
        _ => None,
    }
}

fn x86_alignment_verdict(
    snap: &Snapshot,
    cfg_graph: &CfgGraph,
    g: &FunctionGraph,
    is_64: bool,
) -> PyResult<Option<bool>> {
    let Some((addr, idx)) = g.single_local() else {
        return Ok(None);
    };
    let (kind, _, size, _) = g.node(idx)?;
    if kind != NodeKind::Block || g.has_node_bytes(idx) || size == 0 {
        return Ok(None);
    }
    let Some(bytes) = snap.window(addr, size as usize) else {
        return Ok(None);
    };
    if bytes.len() != size as usize {
        return Ok(None);
    }
    // _is_noop_block: int3 or nop runs, then a VEX no-op block; or all capstone instructions are nops
    if bytes.iter().all(|&b| b == 0x90) || bytes.iter().all(|&b| b == 0xCC) {
        return Ok(Some(true));
    }
    // A non-fallthrough jump cannot satisfy VEX's noop test. A jump to
    // itself can still be an alignment, per the usual local graph check.
    if is_64
        && let Some((len, delta)) = amd64_jump(&bytes)
        && len == bytes.len()
        && delta != 0
    {
        return self_loop(g, addr);
    }
    match x86_all_nops(&bytes, is_64) {
        Some(true) => return Ok(Some(true)),
        // a complete effectful first instruction: VEX does not see a no-op block, and capstone decodes a non-nop
        Some(false) if x86_nop_len(&bytes).is_none() => {
            let len = match first_insn_len(cfg_graph, addr, size)? {
                Some(len) => len,
                // one-byte instructions are complete in any node
                None if is_complete_one_byte_insn(bytes[0]) => 1,
                None => return Ok(None),
            };
            if classify_x86_head(&bytes[..len], is_64) != X86Head::Effectful {
                return Ok(None);
            }
        }
        _ => return Ok(None),
    }
    self_loop(g, addr)
}

fn self_loop(g: &FunctionGraph, addr: u64) -> PyResult<Option<bool>> {
    let Some(node) = g.block_node_at(addr) else {
        return Ok(None);
    };
    if !g.in_local_view(node) {
        return Ok(None);
    }
    let succs = g.local_view_successors(node)?;
    Ok(Some(
        succs.len() == 1 && g.node_addr(succs[0])? == g.node_addr(node)?,
    ))
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
unsafe extern "C" {
    fn malloc_trim(pad: usize) -> std::ffi::c_int;
}

/// Asks the allocator to return freed heap memory to the operating system. Returns whether it did anything.
/// Only glibc has this; elsewhere the function does nothing and returns False.
#[pyfunction]
fn release_freed_heap() -> bool {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        // SAFETY: malloc_trim takes no pointers and may be called at any time
        unsafe { malloc_trim(0) != 0 }
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    {
        false
    }
}

/// `x86_leading_nop_len` for Python tests.
#[pyfunction]
#[pyo3(name = "x86_leading_nop_len")]
fn py_x86_leading_nop_len(bytes: &[u8], max_size: usize, is_64: bool) -> Option<usize> {
    x86_leading_nop_len(bytes, max_size, is_64)
}

/// `x86_all_nops` for Python tests.
#[pyfunction]
#[pyo3(name = "x86_all_nops")]
fn py_x86_all_nops(bytes: &[u8], is_64: bool) -> Option<bool> {
    x86_all_nops(bytes, is_64)
}

pub fn import(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(bad_function_candidates, m)?)?;
    m.add_class::<OverlapScan>()?;
    m.add_function(wrap_pyfunction!(add_alignment_prefix, m)?)?;
    m.add_function(wrap_pyfunction!(eh_frame_candidates, m)?)?;
    m.add_function(wrap_pyfunction!(tail_jump_candidates, m)?)?;
    m.add(
        "X86_NOPS",
        X86_NOPS.iter().map(|n| n.to_vec()).collect::<Vec<_>>(),
    )?;
    m.add_function(wrap_pyfunction!(py_x86_leading_nop_len, m)?)?;
    m.add_function(wrap_pyfunction!(py_x86_all_nops, m)?)?;
    m.add_function(wrap_pyfunction!(x86_alignment_verdicts, m)?)?;
    m.add_function(wrap_pyfunction!(release_freed_heap, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{amd64_jump, disjoint_run, has_stop, merge_keys, non_padding_head};

    #[test]
    fn padding_split_retains_only_the_calls_that_were_forwarded() {
        use super::{NodeFields, PRESENT_JUMPKIND, insert_prefix};
        use crate::cfg::graph::Store;
        for filter in [false, true] {
            let mut g = Store::new(12);
            let fields = NodeFields {
                ins_base: 0x1000,
                ins_sizes: vec![1, 2, 5, 0],
                ..NodeFields::default()
            };
            let old = g.add_node_rec(0x1000, 8, &fields).unwrap().0;
            let next = g.add_node(0x1003, 5).unwrap().0;
            let local = g.add_node(0x1010, 1).unwrap().0;
            let remote = g.add_node(0x2000, 1).unwrap().0;
            let unknown = g.add_node(0x3000, 0).unwrap().0;
            // One existing edge is overwritten, one call needs a new mirror.
            g.add_edge(
                next,
                local,
                PRESENT_JUMPKIND,
                Some("Ijk_Boring"),
                None,
                None,
            )
            .unwrap();
            for dst in [local, remote, unknown] {
                g.add_edge(old, dst, PRESENT_JUMPKIND, Some("Ijk_Call"), None, None)
                    .unwrap();
            }
            let skip = if filter { 0x3000 } else { 0x4000 };
            insert_prefix(
                &mut g,
                old,
                3,
                (skip, 0x5000),
                Some((0x1003, 5)),
                &mut NodeFields::default(),
            )
            .unwrap()
            .unwrap();
            assert!(g.find_node(0x1000, 8).unwrap().is_none());
            let mut restored = Store::from_bytes(&g.to_bytes().unwrap()).unwrap();
            for graph in [&mut g, &mut restored] {
                for dst in [local, remote, unknown] {
                    let forwarded = dst != unknown || !filter;
                    assert_eq!(graph.has_edge(next, dst).unwrap(), forwarded);
                    assert_eq!(graph.is_call_destination(dst).unwrap(), forwarded);
                }
                graph.remove_node(next).unwrap();
                assert!(graph.call_destinations().unwrap().is_empty());
            }
        }
    }

    #[test]
    fn bulk_overlap_scan_stops_before_every_exception() {
        let mut keys: Vec<_> = (0..67).map(|i| (i * 4, 4)).collect();
        for len in 1..=keys.len() {
            assert_eq!(disjoint_run(&keys[..len], &[], None), (len - 1) / 16 * 16);
        }
        for i in 1..keys.len() {
            let addr = keys[i].0;
            assert!(disjoint_run(&keys, &[0, addr], None) < i);
            assert!(disjoint_run(&keys, &[], Some(addr)) < i);
            keys[i - 1].1 = 5;
            assert_eq!(disjoint_run(&keys, &[], None), (i - 1).min(64));
            keys[i - 1].1 = 4;
        }
        for key in &mut keys {
            key.0 += u64::MAX - 264;
        }
        keys[63].1 = i64::MAX;
        assert!(disjoint_run(&keys[..65], &[], None) < 64);
        keys[63].1 = 4;
        keys[64] = keys[63];
        assert!(disjoint_run(&keys, &[], None) < 64);
    }

    #[test]
    fn overlap_mask_never_skips_a_scalar_match() {
        let mut state = 2509u64;
        let mut sample = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for round in 0..500 {
            let mut keys: Vec<_> = (0..128)
                .map(|_| {
                    let bits = sample();
                    let size = match round % 4 {
                        0 => bits as i64,
                        1 => (bits & 0xff) as i64,
                        2 => i64::MIN.wrapping_add(bits as i64 & 0xff),
                        _ => bits as i64 & 7,
                    };
                    (
                        if round & 1 == 0 {
                            sample()
                        } else {
                            sample() % 2048
                        },
                        size,
                    )
                })
                .collect();
            keys.sort_unstable();
            for i in 0..keys.len() {
                let n = disjoint_run(&keys[i..], &[], None);
                assert!(
                    keys[i..=i + n]
                        .windows(2)
                        .all(|w| { w[0].0 as i128 + w[0].1 as i128 <= w[1].0 as i128 })
                );
            }
        }
    }

    #[test]
    fn alignment_relifts_require_complete_instructions() {
        for bytes in [
            &[0xff, 0x25, 0, 0, 0, 0][..],
            &[0xc2, 0, 0],
            &[0x0f, 0x10, 0x84, 0x84, 0, 0, 0, 0],
            &[0x0f, 0xb6, 0xc0],
            &[0x0f, 0xb7, 0x84, 0x84, 0, 0, 0, 0],
        ] {
            assert!(non_padding_head(bytes, false));
            let prefixed = [&[0x48], bytes].concat();
            assert!(!non_padding_head(&prefixed, false));
            assert!(non_padding_head(&prefixed, true));
            for n in 0..bytes.len() {
                assert!(!non_padding_head(&bytes[..n], true));
                assert!(!non_padding_head(&prefixed[..=n], true));
            }
        }
        assert!(!non_padding_head(&[0x90; 12], true));
        assert!(!non_padding_head(&[0x0f, 0x1f, 0, 0, 0, 0, 0, 0], true));
    }

    #[test]
    fn merging_overlap_keys_keeps_duplicates_and_sizes() {
        for mut current in [vec![], vec![(4, 1), (4, 3), (8, 2), (u64::MAX, 0)]] {
            for keys in [
                vec![],
                vec![(4, 3), (2, 5), (4, -1), (4, 3), (7, 2)],
                vec![(0, -9)],
                vec![(u64::MAX, 1), (u64::MAX, 2)],
            ] {
                let mut expected = current.clone();
                expected.extend_from_slice(&keys);
                expected.sort_unstable();
                merge_keys(&mut current, keys);
                assert_eq!(current, expected);
            }
        }
    }

    #[test]
    fn stop_ranges_wrap_and_exclude_the_end() {
        let sorted = [0, 2, 4, 1024, u64::MAX - 1];
        for set in [sorted.as_slice(), &sorted[1..], &sorted[2..4], &[]] {
            for start in [
                0,
                1,
                2,
                3,
                4,
                5,
                1023,
                1024,
                1025,
                u64::MAX - 2,
                u64::MAX - 1,
                u64::MAX,
            ] {
                for len in [0, 1, 2, 3, 4, 1000, u64::MAX] {
                    assert_eq!(
                        has_stop(set, start, len),
                        set.iter().any(|&a| a.wrapping_sub(start) < len)
                    );
                }
            }
        }
    }

    #[test]
    fn unprefixed_jumps_require_the_whole_displacement() {
        for (bytes, delta) in [
            (&[0xeb, 0xfe][..], -2),
            (&[0xeb, 0][..], 0),
            (&[0xe9, 0, 0, 0, 0x80][..], -0x8000_0000),
            (&[0xe9, 1, 0, 0, 0][..], 1),
        ] {
            assert_eq!(amd64_jump(bytes), Some((bytes.len(), delta)));
            assert_eq!(amd64_jump(&bytes[..bytes.len() - 1]), None);
        }
        assert_eq!(amd64_jump(&[0x66, 0xeb, 0]), None);
        assert_eq!(amd64_jump(&[0xe8, 0, 0, 0, 0]), None);
    }
}
