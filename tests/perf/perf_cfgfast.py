"""Measure loading and CFGFast separately on a fresh project per sample.

RAYON_NUM_THREADS=1 python -m tests.perf.perf_cfgfast --repeat 3
RAYON_NUM_THREADS=4 python -m tests.perf.perf_cfgfast --repeat 3
python -m tests.perf.perf_cfgfast --normalize /path/to/binary
python -m tests.perf.perf_cfgfast --entry-point 0xffffffff81000c43 /path/to/vmlinux
"""

from __future__ import annotations

import argparse
import gc
import hashlib
from pathlib import Path
from statistics import median
from time import perf_counter

import angr


def fingerprint(cfg) -> str:
    """Include block ownership, edge attributes, function starts and iteration order."""
    digest = hashlib.sha256()
    for node in cfg.graph.nodes():
        digest.update(f"{node.addr},{node.size},{node.function_address}\n".encode())
    for src, dst, data in cfg.graph.edges(data=True):
        digest.update(f"{src.addr},{src.size},{dst.addr},{dst.size},{list(data.items())}\n".encode())
    for addr in cfg.kb.functions:
        status = (cfg.kb.functions.is_func_nonreturning(addr), cfg.kb.functions.is_func_returning_unknown(addr))
        digest.update(f"{addr},{status}\n".encode())
    return digest.hexdigest()


def measure(binary: Path, normalize: bool, entry_point: int | None) -> tuple[float, float, str]:
    options = {} if entry_point is None else {"entry_point": entry_point}
    gc.collect()
    start = perf_counter()
    project = angr.Project(str(binary), auto_load_libs=False, main_opts=options)
    loaded = perf_counter()
    cfg = project.analyses.CFGFast(normalize=True) if normalize else project.analyses.CFGFast()
    finished = perf_counter()
    assert not cfg.should_abort and len(cfg.graph)
    print(
        f"Load {loaded - start:.3f} s  CFG {finished - loaded:.3f} s  Total {finished - start:.3f} s  "
        f"{len(cfg.graph)} nodes  {cfg.graph.number_of_edges()} edges  {len(cfg.kb.functions)} functions",
        flush=True,
    )
    return loaded - start, finished - loaded, fingerprint(cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("binary", nargs="?", type=Path, help="an executable or decompressed kernel ELF")
    parser.add_argument("--normalize", action="store_true")
    parser.add_argument(
        "--entry-point", type=lambda text: int(text, 0), help="override the ELF entry with a virtual address"
    )
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.binary is None:
        # A supplied image can be benchmarked without the separate test corpus.
        from tests.common import bin_location

        args.binary = Path(bin_location) / "tests" / "x86_64" / "libc.so.6"
    samples = [measure(args.binary, args.normalize, args.entry_point) for _ in range(args.repeat)]
    assert len({digest for _, _, digest in samples}) == 1, "CFG changed between runs"
    print(
        f"Median load {median(load for load, _, _ in samples):.3f} s  "
        f"CFG {median(cfg for _, cfg, _ in samples):.3f} s  "
        f"total {median(load + cfg for load, cfg, _ in samples):.3f} s  SHA-256 {samples[0][2]}"
    )


if __name__ == "__main__":
    main()
