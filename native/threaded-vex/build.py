"""Build and test the thread-safe pyvex wheel without changing the active environment."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PATCHES = Path(__file__).resolve().parent
PYVEX = "026a8086d5f484c1f8b1da1c8d9cfebe376253a6"
VEX = "4e5015f8af59bfd2826631c4b4ed46bd6e3b9839"


def build(source: Path, output: Path) -> None:
    def run(*args: str | Path, **kwargs) -> None:
        subprocess.run(args, cwd=source, check=True, **kwargs)

    # This revision of pyvex pins the VEX submodule. Check both object IDs
    # before applying either patch, including when using a local Git mirror.
    run("git", "init", "--quiet")
    run("git", "fetch", "--depth=1", "https://github.com/angr/pyvex.git", PYVEX)
    run("git", "checkout", "--quiet", "--detach", PYVEX)
    run("git", "submodule", "update", "--init", "--depth=1", "--", "vex")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source / "vex", text=True).strip()
    if revision != VEX:
        raise RuntimeError(f"Unexpected VEX revision {revision}")
    run("git", "-C", "vex", "apply", "--index", PATCHES / "vex.patch")
    run("git", "apply", "--index", PATCHES / "pyvex.patch")
    cmake_args = os.environ.get("CMAKE_ARGS", "")
    env = dict(os.environ, CMAKE_ARGS=f"{cmake_args} -DPYVEX_BUILD_TESTS=ON".strip())
    run("uv", "build", "--python", sys.executable, "--wheel", env=env)
    run("ctest", "--test-dir", "scikit_build", "-C", "Release", "--output-on-failure", "--no-tests=error")
    # Only publish a wheel after its matching native test succeeds.
    (wheel,) = (source / "dist").glob("pyvex-*.whl")
    output.mkdir(parents=True, exist_ok=True)
    print(shutil.copy2(wheel, output))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("dist"), help="wheel output directory")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="threaded-vex-") as workspace:
        build(Path(workspace), args.out_dir.resolve())


if __name__ == "__main__":
    main()
