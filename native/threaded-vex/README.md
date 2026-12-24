# Concurrent libVEX translation

This directory contains the two dependency changes needed to run native translations on separate threads in one process. The rest of angr works with its normal pyvex dependency. That version retains serial lifting.

* `vex.patch` applies to [VEX 4e5015f](https://github.com/angr/vex/commit/4e5015f8af59bfd2826631c4b4ed46bd6e3b9839). It adds opt-in thread-local translator state and lets the host supply the arena for each thread. Standalone VEX retains its original storage model unless compiled with `VEX_ENABLE_THREADS`.
* `pyvex.patch` applies to [pyvex 026a808](https://github.com/angr/pyvex/commit/026a8086d5f484c1f8b1da1c8d9cfebe376253a6), which pins that VEX submodule. It enables the threaded build on native platforms, owns the arenas and publishes a versioned function table to Python. The single-threaded WebAssembly build retains its original behavior.

The patches can be retired once pyvex ships the versioned API and pins the corresponding VEX revision. The Rust consumer checks the capsule name, layout sizes and required functions before using the table. It uses the ordinary serial lookup only when the capsule is absent.

## Build and test

Use a checkout of angr with Git, uv, a C/C++ toolchain, CMake and CTest on PATH. Run these commands from the top of the checkout. The helper downloads the two pinned sources into a temporary directory. It applies the patches, builds a wheel and runs the native six-thread CTest. It leaves the current Python environment alone.

```sh
uv sync --python 3.12
uv run --no-sync python native/threaded-vex/build.py --out-dir dist/threaded
```

Install the resulting wheel in the development environment to exercise the threaded path. Use `--no-sync` for subsequent commands so uv keeps the locally built wheel.

```sh
uv pip install --reinstall --no-deps dist/threaded/pyvex-*.whl
uv run --no-sync python -c 'from pyvex.native import pvc; print(pvc._vex_api_v1)'
uv run --no-sync python -m pytest -q tests/analyses/cfg/test_threaded_vex.py
```

If a Python distribution names an unavailable compiler, set `CC` and `CXX` to the local compilers before building. On Linux with GCC use `export CC=gcc CXX=g++`. Run `uv sync --reinstall-package pyvex` to restore the configured dependency.

## Lifetime and compatibility

Each native worker uses the same library mapping. The first lift on that thread initializes the decoder, optimizer, error handler and scratch arena. The AVX-512 configuration reserves about 100 MB of address space per translating thread. The thread owner frees it on exit.

Raw IR belongs to the translating thread until the next lift or thread exit. Copy it before returning it to another worker. Nested lifts on the same thread are unsupported. Read-only regions, initial register values, data reference windows and logs are local to the translating thread. Register and clear them there. Keep any native backing buffers alive and immutable until deregistration. The Python binding pins its buffer exports until release or thread exit.

The native pyvex binding releases the GIL for translation of immutable Python bytes when no registered memory is read. The guard stays held until Python has copied the result. Mutable input and reads of registered buffers retain the GIL. Concurrent translation does not make concurrent mutation of the same project or knowledge base safe.

Rebuild direct C consumers against the new headers. For logging, use `get_log`, `clear_log` and `set_log_level` in place of the old exported mutable data symbols.
