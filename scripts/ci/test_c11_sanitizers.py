#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Build and exercise the C11 Engine under Linux ASan, UBSan, and LSan."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mindie_agent.core.outcome import Deadline  # noqa: E402
from mindie_agent.core.process import ProcessOutcome, ProcessSpec, run_owned  # noqa: E402

RUNTIME = ROOT / "mindie_agent/sim/prediction/runtime"
SOURCE = RUNTIME / "_engine_accel.c"
HARNESS = ROOT / "tests/sim/runtime/native/accel_sanitizer_harness.c"
STRESS = ROOT / "tests/sim/test_c11_memory_safety_concurrency.py"
UBSAN = "print_stacktrace=1:halt_on_error=1"
FLAGS = (
    "-std=c11", "-O1", "-g", "-fno-fast-math", "-ffp-contract=off",
    "-fno-associative-math", "-fexcess-precision=standard",
    "-fsanitize=address,undefined", "-fsanitize=float-cast-overflow", "-fno-sanitize-recover=all",
    "-fno-omit-frame-pointer", "-Wall", "-Wextra", "-Werror",
)
UNSET = (
    "LD_PRELOAD", "ASAN_OPTIONS", "UBSAN_OPTIONS", "LSAN_OPTIONS",
    "PYTEST_ADDOPTS", "PYTEST_PLUGINS",
)
WARNING = re.compile(r"(?:^|:\s+)(?:fatal )?warning:|\berror:.*\[-Werror(?:[=,\]])")
SANITIZER_ERROR = re.compile(
    rb"AddressSanitizer:|LeakSanitizer:|UndefinedBehaviorSanitizer:|runtime error:"
)


def _run(
    argv: list[str], *, timeout: float = 120, env: dict[str, str] | None = None,
) -> ProcessOutcome:
    return run_owned(ProcessSpec(
        argv=tuple(argv), cwd=ROOT, deadline=Deadline.from_timeout(timeout),
        env_unset=UNSET, env_overrides=tuple((env or {}).items()),
    ))


def _show(run: ProcessOutcome) -> None:
    for data in (run.stdout, run.stderr):
        if data:
            print(data.decode(errors="replace"), end="", file=sys.stderr)
    if run.timed_out:
        print("Stage timed out", file=sys.stderr)


def _asan_runtime(cc: str, clang: bool) -> str:
    name = f"libclang_rt.asan-{platform.machine()}.so" if clang else "libasan.so"
    drivers = (cc,) if clang else dict.fromkeys(
        driver for driver in (cc, shutil.which("gcc"), shutil.which("cc")) if driver
    )
    for driver in drivers:
        probe = _run([driver, f"-print-file-name={name}"], timeout=15)
        path = Path(os.fsdecode(probe.stdout.strip()))
        if probe.exit_code == 0 and path.is_absolute() and path.is_file():
            return str(path)
    if not clang and (ldconfig := shutil.which("ldconfig", path="/sbin:/usr/sbin")):
        probe = _run([ldconfig, "-p"], timeout=15)
        machine = platform.machine().replace("_", "-").lower()
        for line in os.fsdecode(probe.stdout).splitlines():
            name, _, path = line.strip().partition(" => ")
            if name.startswith("libasan.so") and machine in name.lower() and Path(path).is_file():
                return path
    raise RuntimeError(f"AddressSanitizer shared runtime unavailable for {cc}")


def _seed_cache(directory: Path, library: Path, compiler: str) -> Path:
    # Use the real source and compiler identity for normal loader discovery.
    # The temporary cache belongs to this CLI process and its pytest child.
    from mindie_agent.sim.prediction.runtime import accel_build

    os.environ["MINDIE_CACHE_HOME"] = str(directory / "cache")
    os.environ["MINDIE_SIM_CC"] = compiler
    identity = accel_build._compiler_identity(compiler, persist=True)
    digest = accel_build.cache_digest(
        accel_build.source_bytes(), compiler, accel_build.compiler_flags(compiler), identity,
    )
    target = accel_build.cache_root() / f"{digest}-0.so"
    target.parent.mkdir(parents=True, exist_ok=True)
    library.rename(target)
    target.with_suffix(".so.json").write_text(
        json.dumps({"digest": digest, "library": str(target)}), encoding="utf-8",
    )
    return target


def _compile(argv: list[str], summary: dict) -> bool:
    run = _run(argv, env={"LC_ALL": "C"})
    _show(run)
    diagnostics = (run.stdout + run.stderr).decode(errors="replace")
    count = sum(bool(WARNING.search(line)) for line in diagnostics.splitlines())
    summary["warning_count"] += count
    return run.exit_code == 0 and count == 0


def _test(argv: list[str], env: dict[str, str], *, timeout: float) -> tuple[str, float]:
    run = _run(argv, timeout=timeout, env=env)
    _show(run)
    failed = run.exit_code != 0 or SANITIZER_ERROR.search(run.stdout + run.stderr)
    return ("failed" if failed else "passed", round(run.elapsed_ms / 1000, 3))


def _exercise(
    cc: str, directory: Path, summary: dict, *, standalone_only: bool, pytest_timeout: int,
) -> None:
    version = _run([cc, "--version"], timeout=15, env={"LC_ALL": "C"})
    if version.exit_code != 0 or not version.stdout.strip():
        _show(version)
        raise RuntimeError(f"Compiler version unavailable for {cc}")
    summary["compiler"] = version.stdout.decode(errors="replace").splitlines()[0]
    clang = b"clang" in version.stdout.lower()
    library = directory / "_engine_accel.so"
    harness = directory / "accel_sanitizer_harness"
    harness_object = harness.with_suffix(".o")
    shared_flags = ["-shared", "-fPIC"]
    if clang:
        shared_flags.append("-shared-libasan")
    summary["shared_build"] = "passed" if _compile(
        [cc, *FLAGS, *shared_flags, str(SOURCE), "-o", str(library), "-lm"], summary,
    ) else "failed"
    # The harness embeds a renamed fault-injection copy of the engine. Its
    # periodic wave export is the one symbol left unrenamed by the headers.
    harness_built = _compile(
        [cc, *FLAGS, "-pthread", "-I", str(RUNTIME),
         "-Dmsim_ctx_run_periodic_waves=r7_ctx_run_periodic_waves",
         "-c", str(HARNESS), "-o", str(harness_object)], summary,
    ) and _compile(
        [cc, *FLAGS, "-pthread", "-no-pie", str(SOURCE), str(harness_object),
         "-o", str(harness), "-lm"], summary,
    )
    summary["standalone_build"] = "passed" if harness_built else "failed"
    if summary["standalone_build"] == "passed":
        summary["standalone_asan_ubsan_lsan"], summary["standalone_seconds"] = _test(
            [str(harness)],
            {"ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1:strict_string_checks=1",
             "UBSAN_OPTIONS": UBSAN},
            timeout=90,
        )
    if not standalone_only and summary["shared_build"] == "passed":
        runtime = _asan_runtime(cc, clang)
        cached = _seed_cache(directory, library, cc)
        summary["python_asan_ubsan"], summary["pytest_seconds"] = _test(
            [sys.executable, "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider", str(STRESS)],
            {"LD_PRELOAD": runtime, "ASAN_OPTIONS": "detect_leaks=0:halt_on_error=1:quarantine_size_mb=32",
             "UBSAN_OPTIONS": UBSAN, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
             "PYTHONDONTWRITEBYTECODE": "1", "MINDIE_SIM_ACCEL_EPOCH": "1",
             "MINDIE_C11_SANITIZER_LIBRARY": str(cached), "MINDIE_C11_SANITIZER_CC": cc},
            timeout=pytest_timeout,
        )


REPORT = """# Track 3 — C11 Engine sanitizers and concurrency

## Files

- `scripts/ci/test_c11_sanitizers.py` builds the shared library and standalone
  harness with warnings treated as errors, checks the C harness with LSan,
  and uses the normal loader to run pytest against the instrumented library.
- `tests/sim/test_c11_memory_safety_concurrency.py` checks catalog decode geometry,
  Python/C11 numerical parity, 16 concurrent predictors and Engines, and
  arena growth, reuse, explicit close, finalization, and resident memory.
  The decode cases cover DeepSeek-V3 EP128 and EP256 with idle replicas,
  DeepSeek-V4-Flash KV lengths of 131072, 262144, 524288, and 1048576, and
  Qwen3 batches up to 4096. Each decode query contributes one token to its
  KV length. The concurrency test uses A2, A3, and A5 and compares finite
  timing and resource receipts bit for bit against serial C11 observations.
  The lifecycle test runs 256 arenas, each with two submission waves.

## Static audit at `496a76f`

The C11 translation unit and six included headers total 5,933 lines. The scope
covers submit/activate/link and CSR spans, arena ownership and growth, rate
solvers, settlement and output continuation, prepared terms and observation
buffers, periodic waves, and their Python marshalling, loading, and hand-back.

- **Periodic-wave cache race.** `mindie_agent/sim/prediction/runtime/accel_terms.py:1028`
  reads the shared LRU and line 1030 promotes the entry. Another Engine running
  distinct valid CATLASS waves can evict it at line 1095 in between, raising
  `KeyError` on a cache hit. Hold one lock across lookup/promotion and across
  insertion/eviction, including the clear at line 959. Leave the C call outside it.
- **Periodic-wave arena survives explicit close.**
  `mindie_agent/sim/prediction/runtime/accel_terms.py:1036`–1042 registers the
  additional C context for Engine finalization. `Engine.close` in
  `mindie_agent/sim/prediction/runtime/engine.py:1498` releases the main arena
  only. A caller retaining closed Engines after valid CATLASS wave runs retains
  each additional C arena until collection. Pop the Engine's wave-context entry
  and invoke its finalizer as part of close.
- **Body prediction cache race.**
  `mindie_agent/sim/prediction/frontend/body_spec.py:453`–455 evicts from the
  two-entry process-wide declaration cache. Two distinct concurrent catalog
  predictions can both select the oldest entry before either pop executes.
  The second pop raises `KeyError`. Guard eviction and publication together,
  leaving graph declaration outside the lock.

The C kernel keeps mutable state in each `msim_ctx`. Task slots, resource
tables, unit memberships and output buffers have distinct limits. The unit
bitset bounds indices and masks shifts to one word. Wire-level binary64
conversion uses `memcpy`, and the observation timestamp conversion bounds
the rounded value before casting. Growth retains ownership of every
successful allocation, including partially grown tables on failure.
The main arena's shared finalizer box clears the handle before freeing it.
The audit found no source-confirmed C buffer overrun, invalid free,
persistent C leak, or shape-driven arithmetic UB on the scoped workloads.
ASan/UBSan plus deterministic stress exercise concurrent behavior and cannot
establish race freedom. LSan covers allocations reached by the standalone
harness. CPython uses ASan and UBSan with exit leak detection disabled and a
32 MiB quarantine so the retained-Engine RSS assertion measures ownership.

`accel_build.py` hashes all shipped C sources, compiler identity, platform, and
build flags, then publishes an immutable generation and manifest. `accel_loader.py`
maps the manifest's library under the cache lock and checks the ABI probe before
memoizing it. `MINDIE_SIM_ACCEL` selects the backend and `MINDIE_SIM_CC` selects
the compiler. `CC`, `MINDIE_SIM_CFLAGS`, and `MINDIE_SIM_ACCEL_FLAGS` appear in
the bridge's attach memo key and have no effect on the build flags. The audited
build/loader/bridge modules use `mindie_agent.sim` and relative imports.
The scalar probe checks pointer and wire widths, strides, and floating-point
sentinels. The terms ABI adds a size/offset probe for the `ctypes.Structure`
bindings. The Linux matrix verifies the live bindings for each CPython version.

The existing standalone harness embeds a renamed fault-injection copy of
the kernel. The harness compile renames its periodic-wave export as well,
keeping one production definition at link time. The harness also exercises
the wide and bounded-stack cases with pthreads.

## Local handoff checks

The new files passed Ruff, `py_compile`, and the repository's license-header
validator. The docs/agents, LF, raw-kill and windowless Windows gates passed.
The checkout's existing files had 4,268 Ruff findings and 936 license-header
violations. Catalog and capacity inspection accepted the extreme shapes.
Compilation, sanitizer results, and the stress runtime budget are verified
by the Linux runs.

## Linux x86-64 matrix

Run from the checkout with pytest and the project dependencies available to each
CPython interpreter.

```bash
status=0
for version in 3.11 3.12 3.13; do
    "python${version}" scripts/ci/test_c11_sanitizers.py --cc gcc \\
        -o "/tmp/c11-sanitizers-python${version}.md" || status=1
done
exit "$status"
```
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cc", default=os.environ.get("MINDIE_SIM_CC"),
                        help="GCC or Clang executable (default: gcc, cc, then clang)")
    parser.add_argument("-o", "--output", type=Path, help="Write the Markdown report")
    parser.add_argument("--standalone-only", action="store_true",
                        help="Exercise the compiled C harness without invoking pytest")
    parser.add_argument("--pytest-timeout", type=int, default=300, metavar="SECONDS",
                        help="Time limit for the instrumented Python stress suite (default 300s)")
    args = parser.parse_args()
    if args.pytest_timeout <= 0:
        parser.error("--pytest-timeout must be positive")
    summary = dict.fromkeys(
        ("shared_build", "standalone_build", "standalone_asan_ubsan_lsan", "python_asan_ubsan"),
        "not_run",
    )
    summary.update(compiler=None, warning_count=0, python=platform.python_version())
    try:
        if sys.platform != "linux":
            raise RuntimeError("The sanitizer runner requires Linux")
        compiler = shutil.which(args.cc) if args.cc else next(
            (path for name in ("gcc", "cc", "clang") if (path := shutil.which(name))), None,
        )
        if compiler is None:
            raise RuntimeError("Requested C compiler unavailable")
        with TemporaryDirectory(prefix="mindie-c11-sanitizers-") as temp:
            _exercise(compiler, Path(temp).resolve(), summary,
                      standalone_only=args.standalone_only, pytest_timeout=args.pytest_timeout)
    except TimeoutError:
        raise
    except (OSError, RuntimeError) as error:
        summary["error"] = str(error)
    rendered = json.dumps(summary, indent=2, sort_keys=True)
    print(rendered)
    if args.output is not None:
        args.output.write_text(f"{REPORT}\n## Run results\n\n```json\n{rendered}\n```\n",
                               encoding="utf-8")
    stages = ("shared_build", "standalone_build", "standalone_asan_ubsan_lsan")
    if not args.standalone_only:
        stages += ("python_asan_ubsan",)
    return int(any(summary[key] != "passed" for key in stages))


if __name__ == "__main__":
    raise SystemExit(main())
