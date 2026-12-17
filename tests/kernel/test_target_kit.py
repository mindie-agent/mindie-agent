# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock tests for the single-package engine-agnostic target_kit and clean-room native templates."""

from __future__ import annotations

import ctypes
import shutil
from pathlib import Path

import pytest
from mindie_agent.contracts.kernel import CoDesignKind, GateCode, LinearityPoint, Verdict
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.kernel.evaluate import StateSnapshot
from mindie_agent.kernel.target_kit import (
    NATIVE_SOURCE_NAMES,
    SpeculativeStepCase,
    StrideBenchmarkInputs,
    build_2d_grid,
    compile_native_launcher,
    native_source_dir,
    packaged_native_sources,
    run_linearity_sweep,
    run_three_way_stride_diagnostic,
    target_kit_dir,
    verify_slot_addressing_64bit,
    verify_speculative_state_outcomes,
)


def test_packaged_native_sources_present_and_clean_room() -> None:
    assert target_kit_dir().is_dir()
    sources = packaged_native_sources()
    assert tuple(p.name for p in sources) == NATIVE_SOURCE_NAMES
    for path in sources:
        text = path.read_text(encoding="utf-8")
        assert "Mulan PSL v2" in text
        assert "acl/acl.h" not in text and "acl_rt.h" not in text and "kernel_operator.h" not in text


@pytest.mark.skipif(
    shutil.which("g++") is None and shutil.which("clang++") is None,
    reason="no C++ compiler available on host",
)
def test_native_launcher_and_headers_compile_cleanly(tmp_path: Path) -> None:
    compiler = shutil.which("g++") or shutil.which("clang++")
    assert compiler is not None
    built = compile_native_launcher(tmp_path / "lib", compiler=compiler)
    assert built.library_path.is_file() and not built.cache_hit
    cached = compile_native_launcher(tmp_path / "lib", compiler=compiler)
    assert cached.cache_hit and cached.library_sha256 == built.library_sha256
    # Verify C ABI symbols resolve cleanly; without libascendcl.so, runtime reports unavailable (0).
    lib = ctypes.CDLL(str(built.library_path))
    lib.mindie_elf_runtime_available.restype = ctypes.c_int32
    has_acl = False
    try:
        ctypes.CDLL("libascendcl.so")
        has_acl = True
    except OSError:
        has_acl = False
    assert lib.mindie_elf_runtime_available() == (1 if has_acl else 0)

    # Compile-check all three header-only templates with C++17 strict warnings.
    probe = tmp_path / "header_probe.cpp"
    probe.write_text(
        '#include "cycle_timer.hpp"\n'
        '#include "a5_tile_primitives.hpp"\n'
        '#include "schedule_skeletons.hpp"\n'
        "int main() {\n"
        "  uint64_t off = 0;\n"
        "  bool ok = mindie_kernel::a5::checked_byte_offset_u64(0, 2048ULL, 1048576ULL, 1048576ULL, 4294967296ULL, &off);\n"
        "  if (!ok || off != 2147483648ULL) return 1;\n"
        "  uint8_t s = 0;\n"
        "  if (!mindie_kernel::a5::mx_e2m1_bias_scale_byte(127, &s) || s != 133) return 2;\n"
        "  if (mindie_kernel::a5::mx_e2m1_bias_scale_byte(249, &s)) return 3;\n"
        "  if (!mindie_kernel::a5::mx_e2m1_bias_scale_byte(255, &s) || s != 255) return 4;\n"
        "  int seen = 0;\n"
        "  mindie_kernel::schedules::PagedAttnSchedule<true>::run_blocks(\n"
        "      3, [&](uint32_t, uint32_t){}, [&](uint32_t, uint32_t){ ++seen; },\n"
        "      [&](bool partial){ if (!partial) seen = -1; });\n"
        "  return seen == 3 ? 0 : 5;\n"
        "}\n",
        encoding="utf-8",
    )
    exe = tmp_path / "header_probe"
    comp = run_owned(ProcessSpec(
        (compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(native_source_dir()),
         str(probe), "-o", str(exe)),
        Deadline.from_timeout(30),
        cwd=tmp_path,
    ))
    assert comp.exit_code == 0, comp.stderr
    run = run_owned(ProcessSpec((str(exe),), Deadline.from_timeout(10), cwd=tmp_path))
    assert run.exit_code == 0, run.stderr


def test_stateful_64bit_addressing_and_speculative_outcomes() -> None:
    checks = verify_slot_addressing_64bit(
        (0, 2047, 2048, 4096, 4097),
        stride_bytes=1 << 20,
        payload_bytes=1 << 20,
        allocation_bytes=4097 * (1 << 20),
    )
    assert checks[1].in_bounds and not checks[1].crosses_int32_bytes
    assert checks[2].in_bounds and checks[2].crosses_int32_bytes and checks[2].byte_offset == (1 << 31)
    assert checks[3].in_bounds and checks[3].crosses_int32_elements
    assert not checks[4].in_bounds

    before = StateSnapshot((b"a0", b"sentinel"), (1, 1), ())
    good_after = StateSnapshot((b"a1", b"sentinel"), (2, 1), (0,))
    bad_after = StateSnapshot((b"a1", b"corrupt!"), (2, 1), (0,))
    ok = verify_speculative_state_outcomes((
        SpeculativeStepCase(0, before, good_after, good_after, b"out0", b"out0"),
        SpeculativeStepCase(1, before, good_after, good_after, b"out1", b"out1"),
    ))
    assert ok.verdict is Verdict.PASS and ok.outcomes_checked == 2
    fail = verify_speculative_state_outcomes((
        SpeculativeStepCase(0, before, good_after, bad_after, b"out0", b"out0"),
        SpeculativeStepCase(1, before, good_after, good_after, b"out1", b"wrong"),
    ))
    assert fail.verdict is Verdict.FAIL
    assert fail.failed_outcomes == (0,)
    assert fail.next_output_mismatches == (1,)


def test_linearity_sweeper_and_three_way_stride_diagnostic() -> None:
    grid = build_2d_grid((4096, 16384), (32, 64), boundary_neighbors=((16384, 65),))
    assert grid == ((4096, 32), (4096, 64), (16384, 32), (16384, 64), (16384, 65))
    summary = run_linearity_sweep(
        grid,
        lambda ctx, bs: LinearityPoint(ctx, bs, measured_us=ctx * bs / 1000.0,
                                       baseline_us=ctx * bs / 800.0, floor_us=ctx * bs / 1200.0),
    )
    assert summary.gate.code is GateCode.PASS
    assert summary.to_dict()["gate"]["points_checked"] == 5

    diag = run_three_way_stride_diagnostic(StrideBenchmarkInputs("attention", 2960.0, 344.0, 180.0))
    assert diag.code is GateCode.STRIDE_LAYOUT
    assert diag.codesign_order is not None and diag.codesign_order.kind is CoDesignKind.FRAMEWORK_LAYOUT
