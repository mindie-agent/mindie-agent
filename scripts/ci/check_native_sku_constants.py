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

"""Generate and CI-verify C++ constexpr SKU constants from `contracts/kernel.py` SSOT.

[Role] Keep `mindie_agent/kernel/native/sku_constants.hpp` (and every Python SKU projection)
  100% synchronized with `mindie_agent.contracts.kernel.CANONICAL_SKU_PROFILES`.
[Invariants]
  - Zero duplicate hardcoded SKU tables in `a5_tile_primitives.hpp`, `motif_generator.py`,
    or `direct_elf_harness.py`.
  - Distinct compile-time SKU macro branches (`MINDIE_TARGET_ARCH_A5_9582`,
    `MINDIE_TARGET_ARCH_A3_9362`, `MINDIE_TARGET_ARCH_A3_9382`) with compile-time
    `#error` conflict guards so A3 selection can NEVER silently compile as A5.
  - Strictly read-only in `--check` mode (default); `--write` deterministically writes LF-only C++.
[Timeouts & Locks] Pure in-memory generation and file comparison (< 1s).
[Side-Effect Policy] Read-only unless `--write` is explicitly supplied.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SKU_HEADER_RELPATH = Path("mindie_agent/kernel/native/sku_constants.hpp")
A5_HEADER_RELPATH = Path("mindie_agent/kernel/native/a5_tile_primitives.hpp")


def _ensure_repo_on_path(root: Path) -> None:
    root_str = str(root.resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def _cpp_bool(value: bool) -> str:
    return "true" if value else "false"


def _render_sku_struct(struct_name: str, prof: object) -> str:
    # Direct attribute access on SkuHardwareProfile (no getattr reflection).
    from mindie_agent.contracts.kernel import SkuHardwareProfile

    assert isinstance(prof, SkuHardwareProfile)
    lines = [
        f"struct {struct_name} {{",
        "    static constexpr ArchProfile kProfile = {",
        f"        {prof.aic_count}U,  // aic",
        f"        {prof.aiv_count}U,  // aiv",
        f"        {prof.ub_bytes}ULL,  // ub_bytes ({prof.ub_bytes // 1024} KiB usable)",
        f"        {prof.ub_physical_bytes}ULL,  // ub_physical_bytes ({prof.ub_physical_bytes // 1024} KiB physical)",
        f"        {prof.ub_system_reserve_bytes}ULL,  // ub_system_reserve_bytes",
        f"        {prof.l1_bytes}ULL,  // l1_bytes ({prof.l1_bytes // 1024} KiB)",
        f"        {prof.l0a_bytes}ULL,  // l0a_bytes ({prof.l0a_bytes // 1024} KiB)",
        f"        {prof.l0b_bytes}ULL,  // l0b_bytes ({prof.l0b_bytes // 1024} KiB)",
        f"        {prof.l0c_bytes}ULL,  // l0c_bytes ({prof.l0c_bytes // 1024} KiB)",
        f"        {prof.l2_bytes}ULL,  // l2_bytes ({prof.l2_bytes // (1024 * 1024)} MiB)",
        f"        {_cpp_bool(prof.has_l0c2ub)},  // has_l0c2ub",
        f"        {_cpp_bool(prof.has_ub2l1)},  // has_ub2l1",
        f"        {_cpp_bool(prof.has_mx_mma)},  // has_mx_mma",
        f"        {_cpp_bool(prof.has_simt)},  // has_simt",
        f"        {_cpp_bool(prof.has_buf_mutex)},  // has_buf_mutex",
        f"        {prof.max_buf_mutex}U,  // max_buf_mutex",
        f"        {prof.max_pipe_events}U,  // max_pipe_events",
        f"        {prof.max_ffts_cross_core_flags}U,  // max_ffts_cross_core_flags",
        f"        {prof.max_ffts_reverse_depth}U,  // max_ffts_reverse_depth",
        f"        {prof.cube_vec_ratio}U,  // cube_vec_ratio",
        f"        {prof.arch_id}U,  // arch_id ({prof.npu_arch})",
        f"        {prof.dma_alignment_bytes}U,  // dma_alignment_bytes",
        f"        {prof.fractal_alignment_bytes}U,  // fractal_alignment_bytes",
        f"        {prof.bank_granularity_bytes}U,  // bank_granularity_bytes",
        "    };",
        f'    static constexpr const char* kSkuName = "{prof.sku}";',
        f'    static constexpr const char* kNpuArch = "{prof.npu_arch}";',
        "    static constexpr uint32_t aic = kProfile.aic;",
        "    static constexpr uint32_t aiv = kProfile.aiv;",
        "    static constexpr uint64_t ub_bytes = kProfile.ub_bytes;",
        "    static constexpr uint64_t ub_physical_bytes = kProfile.ub_physical_bytes;",
        "    static constexpr uint64_t ub_system_reserve_bytes = kProfile.ub_system_reserve_bytes;",
        "    static constexpr uint64_t l1_bytes = kProfile.l1_bytes;",
        "    static constexpr uint64_t l0a_bytes = kProfile.l0a_bytes;",
        "    static constexpr uint64_t l0b_bytes = kProfile.l0b_bytes;",
        "    static constexpr uint64_t l0c_bytes = kProfile.l0c_bytes;",
        "    static constexpr uint64_t l2_bytes = kProfile.l2_bytes;",
        "    static constexpr bool has_l0c2ub = kProfile.has_l0c2ub;",
        "    static constexpr bool has_ub2l1 = kProfile.has_ub2l1;",
        "    static constexpr bool has_mx_mma = kProfile.has_mx_mma;",
        "    static constexpr bool has_simt = kProfile.has_simt;",
        "    static constexpr bool has_buf_mutex = kProfile.has_buf_mutex;",
        "    static constexpr uint32_t max_buf_mutex = kProfile.max_buf_mutex;",
        "    static constexpr uint32_t max_pipe_events = kProfile.max_pipe_events;",
        "    static constexpr uint32_t max_ffts_cross_core_flags = kProfile.max_ffts_cross_core_flags;",
        "    static constexpr uint32_t max_ffts_reverse_depth = kProfile.max_ffts_reverse_depth;",
        "    static constexpr uint32_t cube_vec_ratio = kProfile.cube_vec_ratio;",
        "    static constexpr uint32_t arch_id = kProfile.arch_id;",
        "    static constexpr uint32_t dma_alignment_bytes = kProfile.dma_alignment_bytes;",
        "    static constexpr uint32_t fractal_alignment_bytes = kProfile.fractal_alignment_bytes;",
        "    static constexpr uint32_t bank_granularity_bytes = kProfile.bank_granularity_bytes;",
        "};",
    ]
    return "\n".join(lines)


def render_sku_constants_hpp(
    profiles: Mapping[str, object] | None = None,
    *,
    table_version: str | None = None,
) -> str:
    """Render deterministic C++17/C++20 `sku_constants.hpp` directly from `CANONICAL_SKU_PROFILES`."""
    from mindie_agent.contracts.kernel import CANONICAL_SKU_PROFILES, SKU_TABLE_VERSION

    source_profiles = CANONICAL_SKU_PROFILES if profiles is None else profiles
    ver = SKU_TABLE_VERSION if table_version is None else table_version

    required_skus = ("Ascend950DT_9582", "Ascend910_9382", "Ascend910_9362")
    for sku in required_skus:
        if sku not in source_profiles:
            raise ValueError(f"missing required canonical SKU in SSOT: {sku}")

    body_blocks = [
        _render_sku_struct("Ascend950DT_9582", source_profiles["Ascend950DT_9582"]),
        _render_sku_struct("Ascend910_9382", source_profiles["Ascend910_9382"]),
        _render_sku_struct("Ascend910_9362", source_profiles["Ascend910_9362"]),
    ]

    header = f"""/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MindIE is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

/* AUTO-GENERATED FILE — DO NOT EDIT BY HAND.
 * Source of truth: mindie_agent/contracts/kernel.py (CANONICAL_SKU_PROFILES, {ver})
 * Regenerate via:  python3 scripts/ci/check_native_sku_constants.py --write
 * CI verified by:  python3 scripts/ci/check_native_sku_constants.py --check
 */

#ifndef MINDIE_KERNEL_NATIVE_SKU_CONSTANTS_HPP_
#define MINDIE_KERNEL_NATIVE_SKU_CONSTANTS_HPP_

#include <stdint.h>

namespace mindie_kernel {{
namespace a5 {{

inline constexpr const char* kSkuTableVersion = "{ver}";

struct ArchProfile {{
    uint32_t aic;
    uint32_t aiv;
    uint64_t ub_bytes;                  // Usable UB capacity (after system reserve)
    uint64_t ub_physical_bytes;         // Physical UB SRAM capacity
    uint64_t ub_system_reserve_bytes;   // System-deducted UB reserve
    uint64_t l1_bytes;
    uint64_t l0a_bytes;
    uint64_t l0b_bytes;
    uint64_t l0c_bytes;
    uint64_t l2_bytes;
    bool has_l0c2ub;
    bool has_ub2l1;
    bool has_mx_mma;
    bool has_simt;
    bool has_buf_mutex;
    uint32_t max_buf_mutex;
    uint32_t max_pipe_events;
    uint32_t max_ffts_cross_core_flags;
    uint32_t max_ffts_reverse_depth;
    uint32_t cube_vec_ratio;
    uint32_t arch_id;
    uint32_t dma_alignment_bytes;
    uint32_t fractal_alignment_bytes;
    uint32_t bank_granularity_bytes;
}};

{body_blocks[0]}

{body_blocks[1]}

{body_blocks[2]}

using Ascend950DT = Ascend950DT_9582;
using Ascend910C = Ascend910_9382;
using A5Profile = Ascend950DT_9582;
using A3Profile = Ascend910_9382;
using A3_9382Profile = Ascend910_9382;
using A3_9362Profile = Ascend910_9362;
using Dav3510Profile = Ascend950DT_9582;
using DavC220Profile = Ascend910_9382;

inline constexpr ArchProfile kAscend950DT = Ascend950DT_9582::kProfile;
inline constexpr ArchProfile kAscend950DT_9582 = Ascend950DT_9582::kProfile;
inline constexpr ArchProfile kAscend910C = Ascend910_9382::kProfile;
inline constexpr ArchProfile kAscend910_9382 = Ascend910_9382::kProfile;
inline constexpr ArchProfile kAscend910_9362 = Ascend910_9362::kProfile;

// Compile-time conflict guards: reject mutually exclusive target SKU macros and
// compiler/macro architecture mismatches so A3 selection can NEVER compile as A5.
#if (defined(MINDIE_TARGET_ARCH_A5_9582) && MINDIE_TARGET_ARCH_A5_9582) && \
    ((defined(MINDIE_TARGET_ARCH_A3_9362) && MINDIE_TARGET_ARCH_A3_9362) || \
     (defined(MINDIE_TARGET_ARCH_A3_9382) && MINDIE_TARGET_ARCH_A3_9382) || \
     (defined(MINDIE_TARGET_ARCH_A3) && MINDIE_TARGET_ARCH_A3))
#error "Conflicting MindIE target SKU macros: A5 (9582) and A3 (9362/9382) cannot both be selected"
#endif

#if (defined(MINDIE_TARGET_ARCH_A3_9362) && MINDIE_TARGET_ARCH_A3_9362) && \
    (defined(MINDIE_TARGET_ARCH_A3_9382) && MINDIE_TARGET_ARCH_A3_9382)
#error "Conflicting MindIE target SKU macros: A3 9362 and A3 9382 cannot both be selected"
#endif

#if ((defined(MINDIE_TARGET_ARCH_A3_9362) && MINDIE_TARGET_ARCH_A3_9362) || \
     (defined(MINDIE_TARGET_ARCH_A3_9382) && MINDIE_TARGET_ARCH_A3_9382) || \
     (defined(MINDIE_TARGET_ARCH_A3) && MINDIE_TARGET_ARCH_A3)) && \
    (defined(__DAV_C310__) || defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__) || \
     defined(__DAV_M300__) || (defined(__NPU_ARCH__) && (__NPU_ARCH__ >= 3500)) || \
     (defined(__CCE_AICORE__) && (__CCE_AICORE__ >= 300)))
#error "Conflicting MindIE target SKU: A3 macro selected under dav-3510 (A5) device compiler"
#endif

#if (defined(MINDIE_TARGET_ARCH_A5_9582) && MINDIE_TARGET_ARCH_A5_9582) && \
    (defined(__DAV_C220__) || defined(__DAV_C220_CUBE__) || defined(__DAV_C220_VEC__) || \
     (defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220)))
#error "Conflicting MindIE target SKU: A5 9582 macro selected under dav-c220 (A3) device compiler"
#endif

#if defined(MINDIE_TARGET_ARCH_A3_9362) && MINDIE_TARGET_ARCH_A3_9362
using ActiveArch = Ascend910_9362;
#elif defined(MINDIE_TARGET_ARCH_A3_9382) && MINDIE_TARGET_ARCH_A3_9382
using ActiveArch = Ascend910_9382;
#elif defined(MINDIE_TARGET_ARCH_A5_9582) && MINDIE_TARGET_ARCH_A5_9582
using ActiveArch = Ascend950DT_9582;
#elif defined(__DAV_C220__) || defined(__DAV_C220_CUBE__) || defined(__DAV_C220_VEC__) || \
    (defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220))
using ActiveArch = Ascend910_9382;
#elif defined(__DAV_C310__) || defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__) || \
      defined(__DAV_M300__) || (defined(__NPU_ARCH__) && (__NPU_ARCH__ >= 3500)) || \
      (defined(__CCE_AICORE__) && (__CCE_AICORE__ >= 300))
using ActiveArch = Ascend950DT_9582;
#elif defined(MINDIE_TARGET_ARCH_A3) && MINDIE_TARGET_ARCH_A3
using ActiveArch = Ascend910_9382;
#else
using ActiveArch = Ascend950DT_9582;
#endif

inline constexpr ArchProfile kActiveArch = ActiveArch::kProfile;

}}  // namespace a5
}}  // namespace mindie_kernel

#endif  // MINDIE_KERNEL_NATIVE_SKU_CONSTANTS_HPP_
"""
    return header


def check_sync(root: Path) -> list[str]:
    """Verify C++ sku_constants.hpp, a5_tile_primitives.hpp, and Python SKU projections against SSOT."""
    _ensure_repo_on_path(root)
    from mindie_agent.contracts.kernel import CANONICAL_SKU_PROFILES
    from mindie_agent.kernel.motif_generator import _ARCH_REGISTRY
    from mindie_agent.kernel.target_kit.direct_elf_harness import SKU_HARDWARE_CEILINGS

    violations: list[str] = []
    expected_hpp = render_sku_constants_hpp()
    sku_hpp_path = root / SKU_HEADER_RELPATH
    if not sku_hpp_path.is_file():
        violations.append(f"missing generated header: {SKU_HEADER_RELPATH.as_posix()}")
    else:
        actual_hpp = sku_hpp_path.read_text(encoding="utf-8")
        if actual_hpp != expected_hpp:
            violations.append(
                f"{SKU_HEADER_RELPATH.as_posix()} drifted from mindie_agent/contracts/kernel.py "
                "(run: python3 scripts/ci/check_native_sku_constants.py --write)"
            )

    a5_hpp_path = root / A5_HEADER_RELPATH
    if not a5_hpp_path.is_file():
        violations.append(f"missing native primitives header: {A5_HEADER_RELPATH.as_posix()}")
    else:
        a5_text = a5_hpp_path.read_text(encoding="utf-8")
        if '#include "sku_constants.hpp"' not in a5_text:
            violations.append(f"{A5_HEADER_RELPATH.as_posix()} must #include \"sku_constants.hpp\"")
        if "struct ArchProfile {" in a5_text:
            violations.append(
                f"{A5_HEADER_RELPATH.as_posix()} still contains a duplicate struct ArchProfile definition"
            )

    if set(_ARCH_REGISTRY.keys()) != set(CANONICAL_SKU_PROFILES.keys()):
        violations.append("motif_generator._ARCH_REGISTRY keys differ from CANONICAL_SKU_PROFILES")
    else:
        for sku, prof in CANONICAL_SKU_PROFILES.items():
            arch = _ARCH_REGISTRY[sku]
            pairs = (
                ("npu_arch", arch.npu_arch, prof.npu_arch),
                ("aic_count", arch.aic_count, prof.aic_count),
                ("aiv_count", arch.aiv_count, prof.aiv_count),
                ("ub_bytes", arch.ub_bytes, prof.ub_bytes),
                ("ub_physical_bytes", arch.ub_physical_bytes, prof.ub_physical_bytes),
                ("l1_bytes", arch.l1_bytes, prof.l1_bytes),
                ("l0c_bytes", arch.l0c_bytes, prof.l0c_bytes),
                ("l2_bytes", arch.l2_bytes, prof.l2_bytes),
                ("has_l0c2ub", arch.has_l0c2ub, prof.has_l0c2ub),
                ("hbm_peak_gbps", arch.hbm_peak_gbps, prof.hbm_peak_gbps),
            )
            for field_name, got, want in pairs:
                if got != want:
                    violations.append(f"_ARCH_REGISTRY[{sku}].{field_name}={got!r} != SSOT {want!r}")

    if set(SKU_HARDWARE_CEILINGS.keys()) != set(CANONICAL_SKU_PROFILES.keys()):
        violations.append("direct_elf_harness.SKU_HARDWARE_CEILINGS keys differ from CANONICAL_SKU_PROFILES")
    else:
        for sku, prof in CANONICAL_SKU_PROFILES.items():
            ceil = SKU_HARDWARE_CEILINGS[sku]
            pairs = (
                ("hbm_peak_gbps", ceil.hbm_peak_gbps, prof.hbm_peak_gbps),
                ("l2_bytes", ceil.l2_bytes, prof.l2_bytes),
                ("cube_bf16_peak_tflops", ceil.cube_bf16_peak_tflops, prof.cube_bf16_peak_tflops),
                ("cube_fp8_peak_tflops", ceil.cube_fp8_peak_tflops, prof.cube_fp8_peak_tflops),
                ("aic_count", ceil.aic_count, prof.aic_count),
                ("aiv_count", ceil.aiv_count, prof.aiv_count),
                ("ub_bytes", ceil.ub_bytes, prof.ub_bytes),
                ("l0c_bytes", ceil.l0c_bytes, prof.l0c_bytes),
                ("l1_bytes", ceil.l1_bytes, prof.l1_bytes),
                ("l0a_bytes", ceil.l0a_bytes, prof.l0a_bytes),
                ("l0b_bytes", ceil.l0b_bytes, prof.l0b_bytes),
            )
            for field_name, got, want in pairs:
                if got != want:
                    violations.append(f"SKU_HARDWARE_CEILINGS[{sku}].{field_name}={got!r} != SSOT {want!r}")

    return violations


def run_self_test(root: Path) -> list[str]:
    """Verify both real checkout parity and planted C++ constexpr drift detection."""
    violations = check_sync(root)
    if violations:
        return violations
    with tempfile.TemporaryDirectory(prefix="mindie-sku-selftest-") as tmp:
        tmp_root = Path(tmp)
        (tmp_root / SKU_HEADER_RELPATH).parent.mkdir(parents=True, exist_ok=True)
        expected_hpp = render_sku_constants_hpp()
        # Plant a silent constant drift (change 65536ULL -> 131072ULL for L0A)
        drifted = expected_hpp.replace("65536ULL,  // l0a_bytes", "131072ULL,  // l0a_bytes", 1)
        if drifted == expected_hpp:
            return ["self-test failed to plant L0A drift"]
        (tmp_root / SKU_HEADER_RELPATH).write_text(drifted, encoding="utf-8", newline="\n")
        (tmp_root / A5_HEADER_RELPATH).write_text(
            (root / A5_HEADER_RELPATH).read_text(encoding="utf-8"),
            encoding="utf-8",
            newline="\n",
        )
        caught = check_sync(tmp_root)
        if not any("drifted" in msg for msg in caught):
            return ["self-test failed: planted C++ constexpr L0A drift was not caught"]
    return []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root path")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify zero drift (default)")
    mode.add_argument("--write", action="store_true", help="Write generated sku_constants.hpp")
    mode.add_argument("--self-test", action="store_true", help="Verify sync and planted-drift rejection")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    _ensure_repo_on_path(root)

    if args.write:
        target = root / SKU_HEADER_RELPATH
        target.parent.mkdir(parents=True, exist_ok=True)
        rendered = render_sku_constants_hpp()
        target.write_text(rendered, encoding="utf-8", newline="\n")
        print(f"WROTE {SKU_HEADER_RELPATH.as_posix()} ({len(rendered.encode('utf-8'))} bytes)")
        return 0

    violations = run_self_test(root) if args.self_test else check_sync(root)
    if violations:
        for item in violations:
            print(f"SKU_CONSTANTS_DRIFT: {item}", file=sys.stderr)
        print(f"NATIVE_SKU_CONSTANTS_VERDICT=FAIL ({len(violations)} findings)", file=sys.stderr)
        return 1
    mode_tag = "self-test" if args.self_test else "check"
    print(f"NATIVE_SKU_CONSTANTS_VERDICT=PASS ({mode_tag})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
