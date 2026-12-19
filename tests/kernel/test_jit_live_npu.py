# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Fast (<90s) live-NPU hardware tests for Slice 05 JIT hot-swap, honest R07 shadow checks & S01-S05 CLI milestone."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest
from mindie_agent.cli.main import main
from mindie_agent.contracts.factor_contrast import SpecializedSourceEntry, SpecializedSourceSet
from mindie_agent.contracts.jit import (
    GraphPinStatus,
    JitCandidateSpec,
    JitSampleKind,
    JitSessionPlan,
)
from mindie_agent.contracts.kernel import (
    KERNEL_CODEC,
    FieldKind,
    Parameter,
    ParameterABI,
    Role,
)
from mindie_agent.core.outcome import ExitCode
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.exp.api import ExperimentFingerprint, TrialMeasurement
from mindie_agent.exp.ledger import ExperimentLedger
from mindie_agent.kernel.build import detect_sdk_identity
from mindie_agent.kernel.jit_session import run_jit_session
from mindie_agent.kernel.target_kit.direct_elf_harness import (
    compile_native_launcher,
    native_source_dir,
)
from mindie_agent.kernel.target_kit.jit_runtime import (
    DirectElfNativeBackend,
    ShadowValidationCase,
    probe_native_launcher_capabilities,
)

_LIVE = os.environ.get("MINDIE_LIVE_NPU") == "1"
_MODEL_CONFIGS = Path(__file__).resolve().parents[2] / "mindie_agent" / "sim" / "_data" / "model_configs"

# Honest R07 ABI: explicit strided pointer + explicit device status_out buffer (zero host fabrication!).
_LINEAR_ABI = ParameterABI(
    (
        Parameter("input", FieldKind.POINTER, 0, 8, 8),
        Parameter("output", FieldKind.POINTER, 8, 8, 8),
        Parameter("count", FieldKind.UNSIGNED, 16, 8, 8),
        Parameter("stride", FieldKind.POINTER, 24, 8, 8),
        Parameter("status_out", FieldKind.POINTER, 32, 8, 8),
    ),
    40,
    8,
)

_JIT_LINEAR_HEADER = """\
#ifndef MINDIE_JIT_LINEAR_PARAMS_HPP
#define MINDIE_JIT_LINEAR_PARAMS_HPP
#ifndef MINDIE_JIT_SCALE
#define MINDIE_JIT_SCALE 2
#endif
#ifndef MINDIE_JIT_BIAS
#define MINDIE_JIT_BIAS 1
#endif
#endif
"""

_JIT_KERNEL_ASC = """\
#include <stdint.h>
#include <c_api/asc_simd.h>
#include "jit_linear_params.hpp"
#ifndef MINDIE_JIT_PHYSICAL_ENTRY
#define MINDIE_JIT_PHYSICAL_ENTRY jit_linear_v_0000000000000000
#endif

extern "C" __global__ __aicore__ void MINDIE_JIT_PHYSICAL_ENTRY(
    __gm__ float* input,
    __gm__ float* output,
    uint64_t count,
    __gm__ uint64_t* stride,
    __gm__ uint64_t* status_out
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (get_block_idx() != 0) {
        return;
    }
    dcci(static_cast<__gm__ void*>(input), ENTIRE_DATA_CACHE, CACHELINE_OUT);
    dcci(static_cast<__gm__ void*>(stride), ENTIRE_DATA_CACHE, CACHELINE_OUT);
    uint64_t s = (stride != nullptr && stride[0] > 0) ? stride[0] : 1ULL;
    for (uint64_t i = 0; i < count; ++i) {
        uint64_t idx = i * s;
        output[idx] = input[idx] * static_cast<float>(MINDIE_JIT_SCALE) + static_cast<float>(MINDIE_JIT_BIAS);
    }
#ifdef MINDIE_JIT_INJECT_ALIAS_CORRUPT
    input[0] = -999.0f;
    pipe_barrier(PIPE_ALL);
    dcci(static_cast<__gm__ void*>(input), ENTIRE_DATA_CACHE, CACHELINE_OUT);
#endif
#ifdef MINDIE_JIT_INJECT_STATUS_ERR
    status_out[0] = static_cast<uint64_t>(MINDIE_JIT_INJECT_STATUS_ERR);
#else
    status_out[0] = 0ULL;
#endif
    pipe_barrier(PIPE_ALL);
    dcci(static_cast<__gm__ void*>(output), ENTIRE_DATA_CACHE, CACHELINE_OUT);
    dcci(static_cast<__gm__ void*>(status_out), ENTIRE_DATA_CACHE, CACHELINE_OUT);
}
"""


_JIT_TILED_HEADER = """\
#ifndef MINDIE_JIT_TILED_PARAMS_HPP
#define MINDIE_JIT_TILED_PARAMS_HPP
#ifndef MINDIE_TILE_BM
#define MINDIE_TILE_BM 64
#endif
#ifndef MINDIE_TILE_BN
#define MINDIE_TILE_BN 64
#endif
#ifndef MINDIE_TILE_BK
#define MINDIE_TILE_BK 64
#endif
#ifndef MINDIE_PROBLEM_N
#define MINDIE_PROBLEM_N 256
#endif
#ifndef MINDIE_PROBLEM_K
#define MINDIE_PROBLEM_K 512
#endif
#ifndef MINDIE_WEIGHT_EVEN
#define MINDIE_WEIGHT_EVEN 1
#endif
#ifndef MINDIE_WEIGHT_ODD
#define MINDIE_WEIGHT_ODD 3
#endif
#ifndef MINDIE_JIT_BIAS
#define MINDIE_JIT_BIAS 1
#endif
#endif
"""

_JIT_TILED_KERNEL_ASC = """\
#include <stdint.h>
#include <c_api/asc_simd.h>
#include "jit_tiled_params.hpp"
#ifndef MINDIE_JIT_PHYSICAL_ENTRY
#define MINDIE_JIT_PHYSICAL_ENTRY jit_tiled_gemm_v_0000000000000000
#endif

static_assert(MINDIE_TILE_BM >= 16 && (MINDIE_TILE_BM % 16) == 0, "BM must be positive multiple of 16");
static_assert(MINDIE_TILE_BN >= 16 && (MINDIE_TILE_BN % 16) == 0, "BN must be positive multiple of 16");
static_assert(MINDIE_TILE_BK >= 16 && (MINDIE_TILE_BK % 16) == 0, "BK must be positive multiple of 16");
static_assert(MINDIE_PROBLEM_N >= 16, "PROBLEM_N must be >= 16");
static_assert(MINDIE_PROBLEM_K >= 16 && (MINDIE_PROBLEM_K % 2) == 0, "PROBLEM_K must be even >= 16");

extern "C" __global__ __aicore__ void MINDIE_JIT_PHYSICAL_ENTRY(
    __gm__ float* input,
    __gm__ float* output,
    uint64_t count,
    __gm__ uint64_t* stride,
    __gm__ uint64_t* status_out
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (get_block_idx() != 0) {
        return;
    }
    dcci(static_cast<__gm__ void*>(input), ENTIRE_DATA_CACHE, CACHELINE_OUT);
    dcci(static_cast<__gm__ void*>(stride), ENTIRE_DATA_CACHE, CACHELINE_OUT);
    uint64_t s = (stride != nullptr && stride[0] > 0) ? stride[0] : 1ULL;
    constexpr uint64_t kBM = static_cast<uint64_t>(MINDIE_TILE_BM);
    constexpr uint64_t kBN = static_cast<uint64_t>(MINDIE_TILE_BN);
    constexpr uint64_t kBK = static_cast<uint64_t>(MINDIE_TILE_BK);
    constexpr uint64_t kNSpan = (static_cast<uint64_t>(MINDIE_PROBLEM_N) < 256ULL)
        ? static_cast<uint64_t>(MINDIE_PROBLEM_N)
        : 256ULL;
    constexpr uint64_t kKSpan = (static_cast<uint64_t>(MINDIE_PROBLEM_K) < 512ULL)
        ? static_cast<uint64_t>(MINDIE_PROBLEM_K)
        : 512ULL;
    uint64_t err_bits = 0ULL;

    for (uint64_t m0 = 0; m0 < count; m0 += kBM) {
        uint64_t m_end = (m0 + kBM < count) ? (m0 + kBM) : count;
        for (uint64_t m = m0; m < m_end; ++m) {
            uint64_t idx = m * s;
            float x = input[idx];
            float total_acc = 0.0f;
            uint64_t covered_n = 0ULL;
            for (uint64_t n0 = 0; n0 < kNSpan; n0 += kBN) {
                uint64_t bn_len = (n0 + kBN <= kNSpan) ? kBN : (kNSpan - n0);
                float col_acc = 0.0f;
                uint64_t covered_k = 0ULL;
                for (uint64_t k0 = 0; k0 < kKSpan; k0 += kBK) {
                    uint64_t bk_len = (k0 + kBK <= kKSpan) ? kBK : (kKSpan - k0);
                    float k_tile_acc = 0.0f;
                    for (uint64_t kk = 0; kk < bk_len; ++kk) {
                        uint64_t k_idx = k0 + kk;
                        float w = ((k_idx & 1ULL) != 0ULL)
                            ? static_cast<float>(MINDIE_WEIGHT_ODD)
                            : static_cast<float>(MINDIE_WEIGHT_EVEN);
                        k_tile_acc += x * w;
                    }
                    col_acc += k_tile_acc;
                    covered_k += bk_len;
                }
                if (covered_k != kKSpan) {
                    err_bits |= 1ULL;
                }
                total_acc += (col_acc / static_cast<float>(covered_k)) * static_cast<float>(bn_len);
                covered_n += bn_len;
            }
            if (covered_n != kNSpan) {
                err_bits |= 2ULL;
            }
            output[idx] = (total_acc / static_cast<float>(covered_n)) + static_cast<float>(MINDIE_JIT_BIAS);
        }
    }
    status_out[0] = err_bits;
    pipe_barrier(PIPE_ALL);
    dcci(static_cast<__gm__ void*>(output), ENTIRE_DATA_CACHE, CACHELINE_OUT);
    dcci(static_cast<__gm__ void*>(status_out), ENTIRE_DATA_CACHE, CACHELINE_OUT);
}
"""


def _write_live_kernel_sources(base_dir: Path) -> tuple[Path, Path, Path]:
    base_dir.mkdir(parents=True, exist_ok=True)
    hdr = base_dir / "jit_linear_params.hpp"
    src = base_dir / "jit_linear.asc"
    abi_path = base_dir / "abi.json"
    hdr.write_text(_JIT_LINEAR_HEADER, encoding="utf-8", newline="\n")
    src.write_text(_JIT_KERNEL_ASC, encoding="utf-8", newline="\n")
    abi_path.write_bytes(KERNEL_CODEC.dumps(_LINEAR_ABI))
    return src, hdr, abi_path


def _write_live_tiled_kernel_sources(base_dir: Path) -> tuple[Path, Path, Path]:
    base_dir.mkdir(parents=True, exist_ok=True)
    hdr = base_dir / "jit_tiled_params.hpp"
    src = base_dir / "jit_tiled_gemm.asc"
    abi_path = base_dir / "abi.json"
    hdr.write_text(_JIT_TILED_HEADER, encoding="utf-8", newline="\n")
    src.write_text(_JIT_TILED_KERNEL_ASC, encoding="utf-8", newline="\n")
    abi_path.write_bytes(KERNEL_CODEC.dumps(_LINEAR_ABI))
    return src, hdr, abi_path


def _live_sku() -> str:
    env_sku = os.environ.get("MINDIE_LIVE_SKU")
    return env_sku.strip() if env_sku is not None and env_sku.strip() else "Ascend950DT_9582"


@pytest.mark.live_npu
@pytest.mark.skipif(not _LIVE, reason="Set MINDIE_LIVE_NPU=1 on a leased Ascend NPU target")
@pytest.mark.case_timeout(85)
def test_live_jit_aba_hot_swap_and_device_attribution(
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    """Compile launcher + Direct-ELF variants on live NPU with strict ACLGraph, separated R2-21 profiler & R07 checks."""
    import torch
    import torch_npu  # noqa: F401
    from tests.conftest import record_live_npu_case_evidence

    assert torch.npu.is_available()

    launcher_res = compile_native_launcher(tmp_path / "launcher", enable_torch_npu_queue=True)
    caps = probe_native_launcher_capabilities(launcher_res.library_path, enable_torch_npu_queue=True)
    assert caps.runtime_available is True
    assert caps.launcher_abi_version == 2
    assert caps.graph_hot_swap_supported is True, (
        "Strict graph-mode JIT runtime test forbids silent eager fallback when graph_hot_swap_supported is False"
    )

    src, _hdr, abi_path = _write_live_kernel_sources(tmp_path / "src")
    sdk = detect_sdk_identity()
    sku = _live_sku()

    cand_a = JitCandidateSpec(
        candidate_id="A",
        logical_entry="jit_linear",
        template_id="linear_v1",
        specialization_params=(("BIAS", "1"), ("SCALE", "2"), ("TILE", "16")),
        source_path=str(src),
        abi_path=str(abi_path),
        sku=sku,
        estimated_hbm_bytes=2 * 1024 * 1024,
        defines=("MINDIE_JIT_SCALE=2", "MINDIE_JIT_BIAS=1"),
        includes=(str(src.parent), str(native_source_dir())),
    )
    cand_bad = JitCandidateSpec(
        candidate_id="B_bad",
        logical_entry="jit_linear",
        template_id="linear_v1",
        specialization_params=(("BIAS", "9"), ("SCALE", "3"), ("TILE", "16")),
        source_path=str(src),
        abi_path=str(abi_path),
        sku=sku,
        estimated_hbm_bytes=2 * 1024 * 1024,
        defines=("MINDIE_JIT_SCALE=3", "MINDIE_JIT_BIAS=9"),
        includes=(str(src.parent), str(native_source_dir())),
        expect_validation_failure=True,
    )
    cand_b = JitCandidateSpec(
        candidate_id="B_good",
        logical_entry="jit_linear",
        template_id="linear_v1",
        specialization_params=(("BIAS", "1"), ("SCALE", "2"), ("TILE", "32")),
        source_path=str(src),
        abi_path=str(abi_path),
        sku=sku,
        estimated_hbm_bytes=2 * 1024 * 1024,
        defines=("MINDIE_JIT_SCALE=2", "MINDIE_JIT_BIAS=1"),
        includes=(str(src.parent), str(native_source_dir())),
    )

    plan = JitSessionPlan(
        session_id="live-jit-aba",
        sku=sku,
        worker_id="live-worker-0",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="jit_linear",
        bucket=16,
        hbm_budget_bytes=2 * 1024 * 1024 * 1024,
        cache_root=str(tmp_path / "cache"),
        sdk=sdk,
        candidates=(cand_a, cand_bad, cand_b),
        sequence=("A", "B_bad", "B_good", "A"),
        baseline_hbm_used_bytes=16 * 1024 * 1024,
        graph_pool_bytes_per_gen=4 * 1024 * 1024,
        shadow_state_bytes=1024 * 1024,
        capture_temp_bytes=2 * 1024 * 1024,
        require_graph_pin_support=True,
        max_session_seconds=75.0,
    )
    cases = (
        ShadowValidationCase("live_alt_1", (1.0, 2.0, 3.0, 4.0), (3.0, 5.0, 7.0, 9.0), "contiguous"),
        ShadowValidationCase("live_alt_2", (5.0, -1.0, 2.5, 0.5), (11.0, -1.0, 6.0, 2.0), "strided_2x"),
    )
    backend = DirectElfNativeBackend(
        launcher_so=launcher_res.library_path,
        enable_torch_npu_queue=True,
        device_id=0,
        capture_buffer_elems=16,
    )
    assert backend.collect_device_trace_csv() is None

    # Production run_jit_session separates uninstrumented AB/BA timing from dedicated torch_npu.profiler attribution!
    report = run_jit_session(
        plan,
        backend=backend,
        validation_cases=cases,
        capture_graph=True,
    )
    assert all(rc == 0 for _, rc in report.live_refcounts_at_exit), f"live_refcounts={report.live_refcounts_at_exit}"
    assert report.swaps[0].published and report.swaps[0].pin_status is GraphPinStatus.PINNED, f"swap0={report.swaps[0]}"
    assert not report.swaps[1].published and not report.swaps[1].admitted_to_benefit_ledger, f"swap1={report.swaps[1]}"
    assert report.swaps[1].error_code == "SHADOW_VALIDATION_FAILED", f"swap1={report.swaps[1]}"
    assert report.swaps[1].baseline_intact, f"swap1={report.swaps[1]}"
    assert report.swaps[2].published and report.swaps[2].pin_status is GraphPinStatus.PINNED, f"swap2={report.swaps[2]}"
    assert report.swaps[2].paired_abba is not None and report.swaps[2].paired_abba.pair_valid
    assert report.swaps[2].paired_abba.profiler_instrumented is False
    assert report.swaps[2].paired_abba.order_ab_baseline_device_ms is not None
    assert report.swaps[2].paired_abba.order_ab_candidate_device_ms is not None
    assert report.swaps[2].paired_abba.order_ab_baseline_host_ms is not None
    assert report.swaps[3].published, f"swap3={report.swaps[3]}"
    assert report.specialized_source_set is not None
    ss_names = {Path(e.logical_path).name for e in report.specialized_source_set.entries}
    assert {"jit_linear.asc", "jit_linear_params.hpp"}.issubset(ss_names)
    assert report.attribution_problems != ("missing_external_device_trace",)
    assert report.attribution_verified, f"attribution_problems={report.attribution_problems}"
    assert report.passed, f"report={report}"
    kinds = {s.sample_kind for s in report.latency_summaries}
    assert JitSampleKind.COLD_START in kinds
    assert JitSampleKind.NEW_TILE_COMPILE in kinds
    assert JitSampleKind.WARM_CACHE_HIT in kinds
    record_live_npu_case_evidence(
        request,
        execution_mode="graph",
        backend="direct_elf",
        graph_captured=True,
        cli_invoked=False,
    )


@pytest.mark.live_npu
@pytest.mark.skipif(not _LIVE, reason="Set MINDIE_LIVE_NPU=1 on a leased Ascend NPU target")
@pytest.mark.case_timeout(85)
def test_live_jit_r07_honest_shadow_catches_status_error_and_input_aliasing(
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    """R07 live NPU verification: real device status_out error bits and read-only input aliasing are caught on NPU."""
    import torch
    import torch_npu  # noqa: F401
    from tests.conftest import record_live_npu_case_evidence

    assert torch.npu.is_available()
    src, _hdr, abi_path = _write_live_kernel_sources(tmp_path / "src_r07")
    sdk = detect_sdk_identity()
    sku = _live_sku()

    cand_a = JitCandidateSpec(
        candidate_id="A",
        logical_entry="jit_linear",
        template_id="linear_r07_v1",
        specialization_params=(("MODE", "clean"),),
        source_path=str(src),
        abi_path=str(abi_path),
        sku=sku,
        estimated_hbm_bytes=2 * 1024 * 1024,
        defines=("MINDIE_JIT_SCALE=2", "MINDIE_JIT_BIAS=1"),
        includes=(str(src.parent), str(native_source_dir())),
    )
    cand_status = JitCandidateSpec(
        candidate_id="B_status_err",
        logical_entry="jit_linear",
        template_id="linear_r07_v1",
        specialization_params=(("MODE", "status_err"),),
        source_path=str(src),
        abi_path=str(abi_path),
        sku=sku,
        estimated_hbm_bytes=2 * 1024 * 1024,
        defines=("MINDIE_JIT_SCALE=2", "MINDIE_JIT_BIAS=1", "MINDIE_JIT_INJECT_STATUS_ERR=4"),
        includes=(str(src.parent), str(native_source_dir())),
        expect_validation_failure=True,
        expected_failure_reason="status_error_bits=4",
    )
    cand_alias = JitCandidateSpec(
        candidate_id="B_alias_corrupt",
        logical_entry="jit_linear",
        template_id="linear_r07_v1",
        specialization_params=(("MODE", "alias_corrupt"),),
        source_path=str(src),
        abi_path=str(abi_path),
        sku=sku,
        estimated_hbm_bytes=2 * 1024 * 1024,
        defines=("MINDIE_JIT_SCALE=2", "MINDIE_JIT_BIAS=1", "MINDIE_JIT_INJECT_ALIAS_CORRUPT=1"),
        includes=(str(src.parent), str(native_source_dir())),
        expect_validation_failure=True,
        expected_failure_reason="aliasing violation",
    )

    plan = JitSessionPlan(
        session_id="live-jit-r07-faults",
        sku=sku,
        worker_id="live-worker-r07",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="jit_linear",
        bucket=16,
        hbm_budget_bytes=2 * 1024 * 1024 * 1024,
        cache_root=str(tmp_path / "cache_r07"),
        sdk=sdk,
        candidates=(cand_a, cand_status, cand_alias),
        sequence=("A", "B_status_err", "B_alias_corrupt"),
        baseline_hbm_used_bytes=16 * 1024 * 1024,
        graph_pool_bytes_per_gen=4 * 1024 * 1024,
        shadow_state_bytes=1024 * 1024,
        capture_temp_bytes=2 * 1024 * 1024,
        require_graph_pin_support=False,
        max_session_seconds=75.0,
    )
    report = run_jit_session(plan, capture_graph=False)
    assert report.passed, f"report={report}"
    assert report.attribution_verified, f"attribution_problems={report.attribution_problems}"
    sw_a, sw_status, sw_alias = report.swaps
    assert sw_a.published and sw_a.admitted_to_benefit_ledger
    assert not sw_status.published and sw_status.validation is not None
    assert sw_status.validation.status_error_bits == 4
    assert not sw_alias.published and sw_alias.validation is not None
    assert sw_alias.validation.aliasing_violation is True
    assert all(rc == 0 for _, rc in report.live_refcounts_at_exit)
    record_live_npu_case_evidence(
        request,
        execution_mode="eager",
        backend="direct_elf",
        graph_captured=False,
        cli_invoked=False,
    )


@pytest.mark.live_npu
@pytest.mark.skipif(not _LIVE, reason="Set MINDIE_LIVE_NPU=1 on a leased Ascend NPU target")
@pytest.mark.case_timeout(85)
def test_live_milestone_e2e_s01_to_s05_production_cli_attribution_ledger_and_rollback(
    request: pytest.FixtureRequest,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """R2-25 live hardware S01-S05 milestone: scaffold -> tile-solve -> tiled kernel -> strict ACLGraph CLI -> in-same-runtime rollback -> ExperimentLedger."""
    import torch
    import torch_npu  # noqa: F401
    from tests.conftest import record_live_npu_case_evidence

    assert torch.npu.is_available()
    sku = _live_sku()
    sdk = detect_sdk_identity()

    launcher_res = compile_native_launcher(tmp_path / "launcher", enable_torch_npu_queue=True)
    caps = probe_native_launcher_capabilities(launcher_res.library_path, enable_torch_npu_queue=True)
    assert caps.runtime_available is True
    assert caps.graph_hot_swap_supported is True, (
        "R2-25 milestone requires strict ACLGraph hot-swap support without eager fallback"
    )

    # ------------------------------------------------------------------
    # Stage 1: Real `mindie kernel scaffold` -> consume scaffold_plan.json -> `mindie kernel tile-solve`
    # ------------------------------------------------------------------
    model_cfg = _MODEL_CONFIGS / "qwen3-32b.json"
    assert model_cfg.is_file()
    orders_dir = tmp_path / "scaffold_orders"
    rc_scaf = main(
        [
            "kernel",
            "scaffold",
            "--model-config",
            str(model_cfg),
            "--sku",
            sku,
            "--phase",
            "decode",
            "--tokens",
            "96",
            "--context",
            "4096",
            "--out",
            str(orders_dir),
            "--force",
            "--json",
        ]
    )
    assert rc_scaf == ExitCode.OK
    _ = json.loads(capsys.readouterr().out)
    scaf_plan_path = orders_dir / "scaffold_plan.json"
    assert scaf_plan_path.is_file()
    scaf_plan = json.loads(scaf_plan_path.read_text(encoding="utf-8"))
    ffn_track = next(
        t for t in scaf_plan["tracks"] if isinstance(t.get("geometry"), dict) and "width" in t["geometry"]
    )
    scaffold_region = str(ffn_track["region"])
    scaffold_m = int(scaf_plan["workload"]["tokens"])
    scaffold_n = int(ffn_track["geometry"]["width"])
    scaffold_k = int(scaf_plan["hidden_size"])
    scaffold_aic = int(scaf_plan["peaks"]["aic_count"])
    scaffold_epilogue = "silu" if ffn_track["geometry"].get("gated") else "none"

    problem_doc = {
        "schema": "mindie-tile-problem/1",
        "sku": str(scaf_plan["sku"]),
        "available_aic": scaffold_aic,
        "available_aiv": scaffold_aic * 2,
        "role": "main",
        "phase": str(scaf_plan["workload"]["phase"]),
        "region": scaffold_region,
        "shape_bucket": scaffold_m,
        "m": scaffold_m,
        "n": scaffold_n,
        "k": scaffold_k,
        "max_m": scaffold_m,
        "max_n": scaffold_n,
        "max_k": scaffold_k,
        "dtype_a": "bf16",
        "dtype_b": "bf16",
        "dtype_out": "bf16",
        "epilogue": scaffold_epilogue,
        "max_launches": 2,
        "max_workspace_bytes": 16 * 1024 * 1024,
    }
    problem_path = tmp_path / "tile_problem.json"
    problem_path.write_text(json.dumps(problem_doc, indent=2), encoding="utf-8", newline="\n")
    rc_solve = main(["kernel", "tile-solve", "--problem", str(problem_path), "--top-k", "4", "--json"])
    assert rc_solve == ExitCode.OK
    solved_cands = json.loads(capsys.readouterr().out)["payload"]["candidates"]
    assert len(solved_cands) >= 2
    tile_a = solved_cands[0]
    tile_b = next(
        c
        for c in solved_cands[1:]
        if (c["bm"], c["bn"], c["bk"]) != (tile_a["bm"], tile_a["bn"], tile_a["bk"])
        or c["dataflow"] != tile_a["dataflow"]
    )

    # ------------------------------------------------------------------
    # Stage 2 & 3: Real `mindie kernel jit --plan` production CLI dispatch with:
    # - Tiled `.asc` kernel genuinely consuming solved (BM, BN, BK) + scaffold (N, K)
    # - Strict ACLGraph capture (NO `--no-graph-capture`!)
    # - Separated uninstrumented AB/BA timing + dedicated torch_npu.profiler attribution
    # - In-same-runtime rollback `B_good -> resident A` BEFORE tearing down the runtime!
    # ------------------------------------------------------------------
    src, _hdr, abi_path = _write_live_tiled_kernel_sources(tmp_path / "live_src")
    cache_dir = tmp_path / "jit_cache"
    cand_a = JitCandidateSpec(
        candidate_id="A",
        logical_entry="jit_tiled_gemm",
        template_id="milestone_tiled_v1",
        specialization_params=(
            ("BK", str(tile_a["bk"])),
            ("BM", str(tile_a["bm"])),
            ("BN", str(tile_a["bn"])),
        ),
        source_path=str(src),
        abi_path=str(abi_path),
        sku=sku,
        estimated_hbm_bytes=2 * 1024 * 1024,
        defines=(
            f"MINDIE_TILE_BM={tile_a['bm']}",
            f"MINDIE_TILE_BN={tile_a['bn']}",
            f"MINDIE_TILE_BK={tile_a['bk']}",
            f"MINDIE_PROBLEM_N={scaffold_n}",
            f"MINDIE_PROBLEM_K={scaffold_k}",
            "MINDIE_WEIGHT_EVEN=1",
            "MINDIE_WEIGHT_ODD=3",
            "MINDIE_JIT_BIAS=1",
        ),
        includes=(str(src.parent), str(native_source_dir())),
    )
    cand_bad = JitCandidateSpec(
        candidate_id="B_bad",
        logical_entry="jit_tiled_gemm",
        template_id="milestone_tiled_v1",
        specialization_params=(
            ("BK", str(tile_b["bk"])),
            ("BM", str(tile_b["bm"])),
            ("BN", str(tile_b["bn"])),
            ("FAULT", "math"),
        ),
        source_path=str(src),
        abi_path=str(abi_path),
        sku=sku,
        estimated_hbm_bytes=2 * 1024 * 1024,
        defines=(
            f"MINDIE_TILE_BM={tile_b['bm']}",
            f"MINDIE_TILE_BN={tile_b['bn']}",
            f"MINDIE_TILE_BK={tile_b['bk']}",
            f"MINDIE_PROBLEM_N={scaffold_n}",
            f"MINDIE_PROBLEM_K={scaffold_k}",
            "MINDIE_WEIGHT_EVEN=2",
            "MINDIE_WEIGHT_ODD=4",
            "MINDIE_JIT_BIAS=9",
        ),
        includes=(str(src.parent), str(native_source_dir())),
        expect_validation_failure=True,
    )
    cand_good = JitCandidateSpec(
        candidate_id="B_good",
        logical_entry="jit_tiled_gemm",
        template_id="milestone_tiled_v1",
        specialization_params=(
            ("BK", str(tile_b["bk"])),
            ("BM", str(tile_b["bm"])),
            ("BN", str(tile_b["bn"])),
        ),
        source_path=str(src),
        abi_path=str(abi_path),
        sku=sku,
        estimated_hbm_bytes=2 * 1024 * 1024,
        defines=(
            f"MINDIE_TILE_BM={tile_b['bm']}",
            f"MINDIE_TILE_BN={tile_b['bn']}",
            f"MINDIE_TILE_BK={tile_b['bk']}",
            f"MINDIE_PROBLEM_N={scaffold_n}",
            f"MINDIE_PROBLEM_K={scaffold_k}",
            "MINDIE_WEIGHT_EVEN=1",
            "MINDIE_WEIGHT_ODD=3",
            "MINDIE_JIT_BIAS=1",
        ),
        includes=(str(src.parent), str(native_source_dir())),
    )
    plan = JitSessionPlan(
        session_id="live-milestone-s01-s05",
        sku=sku,
        worker_id="live-milestone-worker",
        device_id=0,
        role=Role.MAIN,
        phase=str(scaf_plan["workload"]["phase"]),
        region=scaffold_region,
        bucket=scaffold_m,
        hbm_budget_bytes=2 * 1024 * 1024 * 1024,
        cache_root=str(cache_dir),
        sdk=sdk,
        candidates=(cand_a, cand_bad, cand_good),
        sequence=("A", "B_bad", "B_good"),
        baseline_hbm_used_bytes=16 * 1024 * 1024,
        graph_pool_bytes_per_gen=4 * 1024 * 1024,
        shadow_state_bytes=1024 * 1024,
        capture_temp_bytes=2 * 1024 * 1024,
        reuse_resident_baseline=True,
        require_graph_pin_support=True,
        verify_rollback=True,
        max_session_seconds=75.0,
    )
    plan_path = tmp_path / "live_jit_plan.json"
    plan_path.write_text(json.dumps(plan.to_dict(), indent=2) + "\n", encoding="utf-8", newline="\n")
    report_path = tmp_path / "live_jit_report.json"

    rc_jit = main(
        [
            "kernel",
            "jit",
            "--plan",
            str(plan_path),
            "--launcher-so",
            str(launcher_res.library_path),
            "--out",
            str(report_path),
            "--json",
        ]
    )
    assert rc_jit == ExitCode.OK
    cli_doc = json.loads(capsys.readouterr().out)
    assert cli_doc["outcome"] == "succeeded"
    assert cli_doc["payload"]["passed"] is True
    assert report_path.is_file()
    # Load the full untruncated JSON written via `--out` (CLI envelope preview truncates large lists).
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    assert rep["passed"] is True
    assert rep["rollback_verified"] is True
    assert rep["attribution_verified"] is True
    assert rep["attribution_problems"] == []
    assert rep["measured_work_ms"] is not None and rep["cleanup_duration_ms"] is not None
    assert all(rc == 0 for _, rc in rep["live_refcounts_at_exit"])
    assert rep["specialized_source_set"] is not None
    ss_doc = rep["specialized_source_set"]
    assert {"jit_tiled_gemm.asc", "jit_tiled_params.hpp"}.issubset(
        {Path(entry["logical_path"]).name for entry in ss_doc["entries"]}
    )

    sw_a1, sw_bad, sw_good, sw_rollback = rep["swaps"]
    assert sw_a1["published"] is True and sw_a1["admitted_to_benefit_ledger"] is True
    assert sw_a1["pin_status"] == "pinned" and sw_a1["graph_generation"] is not None
    assert sw_bad["published"] is False and sw_bad["admitted_to_benefit_ledger"] is False
    assert sw_bad["error_code"] == "SHADOW_VALIDATION_FAILED"
    assert sw_bad["baseline_intact"] is True
    assert sw_good["published"] is True and sw_good["admitted_to_benefit_ledger"] is True
    assert sw_good["pin_status"] == "pinned" and sw_good["graph_generation"] is not None
    assert sw_good["paired_abba"]["pair_valid"] is True
    assert sw_good["paired_abba"]["profiler_instrumented"] is False
    assert sw_good["paired_abba"]["order_ab_baseline_device_ms"] is not None
    assert sw_good["paired_abba"]["order_ab_candidate_device_ms"] is not None
    # Rollback executed IN THE SAME RUNTIME LIFECYCLE restoring exact resident A module & graph generation!
    assert sw_rollback["rolled_back"] is True and sw_rollback["published"] is True
    assert sw_rollback["candidate_id"] == "A"
    assert sw_rollback["module_generation"] == sw_a1["module_generation"]
    assert sw_rollback["graph_generation"] == sw_a1["graph_generation"]
    assert sw_rollback["pin_status"] == "pinned"

    # Confirm append-only SQLite JIT benefit ledger persisted verified swaps and excluded B_bad
    jit_ledger_db = cache_dir / "jit-benefit-ledger.sqlite3"
    assert jit_ledger_db.is_file()
    conn = open_database(jit_ledger_db, policy=SqlitePolicy(readonly=True))
    assert conn is not None
    try:
        persisted_cids = [
            row[0]
            for row in conn.execute("SELECT candidate_id FROM jit_benefit_admissions ORDER BY swap_index").fetchall()
        ]
    finally:
        conn.close()
    assert persisted_cids == ["A", "B_good"]

    # ------------------------------------------------------------------
    # Stage 4: Record verified B_good paired AB/BA with DISTINCT per-arm measurement evidence into ExperimentLedger
    # ------------------------------------------------------------------
    exp_ledger = ExperimentLedger(tmp_path / "exp_ledger" / "exp-ledger.sqlite3")
    exp_ledger.init_campaign(
        "live-jit-milestone",
        goal="Verify live S01-S05 continuous JIT hot-swap, ACLGraph, attribution, rollback & distinct arm evidence",
        metric_name="step_latency_ms",
        unit="ms",
        direction="minimize",
        min_speedup_ratio=1.0,
    )
    spec_set = SpecializedSourceSet.from_entries(
        base_repo_source_sha256=ss_doc["base_repo_source_sha256"],
        generator_id=ss_doc["generator_id"],
        template_version=ss_doc["template_version"],
        compile_inputs_sha256=ss_doc["compile_inputs_sha256"],
        entries=tuple(
            SpecializedSourceEntry(
                logical_path=e["logical_path"],
                role=e["role"],
                content_sha256=e["content_sha256"],
                size_bytes=e["size_bytes"],
            )
            for e in ss_doc["entries"]
        ),
    )
    abba = sw_good["paired_abba"]
    ab_evidence = {
        "schema": "mindie-jit-arm-evidence/1",
        "arm": "AB",
        "session_id": plan.session_id,
        "plan_sha256": rep["plan_sha256"],
        "candidate_build_key": sw_good["build_key"],
        "candidate_artifact_sha256": sw_good["artifact_sha256"],
        "baseline_ms": abba["order_ab_baseline_ms"],
        "candidate_ms": abba["order_ab_candidate_ms"],
        "baseline_device_ms": abba["order_ab_baseline_device_ms"],
        "candidate_device_ms": abba["order_ab_candidate_device_ms"],
        "baseline_host_ms": abba["order_ab_baseline_host_ms"],
        "candidate_host_ms": abba["order_ab_candidate_host_ms"],
        "attributed_tasks": len(rep["attributions"]),
    }
    ba_evidence = {
        "schema": "mindie-jit-arm-evidence/1",
        "arm": "BA",
        "session_id": plan.session_id,
        "plan_sha256": rep["plan_sha256"],
        "candidate_build_key": sw_good["build_key"],
        "candidate_artifact_sha256": sw_good["artifact_sha256"],
        "baseline_ms": abba["order_ba_baseline_ms"],
        "candidate_ms": abba["order_ba_candidate_ms"],
        "baseline_device_ms": abba["order_ba_baseline_device_ms"],
        "candidate_device_ms": abba["order_ba_candidate_device_ms"],
        "baseline_host_ms": abba["order_ba_baseline_host_ms"],
        "candidate_host_ms": abba["order_ba_candidate_host_ms"],
        "attributed_tasks": len(rep["attributions"]),
    }
    ab_bytes = json.dumps(ab_evidence, sort_keys=True).encode("utf-8")
    ba_bytes = json.dumps(ba_evidence, sort_keys=True).encode("utf-8")
    (tmp_path / "arm_ab_evidence.json").write_bytes(ab_bytes)
    (tmp_path / "arm_ba_evidence.json").write_bytes(ba_bytes)
    ab_ev_sha = hashlib.sha256(ab_bytes).hexdigest()
    ba_ev_sha = hashlib.sha256(ba_bytes).hexdigest()
    assert ab_ev_sha != ba_ev_sha
    assert ab_ev_sha != sw_good["artifact_sha256"] and ba_ev_sha != sw_good["artifact_sha256"]

    fp_good = ExperimentFingerprint(
        source_digest=f"sha256:{spec_set.effective_source_digest}",
        git_head="0" * 40,
        dirty=False,
        config_key=f"jit:{sw_good['build_key'][:16]}",
        specialized_source_set=spec_set,
    )
    exp_ledger.record_experiment(
        "live-jit-milestone",
        exp_id="jit-b-good",
        hypothesis="Admit verified live tiled Direct-ELF B_good swap after strict ACLGraph AB/BA and same-runtime rollback",
        fingerprint=fp_good,
        trials=(
            TrialMeasurement(
                round_index=1,
                order="AB",
                baseline_metric=max(1e-6, float(abba["order_ab_baseline_ms"])),
                candidate_metric=max(1e-6, float(abba["order_ab_candidate_ms"])),
                evidence_sha256=ab_ev_sha,
            ),
            TrialMeasurement(
                round_index=2,
                order="BA",
                baseline_metric=max(1e-6, float(abba["order_ba_baseline_ms"])),
                candidate_metric=max(1e-6, float(abba["order_ba_candidate_ms"])),
                evidence_sha256=ba_ev_sha,
            ),
        ),
        compile_ok=True,
        oracle_passed=True,
        build_purpose="release",
    )
    recorded = exp_ledger.list_experiments("live-jit-milestone")
    assert [r.exp_id for r in recorded] == ["jit-b-good"]
    assert all(r.exp_id != "B_bad" for r in recorded)
    record_live_npu_case_evidence(
        request,
        execution_mode="graph",
        backend="direct_elf",
        graph_captured=True,
        cli_invoked=True,
    )
