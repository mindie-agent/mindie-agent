# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Slice 06 zero-mock offline & C++20 host verification suite.

Covers:
1. Pulled-forward minimal W3 hardware observation (`hw_probe.py`) & profiler isolation.
2. Device-side tiling metadata ABI v2, per-lane exclusive OR status reduction,
   launch-budget / overhead accounting, paired sparse gather, FIRST/REUSE snapshot
   in-place overwrite invalidation, Split-KV normalized merge, and shadow batch commits.
3. DeepSeek A5 micro-primitives (`a5_cube_coroutine.hpp`, `a5_resident_scheduler.hpp`,
   `a5_epilogue_handoff.hpp`) + 5-PIPE `DroppablePipeGuard` compile/runtime safety.
4. 4 general `TileLang` / RegBase templates (`fused_transform`, `multi_stream_residual`,
   `moe_route_permute`, `streaming_topk`) with locked FP32 references, rounding points,
   cross-block total-order tie-breaking, aliasing guards, and capability matrix.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import shutil
import sys
import threading
from pathlib import Path

import pytest
from mindie_agent.contracts.kernel import (
    KERNEL_CODEC,
    Acceptance,
    Access,
    BlockKernelDispatch,
    DispatchRole,
    GateCode,
    IOView,
    KernelBackend,
    KernelScope,
    MatchStatus,
    MicrokernelBenchmark,
    MicrokernelKind,
    ParameterABI,
    PhysicsTarget,
    Port,
    RaggedRowGeometryWitness,
    RegionSpec,
    Role,
    ScheduleCandidate,
    ScheduleStatus,
    SiliconTier,
    StageTiming,
    StateAccess,
    StateCommit,
    StepBinding,
    Storage,
    StrategyKind,
)
from mindie_agent.contracts.op_pipe import metric_from_number, metric_unobserved
from mindie_agent.contracts.reconciliation import ExpectedRegionSpec, ObservedKernelRecord
from mindie_agent.contracts.tiling_meta import (
    OverheadDispatchAccounting,
    PairedGatherEntryContract,
    PerLaneStatusSlotRecord,
    SparseSnapshotKeyContract,
)
from mindie_agent.core.outcome import Deadline, ExitCode
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.integrations.kernel_bridge import silicon_peaks
from mindie_agent.kernel.api import evaluate_physics
from mindie_agent.kernel.general_templates import (
    DTYPE_TOLERANCES,
    TEMPLATE_NUMERICAL_CONTRACTS,
    reference_fused_transform,
    reference_moe_route_permute,
    reference_multi_stream_residual,
    reference_streaming_topk,
    validate_no_overlapping_alias,
)
from mindie_agent.kernel.model_config import RegionKind
from mindie_agent.kernel.motif_generator import (
    GENERAL_TEMPLATE_MOTIFS,
    MOTIF_BACKEND_SKU_CAPABILITIES,
    SUPPORTED_MOTIFS,
    MotifKind,
    generate_motif_project,
    lookup_motif_capability,
)
from mindie_agent.kernel.scaffold import recommended_general_templates, scaffold
from mindie_agent.kernel.target_kit.direct_elf_harness import native_source_dir
from mindie_agent.kernel.target_kit.hw_probe import (
    DROPPABLE_PIPE_CAPABILITIES,
    PoisonedBufferInitCheck,
    VariantPipeAblationCapability,
    check_independent_timing,
    inspect_and_diff_elf_binaries,
    parse_msprof_op_summary_counters,
    parse_npu_compute_csv_metrics,
    parse_npu_smi_usage_snapshot,
    verify_hardware_path_execution,
    verify_pipe_ablation_pair,
    verify_poisoned_buffer_initialization,
    verify_terminal_store_ablation_buffer,
)
from mindie_agent.kernel.tiling_meta import (
    ConsumerExecutionOutcome,
    SparseSnapshotRegistry,
    account_layer_tiling_overhead,
    decode_paged_dynamic_header,
    decode_paged_split_slot,
    decode_tiling_status_flags,
    dispatch_tiling_v2_step,
    encode_paged_dynamic_header,
    encode_paged_row_input,
    evaluate_sparse_snapshot_reuse,
    execute_stateful_shadow_commit,
    reduce_lane_status_or,
    reduce_split_kv_partials,
    validate_paired_gather_entries,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_HOST_CXX = shutil.which("clang++") or shutil.which("g++")


def _write_host_asc_stub_headers(inc_dir: Path) -> None:
    """Create clean-room host C++20 stubs for AscendC intrinsics strictly under tmp_path."""
    (inc_dir / "c_api").mkdir(parents=True, exist_ok=True)
    (inc_dir / "c_api" / "asc_simd.h").write_text(
        "#pragma once\n"
        "#include <cstdint>\n"
        "#include <cstring>\n"
        "#define __gm__\n"
        "#define __ubuf__\n"
        "#define __global__\n"
        "#define __aicore__\n"
        "#define __simd_vf__\n"
        "#define KERNEL_TYPE_AIV_ONLY 0\n"
        "#define KERNEL_TYPE_MIX_AIC_1_2 1\n"
        "#define KERNEL_TASK_TYPE_DEFAULT(x) ((void)(x))\n"
        "enum pipe_t { PIPE_ALL = 0, PIPE_S, PIPE_V, PIPE_M, PIPE_MTE1, PIPE_MTE2, PIPE_MTE3, PIPE_FIX };\n"
        "enum event_t { EVENT_ID0 = 0, EVENT_ID1 = 1, EVENT_ID2 = 2, EVENT_ID3 = 3 };\n"
        "enum cache_scope_t { ENTIRE_DATA_CACHE = 0 };\n"
        "enum cache_mode_t { CACHELINE_OUT = 0 };\n"
        "inline uint32_t g_host_blk_idx = 0U;\n"
        "inline uint32_t g_host_blk_num = 1U;\n"
        "inline uint32_t g_host_subblock_id = 0U;\n"
        "alignas(64) inline uint8_t g_host_ub_storage[512U * 1024U] = {};\n"
        "inline uint8_t* mindie_host_ub_base() { return g_host_ub_storage; }\n"
        "inline uint32_t get_block_idx() { return g_host_blk_idx; }\n"
        "inline uint32_t get_block_num() { return g_host_blk_num; }\n"
        "inline uint32_t get_subblockid() { return g_host_subblock_id; }\n"
        "inline uint64_t get_sys_cnt() { return 42ULL; }\n"
        "inline void pipe_barrier(pipe_t) {}\n"
        "inline void dcci(void*, cache_scope_t, cache_mode_t) {}\n"
        "inline void asc_sync_notify(pipe_t, pipe_t, event_t) {}\n"
        "inline void asc_sync_wait(pipe_t, pipe_t, event_t) {}\n"
        "inline void asc_sync_pipe(pipe_t) {}\n"
        "inline void asc_sync_block_arrive(pipe_t, int64_t) {}\n"
        "inline void asc_sync_block_wait(pipe_t, int64_t) {}\n"
        "inline void asc_copy_gm2ub(void* dst, const void* src, uint32_t bytes) { std::memcpy(dst, src, bytes); }\n"
        "inline void asc_copy_ub2gm(void* dst, const void* src, uint32_t bytes) { std::memcpy(dst, src, bytes); }\n"
        "inline void asc_copy_ub2gm_align(void* dst, const void* src, uint32_t bytes) { std::memcpy(dst, src, bytes); }\n",
        encoding="utf-8",
    )
    (inc_dir / "kernel_operator.h").write_text(
        "#pragma once\n"
        "#include <cmath>\n"
        "#include <cstdint>\n"
        "namespace AscendC {\n"
        "namespace MicroAPI {\n"
        "enum class MaskMergeMode { ZEROING };\n"
        "struct MaskReg { uint32_t lanes; };\n"
        "template <typename T> struct RegTensor { T v[64]; };\n"
        "template <typename T> inline MaskReg UpdateMask(uint32_t& vl) { return MaskReg{vl}; }\n"
        "template <typename T> inline void DataCopy(RegTensor<T>& dst, const T* src) {\n"
        "    for (uint32_t i = 0U; i < 64U; ++i) { dst.v[i] = src[i]; }\n"
        "}\n"
        "template <typename T> inline void DataCopy(T* dst, const RegTensor<T>& src, MaskReg m) {\n"
        "    for (uint32_t i = 0U; i < m.lanes; ++i) { dst[i] = src.v[i]; }\n"
        "}\n"
        "template <typename T, MaskMergeMode> inline void MulAddDst(RegTensor<T>& acc, const RegTensor<T>& a, const RegTensor<T>& b, MaskReg m) {\n"
        "    for (uint32_t i = 0U; i < m.lanes; ++i) { acc.v[i] += a.v[i] * b.v[i]; }\n"
        "}\n"
        "template <typename T, MaskMergeMode> inline void Exp(RegTensor<T>& dst, const RegTensor<T>& src, MaskReg m) {\n"
        "    for (uint32_t i = 0U; i < m.lanes; ++i) { dst.v[i] = std::exp(src.v[i]); }\n"
        "}\n"
        "template <typename T> inline void Muls(RegTensor<T>& dst, const RegTensor<T>& src, T s, MaskReg m) {\n"
        "    for (uint32_t i = 0U; i < m.lanes; ++i) { dst.v[i] = src.v[i] * s; }\n"
        "}\n"
        "}  // namespace MicroAPI\n"
        "}  // namespace AscendC\n"
        "template <auto Fn, typename... Args> inline void asc_vf_call(Args... args) { Fn(args...); }\n",
        encoding="utf-8",
    )


def _compile_and_run_cpp20(
    tmp_path: Path,
    name: str,
    code: str,
    *,
    include_dirs: tuple[Path, ...] = (),
    extra_flags: tuple[str, ...] = (),
) -> tuple[int, str, str]:
    assert _HOST_CXX is not None
    src = tmp_path / f"{name}.cpp"
    exe = tmp_path / name
    src.write_text(code, encoding="utf-8")
    inc_args: list[str] = []
    for inc in include_dirs:
        inc_args.extend(["-I", str(inc)])
    comp = run_owned(
        ProcessSpec(
            (
                _HOST_CXX,
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                *inc_args,
                *extra_flags,
                str(src),
                "-o",
                str(exe),
            ),
            Deadline.from_timeout(30),
            cwd=tmp_path,
        )
    )
    assert comp.exit_code == 0, f"C++20 compile failed ({name}):\n{comp.stderr.decode()}"
    run = run_owned(ProcessSpec((str(exe),), Deadline.from_timeout(15), cwd=tmp_path))
    return run.exit_code, run.stdout.decode("utf-8"), run.stderr.decode("utf-8")


# ---------------------------------------------------------------------------
# 1. Pulled-Forward Hardware Observation (`hw_probe.py`)
# ---------------------------------------------------------------------------
def test_s06_hw_probe_parsers_and_path_verification_positive(tmp_path: Path) -> None:
    """Verify npu-smi, npu-compute (tall & wide), msprof op_summary, ELF diff, timing, and path verification."""
    smi_text = (
        "NPU ID                         : 0\n"
        "Chip Count                     : 1\n"
        "Aicore Usage Rate(%)           : 64\n"
        "Aivector Usage Rate(%)         : 48\n"
        "Aicube Usage Rate(%)           : 71\n"
        "HBM Usage Rate(%)              : 32\n"
        "HBM Bandwidth Usage Rate(%)    : 55\n"
        "Aicpu Usage Rate(%)            : 2\n"
        "Ctrlcpu Usage Rate(%)          : 15\n"
    )
    snap = parse_npu_smi_usage_snapshot(smi_text, device_id=0, timestamp_ns=123456)
    assert snap.device_id == 0
    assert snap.aicore_pct == 64.0 and snap.aicube_pct == 71.0 and snap.aivector_pct == 48.0
    assert snap.hbm_bandwidth_pct == 55.0

    tall_csv = (
        "Kernel Name,Section Name,Metric Name,Metric Unit,Metric Value\n"
        "cube_gemm_k,PipeUtilization,aic_mac_ratio,%,62.5%\n"
        "cube_gemm_k,PipeUtilization,aic_fixpipe_ratio,ratio,0.41\n"
        "cube_gemm_k,PipeUtilization,aiv_vec_ratio,ratio,0.0\n"
        "cube_gemm_k,PipeUtilization,aic_mte1_ratio,ratio,N/A\n"
    )
    tall_metrics = parse_npu_compute_csv_metrics(tall_csv, tool_version="9.3.0", kernel_filter="cube_gemm_k")
    by_name = {m.name: m for m in tall_metrics}
    assert by_name["aic_mac_ratio"].state == "value" and math.isclose(by_name["aic_mac_ratio"].value or 0.0, 0.625)
    assert by_name["aic_fixpipe_ratio"].state == "value" and math.isclose(by_name["aic_fixpipe_ratio"].value or 0.0, 0.41)
    assert by_name["aiv_vec_ratio"].state == "measured_zero" and by_name["aiv_vec_ratio"].value == 0.0
    assert by_name["aic_mte1_ratio"].state == "unobserved" and by_name["aic_mte1_ratio"].value is None

    msprof_csv = (
        "Op Name,Task Duration(us),aic_mac_ratio,aic_fixpipe_ratio,aiv_vec_ratio,aiv_mte2_ratio,aiv_mte3_ratio\n"
        "mix_cube_kernel,120.5,0.68,0.44,0.22,0.35,0.28\n"
        "mix_cube_kernel,119.5,0.72,0.46,0.24,0.37,0.30\n"
        "other_op,50.0,0.01,0.01,0.99,0.01,0.01\n"
    )
    ms_metrics = parse_msprof_op_summary_counters(msprof_csv, kernel_filter="mix_cube_kernel")
    ms_map = {m.name: m for m in ms_metrics}
    assert math.isclose(ms_map["aic_mac_ratio"].value or 0.0, 0.70, rel_tol=1e-6)
    assert math.isclose(ms_map["aic_fixpipe_ratio"].value or 0.0, 0.45, rel_tol=1e-6)

    timing = check_independent_timing(
        uninstrumented_samples_us=[98.0, 100.0, 102.0, 101.0, 99.0],
        counter_run_us=145.0,
        shares_raw_run=False,
        min_samples=3,
    )
    assert timing.timing_valid is True and timing.uninstrumented_p50_us == 100.0

    hw_ver = verify_hardware_path_execution(
        target_path="a5_cube_fixpipe",
        required_counter_names=("aic_mac_ratio", "aic_fixpipe_ratio"),
        runtime_metrics=ms_metrics,
        math_parity_ok=True,
        static_evidence_ok=True,
        static_findings=("tilelang::gemm lowered to cube_mma + fixpipe",),
        timing_check=timing,
    )
    assert hw_ver.verdict == "verified" and hw_ver.runtime_counter_ok and hw_ver.end_to_end_measured

    # Positive 5-PIPE ablation pair check with distinct ELF binaries and real target counter drop.
    base_elf = tmp_path / "base.elf"
    abl_elf = tmp_path / "abl.elf"
    base_elf.write_bytes(b"\x7fELFBASE_FULL_PIPELINE_0001")
    abl_elf.write_bytes(b"\x7fELFABLT_NO_VEC_PIPELINE_02")
    diff = inspect_and_diff_elf_binaries(base_elf, abl_elf)
    assert diff.binaries_distinct is True

    base_m = (
        metric_from_number("aiv_vec_ratio", 0.55, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="msprof-test"),
        metric_from_number("aiv_mte2_ratio", 0.42, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="msprof-test"),
        metric_from_number("aiv_mte3_ratio", 0.31, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="msprof-test"),
    )
    abl_m = (
        metric_from_number("aiv_vec_ratio", 0.0, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="msprof-test"),
        metric_from_number("aiv_mte2_ratio", 0.40, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="msprof-test"),
        metric_from_number("aiv_mte3_ratio", 0.29, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="msprof-test"),
    )
    abl_ver = verify_pipe_ablation_pair(
        variant_name="a5_regbase_vector",
        dropped_pipe="vec",
        declared_droppable_pipes=("mte2", "vec", "mte3"),
        baseline_elf=base_elf,
        ablated_elf=abl_elf,
        baseline_metrics=base_m,
        ablated_metrics=abl_m,
        ablated_output_samples=(0.0, 0.0, 0.0, 0.0),
        poison_sentinel=float("nan"),
    )
    assert abl_ver.passed is True and abl_ver.target_counter_changed and abl_ver.downstream_preserved


def test_s06_hw_probe_rejects_shared_run_unobserved_and_noop_ablation_negative(tmp_path: Path) -> None:
    """Negative veto checks: shared raw run, NA/unobserved counters, identical ELFs, undeclared pipe drop, collapsed pipe."""
    shared = check_independent_timing(
        uninstrumented_samples_us=[100.0, 101.0, 102.0],
        counter_run_us=101.0,
        shares_raw_run=True,
        min_samples=3,
    )
    assert shared.timing_valid is False and "MUST NOT share" in shared.reason

    unobs = (
        metric_unobserved("aic_mac_ratio", source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="msprof-test", missing_reason="NA"),
        metric_from_number("aic_fixpipe_ratio", 0.0, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="msprof-test"),
    )
    hw_unobs = verify_hardware_path_execution(
        target_path="a5_cube_fixpipe",
        required_counter_names=("aic_mac_ratio", "aic_fixpipe_ratio"),
        runtime_metrics=unobs,
        math_parity_ok=True,
        static_evidence_ok=True,
        static_findings=("objdump verified asc_mmad + asc_copy_l0c2gm",),
    )
    assert hw_unobs.verdict == "static_only_unverified_runtime" and hw_unobs.runtime_counter_ok is False

    # static_evidence_ok=True with empty static_findings MUST NOT pass as verified!
    hw_empty_static = verify_hardware_path_execution(
        target_path="a5_cube_fixpipe",
        required_counter_names=("aic_mac_ratio",),
        runtime_metrics=(metric_from_number("aic_mac_ratio", 0.5, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="msprof-test"),),
        math_parity_ok=True,
        static_evidence_ok=True,
        static_findings=(),
    )
    assert hw_empty_static.verdict == "math_only_unverified_hw"
    assert hw_empty_static.static_evidence_ok is False
    assert "non-empty static_findings" in hw_empty_static.reason

    hw_shared = verify_hardware_path_execution(
        target_path="a5_cube_fixpipe",
        required_counter_names=("aic_mac_ratio",),
        runtime_metrics=(metric_from_number("aic_mac_ratio", 0.5, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="msprof-test"),),
        math_parity_ok=True,
        static_evidence_ok=True,
        static_findings=("objdump verified asc_mmad",),
        timing_check=shared,
    )
    assert hw_shared.verdict == "failed"

    # Byte-identical ELFs + undeclared pipe drop + collapsed non-dropped pipe MUST ALL fail.
    elf_a = tmp_path / "same_a.elf"
    elf_b = tmp_path / "same_b.elf"
    elf_a.write_bytes(b"\x7fELFIDENTICAL")
    elf_b.write_bytes(b"\x7fELFIDENTICAL")
    base_m = (
        metric_from_number("aic_mac_ratio", 0.6, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="msprof-test"),
        metric_from_number("aiv_vec_ratio", 0.4, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="msprof-test"),
    )
    bad_abl_m = (
        metric_from_number("aic_mac_ratio", 0.6, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="msprof-test"),
        metric_from_number("aiv_vec_ratio", 0.0, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="msprof-test"),
    )
    bad_ver = verify_pipe_ablation_pair(
        variant_name="aiv_only_kernel",
        dropped_pipe="cube",
        declared_droppable_pipes=("mte2", "vec", "mte3"),
        baseline_elf=elf_a,
        ablated_elf=elf_b,
        baseline_metrics=base_m,
        ablated_metrics=bad_abl_m,
        ablated_output_samples=(float("nan"), 0.0),
        poison_sentinel=float("nan"),
    )
    assert bad_ver.passed is False
    joined = " | ".join(bad_ver.failure_reasons)
    assert "declared droppable" in joined
    assert "byte-identical" in joined
    assert "initialization" in joined
    assert "strictly decrease" in joined
    assert "unexpectedly collapsed" in joined

    # Increasing ablated counter (ma > mb) AND zero-baseline counter (mb == 0) MUST both fail!
    elf_diff_a = tmp_path / "diff_a.elf"
    elf_diff_b = tmp_path / "diff_b.elf"
    elf_diff_a.write_bytes(b"\x7fELF_BASE_PIPE_A")
    elf_diff_b.write_bytes(b"\x7fELF_ABL_PIPE_B")
    inc_ver = verify_pipe_ablation_pair(
        variant_name="a5_regbase_vector",
        dropped_pipe="vec",
        declared_droppable_pipes=("mte2", "vec", "mte3"),
        baseline_elf=elf_diff_a,
        ablated_elf=elf_diff_b,
        baseline_metrics=(metric_from_number("aiv_vec_ratio", 0.30, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="msprof-test"),),
        ablated_metrics=(metric_from_number("aiv_vec_ratio", 0.55, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="msprof-test"),),
        ablated_output_samples=(0.0, 0.0),
        poison_sentinel=float("nan"),
    )
    assert inc_ver.passed is False and any("strictly decrease" in r for r in inc_ver.failure_reasons)
    zero_base_ver = verify_pipe_ablation_pair(
        variant_name="a5_regbase_vector",
        dropped_pipe="vec",
        declared_droppable_pipes=("mte2", "vec", "mte3"),
        baseline_elf=elf_diff_a,
        ablated_elf=elf_diff_b,
        baseline_metrics=(metric_from_number("aiv_vec_ratio", 0.0, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="msprof-test"),),
        ablated_metrics=(metric_from_number("aiv_vec_ratio", 0.0, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="msprof-test"),),
        ablated_output_samples=(0.0, 0.0),
        poison_sentinel=float("nan"),
    )
    assert zero_base_ver.passed is False and any("all zero" in r for r in zero_base_ver.failure_reasons)


def test_s06_hw_probe_strict_isolation_from_profiler() -> None:
    """Enforce zero coupling from mindie_agent/kernel/target_kit/hw_probe.py to mindie_agent.profiler."""
    forbidden_roots = frozenset({"tilelang", "torch", "torch_npu"})
    for rel in (
        "mindie_agent/contracts/hw_probe.py",
        "mindie_agent/kernel/target_kit/hw_probe.py",
        "mindie_agent/contracts/tiling_meta.py",
        "mindie_agent/kernel/tiling_meta.py",
        "mindie_agent/kernel/general_templates.py",
    ):
        tree = ast.parse((_REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
        profiler_imports = [m for m in imported if m.startswith("mindie_agent.profiler")]
        forbidden_imports = [m for m in imported if m.split(".")[0] in forbidden_roots]
        assert profiler_imports == [], f"{rel} must stay isolated from profiler: {profiler_imports}"
        assert forbidden_imports == [], f"{rel} must keep control plane free of {forbidden_imports}"


# ---------------------------------------------------------------------------
# 2. Device-Side Tiling Metadata & Multi-Core OR Status Reduction
# ---------------------------------------------------------------------------
@pytest.mark.skipif(_HOST_CXX is None, reason="requires host C++20 compiler")
def test_s06_tiling_meta_cpp20_host_positive(tmp_path: Path) -> None:
    """Compile & execute a5_tiling_meta.hpp verifying dynamic tail clearing, paired gather, reuse gate, and Split-KV."""
    code = r"""
#include "a5_tiling_meta.hpp"
#include <cmath>
#include <vector>

using namespace mindie_kernel::tiling_meta;

int main() {
    PagedAttnFixedDescriptor fixed{};
    fixed.abi_version = kPagedTilingAbiVersion;
    fixed.slot_id = 3U;
    fixed.max_rows = 4U;
    fixed.max_splits = 3U;
    fixed.max_pages_per_row = 6U;
    fixed.page_size = 2U;
    fixed.head_dim_elems = 8U;
    fixed.kv_v_offset_bytes = 2U * 8U * 4U;
    fixed.page_payload_bytes = 2U * fixed.kv_v_offset_bytes;
    fixed.kv_page_stride_bytes = fixed.page_payload_bytes;
    fixed.kv_alloc_bytes = 16ULL * fixed.page_payload_bytes;
    fixed.kv_scale_alloc_bytes = 16ULL * 8ULL;
    fixed.status_lane_capacity = 2U;

    std::vector<PagedAttnSplitSlot> slots(fixed.total_split_slots());
    PerLaneStatusSlot lanes[2]{};

    // Step 1 (long): 4 active rows with 3 splits each.
    PagedAttnDynamicInputHeader h1{10ULL, 4ULL, 1ULL, 1ULL, 10ULL, 3ULL};
    PagedAttnDynamicRowInput rows1[4] = {
        {1, 12, 0, 0, 3}, {1, 10, 0, 0, 2}, {1, 8, 0, 0, 2}, {1, 6, 0, 0, 3},
    };
    for (uint32_t l = 0U; l < 2U; ++l) {
        if (produce_paged_tiling_metadata(fixed, h1, rows1, slots.data(), lanes, l, 2U, slots.size()) != kStatusOk) { return 1; }
    }
    auto sum1 = reduce_per_lane_status_or(lanes, 2U, 10ULL);
    if (!sum1.ok() || !slots[0 * 3 + 2].consumable_for_epoch(10ULL) || !slots[3 * 3 + 2].consumable_for_epoch(10ULL)) {
        return 2;
    }

    // Step 2 (short): 1 active row with 1 split -> ALL tail rows & unused splits MUST be cleared!
    PagedAttnDynamicInputHeader h2{11ULL, 1ULL, 1ULL, 1ULL, 11ULL, 3ULL};
    PagedAttnDynamicRowInput rows2[1] = {{1, 4, 0, 0, 1}};
    for (uint32_t l = 0U; l < 2U; ++l) {
        if (produce_paged_tiling_metadata(fixed, h2, rows2, slots.data(), lanes, l, 2U, slots.size()) != kStatusOk) { return 3; }
    }
    auto sum2 = reduce_per_lane_status_or(lanes, 2U, 11ULL);
    if (!sum2.ok() || !slots[0].consumable_for_epoch(11ULL)) { return 4; }
    for (uint32_t i = 1U; i < slots.size(); ++i) {
        if (slots[i].valid != 0U || slots[i].published_epoch != 0ULL) { return 5; }
    }

    // Step 3 (empty): 0 active rows -> ALL slots invalidated cleanly.
    PagedAttnDynamicInputHeader h3{12ULL, 0ULL, 1ULL, 1ULL, 12ULL, 3ULL};
    for (uint32_t l = 0U; l < 2U; ++l) {
        if (produce_paged_tiling_metadata(fixed, h3, nullptr, slots.data(), lanes, l, 2U, slots.size()) != kStatusOk) { return 6; }
    }
    for (const auto& s : slots) {
        if (s.valid != 0U) { return 7; }
    }

    // Step 4: Paired sparse gather preserves dual valid bits, deduplicates identical phys page bytes, monotonic order.
    PairedGatherEntry pg[3] = {
        {1, 1, 1U, 1U, 0U},   // Same physical page on both sides -> 2 math entries, 1x physical bytes
        {2, -1, 1U, 0U, 1U},  // Single-side valid
        {-1, 3, 0U, 1U, 2U},  // Other single-side valid
    };
    auto pg_res = validate_paired_gather(pg, 3U, fixed.kv_page_stride_bytes, fixed.page_payload_bytes, fixed.kv_alloc_bytes);
    if (!pg_res.ok || pg_res.valid_entries != 4U || pg_res.physical_bytes_loaded != 3ULL * fixed.page_payload_bytes) {
        return 8;
    }

    // Step 5: FIRST/REUSE amortized cost gate + Split-KV normalized PartialOLseAccumulator parity.
    if (!should_enable_sparse_reuse(150.0, 40.0, 100.0, 2U)) { return 9; }  // 150 + 80 = 230 < 300
    const float split_o[2 * 4] = {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F, 8.0F};
    const float split_lse[2] = {1.5F, 2.5F};
    float out_o[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    const float merged_lse = reduce_split_kv_normalized(
        split_o, split_lse, 2U, 4U, out_o,
        [](float x) { return std::exp(x); },
        [](float x) { return std::log(x); }
    );
    const float w0 = std::exp(1.5F - 2.5F);
    const float w1 = 1.0F;
    const float exp_lse = 2.5F + std::log(w0 + w1);
    const float exp_o0 = (w0 * 1.0F + w1 * 5.0F) / (w0 + w1);
    if (std::fabs(merged_lse - exp_lse) > 1e-5F || std::fabs(out_o[0] - exp_o0) > 1e-5F) { return 10; }

    return 0;
}
"""
    rc, _out, err = _compile_and_run_cpp20(tmp_path, "s06_tiling_pos", code, include_dirs=(native_source_dir(),))
    assert rc == 0, f"rc={rc} stderr={err}"


@pytest.mark.skipif(_HOST_CXX is None, reason="requires host C++20 compiler")
def test_s06_tiling_meta_cpp20_host_veto_negative(tmp_path: Path) -> None:
    """Compile & execute negative veto checks: dual-core concurrent OR error, split overflow, bad order, shadow abort."""
    code = r"""
#include "a5_tiling_meta.hpp"
#include <vector>

using namespace mindie_kernel::tiling_meta;

int main() {
    PagedAttnFixedDescriptor fixed{};
    fixed.abi_version = kPagedTilingAbiVersion;
    fixed.slot_id = 0U;
    fixed.max_rows = 2U;
    fixed.max_splits = 2U;
    fixed.max_pages_per_row = 4U;
    fixed.page_size = 2U;
    fixed.head_dim_elems = 8U;
    fixed.kv_v_offset_bytes = 64U;
    fixed.page_payload_bytes = 128U;
    fixed.kv_page_stride_bytes = 128U;
    fixed.kv_alloc_bytes = 512ULL;
    fixed.status_lane_capacity = 2U;

    // 1. Dual-core concurrent distinct errors MUST both survive OR reduction (zero race loss!).
    PerLaneStatusSlot lanes[2]{};
    lanes[0].commit(0U, kErrInvalidPageId, 0U, 77ULL);
    lanes[1].commit(1U, kErrScaleOutOfBounds, 1U, 77ULL);
    auto dual = reduce_per_lane_status_or(lanes, 2U, 77ULL);
    if (dual.ok() || dual.or_err_mask != (kErrInvalidPageId | kErrScaleOutOfBounds)) { return 1; }

    // 2. Stale epoch in lane 1 MUST trigger kErrEpochMismatch even if err_mask == 0!
    lanes[0].commit(0U, kStatusOk, 0xFFFFFFFFU, 88ULL);
    lanes[1].commit(1U, kStatusOk, 0xFFFFFFFFU, 87ULL);
    auto stale = reduce_per_lane_status_or(lanes, 2U, 88ULL);
    if (stale.ok() || (stale.or_err_mask & kErrEpochMismatch) == 0U || stale.epoch_mismatch_lanes != 1U) { return 2; }

    // 3. Dual-core producer: lane 0 sees split overflow on row 0 while lane 1 sees negative page_offset on row 1.
    std::vector<PagedAttnSplitSlot> slots(fixed.total_split_slots());
    PagedAttnDynamicInputHeader hdr{90ULL, 2ULL, 1ULL, 1ULL, 90ULL, 0ULL};
    PagedAttnDynamicRowInput bad_rows[2] = {
        {1, 8, 0, 0, 5},   // req_splits=5 > max_splits=2 -> kErrSplitOverflow
        {1, 8, -1, 0, 1},  // page_offset=-1 -> kErrInvalidArgs
    };
    produce_paged_tiling_metadata(fixed, hdr, bad_rows, slots.data(), lanes, 0U, 2U, slots.size());
    produce_paged_tiling_metadata(fixed, hdr, bad_rows, slots.data(), lanes, 1U, 2U, slots.size());
    auto prod_err = reduce_per_lane_status_or(lanes, 2U, 90ULL);
    if (prod_err.ok() || prod_err.or_err_mask != (kErrSplitOverflow | kErrInvalidArgs)) { return 3; }

    // 4. Non-monotonic paired gather rejected; sparse reuse rejected when T_reuse >= T_direct.
    PairedGatherEntry bad_order[2] = {{0, -1, 1U, 0U, 5U}, {1, -1, 1U, 0U, 5U}};
    if (validate_paired_gather(bad_order, 2U, 128U, 128U, 512ULL).ok) { return 4; }
    if (should_enable_sparse_reuse(100.0, 100.0, 100.0, 100U)) { return 5; }

    // 5. Shadow batch validation aborts on duplicate slot OR OOB slot before ANY live commit.
    const int32_t bad_sids[2] = {0, 9};
    const uint32_t acc[2] = {1U, 1U};
    uint32_t bad_req = 0xFFFFFFFFU;
    const uint32_t batch_err = validate_stateful_batch_slots(
        bad_sids, acc, 2U, 2U, 2U, 64ULL, 256ULL, false, 0ULL, 0ULL, &bad_req
    );
    if (batch_err == kStatusOk || bad_req != 1U) { return 6; }

    // 5. Silent KV truncation veto (Supplement §6.1): eff_kv_len > (max_pages_per_row - start_page)*page_size,
    //    start_page >= max_pages_per_row with eff_kv_len > 0, and negative q_len/kv_len MUST fail closed!
    PagedAttnFixedDescriptor trunc_fixed = fixed;
    trunc_fixed.max_rows = 3U;
    PagedAttnDynamicRowInput trunc_rows[3] = {
        {1, 10, 0, 0, 1},  // max_pages_per_row=4, page_size=2 -> max_toks=8 < 10 -> kErrSplitOverflow!
        {1, 2, 4, 0, 1},   // start_page=4 >= max_pages_per_row=4 with eff_kv_len=2 -> kErrSplitOverflow!
        {-1, 4, 0, 0, 1},  // negative q_len -> kErrInvalidArgs!
    };
    PagedAttnDynamicInputHeader trunc_hdr{88ULL, 3ULL, 1ULL, 1ULL, 88ULL, 0ULL};
    std::vector<PagedAttnSplitSlot> trunc_slots(trunc_fixed.total_split_slots());
    PerLaneStatusSlot trunc_lane[1]{};
    const uint32_t trunc_err = produce_paged_tiling_metadata(
        trunc_fixed, trunc_hdr, trunc_rows, trunc_slots.data(), trunc_lane, 0U, 1U, trunc_slots.size()
    );
    if ((trunc_err & (kErrSplitOverflow | kErrInvalidArgs)) != (kErrSplitOverflow | kErrInvalidArgs)) {
        return 7;
    }
    // Failed rows MUST NOT publish valid split slots!
    for (uint32_t s = 0U; s < trunc_fixed.total_split_slots(); ++s) {
        if (trunc_slots[s].valid != 0U) { return 8; }
    }

    return 0;
}
"""
    rc, _out, err = _compile_and_run_cpp20(tmp_path, "s06_tiling_neg", code, include_dirs=(native_source_dir(),))
    assert rc == 0, f"rc={rc} stderr={err}"


def _make_s06_region_and_binding(
    *,
    region_id: str = "attn_decode_r0",
    launch_budget: int = 1,
) -> tuple[RegionSpec, StepBinding]:
    region = RegionSpec(
        expected=ExpectedRegionSpec(
            region_id=region_id,
            kind="attention",
            stage=0,
            layer=0,
            op_ids=("paged_gather_attn", "commit_state"),
        ),
        role=Role.MAIN,
        phase="decode",
        ports=(
            Port(name="q_in", access=Access.READ, value="q", dtype="fp32", layout="contiguous"),
            Port(name="out_o", access=Access.WRITE, value="o", dtype="fp32", layout="contiguous"),
            Port(name="state_pool", access=Access.READ_WRITE, value="state", dtype="fp32", layout="contiguous"),
        ),
        precision="fp32",
        rounding_points=("fp32_softmax_accum",),
        effects=(StateCommit(port="state_pool", op_id="commit_state"),),
        launch_budget=launch_budget,
    )
    geom = RaggedRowGeometryWitness(
        live_request_ids=("req0", "req1"),
        live_batch=2,
        padded_batch=2,
        capture_key="cap-decode-b2",
        row_owners=("req0", "req1"),
        offsets=(0, 1, 2),
        contexts=(16, 16),
        valid_mask=(True, True),
        live_widths=(1, 1),
        padding=0,
    )
    binding = StepBinding(
        geometry=geom,
        views=(
            IOView(
                port="out_o",
                address_generation=1,
                allocation_bytes=256,
                offset=0,
                shape=(2, 8),
                strides_bytes=(32, 4),
                element_bytes=4,
                access=Access.WRITE,
                dtype="fp32",
                layout="contiguous",
            ),
        ),
        state=(
            StateAccess(
                storage=Storage.SLOT,
                pool="state_pool",
                index=0,
                request="req0",
                version=1,
                access=Access.READ_WRITE,
                read_at=0,
                commit_at=1,
                next_version=2,
            ),
            StateAccess(
                storage=Storage.SLOT,
                pool="state_pool",
                index=1,
                request="req1",
                version=1,
                access=Access.READ_WRITE,
                read_at=0,
                commit_at=1,
                next_version=2,
            ),
        ),
        acceptance=Acceptance.NONE,
        accepted=(),
        producer="tiling_meta_producer",
        ready_event="ev_tiling_ready",
    )
    return region, binding


def test_s06_tiling_meta_control_plane_overhead_and_reuse_positive() -> None:
    """Verify positive control-plane launch budget accounting, OR status reduction, FIRST/REUSE, and shadow commit."""
    region, step_binding = _make_s06_region_and_binding(region_id="attn_decode_r0", launch_budget=1)
    dispatches = (
        BlockKernelDispatch(
            name="paged_gather_attn_kernel",
            role=DispatchRole.CORE,
        ),
    )
    observed = (
        ObservedKernelRecord(
            name="paged_gather_attn_kernel",
            kernel_type="AI_VECTOR_CORE",
            core_type="AIV",
            start_ns=1000,
            duration_us=120.0,
            region_id="attn_decode_r0",
        ),
    )
    overheads = (
        OverheadDispatchAccounting(
            kind="metadata_produce",
            dispatch_name="paged_gather_attn_kernel",
            role=DispatchRole.CORE,
            physical_launches=0,
            measured_us=8.5,
            fused_into_kernel="paged_gather_attn_kernel",
        ),
        OverheadDispatchAccounting(
            kind="zeroing",
            dispatch_name="paged_gather_attn_kernel",
            role=DispatchRole.CORE,
            physical_launches=0,
            measured_us=4.0,
            fused_into_kernel="paged_gather_attn_kernel",
        ),
        OverheadDispatchAccounting(
            kind="status_reduce",
            dispatch_name="paged_gather_attn_kernel",
            role=DispatchRole.CORE,
            physical_launches=0,
            measured_us=2.5,
            fused_into_kernel="paged_gather_attn_kernel",
        ),
    )
    budget_rep = account_layer_tiling_overhead(
        region,
        "sequence_mixing",
        dispatches,
        observed,
        overheads,
        core_us=105.0,
        total_layer_us=120.0,
    )
    assert budget_rep.passed is True and budget_rep.launch_status is MatchStatus.MATCHED
    assert math.isclose(budget_rep.overhead_us, 15.0)

    lane_rep = reduce_lane_status_or(
        (
            PerLaneStatusSlotRecord(lane_id=0, err_mask=0, first_error_pos=0xFFFFFFFF, completed_epoch=42, valid_flag=True),
            PerLaneStatusSlotRecord(lane_id=1, err_mask=0, first_error_pos=0xFFFFFFFF, completed_epoch=42, valid_flag=True),
        ),
        expected_epoch=42,
        expected_ptr=0x1000,
        actual_ptr=0x1000,
        expected_addr_gen=7,
        actual_addr_gen=7,
    )
    assert lane_rep.passed is True and lane_rep.or_err_mask == 0

    pg = validate_paired_gather_entries(
        (
            PairedGatherEntryContract(phys_page_0=0, phys_page_1=0, valid_0=True, valid_1=True, logical_order=0),
            PairedGatherEntryContract(phys_page_0=1, phys_page_1=-1, valid_0=True, valid_1=False, logical_order=1),
        ),
        kv_page_stride_bytes=256,
        page_payload_bytes=256,
        kv_alloc_bytes=1024,
    )
    assert pg.ok and pg.valid_entry_count == 3 and pg.physical_bytes_loaded == 512

    reuse_dec = evaluate_sparse_snapshot_reuse(t_first_us=140.0, t_reuse_us=45.0, t_direct_us=100.0, reuse_count=2)
    assert reuse_dec.enabled is True and reuse_dec.net_saved_us > 0.0

    reg = SparseSnapshotRegistry()
    key = SparseSnapshotKeyContract(
        request_or_prefix_id="req-1",
        seq_generation=1,
        page_table_digest="pt-abc",
        kv_content_generation=10,
        scale_generation=5,
        selection_order_digest="ord-1",
        effective_len=256,
        layout="nz",
        dtype="fp16",
        device_id=0,
        slot_id=0,
    )
    reg.publish(key, {"payload": [1, 2, 3]}, visible=True)
    hit, payload, reason = reg.lookup(key)
    assert hit is True and payload == {"payload": [1, 2, 3]} and reason == "hit"

    merged_o, merged_lse = reduce_split_kv_partials([([1.0, 2.0], 0.5), ([3.0, 4.0], 0.5)], head_dim=2)
    assert math.isclose(merged_o[0], 2.0) and math.isclose(merged_lse, 0.5 + math.log(2.0))

    live_pool = {0: [1.0, 2.0], 1: [3.0, 4.0]}
    commit_rep = execute_stateful_shadow_commit(
        region,
        step_binding,
        live_state_pool=live_pool,
        shadow_updates={0: [10.0, 20.0], 1: [30.0, 40.0]},
        batch_slot_ids=(0, 1),
        lane_status=lane_rep,
    )
    assert commit_rep.committed is True and live_pool == {0: [10.0, 20.0], 1: [30.0, 40.0]}


def test_s06_tiling_meta_control_plane_veto_negative() -> None:
    """Negative veto tests: launch_budget excess, GLUE launch, omitted overhead, in-place overwrite invalidation, shadow abort."""
    region, step_binding = _make_s06_region_and_binding(region_id="attn_decode_r0", launch_budget=1)
    dispatches = (
        BlockKernelDispatch(
            name="paged_gather_attn_kernel",
            role=DispatchRole.CORE,
        ),
        BlockKernelDispatch(
            name="tiling_prep_glue",
            role=DispatchRole.GLUE,
        ),
    )
    observed = (
        ObservedKernelRecord(
            name="paged_gather_attn_kernel",
            kernel_type="AI_VECTOR_CORE",
            core_type="AIV",
            start_ns=1000,
            duration_us=100.0,
            region_id="attn_decode_r0",
        ),
        ObservedKernelRecord(
            name="tiling_prep_glue",
            kernel_type="AI_VECTOR_CORE",
            core_type="AIV",
            start_ns=105000,
            duration_us=20.0,
            region_id="attn_decode_r0",
        ),
    )
    # Physical launches (2) exceed launch_budget (1) + GLUE dispatch + total_layer_us excludes overhead!
    bad_rep = account_layer_tiling_overhead(
        region,
        "sequence_mixing",
        dispatches,
        observed,
        (
            OverheadDispatchAccounting(
                kind="metadata_produce",
                dispatch_name="tiling_prep_glue",
                role=DispatchRole.GLUE,
                physical_launches=1,
                measured_us=20.0,
            ),
        ),
        core_us=100.0,
        total_layer_us=100.0,
    )
    assert bad_rep.passed is False and bad_rep.launch_status is MatchStatus.EXCESS
    joined = " | ".join(bad_rep.failure_reasons)
    assert "budget=1" in joined and "glue" in joined.lower() and "excludes overhead" in joined

    # In-place overwrite at IDENTICAL page_table_digest MUST invalidate sparse snapshot!
    reg = SparseSnapshotRegistry()
    k1 = SparseSnapshotKeyContract(
        request_or_prefix_id="req-ow",
        seq_generation=1,
        page_table_digest="same-phys-pages",
        kv_content_generation=1,
        scale_generation=1,
        selection_order_digest="ord-0",
        effective_len=128,
        layout="nz",
        dtype="bf16",
        device_id=0,
        slot_id=0,
    )
    with pytest.raises(ValueError, match="visibility"):
        reg.publish(k1, "unvisible", visible=False)
    reg.publish(k1, "gen1-data", visible=True)
    k1_overwritten = SparseSnapshotKeyContract(
        request_or_prefix_id="req-ow",
        seq_generation=1,
        page_table_digest="same-phys-pages",
        kv_content_generation=2,  # In-place overwrite bumped content_generation!
        scale_generation=1,
        selection_order_digest="ord-0",
        effective_len=128,
        layout="nz",
        dtype="bf16",
        device_id=0,
        slot_id=0,
    )
    hit, payload, reason = reg.lookup(k1_overwritten)
    assert hit is False and payload is None and reason == "invalidated_inplace_overwrite"
    # Even retrying old key after invalidation MUST NOT resurrect stale data!
    assert reg.lookup(k1)[0] is False

    # Amortized cost gate vetoes reuse_count=0 and T_reuse >= T_direct.
    assert evaluate_sparse_snapshot_reuse(t_first_us=110.0, t_reuse_us=50.0, t_direct_us=100.0, reuse_count=0).enabled is False
    assert evaluate_sparse_snapshot_reuse(t_first_us=110.0, t_reuse_us=105.0, t_direct_us=100.0, reuse_count=50).enabled is False

    # Wrong allocation generation on outside-graph status check MUST fail!
    bad_gen = reduce_lane_status_or(
        (PerLaneStatusSlotRecord(lane_id=0, err_mask=0, first_error_pos=0xFFFFFFFF, completed_epoch=1, valid_flag=True),),
        expected_epoch=1,
        expected_ptr=0x1000,
        actual_ptr=0x1000,
        expected_addr_gen=7,
        actual_addr_gen=8,
    )
    assert bad_gen.passed is False and "ERR_EPOCH_MISMATCH" in bad_gen.decoded_flags
    assert "ERR_INVALID_PAGE_ID" in decode_tiling_status_flags((1 << 2) | (1 << 5))

    # Shadow write-set commit veto: dual-core error leaves ZERO partial commits in live_state_pool!
    err_lanes = reduce_lane_status_or(
        (
            PerLaneStatusSlotRecord(lane_id=0, err_mask=0, first_error_pos=0xFFFFFFFF, completed_epoch=2, valid_flag=True),
            PerLaneStatusSlotRecord(lane_id=1, err_mask=1 << 2, first_error_pos=1, completed_epoch=2, valid_flag=True),
        ),
        expected_epoch=2,
        expected_ptr=0x2000,
        actual_ptr=0x2000,
        expected_addr_gen=1,
        actual_addr_gen=1,
    )
    live_pool = {0: [1.0, 2.0], 1: [3.0, 4.0]}
    aborted = execute_stateful_shadow_commit(
        region,
        step_binding,
        live_state_pool=live_pool,
        shadow_updates={0: [99.0, 99.0], 1: [88.0, 88.0]},
        batch_slot_ids=(0, 1),
        lane_status=err_lanes,
    )
    assert aborted.committed is False and aborted.committed_slots == ()
    assert live_pool == {0: [1.0, 2.0], 1: [3.0, 4.0]}


# ---------------------------------------------------------------------------
# 3. DeepSeek Real-Hardware A5 Micro-Primitives
# ---------------------------------------------------------------------------
@pytest.mark.skipif(_HOST_CXX is None, reason="requires host C++20 compiler")
def test_s06_a5_cube_coroutine_cpp20_positive(tmp_path: Path) -> None:
    """Verify BF16 single/multi-K/tail + unit-basis fractal ZN/NZ + MX8 + MX4 distinct per-row/per-group scales."""
    code = r"""
#include "a5_cube_coroutine.hpp"
#include <cmath>
#include <vector>

using namespace mindie_kernel::a5;

int main() {
    static_assert(kCubeUsesExplicitFsm, "explicit zero-heap FSM required for bare-metal device lowering");

    CubeTileContract bf16_ok{};
    bf16_ok.dtype = CubeDType::BF16;
    bf16_ok.m_tile = 64U;
    bf16_ok.n_tile = 64U;
    bf16_ok.k_tile = 64U;
    if (!bf16_ok.fits_profile(ActiveArch::kProfile)) { return 1; }

    // 1. Unit basis vector verification proving FRACTAL_ZN x FRACTAL_NZ load order (zero silent transpose!).
    constexpr uint32_t kM = 16U, kN = 16U, kK = 16U;
    std::vector<uint16_t> a_row(kM * kK, 0U), b_nk(kN * kK, 0U);
    a_row[3U * kK + 11U] = f32_to_bf16_rne(1.0F);
    b_nk[7U * kK + 11U] = f32_to_bf16_rne(2.5F);
    std::vector<uint16_t> a_zn(kM * kK, 0U), b_nz(kK * kN, 0U);
    pack_bf16_to_fractal_zn(a_row.data(), kK, kM, kK, kM, kK, a_zn.data());
    pack_bf16_rhs_to_fractal_nz(b_nk.data(), kK, kN, kK, kN, kK, b_nz.data());
    std::vector<float> c_l0c(kM * kN, -9.0F);
    cube_mma_fractal_bf16_tile(a_zn.data(), b_nz.data(), c_l0c.data(), kM, kN, kK, true);
    for (uint32_t m = 0U; m < kM; ++m) {
        for (uint32_t n = 0U; n < kN; ++n) {
            const float expected = (m == 3U && n == 7U) ? 2.5F : 0.0F;
            if (std::fabs(c_l0c[m * kN + n] - expected) > 1e-5F) { return 2; }
        }
    }

    // 2. Multi-K BF16 + M/N/K tail parity via CubePipelineFsm (M=19, N=21, K=37 with bm=16, bn=16, bk=16 -> 3 K steps).
    constexpr uint32_t tM = 19U, tN = 21U, tK = 37U;
    std::vector<uint16_t> A(tM * tK), B(tN * tK);
    for (uint32_t m = 0U; m < tM; ++m)
        for (uint32_t k = 0U; k < tK; ++k)
            A[m * tK + k] = f32_to_bf16_rne(0.25F * static_cast<float>((m + 1U) % 5U) - 0.125F * static_cast<float>(k % 7U));
    for (uint32_t n = 0U; n < tN; ++n)
        for (uint32_t k = 0U; k < tK; ++k)
            B[n * tK + k] = f32_to_bf16_rne(0.5F * static_cast<float>((n + 2U) % 4U) + 0.0625F * static_cast<float>(k % 5U));

    std::vector<float> out(tM * tN, -123.0F);
    std::vector<uint16_t> l1a0(16U * 16U), l1a1(16U * 16U), l1b0(16U * 16U), l1b1(16U * 16U);
    std::vector<float> l0c(16U * 16U);
    for (uint32_t m0 = 0U; m0 < tM; m0 += 16U) {
        for (uint32_t n0 = 0U; n0 < tN; n0 += 16U) {
            auto fsm = run_cube_bf16_tile_fsm(
                A.data(), B.data(), out.data(),
                l1a0.data(), l1a1.data(), l1b0.data(), l1b1.data(), l0c.data(),
                m0, n0, tM, tN, tK, 16U, 16U, 16U
            );
            if (!fsm.finished() || fsm.mte2_ops != 3U || fsm.cube_ops != 3U || fsm.fixpipe_ops != 1U) { return 3; }
        }
    }
    for (uint32_t m = 0U; m < tM; ++m) {
        for (uint32_t n = 0U; n < tN; ++n) {
            float ref = 0.0F;
            for (uint32_t k = 0U; k < tK; ++k) {
                ref += bf16_to_f32(A[m * tK + k]) * bf16_to_f32(B[n * tK + k]);
            }
            if (std::fabs(out[m * tN + n] - ref) > 1e-4F) { return 4; }
        }
    }

    // 3. MX8 & MX4 with per-row per-group distinct UE8M0 scales and odd tail K=35 (2 groups: 32 + 3).
    constexpr uint32_t xM = 3U, xN = 4U, xK = 35U, xG = 2U;
    std::vector<uint8_t> a8(xM * xK, 0x38U);  // 0x38 = +1.0 in FP8 E4M3FN
    std::vector<uint8_t> b8(xN * xK, 0x3CU);  // 0x3C = +1.5 in FP8 E4M3FN
    std::vector<uint8_t> sa(xM * xG), sb(xN * xG);
    for (uint32_t m = 0U; m < xM; ++m)
        for (uint32_t g = 0U; g < xG; ++g)
            sa[m * xG + g] = static_cast<uint8_t>(126U + m + g);  // distinct power-of-two per row & group!
    for (uint32_t n = 0U; n < xN; ++n)
        for (uint32_t g = 0U; g < xG; ++g)
            sb[n * xG + g] = static_cast<uint8_t>(125U + n + 2U * g);
    std::vector<float> out8(xM * xN, 0.0F);
    if (!cube_mma_mx8_tile(a8.data(), sa.data(), b8.data(), sb.data(), out8.data(), xM, xN, xK, 32U)) { return 5; }
    for (uint32_t m = 0U; m < xM; ++m) {
        for (uint32_t n = 0U; n < xN; ++n) {
            const float ref =
                (32.0F * 1.5F) * (ue8m0_to_f32(sa[m * xG + 0U]) * ue8m0_to_f32(sb[n * xG + 0U])) +
                (3.0F * 1.5F) * (ue8m0_to_f32(sa[m * xG + 1U]) * ue8m0_to_f32(sb[n * xG + 1U]));
            if (std::fabs(out8[m * xN + n] - ref) > 1e-4F) { return 6; }
        }
    }

    // MX4 packed low-nibble-first (even=2 -> 1.0, odd=4 -> 2.0; high nibble of byte 17 ignored for odd K=35!).
    const uint32_t packed_k = (xK + 1U) / 2U;
    std::vector<uint8_t> a4(xM * packed_k, pack_mxfp4_pair(2U, 4U));
    std::vector<uint8_t> b4(xN * packed_k, pack_mxfp4_pair(3U, 1U));  // even=1.5, odd=0.5
    // Poison unused high nibble of last byte for odd K=35 with max code 7 (6.0) -> MUST be ignored!
    for (uint32_t m = 0U; m < xM; ++m) { a4[m * packed_k + (packed_k - 1U)] = pack_mxfp4_pair(2U, 7U); }
    for (uint32_t n = 0U; n < xN; ++n) { b4[n * packed_k + (packed_k - 1U)] = pack_mxfp4_pair(3U, 7U); }
    std::vector<float> out4(xM * xN, 0.0F);
    if (!cube_mma_mx4_tile(a4.data(), sa.data(), b4.data(), sb.data(), out4.data(), xM, xN, xK, 32U)) { return 7; }
    for (uint32_t m = 0U; m < xM; ++m) {
        for (uint32_t n = 0U; n < xN; ++n) {
            // Group 0 (32 elems = 16 pairs): each pair = 1.0*1.5 + 2.0*0.5 = 2.5 -> 40.0
            // Group 1 (3 elems: even, odd, even): 1.5 + 1.0 + 1.5 = 4.0
            const float ref =
                40.0F * (ue8m0_to_f32(sa[m * xG + 0U]) * ue8m0_to_f32(sb[n * xG + 0U])) +
                4.0F * (ue8m0_to_f32(sa[m * xG + 1U]) * ue8m0_to_f32(sb[n * xG + 1U]));
            if (std::fabs(out4[m * xN + n] - ref) > 1e-4F) { return 8; }
        }
    }
    return 0;
}
"""
    rc, _out, err = _compile_and_run_cpp20(tmp_path, "s06_cube_pos", code, include_dirs=(native_source_dir(),))
    assert rc == 0, f"rc={rc} stderr={err}"


@pytest.mark.skipif(_HOST_CXX is None, reason="requires host C++20 compiler")
def test_s06_a5_cube_coroutine_cpp20_veto_negative(tmp_path: Path) -> None:
    """Negative vetoes: L0 128 KiB > 64 KiB rejection, MX4 scale >= 249 overflow, DroppablePipeGuard compile reject, MTE2 drop safety."""
    code = r"""
#include "a5_cube_coroutine.hpp"
#include <cmath>
#include <vector>

using namespace mindie_kernel::a5;

int main() {
    // 1. Over-budget L0A/L0B contract (128x256 BF16 x 2 stages = 128 KiB > 64 KiB A5 L0A limit) MUST fail!
    CubeTileContract over_l0{};
    over_l0.dtype = CubeDType::BF16;
    over_l0.m_tile = 128U;
    over_l0.n_tile = 128U;
    over_l0.k_tile = 256U;
    over_l0.l0_stages = 2U;
    if (over_l0.fits_profile(ActiveArch::kProfile)) { return 1; }

    // 2. MX4 UE8M0 scale >= 249 MUST fail mx_e2m1_bias_scale_byte overflow guard!
    uint8_t a4[16]{};
    uint8_t b4[16]{};
    uint8_t bad_sa[1] = {249U};
    uint8_t ok_sb[1] = {127U};
    float out4[1] = {0.0F};
    if (cube_mma_mx4_tile(a4, bad_sa, b4, ok_sb, out4, 1U, 1U, 32U, 32U)) { return 2; }

    // 3. Under MINDIE_DROP_PIPE_MTE2=1, CubePipelineFsm pre-zeros L1 so Cube/Fixpipe produce finite zeros (no UB)!
    std::vector<uint16_t> a(16U * 16U, f32_to_bf16_rne(1.0F));
    std::vector<uint16_t> b(16U * 16U, f32_to_bf16_rne(1.0F));
    std::vector<uint16_t> l1a0(16U * 16U, 0x7FC0U), l1a1(16U * 16U, 0x7FC0U);  // NaN-poisoned L1!
    std::vector<uint16_t> l1b0(16U * 16U, 0x7FC0U), l1b1(16U * 16U, 0x7FC0U);
    std::vector<float> l0c(16U * 16U, NAN), out(16U * 16U, NAN);
    auto fsm = run_cube_bf16_tile_fsm(
        a.data(), b.data(), out.data(),
        l1a0.data(), l1a1.data(), l1b0.data(), l1b1.data(), l0c.data(),
        0U, 0U, 16U, 16U, 16U, 16U, 16U, 16U
    );
    if (fsm.mte2_ops != 0U || fsm.cube_ops != 1U || fsm.fixpipe_ops != 1U) { return 3; }
    for (float v : out) {
        if (!std::isfinite(v) || v != 0.0F) { return 4; }
    }
    return 0;
}
"""
    rc, _out, err = _compile_and_run_cpp20(
        tmp_path,
        "s06_cube_neg",
        code,
        include_dirs=(native_source_dir(),),
        extra_flags=("-DMINDIE_DROP_PIPE_MTE2=1",),
    )
    assert rc == 0, f"rc={rc} stderr={err}"

    # 4. DroppablePipeGuard MUST pass for declared drops (Guard::ok) AND fail at compile time for undeclared drops!
    pipe_guard_src = tmp_path / "pipe_guard.cpp"
    pipe_guard_src.write_text(
        '#include "a5_tile_primitives.hpp"\n'
        "static constexpr uint32_t kCubeOnlyMask = mindie_kernel::a5::kPipeMaskMte2 | mindie_kernel::a5::kPipeMaskCube;\n"
        "using Guard = mindie_kernel::a5::DroppablePipeGuard<kCubeOnlyMask>;\n"
        "int main() { return Guard::ok ? 0 : 1; }\n",
        encoding="utf-8",
    )
    assert _HOST_CXX is not None
    good_exe = tmp_path / "good_pipe_guard"
    comp_ok = run_owned(
        ProcessSpec(
            (
                _HOST_CXX,
                "-std=c++20",
                "-I",
                str(native_source_dir()),
                "-DMINDIE_DROP_PIPE_CUBE=1",
                str(pipe_guard_src),
                "-o",
                str(good_exe),
            ),
            Deadline.from_timeout(15),
            cwd=tmp_path,
        )
    )
    assert comp_ok.exit_code == 0, comp_ok.stderr.decode()
    assert run_owned(ProcessSpec((str(good_exe),), Deadline.from_timeout(10), cwd=tmp_path)).exit_code == 0

    comp = run_owned(
        ProcessSpec(
            (
                _HOST_CXX,
                "-std=c++20",
                "-I",
                str(native_source_dir()),
                "-DMINDIE_DROP_PIPE_VEC=1",
                str(pipe_guard_src),
                "-o",
                str(tmp_path / "bad_pipe_guard"),
            ),
            Deadline.from_timeout(15),
            cwd=tmp_path,
        )
    )
    assert comp.exit_code != 0
    assert b"declared droppable pipe set" in comp.stderr


@pytest.mark.skipif(_HOST_CXX is None, reason="requires host C++20 compiler")
def test_s06_a5_resident_scheduler_cpp20_positive(tmp_path: Path) -> None:
    """Verify real owner comparing NO_KEEP vs KEEP_A vs KEEP_B proves genuine refill-byte reductions."""
    code = r"""
#include "a5_resident_scheduler.hpp"

using namespace mindie_kernel::a5;

int main() {
    // 1. Small M (2) x Large N (8) x K (2): KEEP_A must sharply cut A refill bytes vs NO_KEEP!
    const uint64_t a_bytes = 64ULL * 1024ULL;
    const uint64_t b_bytes = 64ULL * 1024ULL;
    const auto no_keep = run_owner_residency_comparison<8U>(ResidencyPolicy::NO_KEEP, 2U, 8U, 2U, a_bytes, b_bytes);
    const auto keep_a = run_owner_residency_comparison<8U>(ResidencyPolicy::KEEP_A, 2U, 8U, 2U, a_bytes, b_bytes);
    if (no_keep.hits_a != 0U || keep_a.hits_a == 0U) { return 1; }
    if (keep_a.refill_bytes_a >= no_keep.refill_bytes_a) { return 2; }
    if (keep_a.total_refill_bytes() >= no_keep.total_refill_bytes()) { return 3; }

    // 2. Large M (8) x Small N (2) x K (2): KEEP_B must sharply cut B refill bytes vs NO_KEEP!
    const auto no_keep2 = run_owner_residency_comparison<8U>(ResidencyPolicy::NO_KEEP, 8U, 2U, 2U, a_bytes, b_bytes);
    const auto keep_b = run_owner_residency_comparison<8U>(ResidencyPolicy::KEEP_B, 8U, 2U, 2U, a_bytes, b_bytes);
    if (keep_b.hits_b == 0U || keep_b.refill_bytes_b >= no_keep2.refill_bytes_b) { return 4; }
    if (keep_b.total_refill_bytes() >= no_keep2.total_refill_bytes()) { return 5; }
    return 0;
}
"""
    rc, _out, err = _compile_and_run_cpp20(tmp_path, "s06_res_pos", code, include_dirs=(native_source_dir(),))
    assert rc == 0, f"rc={rc} stderr={err}"


@pytest.mark.skipif(_HOST_CXX is None, reason="requires host C++20 compiler")
def test_s06_a5_resident_scheduler_cpp20_veto_negative(tmp_path: Path) -> None:
    """Negative vetoes: content/scale mutation invalidates L1 residency; in-use slot eviction blocked; over-budget rejected."""
    code = r"""
#include "a5_resident_scheduler.hpp"

using namespace mindie_kernel::a5;

int main() {
    ResidentPanelScheduler<2U> sched(ResidencyPolicy::KEEP_A, 128ULL * 1024ULL);
    ResidentPanelKey k_gen1{1ULL, 10ULL, 5ULL, 0U, 0U, 0U, 0U};
    uint32_t s0 = 0U;
    if (sched.acquire(PanelOperand::OPERAND_A, k_gen1, 64ULL * 1024ULL, &s0) != AcquireStatus::MISS_LOADED) { return 1; }
    // While consumer holds s0, mutating same location MUST fail closed (cannot evict in-use slot!).
    ResidentPanelKey k_gen2{1ULL, 11ULL, 5ULL, 0U, 0U, 0U, 0U};
    uint32_t s_mut = 0U;
    if (sched.acquire(PanelOperand::OPERAND_A, k_gen2, 64ULL * 1024ULL, &s_mut) != AcquireStatus::REJECTED_ALL_SLOTS_IN_USE) {
        return 2;
    }
    sched.release_consumer(s0);

    // After consumer releases, mutated content_generation MUST invalidate and refill (zero stale hit!).
    if (sched.acquire(PanelOperand::OPERAND_A, k_gen2, 64ULL * 1024ULL, &s_mut) != AcquireStatus::MISS_INVALIDATED_MUTATION) {
        return 3;
    }
    if (sched.stats.invalidations_on_mutation != 1U) { return 4; }
    sched.release_consumer(s_mut);

    // Mutating scale_generation MUST ALSO invalidate and refill!
    ResidentPanelKey k_scale2{1ULL, 11ULL, 6ULL, 0U, 0U, 0U, 0U};
    if (sched.acquire(PanelOperand::OPERAND_A, k_scale2, 64ULL * 1024ULL, &s_mut) != AcquireStatus::MISS_INVALIDATED_MUTATION) {
        return 5;
    }
    sched.release_consumer(s_mut);

    // Over-budget panel (> 128 KiB) MUST fail with REJECTED_OVER_BUDGET.
    if (sched.acquire(PanelOperand::OPERAND_A, k_scale2, 256ULL * 1024ULL, &s_mut) != AcquireStatus::REJECTED_OVER_BUDGET) {
        return 6;
    }
    return 0;
}
"""
    rc, _out, err = _compile_and_run_cpp20(tmp_path, "s06_res_neg", code, include_dirs=(native_source_dir(),))
    assert rc == 0, f"rc={rc} stderr={err}"


@pytest.mark.skipif(_HOST_CXX is None, reason="requires host C++20 compiler")
def test_s06_a5_epilogue_handoff_cpp20_positive(tmp_path: Path) -> None:
    """Verify full Fixpipe -> dual-AIV handoff lifecycle including zero-valid-row tail AIV release & byte accounting."""
    code = r"""
#include "a5_epilogue_handoff.hpp"

using namespace mindie_kernel::a5;

int main() {
    EpilogueHandoffRing<2U, 2U> ring{};
    // Tile 0: full 16x16 tile -> both AIV0 (rows 0..8) and AIV1 (rows 8..16) process payload.
    uint32_t s0 = 0U;
    uint64_t g0 = 0ULL;
    if (ring.aic_begin_produce(16U, 16U, &s0, &g0) != HandoffStatus::OK) { return 1; }
    if (ring.slots[s0].state != EpilogueSlotState::AIC_PRODUCING) { return 2; }
    if (ring.aic_publish_handoff(s0, g0) != HandoffStatus::OK) { return 3; }
    if (ring.slots[s0].state != EpilogueSlotState::HANDOFF_VISIBLE) { return 4; }

    uint32_t rows_done = 0U;
    auto consumer = [&](uint32_t, uint32_t r0, uint32_t r1, uint32_t) { rows_done += (r1 - r0); };
    if (ring.aiv_consume_and_release(s0, 0U, g0, 16U, consumer) != HandoffStatus::OK) { return 5; }
    if (ring.slot_reusable(s0)) { return 6; }  // AIV1 has not released yet!
    if (ring.aiv_consume_and_release(s0, 1U, g0, 16U, consumer) != HandoffStatus::OK) { return 7; }
    if (!ring.slot_reusable(s0) || rows_done != 16U) { return 8; }

    // Tile 1: small tail tile with valid_rows=5 (tile_m=16 -> AIV0 gets [0,5), AIV1 gets empty [5,5) zero-valid release!).
    uint32_t s1 = 0U;
    uint64_t g1 = 0ULL;
    if (ring.aic_begin_produce(5U, 12U, &s1, &g1) != HandoffStatus::OK) { return 9; }
    if (ring.aic_publish_handoff(s1, g1) != HandoffStatus::OK) { return 10; }
    uint32_t aiv1_touched = 0U;
    if (ring.aiv_consume_and_release(s1, 0U, g1, 16U, consumer) != HandoffStatus::OK) { return 11; }
    if (ring.aiv_consume_and_release(s1, 1U, g1, 16U, [&](uint32_t, uint32_t, uint32_t, uint32_t) { ++aiv1_touched; }) != HandoffStatus::OK) {
        return 12;
    }
    if (aiv1_touched != 0U || ring.slots[s1].zero_valid_tail_releases != 1U || !ring.slot_reusable(s1)) { return 13; }

    // Tile 2 reuses slot 0 cleanly proving zero deadlock after tail release!
    uint32_t s2 = 0U;
    uint64_t g2 = 0ULL;
    if (ring.aic_begin_produce(16U, 16U, &s2, &g2) != HandoffStatus::OK || s2 != 0U) { return 14; }
    if (ring.aic_publish_handoff(s2, g2) != HandoffStatus::OK) { return 15; }
    if (ring.aiv_consume_and_release(s2, 0U, g2, 16U, consumer) != HandoffStatus::OK) { return 16; }
    if (ring.aiv_consume_and_release(s2, 1U, g2, 16U, consumer) != HandoffStatus::OK) { return 17; }
    if (ring.completed_tiles != 3U || ring.has_unreleased_consumers() || ring.sync_flags.in_flight() != 0U) { return 18; }

    // Byte accounting separates net logical savings from measured HBM & measured latency.
    EpilogueByteAccounting acct{};
    acct.logical_eliminated_intermediate_bytes = 65536ULL;
    acct.added_scale_bytes = 2048ULL;
    acct.added_metadata_bytes = 1024ULL;
    acct.added_tail_padding_bytes = 512ULL;
    acct.has_measured_hbm = true;
    acct.measured_hbm_bytes_baseline = 200000ULL;
    acct.measured_hbm_bytes_fused = 140000ULL;
    acct.has_measured_latency = true;
    acct.measured_latency_us_baseline = 120.0F;
    acct.measured_latency_us_fused = 95.0F;
    if (acct.net_logical_saved_bytes() != 61952ULL || !acct.can_claim_hbm_reduction() || !acct.can_claim_latency_speedup()) {
        return 19;
    }
    return 0;
}
"""
    rc, _out, err = _compile_and_run_cpp20(tmp_path, "s06_epi_pos", code, include_dirs=(native_source_dir(),))
    assert rc == 0, f"rc={rc} stderr={err}"


@pytest.mark.skipif(_HOST_CXX is None, reason="requires host C++20 compiler")
def test_s06_a5_epilogue_handoff_cpp20_veto_negative(tmp_path: Path) -> None:
    """Negative vetoes: zero-valid-row tail missing AIV1 release -> ERR_MISSING_TAIL_RELEASE; unmeasured HBM/latency denied."""
    code = r"""
#include "a5_epilogue_handoff.hpp"

using namespace mindie_kernel::a5;

int main() {
    EpilogueHandoffRing<2U, 2U> ring{};
    // Tile 0 (slot 0): tail tile with valid_rows=4 -> AIV0 consumes, AIV1 FORGETS zero-valid-row tail release!
    uint32_t s0 = 0U, s1 = 0U, s2 = 0U;
    uint64_t g0 = 0ULL, g1 = 0ULL, g2 = 0ULL;
    auto noop = [](uint32_t, uint32_t, uint32_t, uint32_t) {};
    if (ring.aic_begin_produce(4U, 8U, &s0, &g0) != HandoffStatus::OK) { return 1; }
    if (ring.aic_publish_handoff(s0, g0) != HandoffStatus::OK) { return 2; }
    if (ring.aiv_consume_and_release(s0, 0U, g0, 16U, noop) != HandoffStatus::OK) { return 3; }
    // Duplicate ack from AIV0 MUST fail with ERR_DUPLICATE_ACK!
    if (ring.aiv_consume_and_release(s0, 0U, g0, 16U, noop) != HandoffStatus::ERR_DUPLICATE_ACK) { return 4; }

    // Tile 1 (slot 1) succeeds cleanly, wrapping ring back to slot 0...
    if (ring.aic_begin_produce(16U, 16U, &s1, &g1) != HandoffStatus::OK) { return 5; }
    if (ring.aic_publish_handoff(s1, g1) != HandoffStatus::OK) { return 6; }
    if (ring.aiv_consume_and_release(s1, 0U, g1, 16U, noop) != HandoffStatus::OK) { return 7; }
    if (ring.aiv_consume_and_release(s1, 1U, g1, 16U, noop) != HandoffStatus::OK) { return 8; }

    // Tile 2 attempts to reuse slot 0 -> MUST fail closed with ERR_MISSING_TAIL_RELEASE!
    if (ring.aic_begin_produce(16U, 16U, &s2, &g2) != HandoffStatus::ERR_MISSING_TAIL_RELEASE) { return 9; }
    if (ring.missing_release_faults != 1U || !ring.has_unreleased_consumers()) { return 10; }

    // Logical savings alone MUST NEVER claim measured HBM reduction or latency speedup!
    EpilogueByteAccounting unmeasured{};
    unmeasured.logical_eliminated_intermediate_bytes = 100000ULL;
    unmeasured.added_scale_bytes = 60000ULL;
    unmeasured.added_metadata_bytes = 50000ULL;  // Overhead > eliminated -> net clamped to 0!
    if (unmeasured.net_logical_saved_bytes() != 0ULL) { return 11; }
    if (unmeasured.can_claim_hbm_reduction() || unmeasured.can_claim_latency_speedup()) { return 12; }
    return 0;
}
"""
    rc, _out, err = _compile_and_run_cpp20(tmp_path, "s06_epi_neg", code, include_dirs=(native_source_dir(),))
    assert rc == 0, f"rc={rc} stderr={err}"


# ---------------------------------------------------------------------------
# 4. 4 General TileLang / RegBase Templates & Registration
# ---------------------------------------------------------------------------
def test_s06_general_templates_generation_scaffold_and_capabilities_positive(tmp_path: Path) -> None:
    """Verify all 4 general templates generate cleanly for Direct-ELF (all SKUs), standalone verify_ref, A3/A5 compile, & MTE3 ablation diff."""
    from mindie_agent.cli.main import main as cli_main

    assert len(SUPPORTED_MOTIFS) == 9
    assert len(GENERAL_TEMPLATE_MOTIFS) == 4
    assert set(TEMPLATE_NUMERICAL_CONTRACTS.keys()) == {m.value for m in GENERAL_TEMPLATE_MOTIFS}
    assert all(c.forbids_cosine_only_check for c in TEMPLATE_NUMERICAL_CONTRACTS.values())
    assert "float32" in DTYPE_TOLERANCES and "bfloat16" in DTYPE_TOLERANCES

    inc_dir = tmp_path / "sku_compile_inc"
    _write_host_asc_stub_headers(inc_dir)
    sku_macros = (
        ("Ascend950DT_9582", "-DMINDIE_TARGET_ARCH_A5=1"),
        ("Ascend910_9382", "-DMINDIE_TARGET_ARCH_A3_9382=1"),
        ("Ascend910_9362", "-DMINDIE_TARGET_ARCH_A3_9362=1"),
    )

    for motif in GENERAL_TEMPLATE_MOTIFS:
        # Direct-ELF supported on all 3 canonical SKUs with standalone stdlib-only verify_ref & host compile check!
        for sku, sku_macro in sku_macros:
            assert lookup_motif_capability(motif, KernelBackend.DIRECT_ELF, sku).supported is True
            out_dir = tmp_path / f"elf_{motif.value}_{sku}"
            res = generate_motif_project(motif, out_dir, sku=sku, backend=KernelBackend.DIRECT_ELF)
            assert res.kernel_source.is_file() and res.abi_path is not None and res.abi_path.is_file()
            abi = KERNEL_CODEC.loads(res.abi_path.read_bytes(), expect=ParameterABI)
            assert isinstance(abi, ParameterABI) and abi.size % 8 == 0
            # Verify bundled verify_ref.py is 100% standalone (runs with PYTHONPATH stripped!).
            ref_path = out_dir / "verify_ref.py"
            assert ref_path.is_file()
            ref_src = ref_path.read_text(encoding="utf-8")
            assert "mindie_agent" not in ref_src
            ast.parse(ref_src, filename=str(ref_path))
            proc = run_owned(
                ProcessSpec(
                    (sys.executable, str(ref_path)),
                    Deadline.from_timeout(15),
                    cwd=out_dir,
                    env_overrides=(("PYTHONPATH", ""),),
                )
            )
            assert proc.exit_code == 0, f"{motif.value} standalone verify_ref failed: {proc.stderr.decode()}"
            # Compile generated .asc for each SKU (A5, A3_9382, A3_9362) with strict C++20 -Werror!
            if _HOST_CXX is not None:
                obj_base = tmp_path / f"{motif.value}_{sku}_base.o"
                comp_base = run_owned(
                    ProcessSpec(
                        (
                            _HOST_CXX,
                            "-x",
                            "c++",
                            "-std=c++20",
                            "-O2",
                            "-Wall",
                            "-Wextra",
                            "-Werror",
                            "-DMINDIE_HOST_CPP20_SIM",
                            sku_macro,
                            "-I",
                            str(inc_dir),
                            "-c",
                            str(res.kernel_source),
                            "-o",
                            str(obj_base),
                        ),
                        Deadline.from_timeout(20),
                        cwd=tmp_path,
                    )
                )
                assert comp_base.exit_code == 0, f"{motif.value} ({sku}) compile failed: {comp_base.stderr.decode()}"
                if sku == "Ascend950DT_9582":
                    obj_abl = tmp_path / f"{motif.value}_{sku}_drop_mte3.o"
                    comp_abl = run_owned(
                        ProcessSpec(
                            (
                                _HOST_CXX,
                                "-x",
                                "c++",
                                "-std=c++20",
                                "-O2",
                                "-Wall",
                                "-Wextra",
                                "-Werror",
                                "-DMINDIE_HOST_CPP20_SIM",
                                sku_macro,
                                "-DMINDIE_DROP_PIPE_MTE3=1",
                                "-I",
                                str(inc_dir),
                                "-c",
                                str(res.kernel_source),
                                "-o",
                                str(obj_abl),
                            ),
                            Deadline.from_timeout(20),
                            cwd=tmp_path,
                        )
                    )
                    assert comp_abl.exit_code == 0, comp_abl.stderr.decode()
                    diff = inspect_and_diff_elf_binaries(obj_base, obj_abl)
                    assert diff.binaries_distinct is True, f"{motif.value} MINDIE_DROP_PIPE_MTE3=1 had no binary effect"

        # CLI `mindie-agent kernel init --motif <m>` succeeds for every general template
        cli_out = tmp_path / f"cli_{motif.value}"
        assert (
            cli_main(["kernel", "init", "--motif", motif.value, "--sku", "A5", "--out", str(cli_out), "--json"])
            == ExitCode.OK
        )

    # Scaffold recommends general templates and references target_kit/hw_probe.py + all 4 new native headers.
    assert "fused_transform" in recommended_general_templates(RegionKind.DENSE, "Ascend950DT_9582")
    assert "moe_route_permute" in recommended_general_templates(RegionKind.MOE, "Ascend950DT_9582")
    assert "streaming_topk" in recommended_general_templates(RegionKind.MLA, "Ascend950DT_9582")
    ds_cfg = _REPO_ROOT / "mindie_agent" / "sim" / "_data" / "model_configs" / "deepseek-v3.json"
    sc_out = tmp_path / "ws_s06"
    sc_res = scaffold(ds_cfg, silicon_peaks("Ascend950DT_9582"), sc_out, phase="decode")
    briefs_text = "\n".join(Path(b).read_text(encoding="utf-8") for b in sc_res.briefs)
    assert "moe_route_permute" in briefs_text
    assert "hw_probe.py" in briefs_text


def test_s06_general_templates_unsupported_backend_and_sku_negative(tmp_path: Path) -> None:
    """Negative capability matrix & compile-time pipe-drop veto checks across all 4 templates & AIV-only motifs."""
    # Every (motif, backend, sku) marked unsupported MUST fail fast in generate_motif_project (zero no-op TileLang stubs!).
    unsupported_checked = 0
    for motif in GENERAL_TEMPLATE_MOTIFS:
        for backend in (
            KernelBackend.TILELANG,
            KernelBackend.TRITON,
            KernelBackend.ACLNN,
            KernelBackend.SHARED_LIB,
        ):
            for sku in ("Ascend950DT_9582", "Ascend910_9382", "Ascend910_9362"):
                assert lookup_motif_capability(motif, backend, sku).supported is False
                unsupported_checked += 1
                assert MOTIF_BACKEND_SKU_CAPABILITIES[(motif.value, backend.value, sku)].supported is False
                with pytest.raises(ValueError, match="unsupported"):
                    generate_motif_project(motif, tmp_path / f"bad_{motif.value}_{backend.value}_{sku}", sku=sku, backend=backend)
    assert unsupported_checked == 48  # 4 motifs * 4 non-direct_elf backends * 3 SKUs = 48 unsupported combos!

    # Compile-time pipe-drop veto:
    # - paged_gather_attn / stateful_recurrence / a5_regbase_vector reject CUBE & FIXPIPE
    # - 4 general templates honestly declare MTE3 only, rejecting MTE2, VEC, CUBE, & FIXPIPE!
    if _HOST_CXX is not None:
        inc_dir = tmp_path / "stub_inc"
        _write_host_asc_stub_headers(inc_dir)
        for motif in (MotifKind.PAGED_GATHER_ATTN, MotifKind.STATEFUL_RECURRENCE, MotifKind.A5_REGBASE_VECTOR):
            proj = generate_motif_project(motif, tmp_path / f"pipe_rej_{motif.value}", sku="A5")
            for macro in ("-DMINDIE_DROP_PIPE_CUBE=1", "-DMINDIE_DROP_PIPE_FIXPIPE=1"):
                comp = run_owned(
                    ProcessSpec(
                        (
                            _HOST_CXX, "-x", "c++", "-std=c++20", "-Wall", "-Wextra", "-Werror",
                            "-I", str(inc_dir), macro, "-c", str(proj.kernel_source),
                            "-o", str(tmp_path / f"{motif.value}_{macro[2:].replace('=', '_')}.o"),
                        ),
                        Deadline.from_timeout(20),
                        cwd=tmp_path,
                    )
                )
                assert comp.exit_code != 0, f"{motif.value} should reject {macro}"
                assert b"AIV-only" in comp.stderr
        for motif in GENERAL_TEMPLATE_MOTIFS:
            proj = generate_motif_project(motif, tmp_path / f"pipe_rej_{motif.value}", sku="A5")
            for macro in (
                "-DMINDIE_DROP_PIPE_MTE2=1",
                "-DMINDIE_DROP_PIPE_VEC=1",
                "-DMINDIE_DROP_PIPE_CUBE=1",
                "-DMINDIE_DROP_PIPE_FIXPIPE=1",
            ):
                comp = run_owned(
                    ProcessSpec(
                        (
                            _HOST_CXX, "-x", "c++", "-std=c++20", "-Wall", "-Wextra", "-Werror",
                            "-I", str(inc_dir), macro, "-c", str(proj.kernel_source),
                            "-o", str(tmp_path / f"{motif.value}_{macro[2:].replace('=', '_')}.o"),
                        ),
                        Deadline.from_timeout(20),
                        cwd=tmp_path,
                    )
                )
                assert comp.exit_code != 0, f"{motif.value} should reject {macro}"
                assert b"sole hardware droppable pipe" in comp.stderr


@pytest.mark.skipif(_HOST_CXX is None, reason="requires host C++20 compiler")
def test_s06_general_templates_cpp20_host_parity_positive(tmp_path: Path) -> None:
    """Compile and execute all 4 generated Direct-ELF .asc general templates in C++20 and verify exact FP32 reference parity."""
    inc_dir = tmp_path / "asc_inc"
    _write_host_asc_stub_headers(inc_dir)

    projs = {
        m: generate_motif_project(m, tmp_path / f"gen_{m.value}", sku="A5")
        for m in GENERAL_TEMPLATE_MOTIFS
    }

    # 1. fused_transform host parity (interleaved RoPE + group_size=32 + non-multiple tail D=40 + all-zero row)
    ft_x = [[0.0] * 40, [0.15 * ((d % 7) - 3) + 0.05 for d in range(40)]]
    ft_gamma = [0.8 + 0.01 * d for d in range(40)]
    ft_pos = [0, 7]
    ft_ref = reference_fused_transform(ft_x, ft_gamma, ft_pos, eps=1e-6, rope_pairing="interleaved", group_size=32)

    ft_driver = (
        f'#include "{projs[MotifKind.FUSED_TRANSFORM].kernel_source}"\n'
        "#include <cmath>\n"
        "#include <cstdio>\n"
        "#include <vector>\n"
        "int main() {\n"
        f"    std::vector<float> x = {{{', '.join(f'{v:.8f}F' for r in ft_x for v in r)}}};\n"
        f"    std::vector<float> g = {{{', '.join(f'{v:.8f}F' for v in ft_gamma)}}};\n"
        "    int32_t pos[2] = {0, 7};\n"
        "    std::vector<int8_t> qout(80, 99);\n"
        "    std::vector<float> scales(4, -1.0F);\n"
        "    std::vector<float> nr(80, NAN);\n"
        "    std::vector<uint32_t> st(16, 0U);\n"
        "    g_host_blk_num = 2U;\n"
        "    for (uint32_t b = 0U; b < 2U; ++b) {\n"
        "        g_host_blk_idx = b;\n"
        "        fused_transform_kernel(x.data(), g.data(), pos, qout.data(), scales.data(), nr.data(), st.data(), 2U, 40U, 32U, 0U, 1e-6F, 2U);\n"
        "    }\n"
        "    if ((st[0] | st[8]) != 0U) { return 1; }\n"
        "    std::printf(\"{\\\"q\\\":[ \");\n"
        "    for (size_t i = 0; i < qout.size(); ++i) std::printf(\"%s%d\", i ? \",\" : \"\", static_cast<int>(qout[i]));\n"
        "    std::printf(\"],\\\"s\\\":[ \");\n"
        "    for (size_t i = 0; i < scales.size(); ++i) std::printf(\"%s%.9g\", i ? \",\" : \"\", static_cast<double>(scales[i]));\n"
        "    std::printf(\"]}\\n\");\n"
        "    return 0;\n"
        "}\n"
    )
    rc, out, err = _compile_and_run_cpp20(tmp_path, "ft_parity", ft_driver, include_dirs=(inc_dir,), extra_flags=("-DMINDIE_HOST_CPP20_SIM",))
    assert rc == 0, f"ft rc={rc} err={err}"
    ft_got = json.loads(out)
    ref_q = [v for row in ft_ref["quant_i8"] for v in row]  # type: ignore[union-attr]
    ref_s = [v for row in ft_ref["scales"] for v in row]  # type: ignore[union-attr]
    assert max(abs(a - b) for a, b in zip(ft_got["q"], ref_q, strict=True)) <= 1
    assert max(abs(a - b) for a, b in zip(ft_got["s"], ref_s, strict=True)) < 1e-4

    # 1b. Exact round-half-to-even verification at .5 ties with power-of-2 RMS (mean_sq=1024 -> rms=32 exact in FP32!):
    # 0.5->0, 1.5->2, 2.5->2, 3.5->4, -0.5->0, -1.5->-2, -2.5->-2!
    tie_vals = [127.0, 0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, 15.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    tie_driver = (
        f'#include "{projs[MotifKind.FUSED_TRANSFORM].kernel_source}"\n'
        "#include <cstdio>\n"
        "#include <vector>\n"
        "int main() {\n"
        f"    std::vector<float> x = {{{', '.join(f'{v:.1f}F' for v in tie_vals)}}};\n"
        "    std::vector<float> g(16, 32.0F);\n"
        "    int32_t pos[1] = {0};\n"
        "    std::vector<int8_t> qout(16, 99);\n"
        "    std::vector<float> sc(1, -1.0F);\n"
        "    std::vector<uint32_t> st(8, 0U);\n"
        "    g_host_blk_num = 1U; g_host_blk_idx = 0U;\n"
        "    fused_transform_kernel(x.data(), g.data(), pos, qout.data(), sc.data(), nullptr, st.data(), 1U, 16U, 16U, 0U, 0.0F, 1U);\n"
        "    if (st[0] != 0U) { return 1; }\n"
        "    for (size_t i = 0; i < 8; ++i) std::printf(\"%s%d\", i ? \",\" : \"\", static_cast<int>(qout[i]));\n"
        "    std::printf(\"\\n\");\n"
        "    return 0;\n"
        "}\n"
    )
    rc, out, err = _compile_and_run_cpp20(tmp_path, "ft_tie_even", tie_driver, include_dirs=(inc_dir,), extra_flags=("-DMINDIE_HOST_CPP20_SIM",))
    assert rc == 0, f"ft_tie rc={rc} err={err}"
    assert [int(tok) for tok in out.strip().split(",")] == [127, 0, 2, 2, 4, 0, -2, -2]

    # 2. multi_stream_residual host parity (asymmetric mHC H matrix + mix_h alias rejection!)
    streams = [[1.0, 2.0, 3.0, 4.0], [-1.0, 0.5, -0.25, 2.0], [0.25, -0.5, 1.5, -1.0]]
    deltas = [[0.1, 0.2, 0.3, 0.4], [0.5, -0.5, 0.25, -0.25], [-0.2, 0.4, -0.6, 0.8]]
    mix_h = [[0.7, 0.2, 0.1], [0.05, 0.85, 0.1], [0.3, 0.1, 0.6]]  # Asymmetric!
    mix_b = [[1.0, 0.0, 0.2], [0.0, 1.0, 0.0], [0.1, 0.0, 0.9]]
    msr_ref = reference_multi_stream_residual(streams, deltas, mode="mhc_mixing", mix_matrix_h=mix_h, mix_matrix_b=mix_b)
    msr_driver = (
        f'#include "{projs[MotifKind.MULTI_STREAM_RESIDUAL].kernel_source}"\n'
        "#include <cmath>\n"
        "#include <cstdio>\n"
        "#include <vector>\n"
        "int main() {\n"
        f"    std::vector<float> s = {{{', '.join(f'{v:.6f}F' for r in streams for v in r)}}};\n"
        f"    std::vector<float> d = {{{', '.join(f'{v:.6f}F' for r in deltas for v in r)}}};\n"
        f"    std::vector<float> h = {{{', '.join(f'{v:.6f}F' for r in mix_h for v in r)}}};\n"
        f"    std::vector<float> b = {{{', '.join(f'{v:.6f}F' for r in mix_b for v in r)}}};\n"
        "    std::vector<float> out(12, NAN);\n"
        "    std::vector<uint32_t> st(16, 0U);\n"
        "    g_host_blk_num = 2U;\n"
        "    for (uint32_t blk = 0U; blk < 2U; ++blk) {\n"
        "        g_host_blk_idx = blk;\n"
        "        multi_stream_residual_kernel(s.data(), d.data(), h.data(), b.data(), out.data(), st.data(), 3U, 4U, 1U, 2U);\n"
        "    }\n"
        "    if ((st[0] | st[8]) != 0U) { return 1; }\n"
        "    // Alias check: out_gm overlapping mix_h_gm MUST report kErrAliasViolation!\n"
        "    std::fill(st.begin(), st.end(), 0U);\n"
        "    g_host_blk_num = 1U; g_host_blk_idx = 0U;\n"
        "    multi_stream_residual_kernel(s.data(), d.data(), h.data(), b.data(), h.data(), st.data(), 3U, 4U, 1U, 1U);\n"
        "    if ((st[0] & kErrAliasViolation) == 0U) { return 2; }\n"
        "    for (size_t i = 0; i < out.size(); ++i) std::printf(\"%s%.9g\", i ? \",\" : \"\", static_cast<double>(out[i]));\n"
        "    std::printf(\"\\n\");\n"
        "    return 0;\n"
        "}\n"
    )
    rc, out, err = _compile_and_run_cpp20(tmp_path, "msr_parity", msr_driver, include_dirs=(inc_dir,), extra_flags=("-DMINDIE_HOST_CPP20_SIM",))
    assert rc == 0, f"msr rc={rc} err={err}"
    got_msr = [float(tok) for tok in out.strip().split(",")]
    flat_ref_msr = [v for r in msr_ref for v in r]
    assert max(abs(a - b) for a, b in zip(got_msr, flat_ref_msr, strict=True)) < 1e-5

    # 3. moe_route_permute host parity (tie-break, capacity=2 drop/pad, permuted_token_ids, inverse_map, unpermute, & overflow error!)
    logits = [[1.0, 1.0, 0.5, -2.0], [2.0, 0.1, 1.5, -3.0], [1.8, 1.7, 0.2, -1.0]]
    tokens = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    moe_ref = reference_moe_route_permute(logits, tokens, top_k=2, capacity_per_expert=2, renorm_after_topk=True)
    moe_driver = (
        f'#include "{projs[MotifKind.MOE_ROUTE_PERMUTE].kernel_source}"\n'
        "#include <cstdio>\n"
        "#include <vector>\n"
        "int main() {\n"
        f"    std::vector<float> lg = {{{', '.join(f'{v:.6f}F' for r in logits for v in r)}}};\n"
        f"    std::vector<float> tk = {{{', '.join(f'{v:.6f}F' for r in tokens for v in r)}}};\n"
        "    std::vector<int32_t> eids(6, -99);\n"
        "    std::vector<float> ew(6, 0.0F);\n"
        "    std::vector<uint32_t> counts(4, 99U);\n"
        "    std::vector<int32_t> perm_ids(8, 99);\n"
        "    std::vector<int32_t> inv_map(12, 99);\n"
        "    std::vector<float> unperm(6, -1.0F);\n"
        "    std::vector<uint32_t> st(8, 0U);\n"
        "    g_host_blk_num = 1U; g_host_blk_idx = 0U;\n"
        "    moe_route_permute_kernel(\n"
        "        lg.data(), tk.data(), eids.data(), ew.data(), counts.data(), perm_ids.data(), inv_map.data(), unperm.data(), st.data(),\n"
        "        3U, 4U, 0U, 4U, 2U, 2U, 2U, 1U, 0U, 1U\n"
        "    );\n"
        "    if (st[0] != 0U) { return 1; }\n"
        "    // Negative check: error_on_overflow=1 MUST report kErrCapacityOverflow!\n"
        "    std::vector<uint32_t> st_ov(8, 0U);\n"
        "    moe_route_permute_kernel(\n"
        "        lg.data(), tk.data(), eids.data(), ew.data(), counts.data(), perm_ids.data(), inv_map.data(), unperm.data(), st_ov.data(),\n"
        "        3U, 4U, 0U, 4U, 2U, 2U, 2U, 1U, 1U, 1U\n"
        "    );\n"
        "    if ((st_ov[0] & kErrCapacityOverflow) == 0U) { return 2; }\n"
        "    std::printf(\"{\\\"ids\\\":[%d,%d,%d,%d,%d,%d],\\\"counts\\\":[%u,%u,%u,%u],\\\"perm\\\":[%d,%d,%d,%d,%d,%d,%d,%d],\\\"inv\\\":[\",\n"
        "        eids[0],eids[1],eids[2],eids[3],eids[4],eids[5], counts[0],counts[1],counts[2],counts[3],\n"
        "        perm_ids[0],perm_ids[1],perm_ids[2],perm_ids[3],perm_ids[4],perm_ids[5],perm_ids[6],perm_ids[7]);\n"
        "    for (size_t i = 0; i < inv_map.size(); ++i) std::printf(\"%s%d\", i ? \",\" : \"\", inv_map[i]);\n"
        "    std::printf(\"],\\\"unperm\\\":[\");\n"
        "    for (size_t i = 0; i < unperm.size(); ++i) std::printf(\"%s%.9g\", i ? \",\" : \"\", static_cast<double>(unperm[i]));\n"
        "    std::printf(\"]}\\n\");\n"
        "    return 0;\n"
        "}\n"
    )
    rc, out, err = _compile_and_run_cpp20(tmp_path, "moe_parity", moe_driver, include_dirs=(inc_dir,), extra_flags=("-DMINDIE_HOST_CPP20_SIM",))
    assert rc == 0, f"moe rc={rc} err={err}"
    got_moe = json.loads(out)
    assert got_moe["ids"] == [e for row in moe_ref["selected_experts"] for e in row]  # type: ignore[union-attr]
    assert got_moe["counts"] == moe_ref["valid_counts"]
    assert got_moe["counts"][3] == 0
    assert got_moe["perm"] == [p for row in moe_ref["permuted_token_ids"] for p in row]  # type: ignore[union-attr]
    assert got_moe["inv"] == [x for row in moe_ref["inverse_map"] for pair in row for x in pair]  # type: ignore[union-attr]
    ref_unperm = [v for row in moe_ref["unpermuted"] for v in row]  # type: ignore[union-attr]
    assert max(abs(a - b) for a, b in zip(got_moe["unperm"], ref_unperm, strict=True)) < 1e-4

    # 4. streaming_topk host parity (cross-block tie-breaking across blocks of size 4, L < K, L == 0, index_offset=100!)
    topk_scores = [
        [2.0, 2.0, 2.0, 2.0, 2.0, 5.0, 2.0, 5.0, 2.0, 2.0],  # Ties spanning blocks 0, 1, 2!
        [3.0, 1.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0],  # valid_len=2 < K=4 (tail padded with -1)
        [7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0],  # valid_len=0 (all padded with -1)
    ]
    valid_lens = [10, 2, 0]
    ref_v, ref_i = reference_streaming_topk(topk_scores, k=4, block_size=4, valid_prefix_lens=valid_lens, index_offset=100)
    tk_driver = (
        f'#include "{projs[MotifKind.STREAMING_TOPK].kernel_source}"\n'
        "#include <cstdio>\n"
        "#include <vector>\n"
        "int main() {\n"
        f"    std::vector<float> sc = {{{', '.join(f'{v:.6f}F' for r in topk_scores for v in r)}}};\n"
        "    int32_t vl[3] = {10, 2, 0};\n"
        "    std::vector<float> ov(12, 0.0F);\n"
        "    std::vector<int32_t> oi(12, -99);\n"
        "    std::vector<uint32_t> st(16, 0U);\n"
        "    g_host_blk_num = 2U;\n"
        "    for (uint32_t b = 0U; b < 2U; ++b) {\n"
        "        g_host_blk_idx = b;\n"
        "        streaming_topk_kernel(sc.data(), vl, ov.data(), oi.data(), st.data(), 3U, 10U, 10U, 4U, 4U, 100U, 2U, 1U);\n"
        "    }\n"
        "    if ((st[0] | st[8]) != 0U) { return 1; }\n"
        "    for (size_t i = 0; i < oi.size(); ++i) std::printf(\"%s%d\", i ? \",\" : \"\", oi[i]);\n"
        "    std::printf(\"\\n\");\n"
        "    return 0;\n"
        "}\n"
    )
    rc, out, err = _compile_and_run_cpp20(tmp_path, "tk_parity", tk_driver, include_dirs=(inc_dir,), extra_flags=("-DMINDIE_HOST_CPP20_SIM",))
    assert rc == 0, f"tk rc={rc} err={err}"
    got_idx = [int(tok) for tok in out.strip().split(",")]
    assert got_idx == [i for row in ref_i for i in row]
    assert got_idx[:4] == [105, 107, 100, 101]  # Cross-block tie-breaking: 5.0 at 105,107 then 2.0 at 100,101!
    assert got_idx[4:8] == [100, 101, -1, -1]
    assert got_idx[8:12] == [-1, -1, -1, -1]


def test_s06_general_templates_numerical_and_aliasing_veto_negative(tmp_path: Path) -> None:
    """Negative vetoes across all 4 templates: aliasing, asymmetric H swap, NaN, int32 overflow, MoE overflow, TileLang SRAM."""
    # 1. Aliasing violation in multi_stream_residual MUST raise ValueError!
    with pytest.raises(ValueError, match="aliasing violation"):
        validate_no_overlapping_alias(((0, 1024), (1536, 2560)), (1024, 2048))

    # standard_residual forbids mHC matrices
    with pytest.raises(ValueError, match="mhc_mixing"):
        reference_multi_stream_residual([[1.0, 2.0]], [[0.5, 0.5]], mode="standard_residual", mix_matrix_h=[[1.0]])

    # 2. fused_transform rejects NaN inputs and odd hidden dims; all-zero group stays finite!
    with pytest.raises(ValueError, match="non-finite"):
        reference_fused_transform([[float("nan"), 1.0]], [1.0, 1.0], [0])
    with pytest.raises(ValueError, match="even"):
        reference_fused_transform([[1.0, 2.0, 3.0]], [1.0, 1.0, 1.0], [0])

    # 3. moe_route_permute rejects capacity overflow under error_on_overflow & enforces conservation under drop_excess.
    logits_ov = [[2.0, 0.0], [3.0, 0.0], [4.0, 0.0]]
    toks_ov = [[1.0], [2.0], [3.0]]
    with pytest.raises(ValueError, match="exceeded capacity"):
        reference_moe_route_permute(logits_ov, toks_ov, top_k=1, capacity_per_expert=2, overflow_policy="error_on_overflow")
    dropped_res = reference_moe_route_permute(logits_ov, toks_ov, top_k=1, capacity_per_expert=2, overflow_policy="drop_excess")
    assert sum(dropped_res["valid_counts"]) + len(dropped_res["dropped_pairs"]) == 3  # type: ignore[arg-type]

    # 4. streaming_topk rejects NaN under reject_nan and rejects int32 index overflow!
    with pytest.raises(ValueError, match="NaN"):
        reference_streaming_topk([[1.0, float("nan"), 2.0]], k=2, nan_policy="reject_nan")
    with pytest.raises(ValueError, match="int32 index overflow"):
        reference_streaming_topk([[1.0, 2.0, 3.0]], k=2, index_offset=2147483646, index_dtype="int32")

    # 5. Generated TileLang GEMM template enforces SRAM budget & explicit PRECONDITION_MISSING without tilelang installed!
    tl_dir = tmp_path / "tl_sram_check"
    tl_res = generate_motif_project(MotifKind.MIX_1C2V_GEMM_EPILOGUE, tl_dir, sku="Ascend950DT_9582", backend=KernelBackend.TILELANG)
    spec = importlib.util.spec_from_file_location("tl_gemm_sram_mod", tl_res.kernel_source)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["tl_gemm_sram_mod"] = mod
    spec.loader.exec_module(mod)
    with pytest.raises(ValueError, match="L0A SRAM overflow"):
        mod.TileLangGemmConfig(m=256, n=256, k=256, block_m=128, block_n=128, k_l1=256, l0_stages=2)
    valid_tl_cfg = mod.TileLangGemmConfig(m=256, n=256, k=256, block_m=128, block_n=128, k_l1=64)
    assert len(valid_tl_cfg.specialization_signature) == 64
    assert "tilelang" not in sys.modules
    with pytest.raises(RuntimeError, match="PRECONDITION_MISSING"):
        mod.build_tilelang_gemm(valid_tl_cfg)


# ---------------------------------------------------------------------------
# 5. Round-1 Regression Suite (R15, R16, R40, R41, R42, R52)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(_HOST_CXX is None, reason="requires host C++20 compiler")
def test_s06_r15_abi_v2_cross_language_binary_roundtrip_cpp20(tmp_path: Path) -> None:
    """R15: Python SSOT -> native a5_tiling_meta.hpp -> generated paged_gather_attn.asc -> Python decoder byte-identical."""
    inc_dir = tmp_path / "r15_inc"
    _write_host_asc_stub_headers(inc_dir)
    paged_dir = tmp_path / "r15_paged"
    paged_res = generate_motif_project(MotifKind.PAGED_GATHER_ATTN, paged_dir, sku="Ascend950DT_9582")

    # Pack 48B header with >32-bit epoch and nonzero slot_id=5 (previously corrupted active_rows under R15!)
    big_epoch = (1 << 33) + 7
    hdr_bytes = encode_paged_dynamic_header(
        epoch=big_epoch,
        active_rows=2,
        kv_content_gen=11,
        scale_content_gen=13,
        ready_event_seq=17,
        slot_id=5,
    )
    assert len(hdr_bytes) == 48
    assert decode_paged_dynamic_header(hdr_bytes)["slot_id"] == 5
    rows_bytes = (
        encode_paged_row_input(q_len=1, kv_len=4, page_offset=0, causal_tail_len=0, requested_splits=2)
        + encode_paged_row_input(q_len=1, kv_len=2, page_offset=0, causal_tail_len=0, requested_splits=1)
    )
    hdr_path = tmp_path / "hdr.bin"
    rows_path = tmp_path / "rows.bin"
    gen_slots_path = tmp_path / "gen_slots.bin"
    hdr_path.write_bytes(hdr_bytes)
    rows_path.write_bytes(rows_bytes)

    driver = (
        '#include "a5_tiling_meta.hpp"\n'
        f'#include "{paged_res.kernel_source}"\n'
        "#include <cstdio>\n"
        "#include <cstring>\n"
        "#include <fstream>\n"
        "#include <vector>\n"
        "int main() {\n"
        "    using namespace mindie_kernel::tiling_meta;\n"
        "    static_assert(sizeof(PagedAttnDynamicInputHeader) == 48U);\n"
        "    static_assert(sizeof(PagedAttnSplitSlot) == 64U);\n"
        "    static_assert(kTilingSlotStrideU32 == 16U);\n"
        f'    std::ifstream f_hdr("{hdr_path}", std::ios::binary);\n'
        "    std::vector<uint8_t> hdr_buf(48U);\n"
        "    f_hdr.read(reinterpret_cast<char*>(hdr_buf.data()), 48);\n"
        f'    std::ifstream f_rows("{rows_path}", std::ios::binary);\n'
        "    std::vector<uint8_t> rows_buf(40U);\n"
        "    f_rows.read(reinterpret_cast<char*>(rows_buf.data()), 40);\n"
        "    PagedAttnDynamicInputHeader native_hdr{};\n"
        "    std::memcpy(&native_hdr, hdr_buf.data(), sizeof(native_hdr));\n"
        "    if (native_hdr.active_rows != 2ULL || native_hdr.slot_id != 5ULL) { return 1; }\n"
        "    PagedAttnDynamicRowInput native_rows[2]{};\n"
        "    std::memcpy(native_rows, rows_buf.data(), sizeof(native_rows));\n"
        "    PagedAttnFixedDescriptor fixed{};\n"
        "    fixed.abi_version = 2U; fixed.slot_id = 5U; fixed.max_rows = 3U; fixed.max_splits = 2U;\n"
        "    fixed.max_pages_per_row = 2U; fixed.page_size = 2U; fixed.head_dim_elems = 8U;\n"
        "    fixed.kv_v_offset_bytes = 64U; fixed.page_payload_bytes = 128U; fixed.kv_page_stride_bytes = 128U;\n"
        "    fixed.kv_alloc_bytes = 512ULL; fixed.kv_scale_alloc_bytes = 32ULL; fixed.status_lane_capacity = 2U;\n"
        "    std::vector<PagedAttnSplitSlot> native_slots(6U);\n"
        "    PerLaneStatusSlot native_lanes[2]{};\n"
        "    for (uint32_t l = 0U; l < 2U; ++l) {\n"
        "        if (produce_paged_tiling_metadata(fixed, native_hdr, native_rows, native_slots.data(), native_lanes, l, 2U, native_slots.size()) != kStatusOk) {\n"
        "            return 2;\n"
        "        }\n"
        "    }\n"
        "    // Now feed the EXACT SAME raw bytes to generated paged_gather_attn_kernel!\n"
        "    std::vector<float> q(3U * 8U, 0.25F), kv(4U * 2U * 2U * 8U, 0.5F), sc(4U * 2U, 1.0F);\n"
        "    std::vector<int32_t> pt = {0, 1, 2, 3, 0, 1};\n"
        "    std::vector<uint32_t> gen_slots(6U * 16U, 0xDEADBEEFU);\n"
        "    std::vector<float> out_o(3U * 8U, 0.0F), out_lse(3U, 0.0F);\n"
        "    std::vector<uint32_t> gen_status(2U * 8U, 0U);\n"
        "    g_host_blk_num = 2U;\n"
        "    for (uint32_t b = 0U; b < 2U; ++b) {\n"
        "        g_host_blk_idx = b;\n"
        "        paged_gather_attn_kernel(\n"
        "            q.data(), reinterpret_cast<uint8_t*>(kv.data()), sc.data(), pt.data(),\n"
        "            reinterpret_cast<uint64_t*>(hdr_buf.data()), reinterpret_cast<int32_t*>(rows_buf.data()),\n"
        "            gen_slots.data(), out_o.data(), out_lse.data(), nullptr, gen_status.data(),\n"
        "            128ULL, 512ULL, 32ULL, 2U, 5U, 3U, 2U, 2U, 2U, 128U, 64U, 2U, 1U, 0U, 8U, 0.35F, 0U\n"
        "        );\n"
        "    }\n"
        "    if ((gen_status[0] | gen_status[8]) != 0U) { return 3; }\n"
        "    if (std::memcmp(native_slots.data(), gen_slots.data(), 6U * 64U) != 0) { return 4; }\n"
        f'    std::ofstream f_out("{gen_slots_path}", std::ios::binary);\n'
        "    f_out.write(reinterpret_cast<const char*>(gen_slots.data()), 6 * 64);\n"
        "    return 0;\n"
        "}\n"
    )
    rc, _out, err = _compile_and_run_cpp20(
        tmp_path,
        "r15_roundtrip",
        driver,
        include_dirs=(native_source_dir(), inc_dir),
        extra_flags=("-DMINDIE_HOST_CPP20_SIM",),
    )
    assert rc == 0, f"R15 round-trip failed rc={rc} stderr={err}"

    # Decode raw 64B slots back in Python via BOTH tiling_meta.py AND generated verify_ref.py!
    raw_slots = gen_slots_path.read_bytes()
    assert len(raw_slots) == 6 * 64
    spec = importlib.util.spec_from_file_location("r15_paged_ref", paged_dir / "verify_ref.py")
    assert spec is not None and spec.loader is not None
    pref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pref)

    slot0_tm = decode_paged_split_slot(raw_slots[0:64])
    slot0_ref = pref.unpack_split_slot(raw_slots[0:64])
    assert slot0_tm == slot0_ref
    assert slot0_tm["valid"] == 1 and slot0_tm["row_idx"] == 0 and slot0_tm["split_count"] == 2
    assert slot0_tm["tok_begin"] == 0 and slot0_tm["tok_end"] == 2
    assert slot0_tm["published_epoch"] == big_epoch
    assert slot0_tm["kv_content_gen"] == 11 and slot0_tm["scale_content_gen"] == 13 and slot0_tm["ready_event_seq"] == 17
    # Tail row 2 (inactive) MUST be invalidated (valid==0, published_epoch==0).
    tail_slot = decode_paged_split_slot(raw_slots[4 * 64 : 5 * 64])
    assert tail_slot["valid"] == 0 and tail_slot["published_epoch"] == 0


@pytest.mark.skipif(_HOST_CXX is None, reason="requires host C++20 compiler")
def test_s06_r16_native_tiling_lane_order_concurrency_and_capacity_bounds_cpp20(tmp_path: Path) -> None:
    """R16: Deterministic lane 0->1, lane 1->0, concurrent threads, and pre-write capacity checks."""
    code = r"""
#include "a5_tiling_meta.hpp"
#include <cstring>
#include <thread>
#include <vector>

using namespace mindie_kernel::tiling_meta;

int main() {
    PagedAttnFixedDescriptor fixed{};
    fixed.abi_version = kPagedTilingAbiVersion;
    fixed.slot_id = 1U;
    fixed.max_rows = 4U;
    fixed.max_splits = 2U;
    fixed.max_pages_per_row = 4U;
    fixed.page_size = 2U;
    fixed.head_dim_elems = 8U;
    fixed.kv_v_offset_bytes = 64U;
    fixed.page_payload_bytes = 128U;
    fixed.kv_page_stride_bytes = 128U;
    fixed.kv_alloc_bytes = 1024ULL;
    fixed.status_lane_capacity = 2U;

    PagedAttnDynamicInputHeader h_long{50ULL, 4ULL, 3ULL, 4ULL, 50ULL, 1ULL};
    PagedAttnDynamicRowInput rows_long[4] = {
        {1, 8, 0, 0, 2}, {1, 6, 0, 0, 2}, {1, 4, 0, 0, 2}, {1, 2, 0, 0, 1},
    };
    // 1. Compare lane 0->1 vs lane 1->0 execution order (previously lane 1 clobbered row 0 slot 1!).
    std::vector<PagedAttnSplitSlot> slots_01(fixed.total_split_slots()), slots_10(fixed.total_split_slots());
    std::memset(slots_01.data(), 0xA5, slots_01.size() * sizeof(PagedAttnSplitSlot));
    std::memset(slots_10.data(), 0x5A, slots_10.size() * sizeof(PagedAttnSplitSlot));
    PerLaneStatusSlot lanes_01[2]{}, lanes_10[2]{};
    if (produce_paged_tiling_metadata(fixed, h_long, rows_long, slots_01.data(), lanes_01, 0U, 2U, slots_01.size()) != kStatusOk) { return 1; }
    if (produce_paged_tiling_metadata(fixed, h_long, rows_long, slots_01.data(), lanes_01, 1U, 2U, slots_01.size()) != kStatusOk) { return 2; }
    if (produce_paged_tiling_metadata(fixed, h_long, rows_long, slots_10.data(), lanes_10, 1U, 2U, slots_10.size()) != kStatusOk) { return 3; }
    if (produce_paged_tiling_metadata(fixed, h_long, rows_long, slots_10.data(), lanes_10, 0U, 2U, slots_10.size()) != kStatusOk) { return 4; }
    if (std::memcmp(slots_01.data(), slots_10.data(), slots_01.size() * sizeof(PagedAttnSplitSlot)) != 0) { return 5; }
    // Verify row 0 split 1 survived intact!
    if (!slots_01[1].consumable_for_snapshot(50ULL, 3ULL, 4ULL) || slots_01[1].ready_event_seq != 50ULL) { return 6; }

    // 2. Concurrent multi-threaded execution (2 threads across 64 long/short steps) matches sequential byte-for-byte!
    std::vector<PagedAttnSplitSlot> slots_mt(fixed.total_split_slots());
    PerLaneStatusSlot lanes_mt[2]{};
    for (uint32_t iter = 0U; iter < 64U; ++iter) {
        std::thread t0([&]() {
            produce_paged_tiling_metadata(fixed, h_long, rows_long, slots_mt.data(), lanes_mt, 0U, 2U, slots_mt.size());
        });
        std::thread t1([&]() {
            produce_paged_tiling_metadata(fixed, h_long, rows_long, slots_mt.data(), lanes_mt, 1U, 2U, slots_mt.size());
        });
        t0.join();
        t1.join();
        if (std::memcmp(slots_mt.data(), slots_01.data(), slots_mt.size() * sizeof(PagedAttnSplitSlot)) != 0) {
            return 7;
        }
    }

    // 3. Capacity check BEFORE ANY memory write: status_lane_capacity=1, num_lanes=2, lane_id=1 MUST NOT touch canary slot[1]!
    PagedAttnFixedDescriptor small_cap = fixed;
    small_cap.status_lane_capacity = 1U;
    PerLaneStatusSlot canary_lanes[2]{};
    std::memset(&canary_lanes[1], 0xCC, sizeof(PerLaneStatusSlot));
    PerLaneStatusSlot expected_canary{};
    std::memset(&expected_canary, 0xCC, sizeof(PerLaneStatusSlot));
    std::vector<PagedAttnSplitSlot> canary_slots(fixed.total_split_slots());
    std::memset(canary_slots.data(), 0xDD, canary_slots.size() * sizeof(PagedAttnSplitSlot));
    std::vector<PagedAttnSplitSlot> expected_slots = canary_slots;

    const uint32_t cap_err = produce_paged_tiling_metadata(
        small_cap, h_long, rows_long, canary_slots.data(), canary_lanes, 1U, 2U, canary_slots.size()
    );
    if (cap_err != kErrLaneCapacityTooSmall) { return 8; }
    if (std::memcmp(&canary_lanes[1], &expected_canary, sizeof(PerLaneStatusSlot)) != 0) { return 9; }
    if (std::memcmp(canary_slots.data(), expected_slots.data(), canary_slots.size() * sizeof(PagedAttnSplitSlot)) != 0) { return 10; }

    // 4. Undersized split_slots_capacity MUST reject BEFORE touching split_slots_out!
    const uint32_t slot_cap_err = produce_paged_tiling_metadata(
        fixed, h_long, rows_long, canary_slots.data(), canary_lanes, 0U, 2U, fixed.total_split_slots() - 1U
    );
    if (slot_cap_err != kErrInvalidArgs) { return 11; }
    if (std::memcmp(canary_slots.data(), expected_slots.data(), canary_slots.size() * sizeof(PagedAttnSplitSlot)) != 0) { return 12; }
    return 0;
}
"""
    rc, _out, err = _compile_and_run_cpp20(
        tmp_path,
        "r16_lane_race",
        code,
        include_dirs=(native_source_dir(),),
        extra_flags=("-pthread",),
    )
    assert rc == 0, f"R16 failed rc={rc} stderr={err}"


@pytest.mark.skipif(_HOST_CXX is None, reason="requires host C++20 compiler")
def test_s06_r40_native_headers_honest_execution_path_classification_cpp20(tmp_path: Path) -> None:
    """R40: Scalar/FSM headers explicitly tag themselves as reference/model paths and cannot claim native HW execution."""
    code = r"""
#include "a5_cube_coroutine.hpp"
#include "a5_resident_scheduler.hpp"
#include "a5_epilogue_handoff.hpp"

using namespace mindie_kernel::a5;

int main() {
    static_assert(kScalarCubeReferenceDescriptor.path_kind == ExecutionPathKind::SCALAR_FSM_REFERENCE);
    static_assert(!kScalarCubeReferenceDescriptor.issues_hardware_aic_mma);
    static_assert(!kScalarCubeReferenceDescriptor.issues_hardware_fixpipe);

    CubePipelineFsm fsm{};
    if (fsm.execution_path != ExecutionPathKind::SCALAR_FSM_REFERENCE || fsm.can_claim_hardware_aic_mma()) {
        return 1;
    }

    auto ka = run_owner_residency_comparison<8U>(ResidencyPolicy::KEEP_A, 2U, 6U, 2U, 65536ULL, 65536ULL);
    if (ka.evidence_kind != ResidencyEvidenceKind::MODELED_FSM_POLICY || ka.can_claim_measured_hw_refill_reduction()) {
        return 2;
    }
    // R2-26: Attaching measured HW MTE2 counters rejects <=0 baseline and distinguishes real reduction vs regression.
    if (ka.attach_measured_hw_counters(0.0F, 0.25F) || ka.can_claim_measured_hw_refill_reduction()) {
        return 21;
    }
    if (!ka.attach_measured_hw_counters(0.60F, 0.65F) || ka.can_claim_measured_hw_refill_reduction()) {
        return 22;
    }
    if (!ka.attach_measured_hw_counters(0.60F, 0.35F) || !ka.can_claim_measured_hw_refill_reduction()) {
        return 23;
    }

    EpilogueHandoffRing<2U, 2U> ring{};
    static_assert(EpilogueHandoffRing<2U, 2U>::kExecutionKind == HandoffExecutionKind::FSM_PROTOCOL_MODEL);
    if (ring.can_claim_native_mix_handoff()) { return 3; }
    uint32_t slot = 0U;
    uint64_t gen = 0ULL;
    ring.aic_begin_produce(5U, 16U, &slot, &gen);
    ring.aic_publish_handoff(slot, gen);
    auto real_consumer = [](uint32_t, uint32_t, uint32_t, uint32_t) {};
    ring.aiv_consume_and_release(slot, 0U, gen, 16U, real_consumer);
    ring.aiv_consume_and_release(slot, 1U, gen, 16U, real_consumer);
    if (ring.payload_rows_consumed != 5U || ring.slots[slot].zero_valid_tail_releases != 1U ||
        ring.zero_valid_tail_releases_total != 1U) {
        return 4;
    }
    // Even with EmitHardwareSync=true, host C++20 compilation stays FSM_PROTOCOL_MODEL (not dav-3510 MIX).
    EpilogueHandoffRing<2U, 2U, true> host_sync_ring{};
    if (host_sync_ring.can_claim_native_mix_handoff()) { return 5; }
    return 0;
}
"""
    rc, _out, err = _compile_and_run_cpp20(tmp_path, "r40_honest_paths", code, include_dirs=(native_source_dir(),))
    assert rc == 0, f"R40 failed rc={rc} stderr={err}"


def test_s06_r41_production_dispatch_first_reuse_invalidation_and_launch_budget() -> None:
    """R41: Wire metadata-ready event, FIRST/REUSE same-address overwrite invalidation, and launch_budget into dispatch & physics."""
    region, _ = _make_s06_region_and_binding(region_id="attn_decode_r41", launch_budget=1)
    dispatches = (BlockKernelDispatch(name="paged_gather_attn_kernel", role=DispatchRole.CORE),)
    observed_ok = (
        ObservedKernelRecord(
            name="paged_gather_attn_kernel",
            kernel_type="AI_VECTOR_CORE",
            core_type="AIV",
            start_ns=1000,
            duration_us=110.0,
            region_id="attn_decode_r41",
        ),
    )
    overheads = (
        OverheadDispatchAccounting(
            kind="metadata_produce",
            dispatch_name="paged_gather_attn_kernel",
            role=DispatchRole.CORE,
            physical_launches=0,
            measured_us=10.0,
            fused_into_kernel="paged_gather_attn_kernel",
        ),
    )
    reg = SparseSnapshotRegistry()
    waited: list[int] = []
    submitted: list[tuple[dict[str, int], str, object | None]] = []

    def _ok_lanes(ep: int) -> tuple[PerLaneStatusSlotRecord, ...]:
        return (
            PerLaneStatusSlotRecord(lane_id=0, err_mask=0, first_error_pos=0xFFFFFFFF, completed_epoch=ep, valid_flag=True),
            PerLaneStatusSlotRecord(lane_id=1, err_mask=0, first_error_pos=0xFFFFFFFF, completed_epoch=ep, valid_flag=True),
        )

    def _make_consumer(
        *,
        observed_list: tuple[ObservedKernelRecord, ...] = observed_ok,
        status_ptr: int = 0x4000,
        addr_gen: int = 1,
    ):
        def _on_submit(hdr_raw: bytes, mode: str, cached_payload: object | None) -> ConsumerExecutionOutcome:
            hdr = decode_paged_dynamic_header(hdr_raw)
            submitted.append((hdr, mode, cached_payload))
            produced = (
                cached_payload
                if mode == "reuse"
                else {"snapshot_epoch": hdr["epoch"], "kv_gen": hdr["kv_content_gen"], "ready_seq": hdr["ready_event_seq"]}
            )
            return ConsumerExecutionOutcome(
                status_lanes=_ok_lanes(hdr["epoch"]),
                actual_status_ptr=status_ptr,
                actual_addr_gen=addr_gen,
                observed_kernels=observed_list,
                produced_snapshot_payload=produced,
                core_us=100.0,
                total_layer_us=110.0,
            )

        return _on_submit

    consumer_ok = _make_consumer()

    key_gen1 = SparseSnapshotKeyContract(
        request_or_prefix_id="req-stream-a",
        seq_generation=1,
        page_table_digest="same-phys-addr-0x8000",
        kv_content_generation=1,
        scale_generation=1,
        selection_order_digest="ord-1",
        effective_len=128,
        layout="nz",
        dtype="fp16",
        device_id=0,
        slot_id=2,
    )
    # Step 1: FIRST build & publish after metadata-ready event seq=1.
    r1 = dispatch_tiling_v2_step(
        region_spec=region,
        sublayer_kind="sequence_mixing",
        dispatches=dispatches,
        overhead_items=overheads,
        snapshot_key=key_gen1,
        registry=reg,
        epoch=1,
        active_rows=2,
        ready_event_seq=1,
        metadata_ready_confirmed=True,
        expected_status_ptr=0x4000,
        expected_addr_gen=1,
        reuse_timing=(140.0, 40.0, 100.0, 2),
        wait_metadata_ready=waited.append,
        submit_consumer=consumer_ok,
    )
    assert r1.passed is True and r1.snapshot_mode == "first" and waited == [1]
    assert submitted[-1][0]["kv_content_gen"] == 1 and submitted[-1][0]["ready_event_seq"] == 1
    assert submitted[-1][2] is None and r1.published_snapshot_payload == {"snapshot_epoch": 1, "kv_gen": 1, "ready_seq": 1}

    # Step 2: Identical address & generation -> REUSE hit delivers the actual cached payload!
    r2 = dispatch_tiling_v2_step(
        region_spec=region,
        sublayer_kind="sequence_mixing",
        dispatches=dispatches,
        overhead_items=overheads,
        snapshot_key=key_gen1,
        registry=reg,
        epoch=2,
        active_rows=2,
        ready_event_seq=2,
        metadata_ready_confirmed=True,
        expected_status_ptr=0x4000,
        expected_addr_gen=1,
        reuse_timing=(140.0, 40.0, 100.0, 2),
        wait_metadata_ready=waited.append,
        submit_consumer=consumer_ok,
    )
    assert r2.passed is True and r2.snapshot_mode == "reuse" and r2.snapshot_lookup_reason == "hit"
    assert submitted[-1][2] == r1.published_snapshot_payload
    assert r2.consumed_snapshot_payload == r1.published_snapshot_payload

    # Step 3: Producer stream overwrites SAME physical address in-place -> bumps kv_content_generation=2 -> MUST invalidate!
    key_gen2 = SparseSnapshotKeyContract(
        request_or_prefix_id="req-stream-a",
        seq_generation=1,
        page_table_digest="same-phys-addr-0x8000",
        kv_content_generation=2,
        scale_generation=1,
        selection_order_digest="ord-1",
        effective_len=128,
        layout="nz",
        dtype="fp16",
        device_id=0,
        slot_id=2,
    )
    r3 = dispatch_tiling_v2_step(
        region_spec=region,
        sublayer_kind="sequence_mixing",
        dispatches=dispatches,
        overhead_items=overheads,
        snapshot_key=key_gen2,
        registry=reg,
        epoch=3,
        active_rows=2,
        ready_event_seq=3,
        metadata_ready_confirmed=True,
        expected_status_ptr=0x4000,
        expected_addr_gen=1,
        reuse_timing=(140.0, 40.0, 100.0, 2),
        wait_metadata_ready=waited.append,
        submit_consumer=consumer_ok,
    )
    assert r3.passed is True and r3.snapshot_mode == "first" and r3.snapshot_lookup_reason == "invalidated_inplace_overwrite"
    assert submitted[-1][0]["kv_content_gen"] == 2 and submitted[-1][0]["ready_event_seq"] == 3
    assert submitted[-1][2] is None

    # Step 4: Unconfirmed metadata ready event fails closed BEFORE submitting consumer!
    calls_before = len(submitted)
    r_unready = dispatch_tiling_v2_step(
        region_spec=region,
        sublayer_kind="sequence_mixing",
        dispatches=dispatches,
        overhead_items=overheads,
        snapshot_key=key_gen2,
        registry=reg,
        epoch=4,
        active_rows=2,
        ready_event_seq=4,
        metadata_ready_confirmed=False,
        expected_status_ptr=0x4000,
        expected_addr_gen=1,
        wait_metadata_ready=waited.append,
        submit_consumer=consumer_ok,
    )
    assert r_unready.passed is False and len(submitted) == calls_before and r_unready.overhead_report is None

    # Step 5: Excess physical launch fails BOTH dispatch_tiling_v2_step AND api.evaluate_physics!
    observed_excess = (
        *observed_ok,
        ObservedKernelRecord(
            name="extra_unbudgeted_kernel",
            kernel_type="AI_VECTOR_CORE",
            core_type="AIV",
            start_ns=120000,
            duration_us=15.0,
            region_id="attn_decode_r41",
        ),
    )
    r_excess = dispatch_tiling_v2_step(
        region_spec=region,
        sublayer_kind="sequence_mixing",
        dispatches=dispatches,
        overhead_items=overheads,
        snapshot_key=key_gen2,
        registry=reg,
        epoch=5,
        active_rows=2,
        ready_event_seq=5,
        metadata_ready_confirmed=True,
        expected_status_ptr=0x4000,
        expected_addr_gen=1,
        wait_metadata_ready=waited.append,
        submit_consumer=_make_consumer(observed_list=observed_excess),
    )
    assert r_excess.passed is False and r_excess.overhead_report is not None and r_excess.overhead_report.launch_status is MatchStatus.EXCESS

    # Step 6: api.evaluate_physics wires RegionSpec.launch_budget directly into PhysicsReport.failures!
    sc = {
        "l_star_us": 95.0,
        "cube_floor_us": 10.0,
        "hbm_floor_us": 95.0,
        "vector_floor_us": 10.0,
        "fixpipe_floor_us": 0.0,
        "measured_us": 110.0,
        "total_flops": 10_000,
        "compulsory_hbm_bytes": 1000,
        "ridge_point_flops_per_byte": 85.0,
        "regime": "hbm_bound",
    }
    target = PhysicsTarget("run-r41", Role.MAIN, "decode", "attn_decode_r41", 2)
    stages = (StageTiming("gather_attn", 100.0), StageTiming("meta", 10.0))
    mk = MicrokernelBenchmark("mb-r41", MicrokernelKind.GATHER, 85.0, 90.0)
    scheds = (
        ScheduleCandidate("s0", StrategyKind.SPLIT_KV, 100.0, 110.0, 0.85, ScheduleStatus.SELECTED, "best"),
        ScheduleCandidate("s1", StrategyKind.PIPELINE, 100.0, 130.0, 0.72, ScheduleStatus.LOSER, "slower"),
    )
    phys_ok = evaluate_physics(
        target,
        sc,
        stage_timings_us=stages,
        global_barrier_count=0,
        total_measured_us=110.0,
        microkernel=mk,
        schedules=scheds,
        tier=SiliconTier.DEEPSEEK_STRICT,
        scope=KernelScope.MEGAKERNEL,
        sublayer_kind="sequence_mixing",
        sublayer_dispatches=dispatches,
        region_spec=region,
        observed_kernels=observed_ok,
        overhead_items=overheads,
        core_us=100.0,
    )
    assert phys_ok.tiling_overhead is not None and phys_ok.tiling_overhead.code is GateCode.PASS
    phys_bad = evaluate_physics(
        target,
        sc,
        stage_timings_us=stages,
        global_barrier_count=0,
        total_measured_us=110.0,
        microkernel=mk,
        schedules=scheds,
        tier=SiliconTier.DEEPSEEK_STRICT,
        scope=KernelScope.MEGAKERNEL,
        sublayer_kind="sequence_mixing",
        sublayer_dispatches=dispatches,
        region_spec=region,
        observed_kernels=observed_excess,
        overhead_items=overheads,
        core_us=100.0,
    )
    assert phys_bad.tiling_overhead is not None and phys_bad.tiling_overhead.code is GateCode.DISPATCH_BUDGET
    assert GateCode.DISPATCH_BUDGET in phys_bad.failures


def test_s06_r42_ablation_veto_missing_unobserved_downstream_and_poisoned_init(tmp_path: Path) -> None:
    """R42: Missing/unobserved previously-active downstream counters and missing/poisoned init checks MUST fail."""
    elf_a = tmp_path / "r42_base.elf"
    elf_b = tmp_path / "r42_abl.elf"
    elf_a.write_bytes(b"\x7fELF_R42_BASE")
    elf_b.write_bytes(b"\x7fELF_R42_ABLT")

    base_m = (
        metric_from_number("aiv_vec_ratio", 0.55, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="test"),
        metric_from_number("aiv_mte2_ratio", 0.42, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="test"),
        metric_from_number("aiv_mte3_ratio", 0.31, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="test"),
    )

    # 1. Missing previously active downstream counter (aiv_mte3_ratio omitted) MUST fail downstream_preserved!
    abl_missing_mte3 = (
        metric_from_number("aiv_vec_ratio", 0.0, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="test"),
        metric_from_number("aiv_mte2_ratio", 0.40, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="test"),
    )
    ver_miss = verify_pipe_ablation_pair(
        variant_name="a5_regbase_vector",
        dropped_pipe="vec",
        declared_droppable_pipes=("mte2", "vec", "mte3"),
        baseline_elf=elf_a,
        ablated_elf=elf_b,
        baseline_metrics=base_m,
        ablated_metrics=abl_missing_mte3,
        ablated_output_samples=(0.0, 0.0),
        poison_sentinel=float("nan"),
    )
    assert ver_miss.passed is False and ver_miss.downstream_preserved is False
    assert any("incomplete qualification" in r and "missing in ablated metrics" in r for r in ver_miss.failure_reasons)

    # 2. Unobserved (N/A) previously active downstream counter MUST ALSO fail downstream_preserved!
    abl_unobs_mte3 = (
        *abl_missing_mte3,
        metric_unobserved("aiv_mte3_ratio", source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="test", missing_reason="NA"),
    )
    ver_unobs = verify_pipe_ablation_pair(
        variant_name="a5_regbase_vector",
        dropped_pipe="vec",
        declared_droppable_pipes=("mte2", "vec", "mte3"),
        baseline_elf=elf_a,
        ablated_elf=elf_b,
        baseline_metrics=base_m,
        ablated_metrics=abl_unobs_mte3,
        ablated_output_samples=(0.0, 0.0),
        poison_sentinel=float("nan"),
    )
    assert ver_unobs.passed is False and ver_unobs.downstream_preserved is False
    assert any("incomplete qualification" in r and "lost observability" in r for r in ver_unobs.failure_reasons)

    # 3. R2-28: Arbitrary nonempty string waiver parameter (`justified_missing_downstream`) is REMOVED completely!
    with pytest.raises(TypeError):
        verify_pipe_ablation_pair(  # type: ignore[call-arg]
            variant_name="a5_regbase_vector",
            dropped_pipe="vec",
            declared_droppable_pipes=("mte2", "vec", "mte3"),
            baseline_elf=elf_a,
            ablated_elf=elf_b,
            baseline_metrics=base_m,
            ablated_metrics=abl_missing_mte3,
            ablated_output_samples=(0.0, 0.0),
            poison_sentinel=float("nan"),
            justified_missing_downstream={"aiv_mte3_ratio": "arbitrary waiver"},
        )

    # 4. Omitting executable poisoned-buffer init evidence MUST fail closed!
    abl_all_ok = (
        *abl_missing_mte3,
        metric_from_number("aiv_mte3_ratio", 0.28, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="test"),
    )
    ver_no_init = verify_pipe_ablation_pair(
        variant_name="a5_regbase_vector",
        dropped_pipe="vec",
        declared_droppable_pipes=("mte2", "vec", "mte3"),
        baseline_elf=elf_a,
        ablated_elf=elf_b,
        baseline_metrics=base_m,
        ablated_metrics=abl_all_ok,
    )
    assert ver_no_init.passed is False and ver_no_init.downstream_initialized_verified is False

    # 5. Poisoned sentinel value leaking into output fails verify_poisoned_buffer_initialization!
    chk_poison = verify_poisoned_buffer_initialization((0.0, -999.0, 0.0), poison_sentinel=-999.0)
    assert chk_poison.passed is False and chk_poison.unchanged_poison_count == 1
    chk_clean = verify_poisoned_buffer_initialization((0.0, 0.0, 0.0), poison_sentinel=-999.0)
    assert chk_clean.passed is True

    # 6. Terminal-store (mte3) ablation verifies REAL output buffer retained poison sentinel (zero GM writes)!
    term_ok_nan = verify_terminal_store_ablation_buffer((float("nan"), float("nan"), float("nan")), poison_sentinel=float("nan"))
    assert term_ok_nan.passed is True and term_ok_nan.unchanged_poison_count == 3
    term_ok_fin = verify_terminal_store_ablation_buffer((-999.0, -999.0), poison_sentinel=-999.0)
    assert term_ok_fin.passed is True and term_ok_fin.unchanged_poison_count == 2
    term_partial = verify_terminal_store_ablation_buffer((float("nan"), 0.0, float("nan")), poison_sentinel=float("nan"))
    assert term_partial.passed is False and term_partial.mismatched_expected_count == 1
    term_zero = verify_terminal_store_ablation_buffer((0.0, 0.0), poison_sentinel=float("nan"))
    assert term_zero.passed is False and term_zero.mismatched_expected_count == 2

    abl_mte3_drop = (
        metric_from_number("aiv_vec_ratio", 0.52, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="test"),
        metric_from_number("aiv_mte2_ratio", 0.40, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="test"),
        metric_from_number("aiv_mte3_ratio", 0.0, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="test"),
    )
    ver_mte3_ok = verify_pipe_ablation_pair(
        variant_name="a5_regbase_vector",
        dropped_pipe="mte3",
        declared_droppable_pipes=("mte2", "vec", "mte3"),
        baseline_elf=elf_a,
        ablated_elf=elf_b,
        baseline_metrics=base_m,
        ablated_metrics=abl_mte3_drop,
        ablated_output_samples=(float("nan"), float("nan"), float("nan")),
        poison_sentinel=float("nan"),
        expect_unwritten_sentinel=True,
    )
    assert ver_mte3_ok.passed is True and ver_mte3_ok.downstream_initialized_verified is True

    ver_mte3_leaked = verify_pipe_ablation_pair(
        variant_name="a5_regbase_vector",
        dropped_pipe="mte3",
        declared_droppable_pipes=("mte2", "vec", "mte3"),
        baseline_elf=elf_a,
        ablated_elf=elf_b,
        baseline_metrics=base_m,
        ablated_metrics=abl_mte3_drop,
        ablated_output_samples=(float("nan"), 1.25, float("nan")),
        poison_sentinel=float("nan"),
        expect_unwritten_sentinel=True,
    )
    assert ver_mte3_leaked.passed is False and ver_mte3_leaked.downstream_initialized_verified is False

    # expect_unwritten_sentinel=True MUST be rejected on non-terminal pipes (e.g. 'vec').
    ver_wrong_pipe_term = verify_pipe_ablation_pair(
        variant_name="a5_regbase_vector",
        dropped_pipe="vec",
        declared_droppable_pipes=("mte2", "vec", "mte3"),
        baseline_elf=elf_a,
        ablated_elf=elf_b,
        baseline_metrics=base_m,
        ablated_metrics=abl_all_ok,
        ablated_output_samples=(float("nan"), float("nan")),
        poison_sentinel=float("nan"),
        expect_unwritten_sentinel=True,
    )
    assert ver_wrong_pipe_term.passed is False and ver_wrong_pipe_term.downstream_initialized_verified is False


@pytest.mark.skipif(_HOST_CXX is None, reason="requires host C++20 compiler")
def test_s06_r41_two_stream_same_address_inplace_producer_consumer_cpp20(tmp_path: Path) -> None:
    """R41: Two-thread/two-stream same-address in-place producer->event->consumer update in C++20 and Python dispatch."""
    inc_dir = tmp_path / "r41_2stream_inc"
    _write_host_asc_stub_headers(inc_dir)
    paged_proj = generate_motif_project(MotifKind.PAGED_GATHER_ATTN, tmp_path / "r41_2stream_paged", sku="Ascend950DT_9582")

    # 1. C++20 two-thread (producer stream + consumer stream) same-address in-place overwrite with event barrier!
    driver = (
        '#include "a5_tiling_meta.hpp"\n'
        f'#include "{paged_proj.kernel_source}"\n'
        "#include <cmath>\n"
        "#include <condition_variable>\n"
        "#include <cstring>\n"
        "#include <mutex>\n"
        "#include <thread>\n"
        "#include <vector>\n"
        "int main() {\n"
        "    using namespace mindie_kernel::tiling_meta;\n"
        "    constexpr uint32_t kD = 8U, kPs = 2U, kPages = 2U, kMaxRows = 1U, kMaxSplits = 2U;\n"
        "    constexpr uint32_t kPlane = kPs * kD * 4U;\n"
        "    constexpr uint32_t kPayload = 2U * kPlane;\n"
        "    std::vector<float> q(kD, 0.5F);\n"
        "    std::vector<float> shared_kv(kPages * 2U * kPs * kD, 0.0F);\n"
        "    const float* const orig_kv_ptr = shared_kv.data();\n"
        "    std::vector<float> scales(kPages * 2U, 1.0F);\n"
        "    int32_t pt[2] = {0, 1};\n"
        "    PagedAttnDynamicInputHeader shared_hdr{};\n"
        "    const PagedAttnDynamicInputHeader* const orig_hdr_ptr = &shared_hdr;\n"
        "    PagedAttnDynamicRowInput shared_row{1, 4, 0, 0, 2};\n"
        "    PagedAttnFixedDescriptor fixed{};\n"
        "    fixed.abi_version = 2U; fixed.slot_id = 2U; fixed.max_rows = kMaxRows; fixed.max_splits = kMaxSplits;\n"
        "    fixed.max_pages_per_row = 2U; fixed.page_size = kPs; fixed.head_dim_elems = kD;\n"
        "    fixed.kv_v_offset_bytes = kPlane; fixed.page_payload_bytes = kPayload; fixed.kv_page_stride_bytes = kPayload;\n"
        "    fixed.kv_alloc_bytes = shared_kv.size() * 4ULL; fixed.kv_scale_alloc_bytes = scales.size() * 4ULL;\n"
        "    fixed.status_lane_capacity = 1U;\n"
        "    std::vector<PagedAttnSplitSlot> prod_slots(kMaxSplits);\n"
        "    PerLaneStatusSlot prod_lane[1]{};\n"
        "    std::vector<uint32_t> cons_slots(kMaxSplits * kTilingSlotStrideU32, 0U);\n"
        "    std::vector<float> out_o(kD, 0.0F);\n"
        "    float out_lse[1] = {0.0F};\n"
        "    std::vector<uint32_t> cons_status(mindie_kernel::tiling_meta::kStatusLaneStrideU32, 0U);\n"
        "    std::mutex mu;\n"
        "    std::condition_variable cv;\n"
        "    uint64_t ready_seq = 0ULL;\n"
        "    uint64_t consumed_seq = 0ULL;\n"
        "    float out_step1 = 0.0F, out_step2 = 0.0F;\n"
        "    int cons_rc = 0;\n"
        "    std::thread producer([&]() {\n"
        "        // Step 1: produce gen=1 at fixed address & signal ready_seq=10\n"
        "        {\n"
        "            std::lock_guard<std::mutex> lk(mu);\n"
        "            std::fill(shared_kv.begin(), shared_kv.end(), 0.25F);\n"
        "            shared_hdr = PagedAttnDynamicInputHeader{10ULL, 1ULL, 1ULL, 1ULL, 10ULL, 2ULL};\n"
        "            produce_paged_tiling_metadata(fixed, shared_hdr, &shared_row, prod_slots.data(), prod_lane, 0U, 1U, prod_slots.size());\n"
        "            ready_seq = 10ULL;\n"
        "        }\n"
        "        cv.notify_all();\n"
        "        // Wait until consumer completes Step 1, then overwrite SAME physical address in-place (gen=2)!\n"
        "        {\n"
        "            std::unique_lock<std::mutex> lk(mu);\n"
        "            cv.wait(lk, [&]() { return consumed_seq >= 10ULL; });\n"
        "            std::fill(shared_kv.begin(), shared_kv.end(), 0.75F);\n"
        "            shared_hdr = PagedAttnDynamicInputHeader{11ULL, 1ULL, 2ULL, 1ULL, 11ULL, 2ULL};\n"
        "            produce_paged_tiling_metadata(fixed, shared_hdr, &shared_row, prod_slots.data(), prod_lane, 0U, 1U, prod_slots.size());\n"
        "            ready_seq = 11ULL;\n"
        "        }\n"
        "        cv.notify_all();\n"
        "    });\n"
        "    std::thread consumer([&]() {\n"
        "        g_host_blk_num = 1U; g_host_blk_idx = 0U;\n"
        "        for (uint64_t step = 0ULL; step < 2ULL; ++step) {\n"
        "            const uint64_t target_seq = 10ULL + step;\n"
        "            const uint64_t exp_kv_gen = 1ULL + step;\n"
        "            std::unique_lock<std::mutex> lk(mu);\n"
        "            cv.wait(lk, [&]() { return ready_seq >= target_seq; });\n"
        "            if (shared_kv.data() != orig_kv_ptr || &shared_hdr != orig_hdr_ptr) { cons_rc = 1; return; }\n"
        "            std::fill(cons_status.begin(), cons_status.end(), 0U);\n"
        "            paged_gather_attn_kernel(\n"
        "                q.data(), reinterpret_cast<uint8_t*>(shared_kv.data()), scales.data(), pt,\n"
        "                reinterpret_cast<uint64_t*>(&shared_hdr), reinterpret_cast<int32_t*>(&shared_row),\n"
        "                cons_slots.data(), out_o.data(), out_lse, nullptr, cons_status.data(),\n"
        "                kPayload, shared_kv.size() * 4ULL, scales.size() * 4ULL, 2U, 2U, kMaxRows, kMaxSplits, 2U, kPs, kPayload, kPlane, 1U, 1U, 0U, kD, 0.35F, 0U\n"
        "            );\n"
        "            if (cons_status[0] != 0U) { cons_rc = 2; return; }\n"
        "            if (std::memcmp(prod_slots.data(), cons_slots.data(), kMaxSplits * 64U) != 0) { cons_rc = 3; return; }\n"
        "            if (!prod_slots[0].consumable_for_snapshot(target_seq, exp_kv_gen, 1ULL) || prod_slots[0].ready_event_seq != target_seq) {\n"
        "                cons_rc = 4; return;\n"
        "            }\n"
        "            if (step == 0ULL) { out_step1 = out_o[0]; } else { out_step2 = out_o[0]; }\n"
        "            consumed_seq = target_seq;\n"
        "            lk.unlock();\n"
        "            cv.notify_all();\n"
        "        }\n"
        "    });\n"
        "    producer.join();\n"
        "    consumer.join();\n"
        "    if (cons_rc != 0) { return cons_rc; }\n"
        "    if (std::fabs(out_step2 - out_step1) < 0.1F) { return 5; }\n"
        "    if (prod_slots[0].consumable_for_snapshot(11ULL, 1ULL, 1ULL)) { return 6; }\n"
        "    return 0;\n"
        "}\n"
    )
    rc, _out, err = _compile_and_run_cpp20(
        tmp_path,
        "r41_two_stream_inplace",
        driver,
        include_dirs=(native_source_dir(), inc_dir),
        extra_flags=("-DMINDIE_HOST_CPP20_SIM", "-pthread"),
    )
    assert rc == 0, f"R41 two-stream C++20 failed rc={rc} stderr={err}"

    # 2. Python two-thread same-address producer->event->consumer through dispatch_tiling_v2_step + SparseSnapshotRegistry!
    region, _ = _make_s06_region_and_binding(region_id="attn_2stream_py", launch_budget=1)
    dispatches = (BlockKernelDispatch(name="paged_gather_attn_kernel", role=DispatchRole.CORE),)
    observed = (
        ObservedKernelRecord(
            name="paged_gather_attn_kernel",
            kernel_type="AI_VECTOR_CORE",
            core_type="AIV",
            start_ns=1000,
            duration_us=110.0,
            region_id="attn_2stream_py",
        ),
    )
    overheads = (
        OverheadDispatchAccounting(
            kind="metadata_produce",
            dispatch_name="paged_gather_attn_kernel",
            role=DispatchRole.CORE,
            physical_launches=0,
            measured_us=10.0,
            fused_into_kernel="paged_gather_attn_kernel",
        ),
    )
    shared_phys_buf = bytearray(64)
    fixed_buf_addr = id(shared_phys_buf)
    reg = SparseSnapshotRegistry()
    ev_step1 = threading.Event()
    ev_step1_done = threading.Event()
    ev_step2 = threading.Event()
    ev_step2_done = threading.Event()
    ev_step3 = threading.Event()
    results: list[object] = []

    def _producer_stream() -> None:
        shared_phys_buf[:] = b"\x01" * 64
        ev_step1.set()
        assert ev_step1_done.wait(timeout=5.0)
        # Step 2: unchanged same-address data -> consumer hits REUSE
        ev_step2.set()
        assert ev_step2_done.wait(timeout=5.0)
        # Step 3: in-place overwrite at IDENTICAL buffer address -> MUST invalidate snapshot!
        shared_phys_buf[:] = b"\x02" * 64
        assert id(shared_phys_buf) == fixed_buf_addr
        ev_step3.set()

    def _consumer_stream() -> None:
        steps = (
            (1, 1, 101, ev_step1, ev_step1_done),
            (2, 1, 102, ev_step2, ev_step2_done),
            (3, 2, 103, ev_step3, None),
        )
        for ep, kv_gen, ready_seq, wait_ev, done_ev in steps:
            key = SparseSnapshotKeyContract(
                request_or_prefix_id="py-two-stream",
                seq_generation=1,
                page_table_digest=f"buf:{fixed_buf_addr:x}",
                kv_content_generation=kv_gen,
                scale_generation=1,
                selection_order_digest="ord-py",
                effective_len=64,
                layout="nz",
                dtype="fp16",
                device_id=0,
                slot_id=2,
            )
            res = dispatch_tiling_v2_step(
                region_spec=region,
                sublayer_kind="sequence_mixing",
                dispatches=dispatches,
                overhead_items=overheads,
                snapshot_key=key,
                registry=reg,
                epoch=ep,
                active_rows=1,
                ready_event_seq=ready_seq,
                metadata_ready_confirmed=True,
                expected_status_ptr=0x5000,
                expected_addr_gen=1,
                reuse_timing=(140.0, 40.0, 100.0, 2),
                wait_metadata_ready=lambda _seq, ev=wait_ev: ev.wait(timeout=5.0),
                submit_consumer=lambda hdr_b, mode, cached, exp_byte=kv_gen, cur_ep=ep: (
                    assert_same_addr_byte(shared_phys_buf, fixed_buf_addr, exp_byte, hdr_b, mode, cached, cur_ep)
                ),
            )
            results.append(res)
            if done_ev is not None:
                done_ev.set()

    def assert_same_addr_byte(
        buf: bytearray,
        exp_addr: int,
        exp_val: int,
        hdr_b: bytes,
        mode: str,
        cached: object | None,
        cur_ep: int,
    ) -> ConsumerExecutionOutcome:
        assert id(buf) == exp_addr
        assert buf[0] == exp_val
        assert decode_paged_dynamic_header(hdr_b)["kv_content_gen"] == exp_val
        if mode == "reuse":
            assert isinstance(cached, dict) and cached["kv_gen"] == exp_val
            payload = cached
        else:
            assert cached is None
            payload = {"kv_gen": exp_val, "buf_addr": exp_addr, "built_epoch": cur_ep}
        return ConsumerExecutionOutcome(
            status_lanes=(
                PerLaneStatusSlotRecord(
                    lane_id=0,
                    err_mask=0,
                    first_error_pos=0xFFFFFFFF,
                    completed_epoch=cur_ep,
                    valid_flag=True,
                ),
            ),
            actual_status_ptr=0x5000,
            actual_addr_gen=1,
            observed_kernels=observed,
            produced_snapshot_payload=payload,
            core_us=100.0,
            total_layer_us=110.0,
        )

    t_prod = threading.Thread(target=_producer_stream)
    t_cons = threading.Thread(target=_consumer_stream)
    t_prod.start()
    t_cons.start()
    t_prod.join(timeout=10.0)
    t_cons.join(timeout=10.0)
    assert len(results) == 3
    r_s1, r_s2, r_s3 = results
    assert r_s1.passed and r_s1.snapshot_mode == "first"  # type: ignore[attr-defined]
    assert r_s2.passed and r_s2.snapshot_mode == "reuse" and r_s2.snapshot_lookup_reason == "hit"  # type: ignore[attr-defined]
    assert (
        r_s3.passed  # type: ignore[attr-defined]
        and r_s3.snapshot_mode == "first"  # type: ignore[attr-defined]
        and r_s3.snapshot_lookup_reason == "invalidated_inplace_overwrite"  # type: ignore[attr-defined]
    )


@pytest.mark.skipif(_HOST_CXX is None, reason="requires host C++20 compiler")
def test_s06_r52_streaming_topk_effective_valid_len_overflow_parity_cpp20(tmp_path: Path) -> None:
    """R52: index_offset=INT32_MAX, row_len=2, valid_len=1 ACCEPTED by both Python ref and device C++20; valid_len=2 REJECTED."""
    inc_dir = tmp_path / "r52_inc"
    _write_host_asc_stub_headers(inc_dir)
    tk_proj = generate_motif_project(MotifKind.STREAMING_TOPK, tmp_path / "r52_tk", sku="Ascend950DT_9582")

    int32_max = 2147483647
    # Python reference checks:
    v_ok, i_ok = reference_streaming_topk([[3.5, 9.0]], k=1, block_size=2, valid_prefix_lens=[1], index_offset=int32_max)
    assert v_ok == [[3.5]] and i_ok == [[int32_max]]
    v_zero, i_zero = reference_streaming_topk([[3.5, 9.0]], k=1, block_size=2, valid_prefix_lens=[0], index_offset=int32_max)
    assert i_zero == [[-1]] and v_zero[0][0] < -1e30
    with pytest.raises(ValueError, match="int32 index overflow"):
        reference_streaming_topk([[3.5, 9.0]], k=1, block_size=2, valid_prefix_lens=[2], index_offset=int32_max)

    # C++20 device kernel checks exact same 3 boundary cases!
    driver = (
        f'#include "{tk_proj.kernel_source}"\n'
        "#include <vector>\n"
        "int main() {\n"
        "    float sc[2] = {3.5F, 9.0F};\n"
        "    float ov[1] = {0.0F};\n"
        "    int32_t oi[1] = {-99};\n"
        "    uint32_t st[8] = {};\n"
        "    g_host_blk_num = 1U; g_host_blk_idx = 0U;\n"
        "    // Case 1: valid_len=1 at index_offset=INT32_MAX with row_len=2 -> MUST succeed with index=INT32_MAX!\n"
        "    int32_t vl1[1] = {1};\n"
        "    streaming_topk_kernel(sc, vl1, ov, oi, st, 1U, 2U, 2U, 1U, 2U, 0x7FFFFFFFU, 1U, 1U);\n"
        "    if (st[0] != 0U || oi[0] != 2147483647 || ov[0] != 3.5F) { return 1; }\n"
        "    // Case 2: valid_len=0 at index_offset=INT32_MAX with row_len=2 -> MUST succeed with pad -1!\n"
        "    int32_t vl0[1] = {0};\n"
        "    st[0] = 0U;\n"
        "    streaming_topk_kernel(sc, vl0, ov, oi, st, 1U, 2U, 2U, 1U, 2U, 0x7FFFFFFFU, 1U, 1U);\n"
        "    if (st[0] != 0U || oi[0] != -1) { return 2; }\n"
        "    // Case 3: valid_len=2 at index_offset=INT32_MAX -> MUST report kErrIndexOverflow (1<<1)!\n"
        "    int32_t vl2[1] = {2};\n"
        "    st[0] = 0U;\n"
        "    streaming_topk_kernel(sc, vl2, ov, oi, st, 1U, 2U, 2U, 1U, 2U, 0x7FFFFFFFU, 1U, 1U);\n"
        "    if ((st[0] & (1U << 1U)) == 0U) { return 3; }\n"
        "    return 0;\n"
        "}\n"
    )
    rc, _out, err = _compile_and_run_cpp20(
        tmp_path,
        "r52_topk_overflow",
        driver,
        include_dirs=(inc_dir,),
        extra_flags=("-DMINDIE_HOST_CPP20_SIM",),
    )
    assert rc == 0, f"R52 failed rc={rc} stderr={err}"


@pytest.mark.skipif(_HOST_CXX is None, reason="requires host C++20 compiler")
def test_s06_r2_05_mandatory_split_capacity_and_preclear_validation_cpp20(tmp_path: Path) -> None:
    """R2-05: Mandatory split_slots_capacity (7-arg call rejected at compile) + validate BEFORE clearing any split slot."""
    assert _HOST_CXX is not None
    # 1. Calling produce_paged_tiling_metadata with only 7 args MUST fail to compile (no UINT64_MAX default!).
    bad_7arg = tmp_path / "r2_05_7arg_reject.cpp"
    bad_7arg.write_text(
        '#include "a5_tiling_meta.hpp"\n'
        "int main() {\n"
        "    using namespace mindie_kernel::tiling_meta;\n"
        "    PagedAttnFixedDescriptor f{};\n"
        "    PagedAttnDynamicInputHeader h{};\n"
        "    PagedAttnSplitSlot s[1]{};\n"
        "    PerLaneStatusSlot l[1]{};\n"
        "    return static_cast<int>(produce_paged_tiling_metadata(f, h, nullptr, s, l, 0U, 1U));\n"
        "}\n",
        encoding="utf-8",
    )
    comp = run_owned(
        ProcessSpec(
            (
                _HOST_CXX,
                "-std=c++20",
                "-I",
                str(native_source_dir()),
                str(bad_7arg),
                "-o",
                str(tmp_path / "r2_05_7arg_reject"),
            ),
            Deadline.from_timeout(30),
            cwd=tmp_path,
        )
    )
    assert comp.exit_code != 0, "7-arg produce_paged_tiling_metadata MUST fail to compile after R2-05"

    # 2. Malformed descriptor with small buffer & canary guards performs ZERO OOB writes (and zero writes at all!).
    code = r"""
#include "a5_tiling_meta.hpp"
#include <cstring>
#include <vector>

using namespace mindie_kernel::tiling_meta;

int main() {
    // Case A: Malformed descriptor (abi_version=99) claiming max_rows=2, max_splits=2 (4 slots)
    // passed with a 1-slot buffer followed by 3 canary slots -> ZERO bytes touched in ANY slot!
    PagedAttnFixedDescriptor bad_abi{};
    bad_abi.abi_version = 99U;
    bad_abi.max_rows = 2U;
    bad_abi.max_splits = 2U;
    bad_abi.max_pages_per_row = 4U;
    bad_abi.page_size = 2U;
    bad_abi.head_dim_elems = 8U;
    bad_abi.kv_v_offset_bytes = 64U;
    bad_abi.page_payload_bytes = 128U;
    bad_abi.kv_page_stride_bytes = 128U;
    bad_abi.kv_alloc_bytes = 512ULL;
    bad_abi.status_lane_capacity = 1U;

    PagedAttnDynamicInputHeader hdr{7ULL, 1ULL, 1ULL, 1ULL, 7ULL, 1ULL};
    PagedAttnDynamicRowInput row{1, 4, 0, 0, 1};
    PagedAttnSplitSlot guarded_slots[4]{};
    std::memset(guarded_slots, 0xA5, sizeof(guarded_slots));
    PagedAttnSplitSlot expected_guard[4]{};
    std::memset(expected_guard, 0xA5, sizeof(expected_guard));
    PerLaneStatusSlot lane[1]{};

    const uint32_t err_a = produce_paged_tiling_metadata(
        bad_abi, hdr, &row, guarded_slots, lane, 0U, 1U, 1ULL
    );
    if (err_a == kStatusOk || lane[0].err_mask == kStatusOk) { return 1; }
    if (std::memcmp(guarded_slots, expected_guard, sizeof(guarded_slots)) != 0) { return 2; }

    // Case B: Malformed descriptor with sufficient capacity=4 still MUST NOT clear slots on fixed.validate() failure!
    const uint32_t err_b = produce_paged_tiling_metadata(
        bad_abi, hdr, &row, guarded_slots, lane, 0U, 1U, 4ULL
    );
    if (err_b == kStatusOk) { return 3; }
    if (std::memcmp(guarded_slots, expected_guard, sizeof(guarded_slots)) != 0) { return 4; }

    // Case C: Checked byte-extent overflow (max_rows * max_splits * 64 > UINT64_MAX) MUST reject with zero writes!
    PagedAttnFixedDescriptor huge = bad_abi;
    huge.abi_version = kPagedTilingAbiVersion;
    huge.max_rows = 0xFFFFFFFFU;
    huge.max_splits = 0xFFFFFFFFU;
    uint64_t overflow_bytes = 0ULL;
    if (huge.checked_split_slots_bytes(&overflow_bytes)) { return 5; }
    if (huge.validate(1U) == kStatusOk) { return 6; }
    const uint32_t err_c = produce_paged_tiling_metadata(
        huge, hdr, &row, guarded_slots, lane, 0U, 1U, 4ULL
    );
    if (err_c == kStatusOk) { return 7; }
    if (std::memcmp(guarded_slots, expected_guard, sizeof(guarded_slots)) != 0) { return 8; }

    // Case D: Valid descriptor with split_slots_capacity=1 (< 4 required) rejects BEFORE touching guarded_slots[1..3]!
    PagedAttnFixedDescriptor valid = bad_abi;
    valid.abi_version = kPagedTilingAbiVersion;
    const uint32_t err_d = produce_paged_tiling_metadata(
        valid, hdr, &row, guarded_slots, lane, 0U, 1U, 1ULL
    );
    if (err_d != kErrInvalidArgs) { return 9; }
    if (std::memcmp(guarded_slots, expected_guard, sizeof(guarded_slots)) != 0) { return 10; }
    return 0;
}
"""
    rc, _out, err = _compile_and_run_cpp20(tmp_path, "r2_05_preclear_veto", code, include_dirs=(native_source_dir(),))
    assert rc == 0, f"R2-05 failed rc={rc} stderr={err}"


def test_s06_r2_27_mandatory_callbacks_reuse_payload_and_runtime_wiring(tmp_path: Path) -> None:
    """R2-27: Mandatory wait/submit callbacks, real REUSE payload delivery, and generated paged_gather_attn runtime wiring."""
    region, _ = _make_s06_region_and_binding(region_id="attn_r2_27", launch_budget=1)
    dispatches = (BlockKernelDispatch(name="paged_gather_attn_kernel", role=DispatchRole.CORE),)
    overheads = (
        OverheadDispatchAccounting(
            kind="metadata_produce",
            dispatch_name="paged_gather_attn_kernel",
            role=DispatchRole.CORE,
            physical_launches=0,
            measured_us=8.0,
            fused_into_kernel="paged_gather_attn_kernel",
        ),
    )
    reg = SparseSnapshotRegistry()
    key = SparseSnapshotKeyContract(
        request_or_prefix_id="req-r2-27",
        seq_generation=1,
        page_table_digest="pt-r2-27",
        kv_content_generation=1,
        scale_generation=1,
        selection_order_digest="ord-r2-27",
        effective_len=64,
        layout="nz",
        dtype="fp16",
        device_id=0,
        slot_id=2,
    )

    # 1. Omitting wait_metadata_ready or submit_consumer raises TypeError; passing None raises ValueError.
    with pytest.raises(TypeError):
        dispatch_tiling_v2_step(  # type: ignore[call-arg]
            region_spec=region,
            sublayer_kind="sequence_mixing",
            dispatches=dispatches,
            overhead_items=overheads,
            snapshot_key=key,
            registry=reg,
            epoch=1,
            active_rows=1,
            ready_event_seq=1,
            metadata_ready_confirmed=True,
            expected_status_ptr=0x4000,
            expected_addr_gen=1,
        )
    with pytest.raises(ValueError, match="wait_metadata_ready"):
        dispatch_tiling_v2_step(
            region_spec=region,
            sublayer_kind="sequence_mixing",
            dispatches=dispatches,
            overhead_items=overheads,
            snapshot_key=key,
            registry=reg,
            epoch=1,
            active_rows=1,
            ready_event_seq=1,
            metadata_ready_confirmed=True,
            expected_status_ptr=0x4000,
            expected_addr_gen=1,
            wait_metadata_ready=None,  # type: ignore[arg-type]
            submit_consumer=lambda *_a: None,  # type: ignore[arg-type,return-value]
        )
    with pytest.raises(ValueError, match="submit_consumer"):
        dispatch_tiling_v2_step(
            region_spec=region,
            sublayer_kind="sequence_mixing",
            dispatches=dispatches,
            overhead_items=overheads,
            snapshot_key=key,
            registry=reg,
            epoch=1,
            active_rows=1,
            ready_event_seq=1,
            metadata_ready_confirmed=True,
            expected_status_ptr=0x4000,
            expected_addr_gen=1,
            wait_metadata_ready=lambda _s: None,
            submit_consumer=None,  # type: ignore[arg-type]
        )

    # 2. FIRST consumer returning produced_snapshot_payload=None MUST fail closed without publishing!
    obs_one = (
        ObservedKernelRecord(
            name="paged_gather_attn_kernel",
            kernel_type="AI_VECTOR_CORE",
            core_type="AIV",
            start_ns=100,
            duration_us=105.0,
            region_id="attn_r2_27",
        ),
    )
    r_no_payload = dispatch_tiling_v2_step(
        region_spec=region,
        sublayer_kind="sequence_mixing",
        dispatches=dispatches,
        overhead_items=overheads,
        snapshot_key=key,
        registry=reg,
        epoch=1,
        active_rows=1,
        ready_event_seq=1,
        metadata_ready_confirmed=True,
        expected_status_ptr=0x4000,
        expected_addr_gen=1,
        wait_metadata_ready=lambda _s: None,
        submit_consumer=lambda _hdr, _mode, _cached: ConsumerExecutionOutcome(
            status_lanes=(PerLaneStatusSlotRecord(0, 0, 0xFFFFFFFF, 1, True),),
            actual_status_ptr=0x4000,
            actual_addr_gen=1,
            observed_kernels=obs_one,
            produced_snapshot_payload=None,
            core_us=95.0,
            total_layer_us=105.0,
        ),
    )
    assert r_no_payload.passed is False and any("publication" in r for r in r_no_payload.failure_reasons)
    hit_after_fail, payload_after_fail, reason_after_fail = reg.lookup(key)
    assert hit_after_fail is False and payload_after_fail is None and reason_after_fail == "miss_empty"

    # 3. End-to-end wiring via generated paged_gather_attn/verify_ref.py:dispatch_paged_gather_step!
    paged_proj = generate_motif_project(MotifKind.PAGED_GATHER_ATTN, tmp_path / "r2_27_paged", sku="Ascend950DT_9582")
    spec = importlib.util.spec_from_file_location("r2_27_paged_ref", paged_proj.out_dir / "verify_ref.py")
    assert spec is not None and spec.loader is not None
    paged_ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(paged_ref)

    class _DevStatus:
        def __init__(self, lanes: int, ptr: int) -> None:
            self._ptr = ptr
            self._data = [0] * (lanes * paged_ref.STATUS_LANE_STRIDE_U32)

        def data_ptr(self) -> int:
            return self._ptr

        def numel(self) -> int:
            return len(self._data)

        def cpu(self) -> _DevStatus:
            return self

        def reshape(self, *_shape: object) -> _DevStatus:
            return self

        def tolist(self) -> list[int]:
            return list(self._data)

        def zero_(self) -> None:
            for i in range(len(self._data)):
                self._data[i] = 0

        def set_ok(self, epoch: int) -> None:
            for lane in range(len(self._data) // paged_ref.STATUS_LANE_STRIDE_U32):
                base = lane * paged_ref.STATUS_LANE_STRIDE_U32
                self._data[base] = 0
                self._data[base + 1] = 0xFFFFFFFF
                self._data[base + 2] = epoch & 0xFFFFFFFF
                self._data[base + 3] = (epoch >> 32) & 0xFFFFFFFF
                self._data[base + 4] = lane
                self._data[base + 5] = 1

    class _BoundKernel:
        block_dim = 2

        def __init__(self, status_buf: _DevStatus) -> None:
            self._status = status_buf
            self.calls = 0

        def __call__(self, *args, **kwargs):
            self.calls += 1
            hdr_epoch = int(kwargs.get("epoch_hint", 0))
            self._status.set_ok(hdr_epoch)

    status_buf = _DevStatus(lanes=2, ptr=0x880000)
    kern = _BoundKernel(status_buf)
    reused_seen: list[object] = []
    waited_seqs: list[int] = []
    reg_rt = SparseSnapshotRegistry()

    def _run_step(ep: int, kv_gen: int, ready_seq: int, extra_obs: tuple[ObservedKernelRecord, ...] = ()):
        k_cur = SparseSnapshotKeyContract(
            request_or_prefix_id="req-rt-27",
            seq_generation=1,
            page_table_digest="same-addr-0x99000",
            kv_content_generation=kv_gen,
            scale_generation=1,
            selection_order_digest="ord-rt",
            effective_len=64,
            layout="nz",
            dtype="fp16",
            device_id=0,
            slot_id=2,
        )
        return paged_ref.dispatch_paged_gather_step(
            kern,
            region_spec=region,
            snapshot_key=k_cur,
            registry=reg_rt,
            num_pages=4,
            page_size=2,
            head_dim=8,
            page_table=[[0, 1], [2, 3]],
            status_out=status_buf,
            launch_kwargs={"block_dim": 2, "status_lane_capacity": 2, "epoch_hint": ep},
            epoch=ep,
            active_rows=2,
            expected_addr_gen=1,
            actual_addr_gen=1,
            metadata_ready_event_seq=ready_seq,
            metadata_ready_confirmed=True,
            wait_metadata_ready=waited_seqs.append,
            dispatches=dispatches,
            overhead_items=overheads,
            reuse_timing=(140.0, 40.0, 100.0, 2),
            build_snapshot_payload=lambda hdr_b: {"packed_splits_epoch": decode_paged_dynamic_header(hdr_b)["epoch"], "kv_gen": kv_gen},
            on_reuse_snapshot=lambda cached, _hdr_b: reused_seen.append(cached),
            extra_observed_kernels=extra_obs,
        )

    res1 = _run_step(1, 1, 11)
    assert res1.passed is True and res1.snapshot_mode == "first" and res1.observed_physical_launches == 1
    assert waited_seqs == [11] and kern.calls == 1 and res1.published_snapshot_payload == {"packed_splits_epoch": 1, "kv_gen": 1}

    res2 = _run_step(2, 1, 12)
    assert res2.passed is True and res2.snapshot_mode == "reuse" and res2.snapshot_lookup_reason == "hit"
    assert res2.observed_physical_launches == 1 and len(reused_seen) == 1
    assert reused_seen[0] == res1.published_snapshot_payload and res2.consumed_snapshot_payload == res1.published_snapshot_payload

    res3 = _run_step(3, 2, 13)
    assert res3.passed is True and res3.snapshot_mode == "first" and res3.snapshot_lookup_reason == "invalidated_inplace_overwrite"
    assert res3.published_snapshot_payload == {"packed_splits_epoch": 3, "kv_gen": 2}

    res4_excess = _run_step(
        4,
        2,
        14,
        extra_obs=(
            ObservedKernelRecord(
                name="unbudgeted_helper_kernel",
                kernel_type="AI_VECTOR_CORE",
                core_type="AIV",
                start_ns=5000,
                duration_us=12.0,
                region_id="attn_r2_27",
            ),
        ),
    )
    assert res4_excess.passed is False and res4_excess.observed_physical_launches == 2
    assert res4_excess.overhead_report is not None and res4_excess.overhead_report.launch_status is MatchStatus.EXCESS


def test_s06_r2_28_capability_contract_and_poisoned_check_recomputation_veto(tmp_path: Path) -> None:
    """R2-28: Immutable capability contracts + recomputed raw-sample PoisonedBufferInitCheck veto (zero forged booleans)."""
    elf_a = tmp_path / "r2_28_base.elf"
    elf_b = tmp_path / "r2_28_abl.elf"
    elf_a.write_bytes(b"\x7fELF_R2_28_BASE")
    elf_b.write_bytes(b"\x7fELF_R2_28_ABLT")

    # 1. DROPPABLE_PIPE_CAPABILITIES is immutable and enforces exact droppable pipes for known variants.
    with pytest.raises(TypeError):
        DROPPABLE_PIPE_CAPABILITIES["fake"] = VariantPipeAblationCapability("fake", ("vec",))  # type: ignore[index]

    base_m = (
        metric_from_number("aiv_vec_ratio", 0.55, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="test"),
        metric_from_number("aiv_mte2_ratio", 0.42, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="test"),
        metric_from_number("aiv_mte3_ratio", 0.31, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="test"),
    )
    abl_ok = (
        metric_from_number("aiv_vec_ratio", 0.0, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="test"),
        metric_from_number("aiv_mte2_ratio", 0.40, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="test"),
        metric_from_number("aiv_mte3_ratio", 0.29, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="test"),
    )
    # Shrinking declared_droppable_pipes for known variant 'a5_regbase_vector' fails closed!
    ver_shrunk = verify_pipe_ablation_pair(
        variant_name="a5_regbase_vector",
        dropped_pipe="vec",
        declared_droppable_pipes=("mte2", "vec"),
        baseline_elf=elf_a,
        ablated_elf=elf_b,
        baseline_metrics=base_m,
        ablated_metrics=abl_ok,
        ablated_output_samples=(0.0, 0.0),
    )
    assert ver_shrunk.passed is False
    assert any("immutable capability contract" in r for r in ver_shrunk.failure_reasons)

    # Non-applicable pipes (e.g. 'cube' on AIV-only variant) pass when inactive (0 / unobserved) in baseline,
    # but MUST FAIL CLOSED if baseline actually observed positive activity on that pipe!
    base_with_zero_cube = (
        *base_m,
        metric_from_number("aic_mac_ratio", 0.0, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="test"),
    )
    ver_non_app_ok = verify_pipe_ablation_pair(
        variant_name="a5_regbase_vector",
        dropped_pipe="vec",
        declared_droppable_pipes=("mte2", "vec", "mte3"),
        baseline_elf=elf_a,
        ablated_elf=elf_b,
        baseline_metrics=base_with_zero_cube,
        ablated_metrics=abl_ok,
        ablated_output_samples=(0.0, 0.0),
    )
    assert ver_non_app_ok.passed is True and ver_non_app_ok.downstream_preserved is True

    base_with_active_cube = (
        *base_m,
        metric_from_number("aic_mac_ratio", 0.10, source="msprof", tool_version="9.3", raw_unit="ratio", normalized_unit="ratio", sampling_scope="test"),
    )
    ver_active_non_app = verify_pipe_ablation_pair(
        variant_name="a5_regbase_vector",
        dropped_pipe="vec",
        declared_droppable_pipes=("mte2", "vec", "mte3"),
        baseline_elf=elf_a,
        ablated_elf=elf_b,
        baseline_metrics=base_with_active_cube,
        ablated_metrics=abl_ok,
        ablated_output_samples=(0.0, 0.0),
    )
    assert ver_active_non_app.passed is False and ver_active_non_app.downstream_preserved is False
    assert any("refusing to waive active downstream pipe" in r for r in ver_active_non_app.failure_reasons)

    # Custom permissive capability= MUST NOT override registered DROPPABLE_PIPE_CAPABILITIES["a5_regbase_vector"]!
    permissive_override = VariantPipeAblationCapability(
        variant_name="a5_regbase_vector",
        droppable_pipes=("mte2", "vec"),
        non_applicable_pipes=("cube", "fixpipe", "mte3"),
    )
    ver_override = verify_pipe_ablation_pair(
        variant_name="a5_regbase_vector",
        dropped_pipe="vec",
        declared_droppable_pipes=("mte2", "vec"),
        baseline_elf=elf_a,
        ablated_elf=elf_b,
        baseline_metrics=base_m,
        ablated_metrics=abl_ok[:2],  # omits active aiv_mte3_ratio!
        ablated_output_samples=(0.0, 0.0),
        capability=permissive_override,
    )
    assert ver_override.passed is False and ver_override.downstream_preserved is False
    assert any("cannot override registered immutable capability contract" in r for r in ver_override.failure_reasons)
    assert any("incomplete qualification" in r for r in ver_override.failure_reasons)

    # Unregistered variant CANNOT waive an actually-active downstream pipe via custom capability.non_applicable_pipes!
    custom_waive_cap = VariantPipeAblationCapability(
        variant_name="custom_unregistered_kernel",
        droppable_pipes=("mte2", "vec"),
        non_applicable_pipes=("mte3",),
    )
    ver_custom_waive = verify_pipe_ablation_pair(
        variant_name="custom_unregistered_kernel",
        dropped_pipe="vec",
        declared_droppable_pipes=("mte2", "vec"),
        baseline_elf=elf_a,
        ablated_elf=elf_b,
        baseline_metrics=base_m,
        ablated_metrics=abl_ok[:2],  # active aiv_mte3_ratio omitted!
        ablated_output_samples=(0.0, 0.0),
        capability=custom_waive_cap,
    )
    assert ver_custom_waive.passed is False and ver_custom_waive.downstream_preserved is False
    assert any("refusing to waive active downstream pipe" in r for r in ver_custom_waive.failure_reasons)

    # Unregistered variant CANNOT evade downstream check by omitting an active pipe from declared_droppable_pipes!
    ver_unreg_evade = verify_pipe_ablation_pair(
        variant_name="custom_unregistered_kernel",
        dropped_pipe="vec",
        declared_droppable_pipes=("mte2", "vec"),
        baseline_elf=elf_a,
        ablated_elf=elf_b,
        baseline_metrics=base_m,
        ablated_metrics=abl_ok[:2],  # omits active aiv_mte3_ratio!
        ablated_output_samples=(0.0, 0.0),
    )
    assert ver_unreg_evade.passed is False and ver_unreg_evade.downstream_preserved is False
    assert any("incomplete qualification" in r for r in ver_unreg_evade.failure_reasons)

    # 2. Forging PoisonedBufferInitCheck(passed=True) without raw samples or with contradictory samples MUST fail!
    with pytest.raises(ValueError, match="without raw observed_samples"):
        PoisonedBufferInitCheck(
            poison_sentinel=float("nan"),
            total_elements=4,
            nonfinite_count=0,
            unchanged_poison_count=0,
            mismatched_expected_count=0,
            passed=True,
            reason="forged",
        )
    with pytest.raises(ValueError, match="disagree with recomputed"):
        PoisonedBufferInitCheck(
            poison_sentinel=float("nan"),
            total_elements=2,
            nonfinite_count=0,
            unchanged_poison_count=0,
            mismatched_expected_count=0,
            passed=True,
            reason="forged",
            observed_samples=(float("nan"), 0.0),
        )

    # 3. Passing a valid terminal-store check under a non-terminal 'vec' drop (or different sentinel) MUST fail recomputation!
    term_check = verify_terminal_store_ablation_buffer((float("nan"), float("nan")), poison_sentinel=float("nan"))
    assert term_check.passed is True
    ver_wrong_mode = verify_pipe_ablation_pair(
        variant_name="a5_regbase_vector",
        dropped_pipe="vec",
        declared_droppable_pipes=("mte2", "vec", "mte3"),
        baseline_elf=elf_a,
        ablated_elf=elf_b,
        baseline_metrics=base_m,
        ablated_metrics=abl_ok,
        downstream_init_check=term_check,
    )
    assert ver_wrong_mode.passed is False and ver_wrong_mode.downstream_initialized_verified is False

    # Passing a check verified under NaN sentinel when actual poison_sentinel is -999.0 MUST fail recomputation!
    nan_chk = verify_poisoned_buffer_initialization((-999.0, -999.0), poison_sentinel=float("nan"))
    assert nan_chk.passed is True
    ver_wrong_sentinel = verify_pipe_ablation_pair(
        variant_name="a5_regbase_vector",
        dropped_pipe="vec",
        declared_droppable_pipes=("mte2", "vec", "mte3"),
        baseline_elf=elf_a,
        ablated_elf=elf_b,
        baseline_metrics=base_m,
        ablated_metrics=abl_ok,
        downstream_init_check=nan_chk,
        poison_sentinel=-999.0,
    )
    assert ver_wrong_sentinel.passed is False and ver_wrong_sentinel.downstream_initialized_verified is False

    # Conflicting downstream_init_check vs ablated_output_samples MUST fail closed!
    good_chk = verify_poisoned_buffer_initialization((0.0, 0.0), poison_sentinel=float("nan"))
    ver_conflict = verify_pipe_ablation_pair(
        variant_name="a5_regbase_vector",
        dropped_pipe="vec",
        declared_droppable_pipes=("mte2", "vec", "mte3"),
        baseline_elf=elf_a,
        ablated_elf=elf_b,
        baseline_metrics=base_m,
        ablated_metrics=abl_ok,
        downstream_init_check=good_chk,
        ablated_output_samples=(1.0, 1.0),
    )
    assert ver_conflict.passed is False and ver_conflict.downstream_initialized_verified is False
    assert any("disagrees with ablated_output_samples" in r for r in ver_conflict.failure_reasons)
