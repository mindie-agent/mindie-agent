# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Fast (<90s/test) live Ascend A5 (`Ascend950DT_9582`) hardware tests for Slice 06.

Run on a leased A5 die via:
    python3 scripts/ci/run_live_npu_pytest.py --host a5-dev \\
        --container freyfwt-nightly-a5-20261208 --count 1 \\
        --expected-sku Ascend950DT_9582 --expected-topology 1die \\
        -- tests/kernel/test_s06_primitives_live_npu.py -v
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.contracts.kernel import (
    KERNEL_CODEC,
    Access,
    BlockKernelDispatch,
    BuildMode,
    DispatchRole,
    FieldKind,
    KernelBackend,
    Parameter,
    ParameterABI,
    Port,
    RegionSpec,
    Role,
)
from mindie_agent.contracts.reconciliation import ExpectedRegionSpec
from mindie_agent.contracts.tiling_meta import OverheadDispatchAccounting, SparseSnapshotKeyContract
from mindie_agent.kernel.build import BuildRequest, compile_device, detect_sdk_identity
from mindie_agent.kernel.general_templates import (
    reference_fused_transform,
    reference_moe_route_permute,
    reference_multi_stream_residual,
    reference_streaming_topk,
)
from mindie_agent.kernel.motif_generator import MotifKind, generate_motif_project
from mindie_agent.kernel.target_kit.direct_elf_harness import (
    compile_native_launcher,
    load_direct_elf_kernel,
    native_source_dir,
)
from mindie_agent.kernel.target_kit.hw_probe import (
    capture_npu_smi_usage_snapshot,
    check_independent_timing,
    parse_msprof_op_summary_counters,
    probe_hw_observation_capabilities,
    verify_hardware_path_execution,
    verify_pipe_ablation_pair,
)
from mindie_agent.kernel.tiling_meta import (
    SparseSnapshotRegistry,
    decode_paged_split_slot,
    decode_per_lane_status_buffer,
    reduce_lane_status_or,
)
from tests.conftest import record_live_npu_case_evidence

_LIVE = os.environ.get("MINDIE_LIVE_NPU") == "1"


def _leased_physical_die_id() -> int:
    raw = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0").strip()
    first = raw.split(",")[0].strip() if raw else "0"
    return int(first) if first.isdecimal() else 0


def _capture_pipe_utilization_op_summary(prof_dir: Path, run_body: Callable[[], None]) -> str:
    """Collect real Ascend PipeUtilization op_summary*.csv via torch_npu.profiler."""
    import torch
    import torch_npu

    prof_dir.mkdir(parents=True, exist_ok=True)
    profiler = torch_npu.profiler
    with profiler.profile(
        activities=[profiler.ProfilerActivity.NPU],
        experimental_config=profiler._ExperimentalConfig(
            profiler_level=profiler.ProfilerLevel.Level1,
            aic_metrics=profiler.AiCMetrics.PipeUtilization,
            data_simplification=False,
        ),
        schedule=profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
        on_trace_ready=profiler.tensorboard_trace_handler(str(prof_dir)),
    ) as capture:
        run_body()
        torch.npu.synchronize()
        capture.step()
    csvs = sorted(prof_dir.rglob("op_summary*.csv"))
    if not csvs:
        csvs = sorted(prof_dir.rglob("kernel_details*.csv"))
    assert csvs, f"expected torch_npu.profiler PipeUtilization op_summary/kernel_details CSV under {prof_dir}"
    return csvs[0].read_text(encoding="utf-8", errors="replace")


def _load_py_module(path: Path, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.live_npu
@pytest.mark.skipif(not _LIVE, reason="Set MINDIE_LIVE_NPU=1 on a leased Ascend A5 NPU target")
@pytest.mark.case_timeout(85)
def test_live_s06_hw_probe_and_real_cube_fixpipe_tilelang(tmp_path: Path, request: pytest.FixtureRequest) -> None:
    """R2-26: Verify hw_probe, real TileLang Cube+Fixpipe execution, and real L1 resident KEEP_A/KEEP_B vs NO_KEEP MTE2 counter delta."""
    import torch
    import torch_npu  # noqa: F401

    assert torch.npu.is_available()

    # 1. Live capability probe + npu-smi usage snapshot on leased physical die.
    caps = probe_hw_observation_capabilities()
    assert caps.can_capture_smi_usage is True
    assert caps.can_capture_pipe_counters is True
    snap = capture_npu_smi_usage_snapshot(device_id=_leased_physical_die_id())
    assert snap.device_id == _leased_physical_die_id()

    # 2. Generate & compile real TileLang BF16 Cube GEMM + 3 L1 resident panel comparison kernels on Ascend950DT_9582.
    tl_dir = tmp_path / "tl_cube_live"
    tl_res = generate_motif_project(
        MotifKind.MIX_1C2V_GEMM_EPILOGUE,
        tl_dir,
        sku="Ascend950DT_9582",
        backend=KernelBackend.TILELANG,
    )
    tl_mod = _load_py_module(tl_res.kernel_source, "s06_live_tl_cube_mod")
    cfg = tl_mod.TileLangGemmConfig(m=256, n=256, k=256, block_m=128, block_n=128, k_l1=64)
    # Isolate TileLang's internal `tl_kernel-*` compile scratch dirs under tmp_path (zero $TMPDIR leaks!).
    tl_tmp = tmp_path / "tl_compile_tmp"
    tl_tmp.mkdir(parents=True, exist_ok=True)
    saved_tmp_env = {k: os.environ.get(k) for k in ("TMPDIR", "TEMP", "TMP")}
    saved_tempdir = tempfile.tempdir
    try:
        for k in saved_tmp_env:
            os.environ[k] = str(tl_tmp)
        tempfile.tempdir = str(tl_tmp)
        gemm_fn, meta = tl_mod.build_tilelang_gemm(cfg)

        # R2-26: Real target-native A5 TileLang L1 resident panel comparison on identical (2048, 64) @ (64, 2048) BF16 GEMM.
        # Write the 3 TileLang kernels in a standalone module (no PEP 563 deferred annotations) under tmp_path:
        #   - NO_KEEP reloads BOTH A and B tiles into L1 every iteration (32 GM->L1 transfers / core).
        #   - KEEP_A pins A tile in L1 across all 16 N tiles (17 GM->L1 transfers / core, 46.9% fewer MTE2 bytes).
        #   - KEEP_B pins B tile in L1 across all 16 M tiles (17 GM->L1 transfers / core, 46.9% fewer MTE2 bytes).
        res_tl_path = tmp_path / "tl_l1_residency_kernels.py"
        res_tl_path.write_text(
            "import tilelang\n"
            "import tilelang.ascend.language as T\n\n"
            "RES_M, RES_N, RES_K = 2048, 2048, 64\n"
            "BM, BN, BK = 128, 128, 64\n"
            "M_TILES = RES_M // BM\n"
            "N_TILES = RES_N // BN\n\n"
            "def build_residency_kernels():\n"
            "    @tilelang.jit(out_idx=[-1], target='ascend')\n"
            "    def _build_no_keep():\n"
            "        @T.prim_func\n"
            "        def tl_residency_no_keep_kernel(\n"
            "            A: T.Tensor((RES_M, RES_K), 'bfloat16'),\n"
            "            B: T.Tensor((RES_K, RES_N), 'bfloat16'),\n"
            "            C: T.Tensor((RES_M, RES_N), 'bfloat16'),\n"
            "        ):\n"
            "            with T.Kernel(M_TILES) as cid:\n"
            "                a_l1 = T.alloc_l1((BM, BK), 'bfloat16')\n"
            "                b_l1 = T.alloc_l1((BK, BN), 'bfloat16')\n"
            "                a_l0 = T.alloc_l0a((BM, BK), 'bfloat16')\n"
            "                b_l0 = T.alloc_l0b((BK, BN), 'bfloat16')\n"
            "                c_l0c = T.alloc_l0c((BM, BN), 'float32')\n"
            "                for j in T.serial(N_TILES):\n"
            "                    T.copy(A[cid * BM : (cid + 1) * BM, 0:BK], a_l1)\n"
            "                    T.copy(B[0:BK, j * BN : (j + 1) * BN], b_l1)\n"
            "                    T.copy(a_l1, a_l0)\n"
            "                    T.copy(b_l1, b_l0)\n"
            "                    T.gemm(a_l0, b_l0, c_l0c, clear_accum=True)\n"
            "                    T.copy(c_l0c, C[cid * BM : (cid + 1) * BM, j * BN : (j + 1) * BN])\n"
            "        return tl_residency_no_keep_kernel\n\n"
            "    @tilelang.jit(out_idx=[-1], target='ascend')\n"
            "    def _build_keep_a():\n"
            "        @T.prim_func\n"
            "        def tl_residency_keep_a_kernel(\n"
            "            A: T.Tensor((RES_M, RES_K), 'bfloat16'),\n"
            "            B: T.Tensor((RES_K, RES_N), 'bfloat16'),\n"
            "            C: T.Tensor((RES_M, RES_N), 'bfloat16'),\n"
            "        ):\n"
            "            with T.Kernel(M_TILES) as cid:\n"
            "                a_l1 = T.alloc_l1((BM, BK), 'bfloat16')\n"
            "                b_l1 = T.alloc_l1((BK, BN), 'bfloat16')\n"
            "                a_l0 = T.alloc_l0a((BM, BK), 'bfloat16')\n"
            "                b_l0 = T.alloc_l0b((BK, BN), 'bfloat16')\n"
            "                c_l0c = T.alloc_l0c((BM, BN), 'float32')\n"
            "                T.copy(A[cid * BM : (cid + 1) * BM, 0:BK], a_l1)\n"
            "                for j in T.serial(N_TILES):\n"
            "                    T.copy(B[0:BK, j * BN : (j + 1) * BN], b_l1)\n"
            "                    T.copy(a_l1, a_l0)\n"
            "                    T.copy(b_l1, b_l0)\n"
            "                    T.gemm(a_l0, b_l0, c_l0c, clear_accum=True)\n"
            "                    T.copy(c_l0c, C[cid * BM : (cid + 1) * BM, j * BN : (j + 1) * BN])\n"
            "        return tl_residency_keep_a_kernel\n\n"
            "    @tilelang.jit(out_idx=[-1], target='ascend')\n"
            "    def _build_keep_b():\n"
            "        @T.prim_func\n"
            "        def tl_residency_keep_b_kernel(\n"
            "            A: T.Tensor((RES_M, RES_K), 'bfloat16'),\n"
            "            B: T.Tensor((RES_K, RES_N), 'bfloat16'),\n"
            "            C: T.Tensor((RES_M, RES_N), 'bfloat16'),\n"
            "        ):\n"
            "            with T.Kernel(N_TILES) as cid:\n"
            "                a_l1 = T.alloc_l1((BM, BK), 'bfloat16')\n"
            "                b_l1 = T.alloc_l1((BK, BN), 'bfloat16')\n"
            "                a_l0 = T.alloc_l0a((BM, BK), 'bfloat16')\n"
            "                b_l0 = T.alloc_l0b((BK, BN), 'bfloat16')\n"
            "                c_l0c = T.alloc_l0c((BM, BN), 'float32')\n"
            "                T.copy(B[0:BK, cid * BN : (cid + 1) * BN], b_l1)\n"
            "                for i in T.serial(M_TILES):\n"
            "                    T.copy(A[i * BM : (i + 1) * BM, 0:BK], a_l1)\n"
            "                    T.copy(a_l1, a_l0)\n"
            "                    T.copy(b_l1, b_l0)\n"
            "                    T.gemm(a_l0, b_l0, c_l0c, clear_accum=True)\n"
            "                    T.copy(c_l0c, C[i * BM : (i + 1) * BM, cid * BN : (cid + 1) * BN])\n"
            "        return tl_residency_keep_b_kernel\n\n"
            "    return _build_no_keep(), _build_keep_a(), _build_keep_b()\n",
            encoding="utf-8",
        )
        res_tl_mod = _load_py_module(res_tl_path, "s06_live_tl_residency_mod")
        res_no_keep_fn, res_keep_a_fn, res_keep_b_fn = res_tl_mod.build_residency_kernels()
    finally:
        for k, v in saved_tmp_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        tempfile.tempdir = saved_tempdir
    assert meta["backend"] == "tilelang" and meta["sku"] == "Ascend950DT_9582"

    torch.manual_seed(0)
    a = (torch.randn((256, 256), device="npu", dtype=torch.bfloat16) * 0.25).contiguous()
    b = (torch.randn((256, 256), device="npu", dtype=torch.bfloat16) * 0.25).contiguous()
    # Warmup & numerical parity against FP32 reference.
    c_out = gemm_fn(a, b)
    torch.npu.synchronize()
    c_ref = torch.matmul(a.float(), b.float()).to(torch.bfloat16)
    max_abs = float((c_out.float() - c_ref.float()).abs().max().item())
    assert math.isfinite(max_abs) and max_abs < 5e-2, f"TileLang Cube GEMM parity failed: max_abs={max_abs}"

    # 3. Independent UNINSTRUMENTED device-event timing (strictly separate from counter capture run!).
    samples_us: list[float] = []
    for _ in range(5):
        ev0 = torch.npu.Event(enable_timing=True)
        ev1 = torch.npu.Event(enable_timing=True)
        ev0.record()
        _ = gemm_fn(a, b)
        ev1.record()
        torch.npu.synchronize()
        samples_us.append(float(ev0.elapsed_time(ev1)) * 1000.0)
    timing_ok = check_independent_timing(uninstrumented_samples_us=samples_us, shares_raw_run=False, min_samples=3)
    assert timing_ok.timing_valid is True and timing_ok.uninstrumented_p50_us > 0.0
    timing_bad = check_independent_timing(uninstrumented_samples_us=samples_us, shares_raw_run=True, min_samples=3)
    assert timing_bad.timing_valid is False

    # 4. Separate hardware PipeUtilization counter capture confirming real Cube MMA + Fixpipe execution!
    csv_text = _capture_pipe_utilization_op_summary(
        tmp_path / "prof_tl_cube",
        lambda: [gemm_fn(a, b) for _ in range(3)],
    )
    # Match the exact TileLang generated Cube GEMM kernel explicitly (ZERO silent empty-filter fallback!).
    metrics = parse_msprof_op_summary_counters(csv_text, kernel_filter="tilelang_gemm_bf16_kernel")
    assert metrics, f"expected PipeUtilization rows matching 'tilelang_gemm_bf16_kernel'; csv_head={csv_text[:400]!r}"
    metric_names = {m.name for m in metrics}
    req_counters = (
        ("aic_mac_ratio", "aic_fixpipe_ratio")
        if "aic_mac_ratio" in metric_names
        else ("mac_ratio", "fixpipe_ratio")
    )
    hw_ver = verify_hardware_path_execution(
        target_path="a5_tilelang_cube_fixpipe",
        required_counter_names=req_counters,
        runtime_metrics=metrics,
        math_parity_ok=True,
        static_evidence_ok=True,
        static_findings=("tilelang.ascend.language.gemm lowered on Ascend950DT_9582",),
        timing_check=timing_ok,
    )
    assert hw_ver.verdict == "verified", f"expected verified Cube+Fixpipe HW path, got: {hw_ver}; metrics={metrics}"

    # 5. R2-26: Real L1 resident panel comparison (NO_KEEP vs KEEP_A vs KEEP_B) with math parity + measured MTE2 counter delta!
    a_res = (torch.randn((2048, 64), device="npu", dtype=torch.bfloat16) * 0.25).contiguous()
    b_res = (torch.randn((64, 2048), device="npu", dtype=torch.bfloat16) * 0.25).contiguous()
    c_res_ref = torch.matmul(a_res.float(), b_res.float()).to(torch.bfloat16)
    for label, fn in (
        ("no_keep", res_no_keep_fn),
        ("keep_a", res_keep_a_fn),
        ("keep_b", res_keep_b_fn),
    ):
        c_got = fn(a_res, b_res)
        torch.npu.synchronize()
        err = float((c_got.float() - c_res_ref.float()).abs().max().item())
        assert math.isfinite(err) and err < 5e-2, f"L1 residency {label} parity failed: max_abs={err}"

    def _capture_residency_mte2(tag: str, fn: Callable[..., Any], kname: str) -> tuple[float, float, float]:
        csv_r = _capture_pipe_utilization_op_summary(
            tmp_path / f"prof_res_{tag}",
            lambda: [fn(a_res, b_res) for _ in range(5)],
        )
        ms = parse_msprof_op_summary_counters(csv_r, kernel_filter=kname)
        assert ms, f"expected PipeUtilization rows matching {kname!r}; csv_head={csv_r[:400]!r}"
        by_name = {m.name: m for m in ms if m.state == "value" and m.value is not None}
        mac_m = by_name.get("aic_mac_ratio") or by_name.get("mac_ratio")
        mte2_t = by_name.get("aic_mte2_time(us)") or by_name.get("mte2_time(us)")
        mte2_r = by_name.get("aic_mte2_ratio") or by_name.get("mte2_ratio")
        assert mac_m is not None and float(mac_m.value or 0.0) > 0.0, f"{tag} missing positive Cube MAC ratio: {ms}"
        assert mte2_t is not None and float(mte2_t.value or 0.0) > 0.0, f"{tag} missing positive MTE2 time: {ms}"
        return float(mte2_t.value or 0.0), float((mte2_r.value if mte2_r else 0.0) or 0.0), float(mac_m.value or 0.0)

    nk_mte2_us, nk_mte2_ratio, _ = _capture_residency_mte2("no_keep", res_no_keep_fn, "tl_residency_no_keep_kernel")
    ka_mte2_us, ka_mte2_ratio, _ = _capture_residency_mte2("keep_a", res_keep_a_fn, "tl_residency_keep_a_kernel")
    kb_mte2_us, kb_mte2_ratio, _ = _capture_residency_mte2("keep_b", res_keep_b_fn, "tl_residency_keep_b_kernel")
    assert ka_mte2_us < nk_mte2_us, (
        f"R2-26: L1-resident KEEP_A must reduce measured MTE2 refill time vs NO_KEEP "
        f"(keep_a={ka_mte2_us:.3f}us ratio={ka_mte2_ratio:.4f}, no_keep={nk_mte2_us:.3f}us ratio={nk_mte2_ratio:.4f})"
    )
    assert kb_mte2_us < nk_mte2_us, (
        f"R2-26: L1-resident KEEP_B must reduce measured MTE2 refill time vs NO_KEEP "
        f"(keep_b={kb_mte2_us:.3f}us ratio={kb_mte2_ratio:.4f}, no_keep={nk_mte2_us:.3f}us ratio={nk_mte2_ratio:.4f})"
    )

    record_live_npu_case_evidence(request, execution_mode="eager", backend="direct_elf")


@pytest.mark.live_npu
@pytest.mark.skipif(not _LIVE, reason="Set MINDIE_LIVE_NPU=1 on a leased Ascend A5 NPU target")
@pytest.mark.case_timeout(85)
def test_live_s06_device_tiling_dual_core_or_and_5pipe_ablation(tmp_path: Path, request: pytest.FixtureRequest) -> None:
    """Verify ABI v2 dynamic tail clearing, dual-core OR errors in NPUGraph, and real 5-PIPE ablation counter delta."""
    import torch
    import torch_npu  # noqa: F401

    assert torch.npu.is_available()
    sdk = detect_sdk_identity()
    launcher_res = compile_native_launcher(tmp_path / "launcher_out", enable_torch_npu_queue=True)

    # --- Part A: ABI v2 paged_gather_attn dynamic tail clearing + dual-core concurrent OR error inside NPUGraph ---
    paged_dir = tmp_path / "motif_paged_v2"
    paged_res = generate_motif_project(MotifKind.PAGED_GATHER_ATTN, paged_dir, sku="Ascend950DT_9582")
    assert paged_res.abi_path is not None
    paged_abi = KERNEL_CODEC.loads(paged_res.abi_path.read_bytes(), expect=ParameterABI)
    paged_elf = compile_device(
        BuildRequest(
            source=paged_res.kernel_source,
            entries=("paged_gather_attn_kernel",),
            abi=paged_abi,
            mode=BuildMode.RELEASE,
            sdk=sdk,
            sku="Ascend950DT_9582",
            includes=(native_source_dir(),),
        ),
        tmp_path / "paged_cache",
    )
    paged_ref = _load_py_module(paged_dir / "verify_ref.py", "s06_live_paged_v2_ref")
    block_dim = 4
    max_rows, max_splits, pages_per_q, page_size, head_dim, num_pages = 4, 2, 2, 2, 16, 6
    plane_bytes = page_size * head_dim * 4
    payload_bytes = 2 * plane_bytes
    attn_scale = 1.0 / math.sqrt(float(head_dim))

    q_t = torch.linspace(-0.3, 0.4, max_rows * head_dim, device="npu", dtype=torch.float32).reshape(max_rows, head_dim)
    kv_t = torch.linspace(-0.2, 0.5, num_pages * 2 * page_size * head_dim, device="npu", dtype=torch.float32).reshape(
        num_pages, 2 * page_size * head_dim
    )
    sc_t = torch.ones((num_pages, 2), device="npu", dtype=torch.float32)
    pt_ok = torch.tensor([[0, 1], [2, 3], [4, 5], [1, 2]], device="npu", dtype=torch.int32)
    pt_buf = pt_ok.clone()
    hdr_buf = torch.tensor([1, 4, 1, 1, 1, 0], device="npu", dtype=torch.int64)
    tm_ok = torch.tensor(
        [[1, 4, 0, 0, 2], [1, 4, 0, 0, 2], [1, 4, 0, 0, 1], [1, 4, 0, 0, 1]],
        device="npu",
        dtype=torch.int32,
    )
    tm_buf = tm_ok.clone()
    # R15: 64B split slots = 16 uint32 words matching contracts/kernel.py SSOT.
    tout_buf = torch.full(
        (max_rows, max_splits, paged_ref.TILING_SLOT_STRIDE_U32),
        0x7FFFFFFF,
        device="npu",
        dtype=torch.int32,
    )
    out_o = torch.full((max_rows, head_dim), float("nan"), device="npu", dtype=torch.float32)
    out_lse = torch.full((max_rows,), float("nan"), device="npu", dtype=torch.float32)
    status_lanes = torch.zeros((block_dim, 8), device="npu", dtype=torch.int32)

    paged_kernel = load_direct_elf_kernel(
        paged_elf.elf,
        "paged_gather_attn_kernel",
        paged_res.abi_path,
        launcher_so=launcher_res.library_path,
        block_dim=block_dim,
        enable_torch_npu_queue=True,
    )
    try:
        kwargs = {
            "q_gm": q_t.data_ptr(),
            "kv_pool_gm": kv_t.data_ptr(),
            "kv_scale_gm": sc_t.data_ptr(),
            "page_table_gm": pt_buf.data_ptr(),
            "dyn_header_gm": hdr_buf.data_ptr(),
            "tiling_meta_gm": tm_buf.data_ptr(),
            "tiling_out_gm": tout_buf.data_ptr(),
            "out_o_gm": out_o.data_ptr(),
            "out_lse_gm": out_lse.data_ptr(),
            "cycle_ring_gm": 0,
            "status_out_gm": status_lanes.data_ptr(),
            "kv_page_stride_bytes": payload_bytes,
            "kv_alloc_bytes": kv_t.numel() * 4,
            "kv_scale_alloc_bytes": sc_t.numel() * 4,
            "abi_version": 2,
            "slot_id": 0,
            "max_rows": max_rows,
            "max_splits": max_splits,
            "pages_per_query": pages_per_q,
            "page_size": page_size,
            "page_payload_bytes": payload_bytes,
            "kv_v_offset_bytes": plane_bytes,
            "status_lane_capacity": block_dim,
            "emit_partial_lse": 1,
            "ring_capacity": 0,
            "head_dim_elems": head_dim,
            "attn_scale": attn_scale,
            "causal_mask_enable": 0,
        }
        # Capture pure graph-internal submission on a dedicated non-default stream enforcing in-graph
        # metadata-ready event record/wait + header snapshot (ZERO host sync, valid ACLGraph event record!).
        cap_hdr_snap = paged_ref.unpack_dynamic_header(
            paged_ref.pack_dynamic_header(
                epoch=1,
                active_rows=4,
                kv_content_gen=1,
                scale_content_gen=1,
                ready_event_seq=1,
                slot_id=0,
            )
        )
        cap_stream = torch.npu.Stream()
        cap_meta_ev = torch.npu.Event()
        torch.npu.synchronize()
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g, stream=cap_stream):
            cap_meta_ev.record(cap_stream)
            paged_ref.submit_graph_kernel(
                paged_kernel,
                launch_kwargs=kwargs,
                metadata_ready_event_seq=1,
                wait_metadata_ready=lambda _seq, ev=cap_meta_ev, st=cap_stream: st.wait_event(ev),
                expected_kv_content_gen=1,
                expected_scale_content_gen=1,
                dyn_header_snapshot=cap_hdr_snap,
            )
        torch.npu.synchronize()

        # Sequence: long (4 rows) -> short (2 rows) -> empty (0 rows) -> long (4 rows) without recapture!
        for step_idx, active_rows in enumerate((4, 2, 0, 4), start=10):
            hdr_buf[0] = step_idx
            hdr_buf[1] = active_rows
            hdr_buf[4] = step_idx  # R41: bump ready_event_seq per step!
            status_lanes.zero_()
            g.replay()
            torch.npu.synchronize()
            assert (
                paged_ref.check_post_replay_status(
                    status_lanes,
                    expected_ptr=status_lanes.data_ptr(),
                    expected_addr_gen=1,
                    actual_addr_gen=1,
                    active_lanes=block_dim,
                    expected_epoch=step_idx,
                )
                == paged_ref.STATUS_OK
            )
            o_cpu = out_o.cpu()
            lse_cpu = out_lse.cpu()
            tout_cpu = tout_buf.cpu()
            for tail_r in range(active_rows, max_rows):
                assert bool((o_cpu[tail_r] == 0.0).all().item()), f"stale output leaked into tail row {tail_r}"
                assert float(lse_cpu[tail_r].item()) < -1e30
                assert bool((tout_cpu[tail_r, :, 0] == 0).all().item()), f"stale split slot leaked on row {tail_r}"

        # Wrong generation check outside graph MUST fail closed!
        with pytest.raises(RuntimeError, match="generation mismatch"):
            paged_ref.check_post_replay_status(
                status_lanes,
                expected_ptr=status_lanes.data_ptr(),
                expected_addr_gen=1,
                actual_addr_gen=2,
                active_lanes=block_dim,
                expected_epoch=13,
            )

        # Dual-core concurrent distinct errors over REUSED FINITE outputs:
        # core 0 (row 0) gets out-of-range page_id=99 -> ERR_INVALID_PAGE_ID;
        # core 1 (row 1) gets req_splits=5 > max_splits=2 -> ERR_SPLIT_OVERFLOW!
        # R18: affected rows MUST invalidate ALL split slots (valid==0), never leaving valid metadata paired with stale output!
        saved_o0 = out_o.cpu()[0].clone()
        saved_o1 = out_o.cpu()[1].clone()
        pt_buf[0, 0] = 99
        tm_buf[1, 4] = 5
        hdr_buf[0] = 20
        hdr_buf[1] = 4
        hdr_buf[4] = 20
        status_lanes.zero_()
        g.replay()
        torch.npu.synchronize()
        reduced = paged_ref.reduce_status_lanes_or(status_lanes, active_lanes=block_dim, expected_epoch=20)
        assert reduced == (paged_ref.ERR_INVALID_PAGE_ID | paged_ref.ERR_SPLIT_OVERFLOW), hex(reduced)
        assert torch.equal(out_o.cpu()[0], saved_o0)
        assert torch.equal(out_o.cpu()[1], saved_o1)
        tout_err_cpu = tout_buf.cpu()
        assert bool((tout_err_cpu[0, :, 0] == 0).all().item()), "R18: row 0 split slots must be invalidated on error"
        assert bool((tout_err_cpu[1, :, 0] == 0).all().item()), "R18: row 1 split slots must be invalidated on error"

        # Silent KV truncation & negative-length veto (Supplement §6.1) inside NPUGraph over reused finite outputs:
        # row 0: eff_kv_len=6 > (2 - 0)*2 = 4 -> ERR_SPLIT_OVERFLOW;
        # row 1: start_page=2 >= pages_per_query=2 with eff_kv_len=2 -> ERR_SPLIT_OVERFLOW;
        # row 2: kv_len=-1 -> ERR_INVALID_ARGS; all reused finite outputs preserved untouched & split slots invalidated!
        saved_o2 = out_o.cpu()[2].clone()
        pt_buf.copy_(pt_ok)
        tm_buf.copy_(tm_ok)
        tm_buf[0, 1] = 6
        tm_buf[1, 1] = 2
        tm_buf[1, 2] = 2
        tm_buf[2, 1] = -1
        hdr_buf[0] = 21
        hdr_buf[1] = 4
        hdr_buf[4] = 21
        status_lanes.zero_()
        g.replay()
        torch.npu.synchronize()
        trunc_reduced = paged_ref.reduce_status_lanes_or(status_lanes, active_lanes=block_dim, expected_epoch=21)
        assert trunc_reduced == (paged_ref.ERR_SPLIT_OVERFLOW | paged_ref.ERR_INVALID_ARGS), hex(trunc_reduced)
        assert torch.equal(out_o.cpu()[0], saved_o0)
        assert torch.equal(out_o.cpu()[1], saved_o1)
        assert torch.equal(out_o.cpu()[2], saved_o2)
        tout_trunc_cpu = tout_buf.cpu()
        for bad_r in (0, 1, 2):
            assert bool((tout_trunc_cpu[bad_r, :, 0] == 0).all().item()), f"R18: row {bad_r} split slots must be invalidated"

        # R41 + R2-27: Production dispatch_paged_gather_step() wired across producer/consumer streams with
        # real torch.npu.Event readiness wait, FIRST -> REUSE (cached snapshot payload delivered!) ->
        # same-address in-place KV overwrite invalidation, and physical launch-budget accounting!
        pt_buf.copy_(pt_ok)
        tm_buf.copy_(tm_ok)
        kv_ptr_fixed = kv_t.data_ptr()
        producer_stream = torch.npu.Stream()
        consumer_stream = torch.npu.Stream()
        snap_reg = SparseSnapshotRegistry()
        live_region = RegionSpec(
            expected=ExpectedRegionSpec(
                region_id="live_paged_gather_s06",
                kind="attention",
                stage=0,
                layer=0,
                op_ids=("paged_gather_attn",),
            ),
            role=Role.MAIN,
            phase="decode",
            ports=(
                Port(name="q_in", access=Access.READ, value="q", dtype="fp32", layout="contiguous"),
                Port(name="out_o", access=Access.WRITE, value="o", dtype="fp32", layout="contiguous"),
            ),
            precision="fp32",
            rounding_points=("fp32_softmax_accum",),
            effects=(),
            launch_budget=1,
        )
        live_dispatches = (BlockKernelDispatch(name="paged_gather_attn_kernel", role=DispatchRole.CORE),)
        live_overheads = (
            OverheadDispatchAccounting(
                kind="metadata_produce",
                dispatch_name="paged_gather_attn_kernel",
                role=DispatchRole.CORE,
                physical_launches=0,
                measured_us=1.0,
                fused_into_kernel="paged_gather_attn_kernel",
            ),
        )
        key_gen1 = SparseSnapshotKeyContract(
            request_or_prefix_id="live-two-stream",
            seq_generation=1,
            page_table_digest=f"ptr:{kv_ptr_fixed:x}",
            kv_content_generation=1,
            scale_generation=1,
            selection_order_digest="ord-live",
            effective_len=4,
            layout="paged_nd",
            dtype="fp32",
            device_id=_leased_physical_die_id(),
            slot_id=0,
        )
        reused_payloads: list[object] = []

        pt_ok_list = pt_ok.cpu().tolist()
        # Step 1 (FIRST): producer writes kv=0.25 + header(epoch=30, kv_gen=1), consumer runs via dispatch_paged_gather_step!
        ev_gen1 = torch.npu.Event()
        with torch.npu.stream(producer_stream):
            kv_t.fill_(0.25)
            hdr_buf[0] = 30
            hdr_buf[1] = 4
            hdr_buf[2] = 1
            hdr_buf[3] = 1
            hdr_buf[4] = 30
            hdr_buf[5] = 0
            ev_gen1.record(producer_stream)
        with torch.npu.stream(consumer_stream):
            disp1 = paged_ref.dispatch_paged_gather_step(
                paged_kernel,
                region_spec=live_region,
                snapshot_key=key_gen1,
                registry=snap_reg,
                num_pages=num_pages,
                page_size=page_size,
                head_dim=head_dim,
                page_table=pt_ok_list,
                status_out=status_lanes,
                launch_kwargs=kwargs,
                epoch=30,
                active_rows=4,
                expected_addr_gen=1,
                actual_addr_gen=1,
                metadata_ready_event_seq=30,
                metadata_ready_confirmed=True,
                wait_metadata_ready=lambda _seq, ev=ev_gen1, cs=consumer_stream: cs.wait_event(ev),
                dispatches=live_dispatches,
                overhead_items=live_overheads,
                reuse_timing=(140.0, 40.0, 100.0, 2),
                build_snapshot_payload=lambda _hdr_b: {"kv_ptr": kv_ptr_fixed, "kv_gen": 1, "built_epoch": 30},
                on_reuse_snapshot=lambda cached, _hdr_b: reused_payloads.append(cached),
                synchronize=consumer_stream.synchronize,
            )
        assert disp1.passed is True and disp1.snapshot_mode == "first" and disp1.observed_physical_launches == 1, disp1
        assert disp1.published_snapshot_payload == {"kv_ptr": kv_ptr_fixed, "kv_gen": 1, "built_epoch": 30}
        out_gen1 = out_o.cpu().clone()
        slot0_gen1 = paged_ref.unpack_split_slot_u32(tout_buf.cpu()[0, 0].tolist())
        assert (
            slot0_gen1["valid"] == 1
            and slot0_gen1["published_epoch"] == 30
            and slot0_gen1["kv_content_gen"] == 1
            and slot0_gen1["scale_content_gen"] == 1
            and slot0_gen1["ready_event_seq"] == 30
        ), slot0_gen1

        # Step 2 (REUSE): identical same-address kv_gen=1 hits REUSE and delivers exact cached snapshot payload!
        ev_reuse = torch.npu.Event()
        with torch.npu.stream(producer_stream):
            hdr_buf[0] = 31
            hdr_buf[4] = 31
            ev_reuse.record(producer_stream)
        with torch.npu.stream(consumer_stream):
            disp2 = paged_ref.dispatch_paged_gather_step(
                paged_kernel,
                region_spec=live_region,
                snapshot_key=key_gen1,
                registry=snap_reg,
                num_pages=num_pages,
                page_size=page_size,
                head_dim=head_dim,
                page_table=pt_ok_list,
                status_out=status_lanes,
                launch_kwargs=kwargs,
                epoch=31,
                active_rows=4,
                expected_addr_gen=1,
                actual_addr_gen=1,
                metadata_ready_event_seq=31,
                metadata_ready_confirmed=True,
                wait_metadata_ready=lambda _seq, ev=ev_reuse, cs=consumer_stream: cs.wait_event(ev),
                dispatches=live_dispatches,
                overhead_items=live_overheads,
                reuse_timing=(140.0, 40.0, 100.0, 2),
                build_snapshot_payload=lambda _hdr_b: {"unexpected": True},
                on_reuse_snapshot=lambda cached, _hdr_b: reused_payloads.append(cached),
                synchronize=consumer_stream.synchronize,
            )
        assert disp2.passed is True and disp2.snapshot_mode == "reuse" and disp2.snapshot_lookup_reason == "hit", disp2
        assert disp2.observed_physical_launches == 1
        assert reused_payloads == [disp1.published_snapshot_payload]
        assert disp2.consumed_snapshot_payload == disp1.published_snapshot_payload

        # Step 3: Producer stream overwrites KV IN-PLACE at exact same data_ptr() -> bumps kv_content_gen=2 -> INVALIDATES!
        ev_gen2 = torch.npu.Event()
        with torch.npu.stream(producer_stream):
            kv_t.fill_(0.75)
            assert kv_t.data_ptr() == kv_ptr_fixed
            hdr_buf[0] = 32
            hdr_buf[1] = 4
            hdr_buf[2] = 2
            hdr_buf[3] = 1
            hdr_buf[4] = 32
            hdr_buf[5] = 0
            ev_gen2.record(producer_stream)
        key_gen2 = SparseSnapshotKeyContract(
            request_or_prefix_id="live-two-stream",
            seq_generation=1,
            page_table_digest=f"ptr:{kv_ptr_fixed:x}",
            kv_content_generation=2,
            scale_generation=1,
            selection_order_digest="ord-live",
            effective_len=4,
            layout="paged_nd",
            dtype="fp32",
            device_id=_leased_physical_die_id(),
            slot_id=0,
        )
        with torch.npu.stream(consumer_stream):
            disp3 = paged_ref.dispatch_paged_gather_step(
                paged_kernel,
                region_spec=live_region,
                snapshot_key=key_gen2,
                registry=snap_reg,
                num_pages=num_pages,
                page_size=page_size,
                head_dim=head_dim,
                page_table=pt_ok_list,
                status_out=status_lanes,
                launch_kwargs=kwargs,
                epoch=32,
                active_rows=4,
                expected_addr_gen=1,
                actual_addr_gen=1,
                metadata_ready_event_seq=32,
                metadata_ready_confirmed=True,
                wait_metadata_ready=lambda _seq, ev=ev_gen2, cs=consumer_stream: cs.wait_event(ev),
                dispatches=live_dispatches,
                overhead_items=live_overheads,
                reuse_timing=(140.0, 40.0, 100.0, 2),
                build_snapshot_payload=lambda _hdr_b: {"kv_ptr": kv_ptr_fixed, "kv_gen": 2, "built_epoch": 32},
                on_reuse_snapshot=lambda cached, _hdr_b: reused_payloads.append(cached),
                synchronize=consumer_stream.synchronize,
            )
        assert (
            disp3.passed is True
            and disp3.snapshot_mode == "first"
            and disp3.snapshot_lookup_reason == "invalidated_inplace_overwrite"
            and disp3.observed_physical_launches == 1
        ), disp3
        out_gen2 = out_o.cpu().clone()
        assert float((out_gen2 - out_gen1).abs().max().item()) > 0.1
        slot0_gen2 = paged_ref.unpack_split_slot_u32(tout_buf.cpu()[0, 0].tolist())
        assert (
            slot0_gen2["valid"] == 1
            and slot0_gen2["published_epoch"] == 32
            and slot0_gen2["kv_content_gen"] == 2
            and slot0_gen2["scale_content_gen"] == 1
            and slot0_gen2["ready_event_seq"] == 32
        ), slot0_gen2
    finally:
        paged_kernel.close()

    # --- Part B: True 5-PIPE hardware ablation on a5_regbase_vector (ELF diff + finite output + real counter delta) ---
    from concurrent.futures import ThreadPoolExecutor

    reg_dir = tmp_path / "motif_regbase_ablation"
    reg_res = generate_motif_project(MotifKind.A5_REGBASE_VECTOR, reg_dir, sku="Ascend950DT_9582")
    assert reg_res.abi_path is not None
    reg_abi = KERNEL_CODEC.loads(reg_res.abi_path.read_bytes(), expect=ParameterABI)

    def _compile_reg_variant(cache_name: str, macros: tuple[str, ...]) -> Any:
        return compile_device(
            BuildRequest(
                source=reg_res.kernel_source,
                entries=("a5_regbase_vector_kernel",),
                abi=reg_abi,
                mode=BuildMode.RELEASE,
                sdk=sdk,
                sku="Ascend950DT_9582",
                macros=macros,
            ),
            tmp_path / cache_name,
        )

    # Compile all 4 independent ablation ELFs concurrently so the full test stays well within <85s budget.
    with ThreadPoolExecutor(max_workers=4) as pool:
        f_full = pool.submit(_compile_reg_variant, "reg_full", ())
        f_novec = pool.submit(_compile_reg_variant, "reg_novec", ("MINDIE_DROP_PIPE_VEC=1",))
        f_nomte2 = pool.submit(_compile_reg_variant, "reg_no_mte2", ("MINDIE_DROP_PIPE_MTE2=1",))
        f_nomte3 = pool.submit(_compile_reg_variant, "reg_no_mte3", ("MINDIE_DROP_PIPE_MTE3=1",))
        elf_full = f_full.result()
        elf_no_vec = f_novec.result()
        drop_elfs = {"mte2": f_nomte2.result(), "mte3": f_nomte3.result()}

    n_elems = 16384
    x_v = torch.linspace(-0.5, 0.5, n_elems, device="npu", dtype=torch.float32)
    w_v = torch.full((n_elems,), 0.75, device="npu", dtype=torch.float32)
    b_v = torch.full((n_elems,), 0.25, device="npu", dtype=torch.float32)
    y_full = torch.full((n_elems,), float("nan"), device="npu", dtype=torch.float32)
    y_novec = torch.full((n_elems,), float("nan"), device="npu", dtype=torch.float32)

    k_full = load_direct_elf_kernel(
        elf_full.elf, "a5_regbase_vector_kernel", reg_res.abi_path, launcher_so=launcher_res.library_path, block_dim=4, enable_torch_npu_queue=True
    )
    k_novec = load_direct_elf_kernel(
        elf_no_vec.elf, "a5_regbase_vector_kernel", reg_res.abi_path, launcher_so=launcher_res.library_path, block_dim=4, enable_torch_npu_queue=True
    )
    try:
        full_kw = {
            "x_gm": x_v.data_ptr(),
            "w_gm": w_v.data_ptr(),
            "bias_gm": b_v.data_ptr(),
            "out_gm": y_full.data_ptr(),
            "cycle_ring_gm": 0,
            "tile_bytes": 4096,
            "num_tiles": 16,
            "ring_capacity": 0,
            "alpha": 0.5,
            "use_exp_gate": 1,
        }
        novec_kw = {**full_kw, "out_gm": y_novec.data_ptr()}

        # Verify finite outputs & full-tensor parity on full run, and finite zero output under ablated VEC (no UB NaN!).
        k_full(**full_kw)
        k_novec(**novec_kw)
        torch.npu.synchronize()
        y_full_cpu = y_full.cpu()
        y_novec_cpu = y_novec.cpu()
        assert bool(torch.isfinite(y_full_cpu).all().item())
        y_ref = 0.5 * torch.exp(b_v.cpu() + x_v.cpu() * w_v.cpu())
        assert float((y_full_cpu - y_ref).abs().max().item()) < 1e-4
        assert bool(torch.isfinite(y_novec_cpu).all().item())
        assert bool((y_novec_cpu == 0.0).all().item())

        csv_full = _capture_pipe_utilization_op_summary(
            tmp_path / "prof_reg_full", lambda: [k_full(**full_kw) for _ in range(4)]
        )
        csv_novec = _capture_pipe_utilization_op_summary(
            tmp_path / "prof_reg_novec", lambda: [k_novec(**novec_kw) for _ in range(4)]
        )
        m_full = parse_msprof_op_summary_counters(csv_full, kernel_filter="a5_regbase_vector_kernel")
        m_novec = parse_msprof_op_summary_counters(csv_novec, kernel_filter="a5_regbase_vector_kernel")
        assert m_full, f"expected baseline PipeUtilization rows for 'a5_regbase_vector_kernel'; csv_head={csv_full[:400]!r}"
        assert m_novec, f"expected ablated PipeUtilization rows for 'a5_regbase_vector_kernel'; csv_head={csv_novec[:400]!r}"

        abl_ver = verify_pipe_ablation_pair(
            variant_name="a5_regbase_vector",
            dropped_pipe="vec",
            declared_droppable_pipes=("mte2", "vec", "mte3"),
            baseline_elf=elf_full.elf,
            ablated_elf=elf_no_vec.elf,
            baseline_metrics=m_full,
            ablated_metrics=m_novec,
            ablated_output_samples=y_novec_cpu[:256].tolist(),
            poison_sentinel=float("nan"),
        )
        assert abl_ver.passed is True, f"5-PIPE VEC ablation verification failed: {abl_ver}"
    finally:
        k_full.close()
        k_novec.close()

    # R40/R42: Also verify declared MTE2 and MTE3 pipe ablations on a5_regbase_vector with distinct ELFs and poisoned outputs!
    for pipe_name in ("mte2", "mte3"):
        elf_drop = drop_elfs[pipe_name]
        y_drop = torch.full((n_elems,), float("nan"), device="npu", dtype=torch.float32)
        k_drop = load_direct_elf_kernel(
            elf_drop.elf,
            "a5_regbase_vector_kernel",
            reg_res.abi_path,
            launcher_so=launcher_res.library_path,
            block_dim=4,
            enable_torch_npu_queue=True,
        )
        try:
            drop_kw = {**full_kw, "out_gm": y_drop.data_ptr()}
            k_drop(**drop_kw)
            torch.npu.synchronize()
            y_drop_cpu = y_drop.cpu()
            if pipe_name == "mte2":
                assert bool(torch.isfinite(y_drop_cpu).all().item()), "MTE2 ablation must produce finite initialized output"
            else:
                assert bool(torch.isnan(y_drop_cpu).all().item()), (
                    "MTE3 terminal-store ablation must leave NaN poison sentinel untouched (zero GM writes)"
                )
            csv_drop = _capture_pipe_utilization_op_summary(
                tmp_path / f"prof_reg_no_{pipe_name}",
                lambda k=k_drop, kw=drop_kw: [k(**kw) for _ in range(4)],
            )
            m_drop = parse_msprof_op_summary_counters(csv_drop, kernel_filter="a5_regbase_vector_kernel")
            assert m_drop
            ver_drop = verify_pipe_ablation_pair(
                variant_name="a5_regbase_vector",
                dropped_pipe=pipe_name,
                declared_droppable_pipes=("mte2", "vec", "mte3"),
                baseline_elf=elf_full.elf,
                ablated_elf=elf_drop.elf,
                baseline_metrics=m_full,
                ablated_metrics=m_drop,
                ablated_output_samples=y_drop_cpu[:256].tolist(),
                poison_sentinel=float("nan"),
                expect_unwritten_sentinel=(pipe_name == "mte3"),
            )
            assert ver_drop.passed is True, f"5-PIPE {pipe_name.upper()} ablation verification failed: {ver_drop}"
        finally:
            k_drop.close()

    record_live_npu_case_evidence(request, execution_mode="graph", backend="direct_elf", graph_captured=True)


@pytest.mark.live_npu
@pytest.mark.skipif(not _LIVE, reason="Set MINDIE_LIVE_NPU=1 on a leased Ascend A5 NPU target")
@pytest.mark.case_timeout(85)
def test_live_s06_native_headers_on_a5_silicon(tmp_path: Path, request: pytest.FixtureRequest) -> None:
    """Compile ALL 4 native FSM/reference .hpp headers via bisheng --npu-arch=dav-3510 and execute multi-block on A5.

    R40 scope honesty: this test verifies bisheng device compilation, multi-block (`block_dim=4`) AIV
    execution, real payload-transforming handoff consumer, and explicit reference/FSM tags
    (`SCALAR_FSM_REFERENCE`, `MODELED_FSM_POLICY`, `FSM_PROTOCOL_MODEL`). Real AIC Cube MMA + Fixpipe
    hardware counters are verified separately in `test_live_s06_hw_probe_and_real_cube_fixpipe_tilelang`.
    """
    import torch
    import torch_npu  # noqa: F401

    assert torch.npu.is_available()
    sdk = detect_sdk_identity()
    launcher_res = compile_native_launcher(tmp_path / "launcher_out", enable_torch_npu_queue=True)

    probe_asc = tmp_path / "s06_native_headers_probe.asc"
    probe_asc.write_text(
        "/*\n"
        " * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.\n"
        " * MindIE is licensed under Mulan PSL v2.\n"
        " */\n"
        "#include <c_api/asc_simd.h>\n"
        '#include "a5_tiling_meta.hpp"\n'
        '#include "a5_cube_coroutine.hpp"\n'
        '#include "a5_resident_scheduler.hpp"\n'
        '#include "a5_epilogue_handoff.hpp"\n\n'
        'extern "C" __global__ __aicore__ void s06_native_headers_probe_kernel(\n'
        "    __gm__ uint32_t* out_flags_gm,\n"
        "    __gm__ uint32_t* tiling_out_gm,\n"
        "    __gm__ uint32_t* status_out_gm\n"
        ") {\n"
        "    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);\n"
        "    const uint32_t blk_idx = static_cast<uint32_t>(get_block_idx());\n"
        "    const uint32_t blk_num = static_cast<uint32_t>(get_block_num());\n"
        "    uint32_t pass_mask = 0U;\n"
        "    // Bit 0 (R40 honest reference check): a5_cube_coroutine scalar BF16/MX4 reference & explicit SCALAR_FSM_REFERENCE tag\n"
        "    {\n"
        "        using namespace mindie_kernel::a5;\n"
        "        uint16_t a_row[16 * 16];\n"
        "        uint16_t b_nk[16 * 16];\n"
        "        uint16_t a_zn[16 * 16];\n"
        "        uint16_t b_nz[16 * 16];\n"
        "        float c_l0c[16 * 16];\n"
        "        for (uint32_t i = 0U; i < 256U; ++i) { a_row[i] = 0U; b_nk[i] = 0U; c_l0c[i] = 0.0F; }\n"
        "        const uint32_t row_i = (2U + blk_idx) % 16U;\n"
        "        const uint32_t col_i = (5U + blk_idx) % 16U;\n"
        "        a_row[row_i * 16U + 9U] = f32_to_bf16_rne(1.0F);\n"
        "        b_nk[col_i * 16U + 9U] = f32_to_bf16_rne(3.0F);\n"
        "        pack_bf16_to_fractal_zn(a_row, 16U, 16U, 16U, 16U, 16U, a_zn);\n"
        "        pack_bf16_rhs_to_fractal_nz(b_nk, 16U, 16U, 16U, 16U, 16U, b_nz);\n"
        "        cube_mma_fractal_bf16_reference(a_zn, b_nz, c_l0c, 16U, 16U, 16U, true);\n"
        "        bool ok_bf16 = (c_l0c[row_i * 16U + col_i] > 2.99F && c_l0c[row_i * 16U + col_i] < 3.01F);\n"
        "        uint8_t a4[16]; uint8_t b4[16];\n"
        "        for (uint32_t i = 0U; i < 16U; ++i) { a4[i] = pack_mxfp4_pair(2U, 4U); b4[i] = pack_mxfp4_pair(3U, 1U); }\n"
        "        uint8_t sa[1] = {128U}; uint8_t sb[1] = {127U}; float out4[1] = {0.0F};\n"
        "        bool ok_mx4 = cube_mma_mx4_reference(a4, sa, b4, sb, out4, 1U, 1U, 32U, 32U) && (out4[0] > 79.9F && out4[0] < 80.1F);\n"
        "        CubePipelineFsm ref_fsm{};\n"
        "        bool honest_tag = (ref_fsm.execution_path == ExecutionPathKind::SCALAR_FSM_REFERENCE) &&\n"
        "                          !ref_fsm.can_claim_hardware_aic_mma();\n"
        "        if (ok_bf16 && ok_mx4 && kCubeUsesExplicitFsm && honest_tag) { pass_mask |= (1U << 0U); }\n"
        "    }\n"
        "    // Bit 1 (R40 honest modeled policy check): a5_resident_scheduler NO_KEEP vs KEEP_A + MODELED_FSM_POLICY tag\n"
        "    {\n"
        "        using namespace mindie_kernel::a5;\n"
        "        const auto nk = run_owner_residency_comparison<8U>(ResidencyPolicy::NO_KEEP, 2U, 6U, 2U, 65536ULL, 65536ULL);\n"
        "        const auto ka = run_owner_residency_comparison<8U>(ResidencyPolicy::KEEP_A, 2U, 6U, 2U, 65536ULL, 65536ULL);\n"
        "        bool honest_tag = (ka.evidence_kind == ResidencyEvidenceKind::MODELED_FSM_POLICY) &&\n"
        "                          !ka.can_claim_measured_hw_refill_reduction();\n"
        "        if (ka.hits_a > 0U && ka.total_refill_bytes() < nk.total_refill_bytes() && honest_tag) { pass_mask |= (1U << 1U); }\n"
        "    }\n"
        "    // Bit 2 (R40 real payload consumer + honest FSM_PROTOCOL_MODEL tag): a5_epilogue_handoff\n"
        "    {\n"
        "        using namespace mindie_kernel::a5;\n"
        "        EpilogueHandoffRing<2U, 2U> ring{};\n"
        "        float payload_buf[16];\n"
        "        for (uint32_t i = 0U; i < 16U; ++i) { payload_buf[i] = static_cast<float>(i + 1U); }\n"
        "        struct ScaleConsumer {\n"
        "            float* buf;\n"
        "            __aicore__ inline void operator()(uint32_t, uint32_t r0, uint32_t r1, uint32_t) const {\n"
        "                for (uint32_t r = r0; r < r1; ++r) { buf[r] *= 2.0F; }\n"
        "            }\n"
        "        };\n"
        "        const ScaleConsumer consumer{payload_buf};\n"
        "        uint32_t s0 = 0U, s1 = 0U, s2 = 0U; uint64_t g0 = 0ULL, g1 = 0ULL, g2 = 0ULL;\n"
        "        bool ok = (ring.aic_begin_produce(4U, 8U, &s0, &g0) == HandoffStatus::OK) &&\n"
        "                  (ring.aic_publish_handoff(s0, g0) == HandoffStatus::OK) &&\n"
        "                  (ring.aiv_consume_and_release(s0, 0U, g0, 16U, consumer) == HandoffStatus::OK) &&\n"
        "                  (ring.aiv_consume_and_release(s0, 1U, g0, 16U, consumer) == HandoffStatus::OK) &&\n"
        "                  (ring.slots[s0].zero_valid_tail_releases == 1U) &&\n"
        "                  (ring.payload_rows_consumed == 4U) &&\n"
        "                  (payload_buf[3] > 7.99F && payload_buf[4] < 5.01F) &&\n"
        "                  !ring.can_claim_native_mix_handoff() &&\n"
        "                  (ring.slot_reusable(s0)) && (ring.sync_flags.in_flight() == 0U);\n"
        "        ring.reset();\n"
        "        ring.aic_begin_produce(4U, 8U, &s0, &g0);\n"
        "        ring.aic_publish_handoff(s0, g0);\n"
        "        ring.aiv_consume_and_release(s0, 0U, g0, 16U, consumer);\n"
        "        ring.aic_begin_produce(16U, 16U, &s1, &g1);\n"
        "        ring.aic_publish_handoff(s1, g1);\n"
        "        ring.aiv_consume_and_release(s1, 0U, g1, 16U, consumer);\n"
        "        ring.aiv_consume_and_release(s1, 1U, g1, 16U, consumer);\n"
        "        bool caught = (ring.aic_begin_produce(16U, 16U, &s2, &g2) == HandoffStatus::ERR_MISSING_TAIL_RELEASE);\n"
        "        if (ok && caught) { pass_mask |= (1U << 2U); }\n"
        "    }\n"
        "    // Bit 3: a5_tiling_meta multi-lane ABI v2 producer publishing owned rows & lane status into shared __gm__\n"
        "    mindie_kernel::tiling_meta::PagedAttnSplitSlot owned_slots[2]{};\n"
        "    uint32_t st_err = 0xDEADBEEFU, st_pos = 0U, st_ep_lo = 0U, st_ep_hi = 0U;\n"
        "    uint32_t st_lane = 0xFFFFFFFFU, st_valid = 0U, st_r0 = 0U, st_r1 = 0U;\n"
        "    {\n"
        "        using namespace mindie_kernel::tiling_meta;\n"
        "        PagedAttnFixedDescriptor fixed{};\n"
        "        fixed.abi_version = kPagedTilingAbiVersion; fixed.slot_id = 1U; fixed.max_rows = 4U; fixed.max_splits = 2U;\n"
        "        fixed.max_pages_per_row = 4U; fixed.page_size = 2U; fixed.head_dim_elems = 8U;\n"
        "        fixed.kv_v_offset_bytes = 64U; fixed.page_payload_bytes = 128U; fixed.kv_page_stride_bytes = 128U;\n"
        "        fixed.kv_alloc_bytes = 1024ULL; fixed.status_lane_capacity = 4U;\n"
        "        PagedAttnDynamicInputHeader hdr{7ULL, 4ULL, 3ULL, 4ULL, 7ULL, 1ULL};\n"
        "        PagedAttnDynamicRowInput rows[4] = {{1,4,0,0,2},{1,4,0,0,2},{1,4,0,0,1},{1,4,0,0,1}};\n"
        "        PagedAttnSplitSlot slots[8]{};\n"
        "        PerLaneStatusSlot lanes[4]{};\n"
        "        uint32_t p_rc = produce_paged_tiling_metadata(fixed, hdr, rows, slots, lanes, blk_idx, blk_num, 8U);\n"
        "        if (blk_idx < 4U) {\n"
        "            owned_slots[0] = slots[blk_idx * 2U + 0U];\n"
        "            owned_slots[1] = slots[blk_idx * 2U + 1U];\n"
        "            const PerLaneStatusSlot& ls = lanes[blk_idx];\n"
        "            st_err = ls.err_mask;\n"
        "            st_pos = ls.first_error_pos;\n"
        "            st_ep_lo = static_cast<uint32_t>(ls.completed_epoch & 0xFFFFFFFFULL);\n"
        "            st_ep_hi = static_cast<uint32_t>(ls.completed_epoch >> 32U);\n"
        "            st_lane = ls.lane_id;\n"
        "            st_valid = ls.valid_flag;\n"
        "            st_r0 = ls.reserved[0];\n"
        "            st_r1 = ls.reserved[1];\n"
        "        }\n"
        "        PerLaneStatusSlot err_lanes[2]{};\n"
        "        err_lanes[0].commit(0U, kErrInvalidPageId, 0U, 5ULL);\n"
        "        err_lanes[1].commit(1U, kErrSplitOverflow, 1U, 5ULL);\n"
        "        const auto sum = reduce_per_lane_status_or(err_lanes, 2U, 5ULL);\n"
        "        const bool reuse_ok = should_enable_sparse_reuse(140.0F, 40.0F, 100.0F, 2U) &&\n"
        "                              !should_enable_sparse_reuse(140.0F, 100.0F, 100.0F, 10U);\n"
        "        if (p_rc == kStatusOk && !sum.ok() && sum.or_err_mask == (kErrInvalidPageId | kErrSplitOverflow) && reuse_ok) {\n"
        "            pass_mask |= (1U << 3U);\n"
        "        }\n"
        "    }\n"
        "    __ubuf__ uint32_t* ub_out = reinterpret_cast<__ubuf__ uint32_t*>(65536ULL);\n"
        "    for (uint32_t i = 0U; i < 8U; ++i) { ub_out[i] = 0U; }\n"
        "    ub_out[0] = pass_mask;\n"
        "    ub_out[1] = blk_idx;\n"
        "    __ubuf__ uint32_t* ub_tiling = reinterpret_cast<__ubuf__ uint32_t*>(65536ULL + 256ULL);\n"
        "    for (uint32_t s = 0U; s < 2U; ++s) {\n"
        "        const uint32_t base = s * 16U;\n"
        "        const auto& sl = owned_slots[s];\n"
        "        ub_tiling[base + 0U] = sl.valid;\n"
        "        ub_tiling[base + 1U] = sl.row_idx;\n"
        "        ub_tiling[base + 2U] = sl.split_idx;\n"
        "        ub_tiling[base + 3U] = sl.split_count;\n"
        "        ub_tiling[base + 4U] = sl.page_begin;\n"
        "        ub_tiling[base + 5U] = sl.page_end;\n"
        "        ub_tiling[base + 6U] = sl.tok_begin;\n"
        "        ub_tiling[base + 7U] = sl.tok_end;\n"
        "        ub_tiling[base + 8U] = static_cast<uint32_t>(sl.published_epoch & 0xFFFFFFFFULL);\n"
        "        ub_tiling[base + 9U] = static_cast<uint32_t>(sl.published_epoch >> 32U);\n"
        "        ub_tiling[base + 10U] = static_cast<uint32_t>(sl.kv_content_gen & 0xFFFFFFFFULL);\n"
        "        ub_tiling[base + 11U] = static_cast<uint32_t>(sl.kv_content_gen >> 32U);\n"
        "        ub_tiling[base + 12U] = static_cast<uint32_t>(sl.scale_content_gen & 0xFFFFFFFFULL);\n"
        "        ub_tiling[base + 13U] = static_cast<uint32_t>(sl.scale_content_gen >> 32U);\n"
        "        ub_tiling[base + 14U] = static_cast<uint32_t>(sl.ready_event_seq & 0xFFFFFFFFULL);\n"
        "        ub_tiling[base + 15U] = static_cast<uint32_t>(sl.ready_event_seq >> 32U);\n"
        "    }\n"
        "    __ubuf__ uint32_t* ub_status = reinterpret_cast<__ubuf__ uint32_t*>(65536ULL + 512ULL);\n"
        "    ub_status[0] = st_err;\n"
        "    ub_status[1] = st_pos;\n"
        "    ub_status[2] = st_ep_lo;\n"
        "    ub_status[3] = st_ep_hi;\n"
        "    ub_status[4] = st_lane;\n"
        "    ub_status[5] = st_valid;\n"
        "    ub_status[6] = st_r0;\n"
        "    ub_status[7] = st_r1;\n"
        "    pipe_barrier(PIPE_ALL);\n"
        "    asc_copy_ub2gm(out_flags_gm + static_cast<uint64_t>(blk_idx) * 8ULL, ub_out, 32U);\n"
        "    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
        "    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
        "    asc_sync_pipe(PIPE_MTE3);\n"
        "    if (blk_idx < 4U) {\n"
        "        asc_copy_ub2gm(tiling_out_gm + static_cast<uint64_t>(blk_idx) * 32ULL, ub_tiling, 128U);\n"
        "        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
        "        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
        "        asc_sync_pipe(PIPE_MTE3);\n"
        "        asc_copy_ub2gm(status_out_gm + static_cast<uint64_t>(blk_idx) * 8ULL, ub_status, 32U);\n"
        "        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
        "        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
        "        asc_sync_pipe(PIPE_MTE3);\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    probe_abi = ParameterABI(
        fields=(
            Parameter("out_flags_gm", FieldKind.POINTER, 0, 8, 8),
            Parameter("tiling_out_gm", FieldKind.POINTER, 8, 8, 8),
            Parameter("status_out_gm", FieldKind.POINTER, 16, 8, 8),
        ),
        size=24,
        alignment=8,
    )
    abi_path = tmp_path / "probe_abi.json"
    abi_path.write_bytes(KERNEL_CODEC.dumps(probe_abi))

    probe_elf = compile_device(
        BuildRequest(
            source=probe_asc,
            entries=("s06_native_headers_probe_kernel",),
            abi=probe_abi,
            mode=BuildMode.RELEASE,
            sdk=sdk,
            sku="Ascend950DT_9582",
            includes=(native_source_dir(),),
        ),
        tmp_path / "probe_elf_cache",
    )
    block_dim = 4
    out_flags = torch.zeros((block_dim, 8), device="npu", dtype=torch.int32)
    shared_tiling_out = torch.full((block_dim, 2, 16), 0x5A5A5A5A, device="npu", dtype=torch.int32)
    shared_status_out = torch.zeros((block_dim, 8), device="npu", dtype=torch.int32)
    kernel = load_direct_elf_kernel(
        probe_elf.elf,
        "s06_native_headers_probe_kernel",
        abi_path,
        launcher_so=launcher_res.library_path,
        block_dim=block_dim,
        enable_torch_npu_queue=True,
    )
    try:
        kernel(
            out_flags_gm=out_flags.data_ptr(),
            tiling_out_gm=shared_tiling_out.data_ptr(),
            status_out_gm=shared_status_out.data_ptr(),
        )
        torch.npu.synchronize()
        flags_cpu = out_flags.cpu()
        for blk in range(block_dim):
            mask = int(flags_cpu[blk, 0].item())
            obs_blk = int(flags_cpu[blk, 1].item())
            assert obs_blk == blk and mask == 0xF, (
                f"expected block {blk} native FSM/reference checks (0xF) to pass, got mask=0x{mask:x} blk={obs_blk}"
            )
        # R40: Host-side cross-block 4-lane status OR reduction & 64B split-slot SSOT verification from shared __gm__!
        raw_status = bytes(shared_status_out.cpu().view(torch.uint8).reshape(-1).tolist())
        lane_records = decode_per_lane_status_buffer(raw_status, active_lanes=block_dim)
        lane_rep = reduce_lane_status_or(
            lane_records,
            expected_epoch=7,
            expected_ptr=shared_status_out.data_ptr(),
            actual_ptr=shared_status_out.data_ptr(),
            expected_addr_gen=1,
            actual_addr_gen=1,
        )
        assert lane_rep.passed is True and lane_rep.lanes_checked == block_dim and lane_rep.or_err_mask == 0, (
            f"{lane_rep}; lane_records={lane_records}; "
            f"status_words={shared_status_out.cpu().tolist()}; "
            f"flags_words={flags_cpu.tolist()}; "
            f"tiling_row0={shared_tiling_out.cpu()[0].tolist()}"
        )

        raw_tiling = bytes(shared_tiling_out.cpu().view(torch.uint8).reshape(-1).tolist())
        expected_splits_per_row = (2, 2, 1, 1)
        for row_idx, exp_splits in enumerate(expected_splits_per_row):
            for split_idx in range(2):
                off = (row_idx * 2 + split_idx) * 64
                slot = decode_paged_split_slot(raw_tiling[off : off + 64])
                if split_idx < exp_splits:
                    assert (
                        slot["valid"] == 1
                        and slot["row_idx"] == row_idx
                        and slot["split_idx"] == split_idx
                        and slot["split_count"] == exp_splits
                        and slot["published_epoch"] == 7
                        and slot["kv_content_gen"] == 3
                        and slot["scale_content_gen"] == 4
                        and slot["ready_event_seq"] == 7
                    ), (row_idx, split_idx, slot)
                else:
                    assert slot["valid"] == 0 and slot["published_epoch"] == 0, (row_idx, split_idx, slot)
    finally:
        kernel.close()

    # R2-26: Real compiled KERNEL_TYPE_MIX_AIC_1_2 Direct-ELF hardware dual-AIV epilogue handoff on A5 silicon!
    # Exercises EpilogueHandoffRing<2U, 2U, /*EmitHardwareSync=*/true> across real AIC (__DAV_C310_CUBE__)
    # and BOTH AIV subblocks (__DAV_C310_VEC__, sub=0 & sub=1) with 3 tiles over a depth-2 ring:
    #   - Tile 0: 16 valid rows (AIV0: rows 0..7, AIV1: rows 8..15)
    #   - Tile 1: 4 valid tail rows (AIV0: rows 0..3, AIV1: 0 valid rows -> MUST execute hardware reverse release!)
    #   - Tile 2: 16 valid rows reusing slot 0 -> proves real hardware FFTS reverse barrier waited for BOTH AIV0 & AIV1!
    mix_handoff_asc = tmp_path / "s06_mix_1c2v_handoff.asc"
    mix_handoff_asc.write_text(
        "/*\n"
        " * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.\n"
        " * MindIE is licensed under Mulan PSL v2.\n"
        " */\n"
        "#include <c_api/asc_simd.h>\n"
        '#include "a5_epilogue_handoff.hpp"\n\n'
        'extern "C" __global__ __aicore__ void s06_mix_1c2v_epilogue_handoff_kernel(\n'
        "    __gm__ float* workspace_gm,\n"
        "    __gm__ float* out_gm,\n"
        "    __gm__ uint32_t* telemetry_gm\n"
        ") {\n"
        "    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);\n"
        "    using namespace mindie_kernel::a5;\n"
        "    constexpr uint32_t kTileM = 16U;\n"
        "    constexpr uint32_t kTileN = 8U;\n"
        "    constexpr uint32_t kTileElems = kTileM * kTileN;\n"
        "    constexpr uint32_t kNumTiles = 3U;\n"
        "    const uint32_t kValidRows[kNumTiles] = {16U, 4U, 16U};\n"
        "    const uint32_t blk_idx = static_cast<uint32_t>(get_block_idx());\n"
        "    EpilogueHandoffRing<2U, 2U, true> ring{};\n"
        "    ring.reset(0U, 1U);\n"
        "#if defined(__DAV_C310_CUBE__)\n"
        "    (void)out_gm;\n"
        "    for (uint32_t t = 0U; t < kNumTiles; ++t) {\n"
        "        uint32_t slot = 0U;\n"
        "        uint64_t gen = 0ULL;\n"
        "        ring.aic_mix_begin_slot(kValidRows[t], kTileN, &slot, &gen);\n"
        "        __gm__ float* ws_slot = workspace_gm + (static_cast<uint64_t>(blk_idx) * 2ULL + static_cast<uint64_t>(slot)) * kTileElems;\n"
        "        for (uint32_t r = 0U; r < kValidRows[t]; ++r) {\n"
        "            for (uint32_t c = 0U; c < kTileN; ++c) {\n"
        "                ws_slot[r * kTileN + c] = static_cast<float>(blk_idx * 1000U + t * 100U + r * 10U + c);\n"
        "            }\n"
        "        }\n"
        "        pipe_barrier(PIPE_ALL);\n"
        "        dcci(static_cast<__gm__ void*>(ws_slot), ENTIRE_DATA_CACHE, CACHELINE_OUT);\n"
        "        pipe_barrier(PIPE_ALL);\n"
        "        asc_sync_pipe(PIPE_FIX);\n"
        "        ring.aic_mix_publish_slot(slot, gen);\n"
        "    }\n"
        "    ring.aic_drain_reverse_acks();\n"
        "    __gm__ uint32_t* tel = telemetry_gm + (static_cast<uint64_t>(blk_idx) * 3ULL + 0ULL) * 128ULL;\n"
        "    tel[0] = ring.can_claim_native_mix_handoff() ? 1U : 0U;\n"
        "    tel[1] = static_cast<uint32_t>(ring.sync_flags.sent);\n"
        "    tel[2] = static_cast<uint32_t>(ring.sync_flags.acked);\n"
        "    tel[3] = static_cast<uint32_t>(ring.completed_tiles);\n"
        "    tel[4] = static_cast<uint32_t>(ring.payload_rows_consumed);\n"
        "    tel[5] = static_cast<uint32_t>(ring.zero_valid_tail_releases_total);\n"
        "    pipe_barrier(PIPE_ALL);\n"
        "    dcci(static_cast<__gm__ void*>(tel), ENTIRE_DATA_CACHE, CACHELINE_OUT);\n"
        "    pipe_barrier(PIPE_ALL);\n"
        "#elif defined(__DAV_C310_VEC__)\n"
        "    const uint32_t sub = static_cast<uint32_t>(get_subblockid());\n"
        "    __ubuf__ float* row_ub = reinterpret_cast<__ubuf__ float*>(65536ULL);\n"
        "    __ubuf__ uint32_t* tel_ub = reinterpret_cast<__ubuf__ uint32_t*>(65536ULL + 4096ULL);\n"
        "    struct MixRowConsumer {\n"
        "        __gm__ float* ws_gm;\n"
        "        __gm__ float* dst_gm;\n"
        "        __ubuf__ float* ub;\n"
        "        uint32_t blk;\n"
        "        uint32_t tile_idx;\n"
        "        __aicore__ inline void operator()(uint32_t slot, uint32_t r0, uint32_t r1, uint32_t cols) const {\n"
        "            __gm__ float* ws_slot = ws_gm + (static_cast<uint64_t>(blk) * 2ULL + static_cast<uint64_t>(slot)) * kTileElems;\n"
        "            __gm__ float* out_tile = dst_gm + (static_cast<uint64_t>(blk) * kNumTiles + static_cast<uint64_t>(tile_idx)) * kTileElems;\n"
        "            for (uint32_t r = r0; r < r1; ++r) {\n"
        "                asc_copy_gm2ub(ub, ws_slot + r * kTileN, kTileN * 4U);\n"
        "                asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);\n"
        "                asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);\n"
        "                for (uint32_t c = 0U; c < cols; ++c) {\n"
        "                    ub[c] = ub[c] * 2.0F + 1.0F;\n"
        "                }\n"
        "                pipe_barrier(PIPE_ALL);\n"
        "                asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);\n"
        "                asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);\n"
        "                asc_copy_ub2gm(out_tile + r * kTileN, ub, kTileN * 4U);\n"
        "                asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
        "                asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
        "                asc_sync_pipe(PIPE_MTE3);\n"
        "            }\n"
        "            pipe_barrier(PIPE_ALL);\n"
        "        }\n"
        "    };\n"
        "    for (uint32_t t = 0U; t < kNumTiles; ++t) {\n"
        "        const MixRowConsumer consumer{workspace_gm, out_gm, row_ub, blk_idx, t};\n"
        "        ring.aiv_mix_consume_and_release(sub, kTileM, kValidRows[t], kTileN, consumer);\n"
        "    }\n"
        "    for (uint32_t i = 0U; i < 8U; ++i) { tel_ub[i] = 0U; }\n"
        "    tel_ub[0] = ring.can_claim_native_mix_handoff() ? 1U : 0U;\n"
        "    tel_ub[1] = static_cast<uint32_t>(ring.completed_tiles);\n"
        "    tel_ub[2] = static_cast<uint32_t>(ring.payload_rows_consumed);\n"
        "    tel_ub[3] = static_cast<uint32_t>(ring.zero_valid_tail_releases_total);\n"
        "    tel_ub[4] = sub;\n"
        "    pipe_barrier(PIPE_ALL);\n"
        "    asc_copy_ub2gm(telemetry_gm + (static_cast<uint64_t>(blk_idx) * 3ULL + 1ULL + static_cast<uint64_t>(sub)) * 128ULL, tel_ub, 32U);\n"
        "    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
        "    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);\n"
        "    asc_sync_pipe(PIPE_MTE3);\n"
        "#endif\n"
        "}\n",
        encoding="utf-8",
    )
    mix_abi = ParameterABI(
        fields=(
            Parameter("workspace_gm", FieldKind.POINTER, 0, 8, 8),
            Parameter("out_gm", FieldKind.POINTER, 8, 8, 8),
            Parameter("telemetry_gm", FieldKind.POINTER, 16, 8, 8),
        ),
        size=24,
        alignment=8,
    )
    mix_abi_path = tmp_path / "mix_handoff_abi.json"
    mix_abi_path.write_bytes(KERNEL_CODEC.dumps(mix_abi))
    mix_elf = compile_device(
        BuildRequest(
            source=mix_handoff_asc,
            entries=("s06_mix_1c2v_epilogue_handoff_kernel",),
            abi=mix_abi,
            mode=BuildMode.RELEASE,
            sdk=sdk,
            sku="Ascend950DT_9582",
            includes=(native_source_dir(),),
        ),
        tmp_path / "mix_handoff_cache",
    )
    mix_blocks = 2
    ws_buf = torch.zeros((mix_blocks, 2, 16, 8), device="npu", dtype=torch.float32)
    out_mix = torch.full((mix_blocks, 3, 16, 8), -777.0, device="npu", dtype=torch.float32)
    tel_buf = torch.zeros((mix_blocks, 3, 128), device="npu", dtype=torch.int32)
    mix_k = load_direct_elf_kernel(
        mix_elf.elf,
        "s06_mix_1c2v_epilogue_handoff_kernel",
        mix_abi_path,
        launcher_so=launcher_res.library_path,
        block_dim=mix_blocks,
        enable_torch_npu_queue=True,
    )
    try:
        mix_k(workspace_gm=ws_buf.data_ptr(), out_gm=out_mix.data_ptr(), telemetry_gm=tel_buf.data_ptr())
        torch.npu.synchronize()
        out_cpu = out_mix.cpu()
        tel_cpu = tel_buf.cpu()
        valid_rows_per_tile = (16, 4, 16)
        for blk in range(mix_blocks):
            # Verify AIC telemetry: native MIX hardware handoff claimed, 3 sent == 3 acked == 3 completed!
            aic_t = tel_cpu[blk, 0].tolist()
            assert aic_t[:5] == [1, 3, 3, 3, 36], f"blk {blk} AIC MIX telemetry mismatch: {aic_t}"
            # Verify AIV0 (20 rows, 0 tail releases) & AIV1 (16 rows, 1 mandatory zero-valid-row tail release!)
            aiv0_t = tel_cpu[blk, 1].tolist()
            aiv1_t = tel_cpu[blk, 2].tolist()
            assert aiv0_t[:5] == [1, 3, 20, 0, 0], f"blk {blk} AIV0 MIX telemetry mismatch: {aiv0_t}"
            assert aiv1_t[:5] == [1, 3, 16, 1, 1], f"blk {blk} AIV1 MIX telemetry mismatch: {aiv1_t}"
            for t_idx, vr in enumerate(valid_rows_per_tile):
                for r in range(16):
                    for c in range(8):
                        got = float(out_cpu[blk, t_idx, r, c].item())
                        if r < vr:
                            exp = float(blk * 1000 + t_idx * 100 + r * 10 + c) * 2.0 + 1.0
                            assert abs(got - exp) < 1e-4, (blk, t_idx, r, c, got, exp)
                        else:
                            assert got == -777.0, f"tail sentinel corrupted at {(blk, t_idx, r, c)}: {got}"
    finally:
        mix_k.close()

    record_live_npu_case_evidence(request, execution_mode="eager", backend="direct_elf")


@pytest.mark.live_npu
@pytest.mark.skipif(not _LIVE, reason="Set MINDIE_LIVE_NPU=1 on a leased Ascend A5 NPU target")
@pytest.mark.case_timeout(85)
def test_live_s06_general_templates_on_a5_silicon(tmp_path: Path, request: pytest.FixtureRequest) -> None:
    """Compile and execute all 4 general Direct-ELF templates live on Ascend A5 silicon with exact FP32 reference parity."""
    import torch
    import torch_npu  # noqa: F401

    assert torch.npu.is_available()
    sdk = detect_sdk_identity()
    launcher_res = compile_native_launcher(tmp_path / "launcher_out", enable_torch_npu_queue=True)

    # 1. fused_transform (RMSNorm + RoPE + group-32 INT8 quant + all-zero row + NaN rejection)
    ft_dir = tmp_path / "live_ft"
    ft_res = generate_motif_project(MotifKind.FUSED_TRANSFORM, ft_dir, sku="Ascend950DT_9582")
    assert ft_res.abi_path is not None
    ft_abi = KERNEL_CODEC.loads(ft_res.abi_path.read_bytes(), expect=ParameterABI)
    ft_elf = compile_device(
        BuildRequest(source=ft_res.kernel_source, entries=("fused_transform_kernel",), abi=ft_abi, mode=BuildMode.RELEASE, sdk=sdk, sku="Ascend950DT_9582"),
        tmp_path / "ft_cache",
    )
    ft_k = load_direct_elf_kernel(ft_elf.elf, "fused_transform_kernel", ft_res.abi_path, launcher_so=launcher_res.library_path, block_dim=2, enable_torch_npu_queue=True)
    try:
        ft_x_l = [[0.0] * 40, [0.15 * ((d % 7) - 3) + 0.05 for d in range(40)]]
        ft_g_l = [0.8 + 0.01 * d for d in range(40)]
        ft_p_l = [0, 7]
        ft_ref = reference_fused_transform(ft_x_l, ft_g_l, ft_p_l, eps=1e-6, rope_pairing="interleaved", group_size=32)
        x_t = torch.tensor(ft_x_l, device="npu", dtype=torch.float32)
        g_t = torch.tensor(ft_g_l, device="npu", dtype=torch.float32)
        p_t = torch.tensor(ft_p_l, device="npu", dtype=torch.int32)
        q_out = torch.full((2, 40), -99, device="npu", dtype=torch.int8)
        s_out = torch.full((2, 2), float("nan"), device="npu", dtype=torch.float32)
        nr_out = torch.full((2, 40), float("nan"), device="npu", dtype=torch.float32)
        st = torch.full((2, 8), 0x7F, device="npu", dtype=torch.int32)
        ft_k(
            x_gm=x_t.data_ptr(), gamma_gm=g_t.data_ptr(), pos_ids_gm=p_t.data_ptr(),
            quant_out_gm=q_out.data_ptr(), scale_out_gm=s_out.data_ptr(), norm_rope_gm=nr_out.data_ptr(),
            status_out_gm=st.data_ptr(), num_rows=2, hidden_dim=40, group_size=32, rope_pairing=0, eps=1e-6, status_lane_capacity=2,
        )
        torch.npu.synchronize()
        assert int(st.cpu()[0, 0].item()) | int(st.cpu()[1, 0].item()) == 0
        assert (q_out.cpu() - torch.tensor(ft_ref["quant_i8"], dtype=torch.int8)).abs().max().item() <= 1
        assert float((s_out.cpu() - torch.tensor(ft_ref["scales"], dtype=torch.float32)).abs().max().item()) < 1e-4
        assert float((nr_out.cpu() - torch.tensor(ft_ref["fp32_ref"], dtype=torch.float32)).abs().max().item()) < 1e-3
        # Exact .5 round-half-to-even verification live on A5 silicon (mean_sq=1024 -> rms=32 exact in FP32)!
        tie_vals = [127.0, 0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, 15.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        tx_t = torch.tensor([tie_vals], device="npu", dtype=torch.float32)
        tg_t = torch.full((16,), 32.0, device="npu", dtype=torch.float32)
        tp_t = torch.zeros((1,), device="npu", dtype=torch.int32)
        tq_out = torch.full((1, 16), -99, device="npu", dtype=torch.int8)
        ts_out = torch.full((1, 1), float("nan"), device="npu", dtype=torch.float32)
        tst = torch.full((2, 8), 0x7F, device="npu", dtype=torch.int32)
        ft_k(
            x_gm=tx_t.data_ptr(), gamma_gm=tg_t.data_ptr(), pos_ids_gm=tp_t.data_ptr(),
            quant_out_gm=tq_out.data_ptr(), scale_out_gm=ts_out.data_ptr(), norm_rope_gm=0,
            status_out_gm=tst.data_ptr(), num_rows=1, hidden_dim=16, group_size=16, rope_pairing=0, eps=0.0, status_lane_capacity=2,
        )
        torch.npu.synchronize()
        assert (int(tst.cpu()[0, 0].item()) | int(tst.cpu()[1, 0].item())) == 0
        assert tq_out.cpu().tolist()[0][:8] == [127, 0, 2, 2, 4, 0, -2, -2]
        # Live negative check: NaN input MUST report non-zero device status bit!
        x_t[1, 3] = float("nan")
        st.zero_()
        ft_k(
            x_gm=x_t.data_ptr(), gamma_gm=g_t.data_ptr(), pos_ids_gm=p_t.data_ptr(),
            quant_out_gm=q_out.data_ptr(), scale_out_gm=s_out.data_ptr(), norm_rope_gm=nr_out.data_ptr(),
            status_out_gm=st.data_ptr(), num_rows=2, hidden_dim=40, group_size=32, rope_pairing=0, eps=1e-6, status_lane_capacity=2,
        )
        torch.npu.synchronize()
        assert (int(st.cpu()[0, 0].item()) | int(st.cpu()[1, 0].item())) != 0
    finally:
        ft_k.close()

    # 2. multi_stream_residual (asymmetric mHC mixing + aliasing overlap status rejection)
    msr_dir = tmp_path / "live_msr"
    msr_res = generate_motif_project(MotifKind.MULTI_STREAM_RESIDUAL, msr_dir, sku="Ascend950DT_9582")
    assert msr_res.abi_path is not None
    msr_abi = KERNEL_CODEC.loads(msr_res.abi_path.read_bytes(), expect=ParameterABI)
    msr_elf = compile_device(
        BuildRequest(source=msr_res.kernel_source, entries=("multi_stream_residual_kernel",), abi=msr_abi, mode=BuildMode.RELEASE, sdk=sdk, sku="Ascend950DT_9582"),
        tmp_path / "msr_cache",
    )
    msr_k = load_direct_elf_kernel(msr_elf.elf, "multi_stream_residual_kernel", msr_res.abi_path, launcher_so=launcher_res.library_path, block_dim=2, enable_torch_npu_queue=True)
    try:
        streams_l = [[1.0, 2.0, 3.0, 4.0], [-1.0, 0.5, -0.25, 2.0], [0.25, -0.5, 1.5, -1.0]]
        deltas_l = [[0.1, 0.2, 0.3, 0.4], [0.5, -0.5, 0.25, -0.25], [-0.2, 0.4, -0.6, 0.8]]
        h_l = [[0.7, 0.2, 0.1], [0.05, 0.85, 0.1], [0.3, 0.1, 0.6]]
        b_l = [[1.0, 0.0, 0.2], [0.0, 1.0, 0.0], [0.1, 0.0, 0.9]]
        msr_ref = reference_multi_stream_residual(streams_l, deltas_l, mode="mhc_mixing", mix_matrix_h=h_l, mix_matrix_b=b_l)
        s_t = torch.tensor(streams_l, device="npu", dtype=torch.float32)
        d_t = torch.tensor(deltas_l, device="npu", dtype=torch.float32)
        h_t = torch.tensor(h_l, device="npu", dtype=torch.float32)
        b_t = torch.tensor(b_l, device="npu", dtype=torch.float32)
        o_t = torch.full((3, 4), float("nan"), device="npu", dtype=torch.float32)
        st = torch.full((2, 8), 0x7F, device="npu", dtype=torch.int32)
        msr_k(
            streams_gm=s_t.data_ptr(), deltas_gm=d_t.data_ptr(), mix_h_gm=h_t.data_ptr(), mix_b_gm=b_t.data_ptr(),
            out_gm=o_t.data_ptr(), status_out_gm=st.data_ptr(), num_streams=3, width=4, mode_mhc=1, status_lane_capacity=2,
        )
        torch.npu.synchronize()
        assert (int(st.cpu()[0, 0].item()) | int(st.cpu()[1, 0].item())) == 0
        assert float((o_t.cpu() - torch.tensor(msr_ref, dtype=torch.float32)).abs().max().item()) < 1e-5
        # Live negative checks: aliasing output onto streams_gm OR mix_h_gm under mhc_mixing MUST report error bit!
        for aliased_ptr in (s_t.data_ptr(), h_t.data_ptr()):
            st.zero_()
            msr_k(
                streams_gm=s_t.data_ptr(), deltas_gm=d_t.data_ptr(), mix_h_gm=h_t.data_ptr(), mix_b_gm=b_t.data_ptr(),
                out_gm=aliased_ptr, status_out_gm=st.data_ptr(), num_streams=3, width=4, mode_mhc=1, status_lane_capacity=2,
            )
            torch.npu.synchronize()
            assert (int(st.cpu()[0, 0].item()) | int(st.cpu()[1, 0].item())) != 0
    finally:
        msr_k.close()

    # 3. moe_route_permute (exact tie-breaking, capacity/drop/pad, permuted_token_ids, inverse_map, unpermute, & negative overflow/NaN!)
    moe_dir = tmp_path / "live_moe"
    moe_res = generate_motif_project(MotifKind.MOE_ROUTE_PERMUTE, moe_dir, sku="Ascend950DT_9582")
    assert moe_res.abi_path is not None
    moe_abi = KERNEL_CODEC.loads(moe_res.abi_path.read_bytes(), expect=ParameterABI)
    moe_elf = compile_device(
        BuildRequest(source=moe_res.kernel_source, entries=("moe_route_permute_kernel",), abi=moe_abi, mode=BuildMode.RELEASE, sdk=sdk, sku="Ascend950DT_9582"),
        tmp_path / "moe_cache",
    )
    moe_k = load_direct_elf_kernel(moe_elf.elf, "moe_route_permute_kernel", moe_res.abi_path, launcher_so=launcher_res.library_path, block_dim=1, enable_torch_npu_queue=True)
    try:
        logits_l = [[1.0, 1.0, 0.5, -2.0], [2.0, 0.1, 1.5, -3.0], [1.8, 1.7, 0.2, -1.0]]
        toks_l = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        moe_ref = reference_moe_route_permute(logits_l, toks_l, top_k=2, capacity_per_expert=2, renorm_after_topk=True)
        lg_t = torch.tensor(logits_l, device="npu", dtype=torch.float32)
        tk_t = torch.tensor(toks_l, device="npu", dtype=torch.float32)
        eids_t = torch.full((3, 2), -99, device="npu", dtype=torch.int32)
        ew_t = torch.full((3, 2), float("nan"), device="npu", dtype=torch.float32)
        cnt_t = torch.full((4,), 999, device="npu", dtype=torch.int32)
        perm_t = torch.full((4, 2), 999, device="npu", dtype=torch.int32)
        inv_t = torch.full((3, 2, 2), 999, device="npu", dtype=torch.int32)
        unperm_t = torch.full((3, 2), float("nan"), device="npu", dtype=torch.float32)
        st = torch.full((1, 8), 0x7F, device="npu", dtype=torch.int32)
        moe_k(
            logits_gm=lg_t.data_ptr(), tokens_gm=tk_t.data_ptr(),
            expert_ids_out_gm=eids_t.data_ptr(), weights_out_gm=ew_t.data_ptr(),
            expert_counts_gm=cnt_t.data_ptr(), permuted_token_ids_gm=perm_t.data_ptr(),
            inverse_map_gm=inv_t.data_ptr(), unpermuted_out_gm=unperm_t.data_ptr(),
            status_out_gm=st.data_ptr(),
            num_tokens=3, num_experts=4, expert_offset=0, num_local_experts=4,
            top_k=2, capacity_per_expert=2, hidden_dim=2, renorm_after_topk=1, error_on_overflow=0, status_lane_capacity=1,
        )
        torch.npu.synchronize()
        assert int(st.cpu()[0, 0].item()) == 0
        assert eids_t.cpu().tolist() == moe_ref["selected_experts"]
        assert cnt_t.cpu().tolist() == moe_ref["valid_counts"]
        assert perm_t.cpu().tolist() == moe_ref["permuted_token_ids"]
        assert inv_t.cpu().tolist() == [[list(p) for p in row] for row in moe_ref["inverse_map"]]
        assert float((ew_t.cpu() - torch.tensor(moe_ref["selected_weights"], dtype=torch.float32)).abs().max().item()) < 1e-4
        assert float((unperm_t.cpu() - torch.tensor(moe_ref["unpermuted"], dtype=torch.float32)).abs().max().item()) < 1e-4
        # Live negative check 1: error_on_overflow=1 MUST report ERR_CAPACITY_OVERFLOW (1 << 2)!
        st.zero_()
        moe_k(
            logits_gm=lg_t.data_ptr(), tokens_gm=tk_t.data_ptr(),
            expert_ids_out_gm=eids_t.data_ptr(), weights_out_gm=ew_t.data_ptr(),
            expert_counts_gm=cnt_t.data_ptr(), permuted_token_ids_gm=perm_t.data_ptr(),
            inverse_map_gm=inv_t.data_ptr(), unpermuted_out_gm=unperm_t.data_ptr(),
            status_out_gm=st.data_ptr(),
            num_tokens=3, num_experts=4, expert_offset=0, num_local_experts=4,
            top_k=2, capacity_per_expert=2, hidden_dim=2, renorm_after_topk=1, error_on_overflow=1, status_lane_capacity=1,
        )
        torch.npu.synchronize()
        assert (int(st.cpu()[0, 0].item()) & (1 << 2)) != 0
        # Live negative check 2: NaN logit MUST report ERR_NON_FINITE (1 << 1)!
        lg_t[1, 2] = float("nan")
        st.zero_()
        moe_k(
            logits_gm=lg_t.data_ptr(), tokens_gm=tk_t.data_ptr(),
            expert_ids_out_gm=eids_t.data_ptr(), weights_out_gm=ew_t.data_ptr(),
            expert_counts_gm=cnt_t.data_ptr(), permuted_token_ids_gm=perm_t.data_ptr(),
            inverse_map_gm=inv_t.data_ptr(), unpermuted_out_gm=unperm_t.data_ptr(),
            status_out_gm=st.data_ptr(),
            num_tokens=3, num_experts=4, expert_offset=0, num_local_experts=4,
            top_k=2, capacity_per_expert=2, hidden_dim=2, renorm_after_topk=1, error_on_overflow=0, status_lane_capacity=1,
        )
        torch.npu.synchronize()
        assert (int(st.cpu()[0, 0].item()) & (1 << 1)) != 0
    finally:
        moe_k.close()

    # 4. streaming_topk (cross-block tie-breaking, L < K, L == 0, index_offset=100, plus live NaN & int32 overflow vetoes!)
    tk_dir = tmp_path / "live_tk"
    tk_res = generate_motif_project(MotifKind.STREAMING_TOPK, tk_dir, sku="Ascend950DT_9582")
    assert tk_res.abi_path is not None
    tk_abi = KERNEL_CODEC.loads(tk_res.abi_path.read_bytes(), expect=ParameterABI)
    tk_elf = compile_device(
        BuildRequest(source=tk_res.kernel_source, entries=("streaming_topk_kernel",), abi=tk_abi, mode=BuildMode.RELEASE, sdk=sdk, sku="Ascend950DT_9582"),
        tmp_path / "tk_cache",
    )
    tk_k = load_direct_elf_kernel(tk_elf.elf, "streaming_topk_kernel", tk_res.abi_path, launcher_so=launcher_res.library_path, block_dim=2, enable_torch_npu_queue=True)
    try:
        sc_l = [
            [2.0, 2.0, 2.0, 2.0, 2.0, 5.0, 2.0, 5.0, 2.0, 2.0],
            [3.0, 1.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0],
            [7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0],
        ]
        vl_l = [10, 2, 0]
        ref_v, ref_i = reference_streaming_topk(sc_l, k=4, block_size=4, valid_prefix_lens=vl_l, index_offset=100)
        sc_t = torch.tensor(sc_l, device="npu", dtype=torch.float32)
        vl_t = torch.tensor(vl_l, device="npu", dtype=torch.int32)
        ov_t = torch.full((3, 4), float("nan"), device="npu", dtype=torch.float32)
        oi_t = torch.full((3, 4), -99, device="npu", dtype=torch.int32)
        st = torch.full((2, 8), 0x7F, device="npu", dtype=torch.int32)
        tk_k(
            scores_gm=sc_t.data_ptr(), valid_lens_gm=vl_t.data_ptr(), out_vals_gm=ov_t.data_ptr(),
            out_idxs_gm=oi_t.data_ptr(), status_out_gm=st.data_ptr(),
            num_rows=3, row_stride=10, row_len=10, top_k=4, block_size=4, index_offset=100, status_lane_capacity=2, reject_nan=1,
        )
        torch.npu.synchronize()
        assert (int(st.cpu()[0, 0].item()) | int(st.cpu()[1, 0].item())) == 0
        assert oi_t.cpu().tolist() == ref_i
        assert oi_t.cpu().tolist()[0] == [105, 107, 100, 101]
        assert float((ov_t.cpu() - torch.tensor(ref_v, dtype=torch.float32)).abs().max().item()) == 0.0
        # Live R52 masked-tail boundary check: index_offset=INT32_MAX, row_len=2, valid_len=1 MUST SUCCEED with index=INT32_MAX!
        sc_b = torch.tensor([[3.5, 9.0]], device="npu", dtype=torch.float32)
        vl_b = torch.tensor([1], device="npu", dtype=torch.int32)
        ov_b = torch.full((1, 1), float("nan"), device="npu", dtype=torch.float32)
        oi_b = torch.full((1, 1), -99, device="npu", dtype=torch.int32)
        st.zero_()
        tk_k(
            scores_gm=sc_b.data_ptr(), valid_lens_gm=vl_b.data_ptr(), out_vals_gm=ov_b.data_ptr(),
            out_idxs_gm=oi_b.data_ptr(), status_out_gm=st.data_ptr(),
            num_rows=1, row_stride=2, row_len=2, top_k=1, block_size=2, index_offset=0x7FFFFFFF, status_lane_capacity=2, reject_nan=1,
        )
        torch.npu.synchronize()
        assert (int(st.cpu()[0, 0].item()) | int(st.cpu()[1, 0].item())) == 0
        assert oi_b.cpu().tolist() == [[2147483647]]
        # Live negative check 1: int32 index overflow MUST report ERR_INDEX_OVERFLOW (1 << 1)!
        st.zero_()
        tk_k(
            scores_gm=sc_t.data_ptr(), valid_lens_gm=vl_t.data_ptr(), out_vals_gm=ov_t.data_ptr(),
            out_idxs_gm=oi_t.data_ptr(), status_out_gm=st.data_ptr(),
            num_rows=3, row_stride=10, row_len=10, top_k=4, block_size=4, index_offset=0x7FFFFFFA, status_lane_capacity=2, reject_nan=1,
        )
        torch.npu.synchronize()
        assert ((int(st.cpu()[0, 0].item()) | int(st.cpu()[1, 0].item())) & (1 << 1)) != 0
        # Live negative check 2: NaN score under reject_nan=1 MUST report ERR_NAN_REJECTED (1 << 2)!
        sc_t[0, 3] = float("nan")
        st.zero_()
        tk_k(
            scores_gm=sc_t.data_ptr(), valid_lens_gm=vl_t.data_ptr(), out_vals_gm=ov_t.data_ptr(),
            out_idxs_gm=oi_t.data_ptr(), status_out_gm=st.data_ptr(),
            num_rows=3, row_stride=10, row_len=10, top_k=4, block_size=4, index_offset=100, status_lane_capacity=2, reject_nan=1,
        )
        torch.npu.synchronize()
        assert ((int(st.cpu()[0, 0].item()) | int(st.cpu()[1, 0].item())) & (1 << 2)) != 0
    finally:
        tk_k.close()

    record_live_npu_case_evidence(request, execution_mode="eager", backend="direct_elf")
