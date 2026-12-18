# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Self-contained live Ascend NPU guard suite replaying all real combat scenarios.

Split into independent per-subsystem hardware tests (P1-29 / P1-30) checking
correctness & evidence-integrity invariants without brittle historical timing thresholds:

    MINDIE_LIVE_NPU=1 pytest -v tests/kernel/test_combat_scenarios_live_npu.py
"""

from __future__ import annotations

import ctypes
import gc
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
from mindie_agent.contracts.kernel import GateCode, PromotionVerdict
from mindie_agent.kernel.build import compile_device, detect_sdk_identity, syntax_precheck
from mindie_agent.kernel.diagnostics import diagnose_fault_log, extract_fault_pcs
from mindie_agent.kernel.evaluate import evaluate_universal_bench
from mindie_agent.kernel.motif_generator import generate_motif_project
from mindie_agent.kernel.target_kit.capture_replay import (
    analyze_routing_histogram,
    capture_module_calls,
    compare_logits_k3,
    replay_captured_call,
)
from mindie_agent.kernel.target_kit.direct_elf_harness import (
    compile_native_launcher,
    load_direct_elf_kernel,
    native_source_dir,
    run_universal_abba_bench,
)
from mindie_agent.kernel.target_kit.linearity_sweeper import (
    NpuLinearityRunner,
    sweep_npu_2d_linearity,
)
from mindie_agent.kernel.target_kit.overlay_stacker import (
    OverlayLayerSpec,
    build_symlink_overlay,
    verify_hit_receipt,
)
from mindie_agent.kernel.target_kit.sanitizer_runner import (
    SanitizerRunConfig,
    run_isolated_sanitizer,
    symbolize_findings,
)
from mindie_agent.kernel.target_kit.stateful_verify import (
    run_npu_high_slot_64bit_test,
    run_npu_stateful_fork_test,
)
from mindie_agent.kernel.target_kit.stride_diagnostic import (
    NpuStrideProbeConfig,
    probe_npu_stride_bandwidth,
)

_LIVE = os.environ.get("MINDIE_LIVE_NPU") == "1"


def _visible_die_count() -> int:
    raw = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
    if not raw:
        return 0
    return len([part for part in raw.split(",") if part.strip().isdecimal()])


@pytest.mark.live_npu
@pytest.mark.skipif(not _LIVE, reason="Set MINDIE_LIVE_NPU=1 on a leased Ascend NPU target")
@pytest.mark.case_timeout(90)
def test_live_combat_01_direct_elf_queued_launcher_and_graph_lifetime(tmp_path: Path) -> None:
    """Compile paged_gather_attn Direct-ELF + queued launcher, verify eager, 10x NPUGraph after unload, & cycle ring."""
    import torch
    import torch_npu  # noqa: F401

    assert torch.npu.is_available()
    sdk = detect_sdk_identity()
    assert sdk and "unknown" not in sdk.lower() and sdk != "latest"

    motif_dir = tmp_path / "motif_paged"
    res_motif = generate_motif_project("paged_gather_attn", motif_dir, sku="Ascend950DT_9582", force=False)
    asc_path = res_motif.kernel_source
    abi_path = res_motif.abi_path
    assert abi_path is not None and asc_path.is_file() and abi_path.is_file()

    # Fast syntax precheck reports warm_ms=None by default (P2-01) and zero errors
    diag = syntax_precheck(asc_path, includes=(native_source_dir(),))
    assert diag.warm_ms is None
    assert not any(f.severity in {"error", "fatal error"} for f in diag.findings)

    # Compile Direct-ELF with MINDIE_CYCLE_TIMER_ENABLE=1 + -lineinfo
    from mindie_agent.contracts.kernel import KERNEL_CODEC, BuildMode, ParameterABI
    from mindie_agent.kernel.build import BuildRequest

    abi = KERNEL_CODEC.loads(abi_path.read_bytes(), expect=ParameterABI)
    elf_res = compile_device(
        BuildRequest(
            source=asc_path,
            entries=("paged_gather_attn_kernel",),
            abi=abi,
            mode=BuildMode.RELEASE,
            sdk=sdk,
            includes=(native_source_dir(),),
            macros=("MINDIE_CYCLE_TIMER_ENABLE=1",),
            flags=("-lineinfo",),
        ),
        tmp_path / "elf_cache",
    )
    assert elf_res.elf.is_file()

    # Load and execute through typed LoadedElfKernel (P1-05) + ACLGraph lifetime pinning (P0-07)
    launcher_res = compile_native_launcher(tmp_path / "launcher_out", enable_torch_npu_queue=True)
    lib = ctypes.CDLL(str(launcher_res.library_path))
    lib.mindie_elf_module_refcount.argtypes = (ctypes.c_uint64,)
    lib.mindie_elf_module_refcount.restype = ctypes.c_int32

    head_dim = 16
    num_pages = 8
    num_queries = 4
    pages_per_query = 2
    ring_cap = 16
    block_dim = 4
    page_stride = head_dim * 4

    kv_a = torch.arange(1, num_pages * head_dim + 1, device="npu", dtype=torch.float32).reshape(num_pages, head_dim)
    kv_b = kv_a * 2.0 + 0.5
    kv_buf = kv_a.clone()
    ptable = torch.tensor([[0, 1], [2, 3], [4, 5], [-1, -1]], device="npu", dtype=torch.int32)
    out_o = torch.full((num_queries, head_dim), float("nan"), device="npu", dtype=torch.float32)
    out_lse = torch.full((num_queries,), float("nan"), device="npu", dtype=torch.float32)
    cycle_ring = torch.zeros((block_dim, ring_cap, 3), device="npu", dtype=torch.int64)

    def _expected(kv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        exp_o = torch.zeros((num_queries, head_dim), device="cpu", dtype=torch.float32)
        exp_lse = torch.full((num_queries,), -3.4028234663852886e38, device="cpu", dtype=torch.float32)
        kv_cpu = kv.cpu()
        pt_cpu = ptable.cpu().tolist()
        for q in range(num_queries):
            valid = [p for p in pt_cpu[q] if p >= 0]
            if valid:
                pages = kv_cpu[valid]
                exp_o[q] = pages.mean(dim=0)
                exp_lse[q] = math.log(float(len(valid)))
        return exp_o, exp_lse

    kernel = load_direct_elf_kernel(
        elf_res.elf,
        "paged_gather_attn_kernel",
        abi_path,
        launcher_so=launcher_res.library_path,
        block_dim=block_dim,
        enable_torch_npu_queue=True,
    )
    gen = kernel.module_generation
    assert lib.mindie_elf_module_refcount(gen) == 1

    # Eager execution through torch_npu OpCommand queue
    kernel(
        kv_pool_gm=kv_buf.data_ptr(),
        page_table_gm=ptable.data_ptr(),
        out_o_gm=out_o.data_ptr(),
        out_lse_gm=out_lse.data_ptr(),
        cycle_ring_gm=cycle_ring.data_ptr(),
        kv_page_stride_bytes=page_stride,
        kv_alloc_bytes=kv_buf.numel() * 4,
        num_queries=num_queries,
        pages_per_query=pages_per_query,
        page_payload_bytes=page_stride,
        emit_partial_lse=1,
        ring_capacity=ring_cap,
        head_dim_elems=head_dim,
    )
    torch.npu.synchronize()
    exp_o_a, exp_lse_a = _expected(kv_a)
    assert float((out_o.cpu() - exp_o_a).abs().max().item()) == 0.0
    assert float((out_lse.cpu()[:3] - exp_lse_a[:3]).abs().max().item()) < 1e-3
    assert float(out_lse.cpu()[3].item()) < -1e30

    # Per-lane cycle records emitted without cross-core overwrite (P0-10)
    ring_cpu = cycle_ring.cpu()
    non_empty_lanes = [int((ring_cpu[b, :, 1] > 0).sum().item()) for b in range(block_dim)]
    assert non_empty_lanes[:3] == [4, 4, 4] or all(c > 0 for c in non_empty_lanes[:3])

    # Capture NPUGraph -> refcount pins -> unload while graph alive -> 10x alternating replays succeed!
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        kernel(
            kv_pool_gm=kv_buf.data_ptr(),
            page_table_gm=ptable.data_ptr(),
            out_o_gm=out_o.data_ptr(),
            out_lse_gm=out_lse.data_ptr(),
            cycle_ring_gm=cycle_ring.data_ptr(),
            kv_page_stride_bytes=page_stride,
            kv_alloc_bytes=kv_buf.numel() * 4,
            num_queries=num_queries,
            pages_per_query=pages_per_query,
            page_payload_bytes=page_stride,
            emit_partial_lse=1,
            ring_capacity=ring_cap,
            head_dim_elems=head_dim,
        )
    torch.npu.synchronize()
    assert lib.mindie_elf_module_refcount(gen) >= 2

    kernel.close()  # Unload while captured graph is still alive
    assert lib.mindie_elf_module_refcount(gen) >= 1

    exp_o_b, _ = _expected(kv_b)
    for step in range(10):
        src = kv_a if step % 2 == 0 else kv_b
        exp_o = exp_o_a if step % 2 == 0 else exp_o_b
        kv_buf.copy_(src)
        out_o.fill_(float("nan"))
        g.replay()
        torch.npu.synchronize()
        assert float((out_o.cpu() - exp_o).abs().max().item()) == 0.0

    del g
    gc.collect()
    torch.npu.synchronize()
    assert lib.mindie_elf_module_refcount(gen) == 0


@pytest.mark.live_npu
@pytest.mark.skipif(not _LIVE, reason="Set MINDIE_LIVE_NPU=1 on a leased Ascend NPU target")
@pytest.mark.case_timeout(90)
def test_live_combat_02_interleaved_kv_stride_and_bench_integrity(tmp_path: Path) -> None:
    """Identical-kernel interleaved KV preserves stride (~1.0x), wrong graph/NaN fail, Triton starter verifies."""
    import torch
    import torch_npu  # noqa: F401

    assert torch.npu.is_available()

    # 1. P0-05: Identical-kernel interleaved KV negative control (zero manufactured compaction speedup)
    observed_strides: list[tuple[int, ...]] = []

    def _gather_k(k_view: torch.Tensor, idx: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        observed_strides.append(tuple(k_view.stride()))
        torch.index_select(k_view, 0, idx, out=out)
        return out

    def _setup_interleaved() -> dict[str, torch.Tensor]:
        pool = torch.randn((2048, 2, 128, 256), device="npu", dtype=torch.bfloat16)
        k_view = pool[:, 0]  # non-contiguous stride (65536, 256, 1) -> 131072B block stride
        idx = torch.arange(0, 256, device="npu", dtype=torch.int64)
        out = torch.empty((256, 128, 256), device="npu", dtype=torch.bfloat16)
        return {"k_view": k_view, "idx": idx, "out": out}

    ident_receipt = run_universal_abba_bench(
        baseline_fn=_gather_k,
        candidate_fn=_gather_k,
        setup_inputs_fn=_setup_interleaved,
        blocks=4,
        replays_per_block=4,
        warmup_iters=2,
        name="interleaved_kv_identity_guard",
        backend="aclnn",
        region="qsa",
    )
    assert ident_receipt.passed is True
    assert ident_receipt.achieved_cold_l2 is True
    assert len(set(observed_strides)) == 1 and observed_strides[0] == (65536, 256, 1)
    assert 0.80 <= ident_receipt.speedup_x <= 1.25

    # 2. P0-03: Deterministically wrong ACLGraph output (finite zeros) MUST fail graph_replay
    def _bad_graph_candidate(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        if torch.npu.is_current_stream_capturing():
            out.zero_()
        else:
            out.copy_(x * 2.0)
        return out

    bad_graph_rec = run_universal_abba_bench(
        baseline_fn=lambda x, out: out.copy_(x * 2.0),
        candidate_fn=_bad_graph_candidate,
        setup_inputs_fn=lambda: {
            "x": torch.randn((1024, 256), device="npu", dtype=torch.float32),
            "out": torch.empty((1024, 256), device="npu", dtype=torch.float32),
        },
        blocks=2,
        replays_per_block=2,
        warmup_iters=1,
        cold_l2=False,
        name="wrong_graph_zeros_guard",
    )
    assert bad_graph_rec.graph_replay_deterministic is True
    assert bad_graph_rec.graph_replay_passed is False
    assert bad_graph_rec.passed is False

    # 3. P0-04: Baseline NaN MUST fail parity (never rel_l2=0, cosine=1)
    nan_rec = run_universal_abba_bench(
        baseline_fn=lambda x: x + float("nan"),
        candidate_fn=lambda x: x.clone(),
        setup_inputs_fn=lambda: {"x": torch.randn((1024,), device="npu", dtype=torch.float32)},
        blocks=2,
        replays_per_block=2,
        warmup_iters=1,
        use_npu_graph=False,
        cold_l2=False,
        name="baseline_nan_guard",
    )
    assert nan_rec.parity_passed is False and nan_rec.passed is False

    # 4. P1-16: Stride diagnostic holds gather count and execution mode fixed
    stride_res = probe_npu_stride_bandwidth(
        NpuStrideProbeConfig(
            num_blocks=1024,
            block_size=128,
            num_kv_heads=1,
            head_dim=256,
            selected_blocks=256,
            dtype="bf16",
            iters=6,
            warmup=2,
            flush_l2=True,
        )
    )
    assert stride_res.real_layout_stride == 131_072
    assert stride_res.gather_count == 2 and stride_res.execution_mode == "eager"

    # 5. P1-06: Generated Triton starter bench.py emits valid mindie-universal-bench/1 receipt
    triton_dir = tmp_path / "motif_triton"
    generate_motif_project("triton_vector_fusion", triton_dir, sku="Ascend950DT_9582", force=False)
    triton_env = dict(os.environ)
    triton_env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
    triton_out = subprocess.check_output(
        [
            sys.executable,
            str(triton_dir / "bench.py"),
            "--rows",
            "4096",
            "--cols",
            "4096",
            "--warmup",
            "10",
            "--blocks",
            "6",
            "--iters",
            "16",
        ],
        env=triton_env,
        text=True,
        timeout=60,
    )
    triton_doc = json.loads(triton_out)
    assert triton_doc["schema"] == "mindie-universal-bench/1"
    assert triton_doc["passed"] is True and len(triton_doc["source_sha256"]) == 64
    v_triton = evaluate_universal_bench(triton_doc, min_speedup=1.0)
    assert v_triton.promotion_verdict is PromotionVerdict.PASS

    # 6. P1-11: Preallocated 2D linearity sweep catches injected fallback
    prealloc: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def _lin_factory(c: int, b: int) -> NpuLinearityRunner:
        if (c, b) not in prealloc:
            x = torch.randn((c, b), device="npu", dtype=torch.bfloat16)
            y = torch.empty_like(x)
            prealloc[(c, b)] = (x, y)
        x, y = prealloc[(c, b)]
        return NpuLinearityRunner(
            candidate_fn=lambda: torch.nn.functional.silu(x, inplace=False),
            baseline_fn=lambda: torch.nn.functional.silu(x, inplace=False),
            used_fallback=(c == 2048 and b == 64),
        )

    lin = sweep_npu_2d_linearity(
        contexts=(1024, 2048),
        batches=(32, 64),
        kernel_runner_factory=_lin_factory,
        floor_us_fn=lambda c, b: (c * b * 4) / 4.0e6,
        iters=4,
        use_npu_graph=False,
        cold_l2=False,
    )
    assert lin.gate.points_checked == 4 and lin.gate.code is not GateCode.PASS


@pytest.mark.live_npu
@pytest.mark.skipif(not _LIVE, reason="Set MINDIE_LIVE_NPU=1 on a leased Ascend NPU target")
@pytest.mark.case_timeout(90)
def test_live_combat_03_diagnostics_and_sanitizer_guards(tmp_path: Path) -> None:
    """Real mssanitizer clean pass, silent rc=0 OOB rejection + fat .so PcSourceMapper, and CPU no-op rejection."""
    # 1. Clean torch_npu workload under mssanitizer passes with >= 1 verified kernel hit
    clean_rep = run_isolated_sanitizer(
        SanitizerRunConfig(
            tool="memcheck",
            command=(
                sys.executable,
                "-c",
                "import torch, torch_npu; x = torch.ones(256, device='npu'); y = (x + 1.0).sum(); torch.npu.synchronize()",
            ),
            min_expected_hits=1,
            timeout_s=45.0,
        ),
        log_dir=tmp_path / "san_clean",
    )
    assert clean_rep.passed is True and clean_rep.verified_kernel_hits >= 1 and clean_rep.error_count == 0

    # 2. CPU no-op strictly rejected
    noop_rep = run_isolated_sanitizer(
        SanitizerRunConfig(
            tool="memcheck",
            command=(sys.executable, "-c", "print('noop')"),
            min_expected_hits=1,
            timeout_s=30.0,
        )
    )
    assert noop_rep.passed is False and "zero_or_insufficient_kernel_hits" in noop_rep.failure_reasons

    # 3. Compile instrumented fat .so with intentional OOB write -> verify mssanitizer catches rc=0 OOB & symbolizes PC
    from mindie_agent.contracts.kernel import BuildMode
    from mindie_agent.kernel.build import SharedLibRequest, compile_shared_lib

    oob_src = tmp_path / "oob_guard.asc"
    oob_src.write_text(
        "#include <acl/acl.h>\n"
        "__global__ __vector__ void oob_guard_kernel(__gm__ float* out) {\n"
        "    if (get_block_idx() == 0) {\n"
        "        out[1024] = 42.0F;\n"
        "    }\n"
        "}\n"
        "extern \"C\" void launch_oob_guard(void* stream) {\n"
        "    void* dev = nullptr;\n"
        "    aclrtMalloc(&dev, 64, ACL_MEM_MALLOC_HUGE_FIRST);\n"
        "    oob_guard_kernel<<<1, nullptr, stream>>>(reinterpret_cast<float*>(dev));\n"
        "    aclrtSynchronizeStream(stream);\n"
        "    aclrtFree(dev);\n"
        "}\n",
        encoding="utf-8",
    )
    so_res = compile_shared_lib(
        SharedLibRequest(
            source=oob_src,
            sdk=detect_sdk_identity(),
            mode=BuildMode.SANITIZER,
            flags=("-g", "-lineinfo"),
        ),
        tmp_path / "oob_cache",
    )
    runner_py = tmp_path / "run_oob.py"
    runner_py.write_text(
        "import ctypes, torch, torch_npu\n"
        f"lib = ctypes.CDLL({str(so_res.library)!r})\n"
        "lib.launch_oob_guard.argtypes = (ctypes.c_void_p,)\n"
        "torch.npu.set_device(0)\n"
        "s = torch.npu.current_stream()\n"
        "lib.launch_oob_guard(int(s.npu_stream))\n"
        "torch.npu.synchronize()\n",
        encoding="utf-8",
    )
    oob_rep = run_isolated_sanitizer(
        SanitizerRunConfig(
            tool="memcheck",
            command=(sys.executable, str(runner_py)),
            target_kernel="oob_guard_kernel",
            min_expected_hits=1,
            timeout_s=45.0,
            binary_path=so_res.library,
        ),
        log_dir=tmp_path / "san_oob",
    )
    assert oob_rep.passed is False and oob_rep.error_count >= 1
    assert any(f.source_location and "oob_guard.asc:" in f.source_location for f in oob_rep.findings)
    raw_log = Path(oob_rep.raw_log_path).read_text(encoding="utf-8") if oob_rep.raw_log_path else ""
    assert all(p.pc_hex is not None and not p.pc_hex.startswith("0x120") for p in extract_fault_pcs(raw_log))
    diag_rep = diagnose_fault_log(so_res.library, raw_log)
    assert diag_rep.status == "resolved"
    sym_direct = symbolize_findings(oob_rep.findings, so_res.library)
    assert any(f.source_location and "oob_guard.asc:" in f.source_location for f in sym_direct)


@pytest.mark.live_npu
@pytest.mark.skipif(not _LIVE, reason="Set MINDIE_LIVE_NPU=1 on a leased Ascend NPU target")
@pytest.mark.case_timeout(90)
def test_live_combat_04_stateful_64bit_and_mtp_fork() -> None:
    """Real >2 GiB 64-bit slot test rejects no-op & passes real write; 2-step MTP fork catches branch-2 bug."""
    import torch
    import torch_npu  # noqa: F401

    assert torch.npu.is_available()

    # P0-12 negative: no-op kernel MUST FAIL high-slot 64-bit test
    hs_noop = run_npu_high_slot_64bit_test(
        lambda pool, slot: None,
        slot_shape=(32, 128, 128),
        dtype="bf16",
        high_slot=2048,
        low_slot=3,
    )
    assert hs_noop.verdict.value == "fail"

    # P0-12 positive: real write at exact start offset 2^31 passes
    hs_ok = run_npu_high_slot_64bit_test(
        lambda pool, slot: (pool[slot].add_(1.0), pool[slot].sum())[1],
        slot_shape=(32, 128, 128),
        dtype="bf16",
        high_slot=2048,
        low_slot=3,
        reference_step_fn=lambda pool, slot: (pool[slot].add_(1.0), pool[slot].sum())[1],
    )
    assert hs_ok.verdict.value == "pass" and hs_ok.crosses_int32_bytes is True
    assert hs_ok.high_slot_byte_offset == 1 << 31

    # P0-12: 2-step MTP fork catches branch-specific step-2 corruption on accept=1
    init_state = torch.randn(8, 32, 64, device="npu", dtype=torch.bfloat16)

    def _clean_step(st: torch.Tensor, acc: int, _step_idx: int) -> torch.Tensor:
        st.add_(float(acc) * 0.1 + 0.05)
        return st.clone()

    last_step1_branch = {"acc": -1}

    def _buggy_step2_branch1(st: torch.Tensor, acc: int, step_idx: int) -> torch.Tensor:
        st.add_(float(acc) * 0.1 + 0.05)
        if step_idx == 0:
            last_step1_branch["acc"] = acc
        elif step_idx == 1 and last_step1_branch["acc"] == 1 and torch.npu.is_current_stream_capturing():
            st.add_(5.0)
        return st.clone()

    sf_ok = run_npu_stateful_fork_test(
        baseline_step_fn=_clean_step,
        candidate_step_fn=_clean_step,
        initial_state_tensor=init_state,
        accept_outcomes=(0, 1, 2, 3),
        replay_count=2,
    )
    assert sf_ok.verdict.value == "pass" and sf_ok.graph_outcomes_checked == (0, 1, 2, 3)

    sf_bad = run_npu_stateful_fork_test(
        baseline_step_fn=_clean_step,
        candidate_step_fn=_buggy_step2_branch1,
        initial_state_tensor=init_state,
        accept_outcomes=(0, 1, 2, 3),
        replay_count=2,
    )
    assert sf_bad.verdict.value == "fail" and 1 in sf_bad.failed_graph_outcomes


@pytest.mark.live_npu
@pytest.mark.skipif(not _LIVE, reason="Set MINDIE_LIVE_NPU=1 on a leased Ascend NPU target")
@pytest.mark.case_timeout(90)
def test_live_combat_05_capture_replay_and_overlay_workers(tmp_path: Path) -> None:
    """Pre-hook in-place capture + wrong-baseline rejection + k3 KL + real subprocess startup overlay receipts."""
    import torch
    import torch_npu  # noqa: F401

    assert torch.npu.is_available()

    # 1. P0-13 + P0-14: Pre-hook captures pre-mutation inputs; wrong baseline rejected; weights_only=True
    class _InPlaceKvUpdate(torch.nn.Module):
        def forward(self, k_view: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
            k_view.add_(delta)
            return k_view.sum(dim=-1)

    mod = _InPlaceKvUpdate()
    cap_dir = tmp_path / "cap_inplace"
    pool = torch.randn(16, 2, 32, 64, device="npu", dtype=torch.bfloat16)
    delta = torch.ones((16, 32, 64), device="npu", dtype=torch.bfloat16) * 0.25
    with capture_module_calls(mod, cap_dir, max_calls=1):
        _ = mod(pool[:, 0], delta)

    rep_ok = replay_captured_call(
        cap_dir / "manifest.json",
        0,
        baseline_fn=lambda kv, d: (kv.add_(d), kv.sum(dim=-1))[1],
        candidate_fn=lambda kv, d: (kv.add_(d), kv.sum(dim=-1))[1],
    )
    assert rep_ok.passed is True and rep_ok.baseline_verified is True and rep_ok.strides_preserved is True

    rep_wrong_base = replay_captured_call(
        cap_dir / "manifest.json",
        0,
        baseline_fn=lambda kv, d: kv.sum(dim=-1) * 3.0,
        candidate_fn=lambda kv, d: kv.sum(dim=-1) * 3.0,
    )
    assert rep_wrong_base.baseline_verified is False and rep_wrong_base.passed is False

    # Routing histogram (without replacement) + chunked k3 KL
    perm = torch.stack([torch.randperm(32, device="npu", dtype=torch.int32)[:8] for _ in range(128)])
    hist = analyze_routing_histogram(perm, num_experts=256)
    assert hist.routing_regime == "highly_concentrated"
    ref_logits = torch.randn(8, 4, 8192, device="npu", dtype=torch.float32)
    assert compare_logits_k3(ref_logits, ref_logits.to(torch.bfloat16).float(), k3_kl_tol=1e-3).passed is True
    assert compare_logits_k3(ref_logits, ref_logits * 1.25, k3_kl_tol=1e-3).passed is False

    # 2. P1-22 + P1-23 + P2-08: Real subprocess normal Python startup overlay + multi-rank + zero-hit overwrite
    base_site = tmp_path / "base_site"
    base_pkg = base_site / "live_eng"
    (base_pkg / "attn").mkdir(parents=True)
    (base_pkg / "__init__.py").write_text("VER = 'stock'\n", encoding="utf-8")
    (base_pkg / "attn" / "__init__.py").write_text("", encoding="utf-8")
    (base_pkg / "attn" / "k.py").write_text("def run_k(n): return ('stock', n)\n", encoding="utf-8")

    patch_k = tmp_path / "k_patched.py"
    patch_k.write_text(
        "from mindie_agent.kernel.target_kit.overlay_stacker import get_default_tracker\n"
        "def run_k(n):\n"
        "    get_default_tracker().record('live_qsa_k', shape=(n,), backend='triton', phase='runtime_exec')\n"
        "    return ('patched', n)\n",
        encoding="utf-8",
    )
    ov_dir = tmp_path / "ov_live"
    comp = build_symlink_overlay(
        base_pkg,
        (OverlayLayerSpec("qsa_l", "live_eng", tmp_path, {"attn/k.py": patch_k}),),
        ov_dir,
    )
    repo_root = Path(__file__).resolve().parents[2]
    receipt_dir = tmp_path / "receipts"
    receipt_dir.mkdir()

    for rank in (0, 1):
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{comp.pythonpath_entry}:{base_site}:{repo_root}"
        env["MINDIE_KERNEL_RECEIPT_PATH"] = str(receipt_dir)
        env["MINDIE_KERNEL_RUN_ID"] = "live-guard-run-1"
        env["RANK"] = str(rank)
        out = subprocess.check_output(
            [sys.executable, "-c", "import live_eng.attn.k as k; print(k.run_k(8))"],
            env=env,
            text=True,
            timeout=20,
        )
        assert "('patched', 8)" in out

    ver_multi = verify_hit_receipt(
        receipt_dir,
        ("live_qsa_k",),
        expected_run_id="live-guard-run-1",
        expected_overlay_sha256=comp.overlay_sha256,
        expected_ranks=(0, 1),
    )
    assert ver_multi.passed is True and ver_multi.observed_ranks == (0, 1)

    # Zero-hit run overwrites stale receipt so old passing proof cannot survive
    single_rec = tmp_path / "single_receipt.json"
    env0 = dict(os.environ)
    env0["PYTHONPATH"] = f"{comp.pythonpath_entry}:{base_site}:{repo_root}"
    env0["MINDIE_KERNEL_RECEIPT_PATH"] = str(single_rec)
    env0["MINDIE_KERNEL_RUN_ID"] = "live-guard-run-2"
    env0.pop("RANK", None)
    subprocess.check_call(
        [sys.executable, "-c", "import live_eng.attn.k as k; k.run_k(4)"],
        env=env0,
        timeout=20,
    )
    assert verify_hit_receipt(single_rec, ("live_qsa_k",), expected_run_id="live-guard-run-2").passed is True

    env0["MINDIE_OVERLAY_QSA_L"] = "0"
    out_off = subprocess.check_output(
        [sys.executable, "-c", "import live_eng.attn.k as k; print(k.run_k(4))"],
        env=env0,
        text=True,
        timeout=20,
    )
    assert "('stock', 4)" in out_off
    assert verify_hit_receipt(single_rec, ("live_qsa_k",)).passed is False


@pytest.mark.live_npu
@pytest.mark.skipif(
    not _LIVE or _visible_die_count() < 2,
    reason="Set MINDIE_LIVE_NPU=1 with >= 2 visible Ascend NPU dies (e.g. ASCEND_RT_VISIBLE_DEVICES=0,1)",
)
@pytest.mark.case_timeout(90)
def test_live_combat_06_2die_hccl_ep_consumer() -> None:
    """Real 2-die file:// rendezvous HCCL sweep + gathered-consumer EP overlap + per-dtype fit."""
    from mindie_agent.kernel.target_kit.distributed_bench import (
        run_comm_compute_overlap_bench,
        run_distributed_collective_sweep,
        select_alpha_beta_fit,
    )

    sweep = run_distributed_collective_sweep(
        world_size=2,
        ops=("allgather", "alltoall"),
        rows_list=(32, 512, 4608),
        hidden_dim=2048,
        dtypes=("bf16", "int8"),
        warmup=3,
        iters=10,
    )
    assert len(sweep.points) == 12
    assert all(pt.wire_transport_proxy is False for pt in sweep.points)
    ag_bf16_fit = select_alpha_beta_fit(sweep, "allgather", "bf16")
    assert ag_bf16_fit is not None and ag_bf16_fit.r_squared >= 0.75

    decomp = run_comm_compute_overlap_bench(
        world_size=2,
        rows_per_rank=4608,
        hidden_dim=2048,
        ffn_dim=1024,
        collective_op="allgather",
        dtype="bf16",
        warmup=3,
        iters=10,
        consume_gathered=True,
        fixed_launch_us=ag_bf16_fit.fixed_launch_us,
    )
    assert decomp.overlap_mode == "ep_gathered_consumer"
    assert decomp.compute_rows == 9216
    assert decomp.timing_anomaly is False
    assert decomp.diagnosis == "ALLGATHER_ROW_AMPLIFICATION_TRY_PREQUANT_OR_ALLTOALL"


@pytest.mark.live_npu
@pytest.mark.skipif(not _LIVE, reason="Set MINDIE_LIVE_NPU=1 on a leased Ascend NPU target")
@pytest.mark.case_timeout(90)
def test_live_combat_07_aclgraph_capture_guard_and_host_gap_gate(tmp_path: Path) -> None:
    """Real NPU ACLGraph capture guard + universal bench verification (clean PASS vs hazard/host-gap FAIL)."""
    import torch
    import torch_npu  # noqa: F401
    from mindie_agent.debugger.aclgraph import ACLGraphCaptureGuard
    from mindie_agent.integrations.kernel_bridge import verify_universal_bench_file

    assert torch.npu.is_available()

    # 1. Live ACLGraphCaptureGuard: clean NPU op inside NPUGraph vs host-sync .item() hazard.
    x = torch.randn((1024, 256), device="npu", dtype=torch.bfloat16)
    y = torch.randn((1024, 256), device="npu", dtype=torch.bfloat16)
    out = torch.empty_like(x)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        torch.add(x, y, out=out)
    stream.synchronize()

    g = torch.npu.NPUGraph()
    with ACLGraphCaptureGuard() as clean_guard, torch.npu.graph(g, stream=stream):
        torch.add(x, y, out=out)
    torch.npu.synchronize()
    assert clean_guard.report().status == "clean"

    with ACLGraphCaptureGuard(strict=False) as hazard_guard:
        _ = float(x[0, 0].item())
    hazard_rep = hazard_guard.report()
    assert hazard_rep.status == "capture_hazard"
    assert any(v.kind == "item" for v in hazard_rep.violations)

    # 2. Live universal AB/BA receipt + --capture-operations + ACLGraph bucket/host-gap gate.
    # Use cold_l2=True and a multi-pass unfused baseline vs compact candidate so L2 order bias stays < 10%
    # and the real default min_speedup=1.15 promotion bar is exercised honestly on silicon.
    bench = run_universal_abba_bench(
        baseline_fn=lambda a, b: ((a + b) * 0.5) + ((a - b) * 0.25) + (a * 0.125) - (b * 0.125),
        candidate_fn=lambda a, b: a.mul(0.875).add_(b, alpha=0.125),
        setup_inputs_fn=lambda: {
            "a": torch.randn((4096, 1024), device="npu", dtype=torch.bfloat16),
            "b": torch.randn((4096, 1024), device="npu", dtype=torch.bfloat16),
        },
        blocks=6,
        replays_per_block=10,
        warmup_iters=3,
        cold_l2=True,
        name="aclgraph_live_acceptance",
        backend="aclnn",
        region="residual",
    )
    assert bench.graph_replay_checked and bench.graph_replay_passed

    rec_doc = bench.to_dict()
    rec_doc["source_sha256"] = "b" * 64
    rec_doc["graph_replay"] = {
        **dict(rec_doc["graph_replay"]),
        "baseline_captured_ratio": 1.0,
        "candidate_captured_ratio": 1.0,
        "baseline_captured_buckets": [64, 128, 6144],
        "candidate_captured_buckets": [64, 128, 6144],
        "baseline_host_gap_us": 400.0,
        "candidate_host_gap_us": 400.0,
        "device_savings_us": 50.0,
    }
    rec_path = tmp_path / "live_aclgraph_receipt.json"
    rec_path.write_text(json.dumps(rec_doc), encoding="utf-8")

    clean_ops = tmp_path / "clean_ops.json"
    clean_ops.write_text(json.dumps({"operations": [{"op": "add"}]}), encoding="utf-8")
    hazard_ops = tmp_path / "hazard_ops.json"
    hazard_ops.write_text(json.dumps({"operations": [{"op": "add"}, {"op": "item"}]}), encoding="utf-8")

    passed_clean, payload_clean = verify_universal_bench_file(
        rec_path, capture_operations=clean_ops,
    )
    assert passed_clean is True, f"expected clean ACLGraph pass, got: {payload_clean}"
    assert payload_clean["capture_guard"]["status"] == "clean"

    passed_haz, payload_haz = verify_universal_bench_file(
        rec_path, capture_operations=hazard_ops,
    )
    assert passed_haz is False and payload_haz["capture_guard"]["status"] == "capture_hazard"

    regressed_doc = dict(rec_doc)
    regressed_doc["graph_replay"] = {
        **dict(rec_doc["graph_replay"]),
        "candidate_captured_buckets": [64, 128],
        "baseline_host_gap_us": 3990.0,
        "candidate_host_gap_us": 188360.0,
        "device_savings_us": 45300.0,
    }
    reg_path = tmp_path / "live_aclgraph_regressed.json"
    reg_path.write_text(json.dumps(regressed_doc), encoding="utf-8")
    passed_reg, payload_reg = verify_universal_bench_file(
        reg_path, capture_operations=clean_ops,
    )
    assert passed_reg is False and payload_reg["graph_replay_verdict"] == "fail"
