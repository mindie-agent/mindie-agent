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
from typing import Any

import pytest
from mindie_agent.cli.main import main as mindie_main
from mindie_agent.contracts.kernel import GateCode, PromotionVerdict
from mindie_agent.core.outcome import ExitCode
from mindie_agent.debugger.exception_dump import diagnose_fault_log, extract_fault_pcs
from mindie_agent.debugger.sanitize import (
    SanitizerRunConfig,
    run_isolated_sanitizer,
    symbolize_findings,
)
from mindie_agent.kernel.build import compile_device, detect_sdk_identity, syntax_precheck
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
from mindie_agent.kernel.target_kit.overlay_stacker import verify_hit_receipt
from mindie_agent.kernel.target_kit.stateful_verify import (
    run_npu_high_slot_64bit_test,
    run_npu_stateful_fork_test,
)
from mindie_agent.kernel.target_kit.stride_diagnostic import (
    NpuStrideProbeConfig,
    probe_npu_stride_bandwidth,
)
from tests.conftest import record_live_npu_case_evidence

_LIVE = os.environ.get("MINDIE_LIVE_NPU") == "1"


def _visible_die_count() -> int:
    raw = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
    if not raw:
        return 0
    return len([part for part in raw.split(",") if part.strip().isdecimal()])


@pytest.mark.live_npu
@pytest.mark.skipif(not _LIVE, reason="Set MINDIE_LIVE_NPU=1 on a leased Ascend NPU target")
@pytest.mark.case_timeout(85)
def test_live_combat_01_direct_elf_queued_launcher_and_graph_lifetime(
    tmp_path: Path,
    request: pytest.FixtureRequest,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Compile paged_gather_attn Direct-ELF via `mindie kernel build` CLI + queued launcher, verify eager, 10x NPUGraph after unload, & cycle ring."""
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

    # Compile Direct-ELF via real `mindie kernel build` CLI (`cli:kernel/build`) with MINDIE_CYCLE_TIMER_ENABLE=1 + -lineinfo
    rc_build = mindie_main(
        [
            "kernel",
            "build",
            "--kind",
            "elf",
            "--source",
            str(asc_path),
            "--entry",
            "paged_gather_attn_kernel",
            "--abi",
            str(abi_path),
            "--sku",
            "Ascend950DT_9582",
            "--output",
            str(tmp_path / "elf_cache"),
            "--include",
            str(native_source_dir()),
            "--define",
            "MINDIE_CYCLE_TIMER_ENABLE=1",
            "--flag=-lineinfo",
            "--json",
        ]
    )
    assert rc_build == ExitCode.OK
    build_payload = json.loads(capsys.readouterr().out)["payload"]
    elf_path = Path(build_payload["elf"])
    assert elf_path.is_file()

    # Load and execute through typed LoadedElfKernel (P1-05) + ACLGraph lifetime pinning (P0-07)
    launcher_res = compile_native_launcher(tmp_path / "launcher_out", enable_torch_npu_queue=True)
    lib = ctypes.CDLL(str(launcher_res.library_path))
    lib.mindie_elf_module_refcount.argtypes = (ctypes.c_uint64,)
    lib.mindie_elf_module_refcount.restype = ctypes.c_int32

    head_dim = 16
    page_size = 2
    num_pages = 8
    num_queries = 4
    pages_per_query = 2
    ring_cap = 16
    block_dim = 4
    plane_bytes = page_size * head_dim * 4
    page_payload_bytes = 2 * plane_bytes
    page_stride = page_payload_bytes + 64  # Extra 64B inter-page stride exercises non-tight striding.
    attn_scale = 1.0 / math.sqrt(float(head_dim))

    q_tensor = torch.linspace(-0.4, 0.5, num_queries * head_dim, device="npu", dtype=torch.float32).reshape(
        num_queries, head_dim
    )
    kv_a = torch.zeros((num_pages, page_stride // 4), device="npu", dtype=torch.float32)
    kv_fill_a = torch.linspace(-0.3, 0.4, num_pages * 2 * page_size * head_dim, device="npu", dtype=torch.float32)
    kv_a[:, : 2 * page_size * head_dim] = kv_fill_a.reshape(num_pages, 2 * page_size * head_dim)
    kv_b = kv_a.clone()
    kv_b[:, : 2 * page_size * head_dim] = kv_a[:, : 2 * page_size * head_dim] * 1.5 - 0.1
    kv_buf = kv_a.clone()

    kv_scales = torch.tensor(
        [[0.5 + 0.1 * p, 0.8 + 0.05 * p] for p in range(num_pages)],
        device="npu",
        dtype=torch.float32,
    )
    # Non-monotonic physical page tables + all-masked last query.
    ptable = torch.tensor([[5, 1], [3, 0], [6, 2], [-1, -1]], device="npu", dtype=torch.int32)
    # ABI v2 dynamic header [epoch, active_rows, kv_gen, scale_gen, ready_seq, slot_id]
    # + static-address tiling metadata [q_len, kv_len, page_offset, causal_tail_len, req_splits].
    max_splits = 2
    dyn_header = torch.tensor([1, num_queries, 1, 1, 1, 0], device="npu", dtype=torch.int64)
    tiling_a = torch.tensor(
        [[2, 4, 0, 1, 2], [1, 4, 0, 0, 1], [1, 2, 1, 0, 1], [1, 4, 0, 0, 1]],
        device="npu",
        dtype=torch.int32,
    )
    tiling_b = torch.tensor(
        [[2, 4, 0, 0, 1], [1, 3, 0, 1, 2], [1, 4, 0, 0, 1], [1, 4, 0, 0, 1]],
        device="npu",
        dtype=torch.int32,
    )
    tiling_buf = tiling_a.clone()
    tiling_out = torch.full((num_queries, max_splits, 16), 0x7FFFFFFF, device="npu", dtype=torch.int32)
    out_o = torch.full((num_queries, head_dim), float("nan"), device="npu", dtype=torch.float32)
    out_lse = torch.full((num_queries,), float("nan"), device="npu", dtype=torch.float32)
    cycle_ring = torch.zeros((block_dim, ring_cap, 3), device="npu", dtype=torch.int64)
    status_out = torch.zeros((block_dim, 8), device="npu", dtype=torch.int32)

    def _expected(kv: torch.Tensor, tiling: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        exp_o = torch.zeros((num_queries, head_dim), device="cpu", dtype=torch.float32)
        exp_lse = torch.full((num_queries,), -3.4028234663852886e38, device="cpu", dtype=torch.float32)
        q_cpu = q_tensor.cpu()
        kv_cpu = kv[:, : 2 * page_size * head_dim].cpu().reshape(num_pages, 2, page_size, head_dim)
        sc_cpu = kv_scales.cpu()
        pt_cpu = ptable.cpu().tolist()
        tm_cpu = tiling.cpu().tolist()
        for q in range(num_queries):
            q_len, kv_len, page_off, tail_len, _req_splits = tm_cpu[q]
            eff_kv = max(0, kv_len - tail_len) if q_len > 0 else 0
            scores: list[float] = []
            vals: list[torch.Tensor] = []
            tok_base = 0
            for p in range(page_off, pages_per_query):
                if tok_base >= eff_kv:
                    break
                phys = pt_cpu[q][p]
                if phys < 0:
                    tok_base += page_size
                    continue
                valid_toks = min(eff_kv - tok_base, page_size)
                k_sc, v_sc = float(sc_cpu[phys, 0]), float(sc_cpu[phys, 1])
                for tok in range(valid_toks):
                    k_vec = kv_cpu[phys, 0, tok] * k_sc
                    v_vec = kv_cpu[phys, 1, tok] * v_sc
                    scores.append(float(torch.dot(q_cpu[q], k_vec).item()) * attn_scale)
                    vals.append(v_vec)
                tok_base += page_size
            if scores:
                s_t = torch.tensor(scores, dtype=torch.float32)
                lse_val = float(torch.logsumexp(s_t, dim=0).item())
                probs = torch.softmax(s_t, dim=0)
                exp_o[q] = sum(probs[i] * vals[i] for i in range(len(vals)))
                exp_lse[q] = lse_val
        return exp_o, exp_lse

    kernel = load_direct_elf_kernel(
        elf_path,
        "paged_gather_attn_kernel",
        abi_path,
        launcher_so=launcher_res.library_path,
        block_dim=block_dim,
        enable_torch_npu_queue=True,
    )
    gen = kernel.module_generation
    assert lib.mindie_elf_module_refcount(gen) == 1

    import importlib.util

    paged_ref_spec = importlib.util.spec_from_file_location("live_paged_ref", motif_dir / "verify_ref.py")
    assert paged_ref_spec is not None and paged_ref_spec.loader is not None
    paged_ref = importlib.util.module_from_spec(paged_ref_spec)
    paged_ref_spec.loader.exec_module(paged_ref)

    # Eager execution through checked launcher + torch_npu OpCommand queue (ABI v2)
    eager_kwargs = {
        "q_gm": q_tensor.data_ptr(),
        "kv_pool_gm": kv_buf.data_ptr(),
        "kv_scale_gm": kv_scales.data_ptr(),
        "page_table_gm": ptable.data_ptr(),
        "dyn_header_gm": dyn_header.data_ptr(),
        "tiling_meta_gm": tiling_buf.data_ptr(),
        "tiling_out_gm": tiling_out.data_ptr(),
        "out_o_gm": out_o.data_ptr(),
        "out_lse_gm": out_lse.data_ptr(),
        "cycle_ring_gm": cycle_ring.data_ptr(),
        "status_out_gm": status_out.data_ptr(),
        "kv_page_stride_bytes": page_stride,
        "kv_alloc_bytes": kv_buf.numel() * 4,
        "kv_scale_alloc_bytes": kv_scales.numel() * 4,
        "abi_version": 2,
        "slot_id": 0,
        "max_rows": num_queries,
        "max_splits": max_splits,
        "pages_per_query": pages_per_query,
        "page_size": page_size,
        "page_payload_bytes": page_payload_bytes,
        "kv_v_offset_bytes": plane_bytes,
        "status_lane_capacity": block_dim,
        "emit_partial_lse": 1,
        "ring_capacity": ring_cap,
        "head_dim_elems": head_dim,
        "attn_scale": attn_scale,
        "causal_mask_enable": 1,
    }
    assert (
        paged_ref.launch_checked(
            kernel,
            num_pages=num_pages,
            page_size=page_size,
            head_dim=head_dim,
            page_table=ptable.cpu().tolist(),
            status_out=status_out,
            launch_kwargs=eager_kwargs,
            kv_scales_len=num_pages,
            active_lanes=block_dim,
            expected_epoch=1,
            expected_addr_gen=1,
            actual_addr_gen=1,
            metadata_ready_event_seq=1,
            wait_metadata_ready=lambda _seq: None,
        )
        == paged_ref.STATUS_OK
    )
    assert paged_ref.reduce_status_lanes_or(status_out, active_lanes=block_dim, expected_epoch=1) == 0
    exp_o_a, exp_lse_a = _expected(kv_a, tiling_a)
    assert float((out_o.cpu() - exp_o_a).abs().max().item()) < 1e-4
    assert float((out_lse.cpu()[:3] - exp_lse_a[:3]).abs().max().item()) < 1e-3
    assert float(out_lse.cpu()[3].item()) < -1e30

    # P1-9: Checked launcher rejects invalid positive page_id & >32 KiB page BEFORE launch,
    # AND raw Direct-ELF valid-to-invalid transitions over REUSED FINITE outputs report exact per-lane OR status bits!
    with pytest.raises(ValueError, match="invalid positive out-of-range page_id"):
        paged_ref.launch_checked(
            kernel,
            num_pages=num_pages,
            page_size=page_size,
            head_dim=head_dim,
            page_table=[[num_pages, 0]],
            status_out=status_out,
            launch_kwargs=eager_kwargs,
            kv_scales_len=num_pages,
            active_lanes=block_dim,
            expected_epoch=1,
            expected_addr_gen=1,
            actual_addr_gen=1,
            metadata_ready_event_seq=1,
            wait_metadata_ready=lambda _seq: None,
        )
    with pytest.raises(ValueError, match="32 KiB"):
        paged_ref.launch_checked(
            kernel,
            num_pages=num_pages,
            page_size=128,
            head_dim=128,
            page_table=[[0]],
            status_out=status_out,
            launch_kwargs={**eager_kwargs, "page_payload_bytes": 2 * 128 * 128 * 4},
            active_lanes=block_dim,
            expected_epoch=1,
            expected_addr_gen=1,
            actual_addr_gen=1,
            metadata_ready_event_seq=1,
            wait_metadata_ready=lambda _seq: None,
        )

    # Reuse FINITE out_o / out_lse from the valid eager invocation (NOT NaN-poisoned!).
    saved_finite_o0 = out_o.cpu()[0].clone()
    saved_finite_lse0 = float(out_lse.cpu()[0].item())
    assert bool(torch.isfinite(saved_finite_o0).all().item()) and math.isfinite(saved_finite_lse0)

    bad_ptable = torch.tensor([[num_pages, 0], [3, 0], [6, 2], [-1, -1]], device="npu", dtype=torch.int32)
    status_out.zero_()
    kernel(**{**eager_kwargs, "page_table_gm": bad_ptable.data_ptr(), "ring_capacity": 0})
    torch.npu.synchronize()
    assert (
        paged_ref.reduce_status_lanes_or(status_out, active_lanes=block_dim, expected_epoch=1)
        == paged_ref.ERR_INVALID_PAGE_ID
    )
    assert torch.equal(out_o.cpu()[0], saved_finite_o0)
    assert float(out_lse.cpu()[0].item()) == saved_finite_lse0

    # Dynamic device-side invalid page table also caught automatically by launch_checked post-launch status check!
    with pytest.raises(RuntimeError, match="ERR_INVALID_PAGE_ID"):
        paged_ref.launch_checked(
            kernel,
            num_pages=num_pages,
            page_size=page_size,
            head_dim=head_dim,
            page_table=ptable.cpu().tolist(),
            status_out=status_out,
            launch_kwargs={**eager_kwargs, "page_table_gm": bad_ptable.data_ptr(), "ring_capacity": 0},
            kv_scales_len=num_pages,
            active_lanes=block_dim,
            expected_epoch=1,
            expected_addr_gen=1,
            actual_addr_gen=1,
            metadata_ready_event_seq=1,
            wait_metadata_ready=lambda _seq: None,
        )

    # Undersized scale allocation and oversized >32 KiB page over reused finite outputs report explicit device status bits.
    status_out.zero_()
    kernel(**{**eager_kwargs, "kv_scale_alloc_bytes": 8, "ring_capacity": 0})
    torch.npu.synchronize()
    assert (
        paged_ref.reduce_status_lanes_or(status_out, active_lanes=block_dim, expected_epoch=1)
        == paged_ref.ERR_SCALE_OUT_OF_BOUNDS
    )

    status_out.zero_()
    kernel(**{**eager_kwargs, "page_payload_bytes": 32800, "kv_page_stride_bytes": 32800, "ring_capacity": 0})
    torch.npu.synchronize()
    assert (
        paged_ref.reduce_status_lanes_or(status_out, active_lanes=block_dim, expected_epoch=1)
        & paged_ref.ERR_PAGE_TOO_LARGE
    ) != 0

    # Real >2 GiB 64-bit high-page test against the compiled paged_gather_attn_kernel Direct-ELF!
    hi_stride_bytes = 1 << 20  # 1 MiB per page -> page 2048 starts at exact 2^31 byte boundary
    hi_pool = torch.zeros((2049, hi_stride_bytes // 4), device="npu", dtype=torch.float32)
    try:
        hi_k = torch.linspace(0.1, 0.4, page_size * head_dim, device="npu", dtype=torch.float32)
        hi_v = torch.linspace(-0.5, 0.6, page_size * head_dim, device="npu", dtype=torch.float32)
        hi_pool[2048, : page_size * head_dim] = hi_k
        hi_pool[2048, page_size * head_dim : 2 * page_size * head_dim] = hi_v
        hi_pool[0, : 2 * page_size * head_dim] = -9.0  # Sentinel at page 0 (would trigger on int32 wrap)
        hi_q = q_tensor[:1].contiguous()
        hi_pt = torch.tensor([[2048]], device="npu", dtype=torch.int32)
        hi_hdr = torch.tensor([1, 1, 1, 1, 1, 0], device="npu", dtype=torch.int64)
        hi_tm = torch.tensor([[1, page_size, 0, 0, 1]], device="npu", dtype=torch.int32)
        hi_out_o = torch.full((1, head_dim), float("nan"), device="npu", dtype=torch.float32)
        hi_out_lse = torch.full((1,), float("nan"), device="npu", dtype=torch.float32)
        hi_status = torch.zeros((block_dim, 8), device="npu", dtype=torch.int32)
        kernel(
            q_gm=hi_q.data_ptr(),
            kv_pool_gm=hi_pool.data_ptr(),
            kv_scale_gm=0,
            page_table_gm=hi_pt.data_ptr(),
            dyn_header_gm=hi_hdr.data_ptr(),
            tiling_meta_gm=hi_tm.data_ptr(),
            tiling_out_gm=0,
            out_o_gm=hi_out_o.data_ptr(),
            out_lse_gm=hi_out_lse.data_ptr(),
            cycle_ring_gm=0,
            status_out_gm=hi_status.data_ptr(),
            kv_page_stride_bytes=hi_stride_bytes,
            kv_alloc_bytes=hi_pool.numel() * 4,
            kv_scale_alloc_bytes=0,
            abi_version=2,
            slot_id=0,
            max_rows=1,
            max_splits=1,
            pages_per_query=1,
            page_size=page_size,
            page_payload_bytes=page_payload_bytes,
            kv_v_offset_bytes=plane_bytes,
            status_lane_capacity=block_dim,
            emit_partial_lse=1,
            ring_capacity=0,
            head_dim_elems=head_dim,
            attn_scale=attn_scale,
            causal_mask_enable=0,
        )
        torch.npu.synchronize()
        assert paged_ref.reduce_status_lanes_or(hi_status, active_lanes=block_dim, expected_epoch=1) == 0
        exp_hi_o, exp_hi_lse = paged_ref.reference_paged_gather_attn(
            hi_q.cpu().tolist(),
            [(hi_k.cpu().reshape(page_size, head_dim).tolist(), hi_v.cpu().reshape(page_size, head_dim).tolist())],
            [[0]],
            attn_scale=attn_scale,
            causal_mask_enable=False,
        )
        assert float((hi_out_o.cpu() - torch.tensor(exp_hi_o, dtype=torch.float32)).abs().max().item()) < 1e-4
        assert abs(float(hi_out_lse.cpu()[0].item()) - exp_hi_lse[0]) < 1e-3
    finally:
        del hi_pool
        torch.npu.empty_cache()

    # Per-lane cycle records emitted without cross-core overwrite (P0-10)
    ring_cpu = cycle_ring.cpu()
    non_empty_lanes = [int((ring_cpu[b, :, 1] > 0).sum().item()) for b in range(block_dim)]
    assert all(c > 0 for c in non_empty_lanes[:3])

    # Capture NPUGraph -> refcount pins -> unload while graph alive -> 10x alternating replays succeed
    # with in-place static-address tiling_meta_gm AND kv_buf updates without graph recapture!
    status_out.zero_()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        kernel(**eager_kwargs)
    torch.npu.synchronize()
    assert lib.mindie_elf_module_refcount(gen) >= 2

    kernel.close()  # Unload while captured graph is still alive
    assert lib.mindie_elf_module_refcount(gen) >= 1

    exp_o_b, exp_lse_b = _expected(kv_b, tiling_b)
    for step in range(10):
        src_kv = kv_a if step % 2 == 0 else kv_b
        src_tm = tiling_a if step % 2 == 0 else tiling_b
        exp_o = exp_o_a if step % 2 == 0 else exp_o_b
        exp_lse = exp_lse_a if step % 2 == 0 else exp_lse_b
        step_ep = step + 2
        dyn_header[0] = step_ep
        dyn_header[4] = step_ep
        kv_buf.copy_(src_kv)
        tiling_buf.copy_(src_tm)
        status_out.zero_()
        out_o.fill_(float("nan"))
        out_lse.fill_(float("nan"))
        g.replay()
        torch.npu.synchronize()
        assert paged_ref.reduce_status_lanes_or(status_out, active_lanes=block_dim, expected_epoch=step_ep) == 0
        assert float((out_o.cpu() - exp_o).abs().max().item()) < 1e-4
        assert float((out_lse.cpu()[:3] - exp_lse[:3]).abs().max().item()) < 1e-3
        assert float(out_lse.cpu()[3].item()) < -1e30

    # P1-9 NPUGraph replay dynamic invalid page table over REUSED FINITE outputs (from step 9!) sets status_out != 0!
    saved_graph_o0 = out_o.cpu()[0].clone()
    ptable_saved = ptable.clone()
    ptable.copy_(bad_ptable)
    dyn_header[0] = 99
    dyn_header[4] = 99
    status_out.zero_()
    g.replay()
    torch.npu.synchronize()
    assert (
        paged_ref.reduce_status_lanes_or(status_out, active_lanes=block_dim, expected_epoch=99)
        == paged_ref.ERR_INVALID_PAGE_ID
    )
    assert torch.equal(out_o.cpu()[0], saved_graph_o0)
    ptable.copy_(ptable_saved)

    del g
    gc.collect()
    torch.npu.synchronize()
    assert lib.mindie_elf_module_refcount(gen) == 0

    record_live_npu_case_evidence(request, execution_mode="eager", backend="direct_elf", cli_invoked=True)
    record_live_npu_case_evidence(
        request, execution_mode="graph", backend="direct_elf", graph_captured=True, cli_invoked=True
    )


@pytest.mark.live_npu
@pytest.mark.skipif(not _LIVE, reason="Set MINDIE_LIVE_NPU=1 on a leased Ascend NPU target")
@pytest.mark.case_timeout(85)
def test_live_combat_02_interleaved_kv_stride_and_bench_integrity(
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> None:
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

    # 4. P1-16 + P0.3: Phase-aware stride diagnostic holds gather count fixed & separates runtime copy.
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
            phase="decode",
            include_repack_arm=True,
        )
    )
    assert stride_res.real_layout_stride == 131_072
    assert stride_res.gather_count == 2 and stride_res.execution_mode == "eager"
    assert stride_res.pre_contiguous_us == stride_res.contiguous_us
    assert stride_res.runtime_copy_us is not None and stride_res.runtime_copy_us > 0
    assert stride_res.phase == "decode" and stride_res.recommendation != ""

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

    record_live_npu_case_evidence(request, execution_mode="eager", backend="torch_npu")
    record_live_npu_case_evidence(request, execution_mode="eager", backend="triton")


@pytest.mark.live_npu
@pytest.mark.skipif(not _LIVE, reason="Set MINDIE_LIVE_NPU=1 on a leased Ascend NPU target")
@pytest.mark.case_timeout(85)
def test_live_combat_03_diagnostics_and_sanitizer_guards(
    tmp_path: Path,
    request: pytest.FixtureRequest,
    fault_isolated_npu_lease: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Real mssanitizer clean pass via `mindie dbg sanitize` CLI under exclusive fault lease, OOB PC symbolization, & CPU no-op rejection."""
    assert fault_isolated_npu_lease.get("fault_isolated") is True

    # 1. Clean torch_npu workload under real `mindie dbg sanitize --backend mssanitizer` CLI (`cli:dbg/sanitize`)
    clean_rep_path = tmp_path / "san_clean_cli_report.json"
    rc_clean = mindie_main(
        [
            "dbg",
            "sanitize",
            "--backend",
            "mssanitizer",
            "--tool",
            "memcheck",
            "--min-hits",
            "1",
            "--timeout",
            "45",
            "--log-dir",
            str(tmp_path / "san_clean"),
            "--report-out",
            str(clean_rep_path),
            "--json",
            "--",
            sys.executable,
            "-c",
            "import torch, torch_npu; x = torch.ones(256, device='npu'); y = (x + 1.0).sum(); torch.npu.synchronize()",
        ]
    )
    assert rc_clean == ExitCode.OK
    cli_clean_doc = json.loads(capsys.readouterr().out)["payload"]
    assert clean_rep_path.is_file()
    assert cli_clean_doc["passed"] is True and cli_clean_doc["verified_kernel_hits"] >= 1 and cli_clean_doc["error_count"] == 0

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
            sku="Ascend950DT_9582",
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

    record_live_npu_case_evidence(
        request, execution_mode="fault_isolated", backend="mssanitizer", cli_invoked=True
    )


@pytest.mark.live_npu
@pytest.mark.skipif(not _LIVE, reason="Set MINDIE_LIVE_NPU=1 on a leased Ascend NPU target")
@pytest.mark.case_timeout(85)
def test_live_combat_04_stateful_64bit_and_mtp_fork(
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> None:
    """Real >2 GiB 64-bit slot test + 2-step MTP fork + Direct-ELF stateful_recurrence two-phase shadow commit on A5."""
    import importlib.util

    import torch
    import torch_npu  # noqa: F401
    from mindie_agent.contracts.kernel import KERNEL_CODEC, BuildMode, ParameterABI
    from mindie_agent.kernel.build import BuildRequest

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

    # Compile & execute stateful_recurrence Direct-ELF (two-phase shadow commit) on A5 silicon for honest direct_elf evidence.
    sdk = detect_sdk_identity()
    launcher_res = compile_native_launcher(tmp_path / "c04_launcher", enable_torch_npu_queue=True)
    rec_dir = tmp_path / "c04_rec"
    rec_res = generate_motif_project("stateful_recurrence", rec_dir, sku="Ascend950DT_9582", force=False)
    assert rec_res.abi_path is not None
    rec_abi = KERNEL_CODEC.loads(rec_res.abi_path.read_bytes(), expect=ParameterABI)
    rec_elf = compile_device(
        BuildRequest(
            source=rec_res.kernel_source,
            entries=(
                "stateful_recurrence_kernel",
                "stateful_recurrence_prepare_shadow_kernel",
                "stateful_recurrence_commit_shadow_kernel",
            ),
            abi=rec_abi,
            mode=BuildMode.RELEASE,
            sdk=sdk,
            sku="Ascend950DT_9582",
        ),
        tmp_path / "c04_rec_cache",
    )
    spec = importlib.util.spec_from_file_location("c04_rec_ref", rec_dir / "verify_ref.py")
    assert spec is not None and spec.loader is not None
    rec_ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rec_ref)
    k_prep = load_direct_elf_kernel(
        rec_elf.elf,
        "stateful_recurrence_prepare_shadow_kernel",
        rec_res.abi_path,
        launcher_so=launcher_res.library_path,
        block_dim=2,
        enable_torch_npu_queue=True,
    )
    k_comm = load_direct_elf_kernel(
        rec_elf.elf,
        "stateful_recurrence_commit_shadow_kernel",
        rec_res.abi_path,
        launcher_so=launcher_res.library_path,
        block_dim=2,
        enable_torch_npu_queue=True,
    )
    try:
        c04_pool = torch.full((4, 1, 8), 2.0, device="npu", dtype=torch.float32)
        c04_shadow = torch.zeros_like(c04_pool)
        c04_tin = torch.full((2, 1, 2, 8), 1.0, device="npu", dtype=torch.float32)
        c04_tout = torch.full_like(c04_tin, float("nan"))
        c04_sids = torch.tensor([1, 2], device="npu", dtype=torch.int32)
        c04_acc = torch.tensor([0, 2], device="npu", dtype=torch.int32)
        c04_cm = torch.tensor([1, 1], device="npu", dtype=torch.int32)
        c04_st = torch.zeros((2, 8), device="npu", dtype=torch.int32)
        assert (
            rec_ref.launch_checked(
                k_prep,
                commit_kernel=k_comm,
                num_slots=4,
                num_heads=1,
                state_elems=8,
                tok_elems=8,
                slot_ids=[1, 2],
                status_out=c04_st,
                launch_kwargs={
                    "state_pool_gm": c04_pool.data_ptr(),
                    "shadow_state_pool_gm": c04_shadow.data_ptr(),
                    "token_in_gm": c04_tin.data_ptr(),
                    "token_out_gm": c04_tout.data_ptr(),
                    "cand_states_gm": 0,
                    "conv_history_gm": 0,
                    "shadow_conv_pool_gm": 0,
                    "slot_ids_gm": c04_sids.data_ptr(),
                    "accept_len_gm": c04_acc.data_ptr(),
                    "commit_mask_gm": c04_cm.data_ptr(),
                    "cycle_ring_gm": 0,
                    "status_out_gm": c04_st.data_ptr(),
                    "state_slot_stride_bytes": 32,
                    "state_head_stride_bytes": 32,
                    "state_alloc_bytes": c04_pool.numel() * 4,
                    "conv_alloc_bytes": 0,
                    "step_epoch": 1,
                    "phase1_verified_epoch": 0,
                    "num_requests": 2,
                    "num_heads": 1,
                    "num_candidates": 2,
                    "conv_width": 0,
                    "gqa_ratio": 1,
                    "state_payload_bytes": 32,
                    "status_lane_capacity": 2,
                    "ring_capacity": 0,
                    "commit_phase": rec_ref.PHASE_PREPARE_SHADOW,
                    "decay_scale": 0.8,
                },
                active_lanes=2,
                expected_epoch=1,
                expected_addr_gen=1,
                actual_addr_gen=1,
            )
            == rec_ref.STATUS_OK
        )
        c04_cpu = c04_pool.cpu()
        assert bool((c04_cpu[1] == 2.0).all().item())  # slot 1 rolled back
        assert float((c04_cpu[2] - 3.08).abs().max().item()) < 1e-4  # 0.8 * (0.8 * 2.0 + 1.0) + 1.0 = 3.08
        assert bool(torch.isfinite(c04_tout.cpu()).all().item())
    finally:
        k_prep.close()
        k_comm.close()

    record_live_npu_case_evidence(request, execution_mode="eager", backend="torch_npu")
    record_live_npu_case_evidence(request, execution_mode="eager", backend="direct_elf")


@pytest.mark.live_npu
@pytest.mark.skipif(not _LIVE, reason="Set MINDIE_LIVE_NPU=1 on a leased Ascend NPU target")
@pytest.mark.case_timeout(85)
def test_live_combat_05_capture_replay_and_overlay_workers(
    tmp_path: Path,
    request: pytest.FixtureRequest,
    capsys: pytest.CaptureFixture[str],
) -> None:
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
    # Build overlay via real `mindie kernel overlay` CLI (`cli:kernel/overlay`)
    rc_ov = mindie_main(
        [
            "kernel",
            "overlay",
            "--base-package",
            str(base_pkg),
            "--layer",
            f"qsa_l:attn/k.py={patch_k}",
            "--out",
            str(ov_dir),
            "--json",
        ]
    )
    assert rc_ov == ExitCode.OK
    ov_payload = json.loads(capsys.readouterr().out)["payload"]
    ov_sha = str(ov_payload["overlay_sha256"])
    ov_pythonpath = str(ov_payload["pythonpath_entry"])
    assert len(ov_sha) == 64
    repo_root = Path(__file__).resolve().parents[2]
    receipt_dir = tmp_path / "receipts"
    receipt_dir.mkdir()

    for rank in (0, 1):
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{ov_pythonpath}:{base_site}:{repo_root}"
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

    # Verify multi-rank receipt via BOTH real `mindie kernel overlay --verify-receipt` CLI and Python API
    rc_ver = mindie_main(
        [
            "kernel",
            "overlay",
            "--verify-receipt",
            str(receipt_dir),
            "--require-kernel",
            "live_qsa_k",
            "--run-id",
            "live-guard-run-1",
            "--overlay-sha256",
            ov_sha,
            "--expect-rank",
            "0",
            "--expect-rank",
            "1",
            "--json",
        ]
    )
    assert rc_ver == ExitCode.OK
    ver_cli_doc = json.loads(capsys.readouterr().out)["payload"]
    assert ver_cli_doc["passed"] is True

    ver_multi = verify_hit_receipt(
        receipt_dir,
        ("live_qsa_k",),
        expected_run_id="live-guard-run-1",
        expected_overlay_sha256=ov_sha,
        expected_ranks=(0, 1),
    )
    assert ver_multi.passed is True and ver_multi.observed_ranks == (0, 1)

    # Zero-hit run overwrites stale receipt so old passing proof cannot survive
    single_rec = tmp_path / "single_receipt.json"
    env0 = dict(os.environ)
    env0["PYTHONPATH"] = f"{ov_pythonpath}:{base_site}:{repo_root}"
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

    record_live_npu_case_evidence(request, execution_mode="eager", backend="torch_npu", cli_invoked=True)


@pytest.mark.live_npu
@pytest.mark.skipif(
    not _LIVE or _visible_die_count() < 2,
    reason="Set MINDIE_LIVE_NPU=1 with >= 2 visible Ascend NPU dies (e.g. ASCEND_RT_VISIBLE_DEVICES=0,1)",
)
@pytest.mark.case_timeout(85)
def test_live_combat_06_2die_hccl_ep_consumer(
    request: pytest.FixtureRequest,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Real `mindie check comm` CLI + 2-die file:// rendezvous HCCL sweep + gathered-consumer EP overlap + per-dtype fit."""
    from mindie_agent.kernel.target_kit.distributed_bench import (
        run_comm_compute_overlap_bench,
        run_distributed_collective_sweep,
        select_alpha_beta_fit,
    )

    rc_comm = mindie_main(
        [
            "check",
            "comm",
            "--world-size",
            "2",
            "--rank",
            "0",
            "--local-rank",
            "0",
            "--master-addr",
            "127.0.0.1",
            "--master-port",
            "29500",
            "--json",
        ]
    )
    assert rc_comm == ExitCode.OK
    comm_doc = json.loads(capsys.readouterr().out)
    assert comm_doc.get("is_error") is False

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

    record_live_npu_case_evidence(request, execution_mode="eager", backend="hccl", cli_invoked=True)


@pytest.mark.live_npu
@pytest.mark.skipif(not _LIVE, reason="Set MINDIE_LIVE_NPU=1 on a leased Ascend NPU target")
@pytest.mark.case_timeout(85)
def test_live_combat_07_aclgraph_capture_guard_and_host_gap_gate(
    tmp_path: Path,
    request: pytest.FixtureRequest,
    capsys: pytest.CaptureFixture[str],
) -> None:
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
        blocks=8,
        replays_per_block=20,
        warmup_iters=6,
        cold_l2=True,
        name="aclgraph_live_acceptance",
        backend="aclnn",
        region="residual",
        build_purpose="release",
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
        "host_gap_provenance": {
            "source": "measured_trace_timestamps",
            "baseline_trace_sha256": "1" * 64,
            "candidate_trace_sha256": "2" * 64,
            "baseline_span_us": 1400.0,
            "baseline_kernel_union_us": 1000.0,
            "candidate_span_us": 1350.0,
            "candidate_kernel_union_us": 950.0,
        },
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

    # Exercise real `mindie dbg aclgraph guard` CLI (`cli:dbg/aclgraph`) on clean vs capture-hazard operations
    rc_ag_clean = mindie_main(["dbg", "aclgraph", "guard", str(clean_ops), "--json"])
    assert rc_ag_clean == ExitCode.OK
    ag_clean_payload = json.loads(capsys.readouterr().out)["payload"]
    assert ag_clean_payload["status"] == "clean"

    _rc_ag_haz = mindie_main(["dbg", "aclgraph", "guard", str(hazard_ops), "--json"])
    ag_haz_payload = json.loads(capsys.readouterr().out)["payload"]
    assert ag_haz_payload["status"] == "capture_hazard"

    record_live_npu_case_evidence(
        request, execution_mode="graph", backend="aclgraph", graph_captured=True, cli_invoked=True
    )


@pytest.mark.live_npu
@pytest.mark.skipif(not _LIVE, reason="Set MINDIE_LIVE_NPU=1 on a leased Ascend A5 (dav-3510) NPU target")
@pytest.mark.case_timeout(85)
def test_live_combat_08_a5_regbase_direct_elf_compile_and_parity(
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> None:
    """Generate a5_regbase_vector starter, syntax-check, compile Direct-ELF, and verify exact FMA + Exp parity on A5."""
    import torch
    import torch_npu  # noqa: F401
    from mindie_agent.contracts.kernel import KERNEL_CODEC, BuildMode, ParameterABI
    from mindie_agent.kernel.build import BuildRequest

    assert torch.npu.is_available()

    sdk = detect_sdk_identity()
    motif_dir = tmp_path / "motif_a5_regbase"
    res_motif = generate_motif_project("a5_regbase_vector", motif_dir, sku="A5", force=False)
    asc_path = res_motif.kernel_source
    abi_path = res_motif.abi_path
    assert abi_path is not None and asc_path.is_file() and abi_path.is_file()

    # 1. Fast syntax precheck reports zero errors on dav-3510 RegBase starter.
    diag = syntax_precheck(asc_path)
    assert not any(f.severity in {"error", "fatal error"} for f in diag.findings), diag.findings

    # 2. Direct-ELF compile + link + ParameterABI TLV validation via compile_device.
    abi = KERNEL_CODEC.loads(abi_path.read_bytes(), expect=ParameterABI)
    elf_res = compile_device(
        BuildRequest(
            source=asc_path,
            entries=("a5_regbase_vector_kernel",),
            abi=abi,
            mode=BuildMode.RELEASE,
            sdk=sdk,
            sku="Ascend950DT_9582",
            macros=("MINDIE_CYCLE_TIMER_ENABLE=1",),
            flags=("-lineinfo",),
        ),
        tmp_path / "elf_cache",
    )
    assert elf_res.elf.is_file()

    # 3. Execute Direct-ELF kernel on A5 across >=3 tiles/core (12 tiles / 4 blocks) to exercise ping-pong reuse (P1-7).
    launcher_res = compile_native_launcher(tmp_path / "launcher_out", enable_torch_npu_queue=True)
    block_dim = 4
    num_tiles = 12  # 3 tiles per core -> forces double-buffer slot reuse with reverse sync
    tile_elems = 128  # 2x 64-lane FP32 A5 SIMD registers per tile (512B, 32B-aligned)
    tile_bytes = tile_elems * 4
    ring_cap = 32
    alpha = 0.75

    tile_idx = torch.arange(num_tiles, dtype=torch.float32).unsqueeze(1)
    elem_idx = torch.arange(tile_elems, dtype=torch.float32).unsqueeze(0)
    x = (torch.sin((tile_idx + 1.0) * 0.73 + elem_idx * 0.11) * (0.4 + 0.05 * tile_idx)).reshape(-1).to("npu")
    w = (torch.cos((tile_idx + 2.0) * 0.51 - elem_idx * 0.07) * 0.6 + 0.9).reshape(-1).to("npu")
    bias = (((tile_idx * 3.0 + elem_idx * 0.25) % 1.7) - 0.85).reshape(-1).to("npu")
    out = torch.full_like(x, float("nan"))
    cycle_ring = torch.zeros((block_dim, ring_cap, 3), device="npu", dtype=torch.int64)

    kernel = load_direct_elf_kernel(
        elf_res.elf,
        "a5_regbase_vector_kernel",
        abi_path,
        launcher_so=launcher_res.library_path,
        block_dim=block_dim,
        enable_torch_npu_queue=True,
    )
    try:
        # Mode 0: exact linear FMA `alpha * (bias + x * w)` from NaN-poisoned output buffer.
        kernel(
            x_gm=x.data_ptr(),
            w_gm=w.data_ptr(),
            bias_gm=bias.data_ptr(),
            out_gm=out.data_ptr(),
            cycle_ring_gm=cycle_ring.data_ptr(),
            tile_bytes=tile_bytes,
            num_tiles=num_tiles,
            ring_capacity=ring_cap,
            alpha=alpha,
            use_exp_gate=0,
        )
        torch.npu.synchronize()
        out_fma_cpu = out.cpu()
        assert not bool(torch.isnan(out_fma_cpu).any().item())
        expected_fma = alpha * (bias.cpu() + x.cpu() * w.cpu())
        assert float((out_fma_cpu - expected_fma).abs().max().item()) < 1e-5

        # Mode 1: device RegBase `Exp` gate `alpha * exp(bias + x * w)` from -999.0-poisoned output buffer.
        out.fill_(-999.0)
        kernel(
            x_gm=x.data_ptr(),
            w_gm=w.data_ptr(),
            bias_gm=bias.data_ptr(),
            out_gm=out.data_ptr(),
            cycle_ring_gm=cycle_ring.data_ptr(),
            tile_bytes=tile_bytes,
            num_tiles=num_tiles,
            ring_capacity=ring_cap,
            alpha=alpha,
            use_exp_gate=1,
        )
        torch.npu.synchronize()
        out_exp_cpu = out.cpu()
        assert not bool((out_exp_cpu == -999.0).any().item())
        expected_exp = alpha * torch.exp(bias.cpu() + x.cpu() * w.cpu())
        assert float((out_exp_cpu - expected_exp).abs().max().item()) < 1e-4
    finally:
        kernel.close()

    record_live_npu_case_evidence(request, execution_mode="eager", backend="direct_elf")


@pytest.mark.live_npu
@pytest.mark.skipif(not _LIVE, reason="Set MINDIE_LIVE_NPU=1 on a leased Ascend A5 (dav-3510) NPU target")
@pytest.mark.case_timeout(85)
def test_live_combat_09_real_math_mix_1c2v_and_stateful_recurrence(
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> None:
    """Compile and verify real-math mix_1c2v_gemm_epilogue and stateful_recurrence Direct-ELF kernels on A5."""
    import importlib.util

    import torch
    import torch_npu  # noqa: F401
    from mindie_agent.contracts.kernel import KERNEL_CODEC, BuildMode, ParameterABI
    from mindie_agent.kernel.build import BuildRequest

    assert torch.npu.is_available()
    sdk = detect_sdk_identity()
    launcher_res = compile_native_launcher(tmp_path / "launcher_out", enable_torch_npu_queue=True)

    def _load_ref(path: Path, mod_name: str):
        spec = importlib.util.spec_from_file_location(mod_name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    # 1. Motif 1: mix_1c2v_gemm_epilogue (tail M=11, N=13, K=48, block-32 scales, gated SiLU, zero warnings).
    mix_dir = tmp_path / "motif_mix"
    mix_res = generate_motif_project("mix_1c2v_gemm_epilogue", mix_dir, sku="A5", force=False)
    assert mix_res.abi_path is not None
    mix_diag = syntax_precheck(mix_res.kernel_source)
    assert not any(f.severity in {"error", "fatal error", "warning"} for f in mix_diag.findings), mix_diag.findings

    mix_abi = KERNEL_CODEC.loads(mix_res.abi_path.read_bytes(), expect=ParameterABI)
    assert isinstance(mix_abi, ParameterABI)
    mix_elf = compile_device(
        BuildRequest(
            source=mix_res.kernel_source,
            entries=("mix_1c2v_gemm_epilogue_kernel",),
            abi=mix_abi,
            mode=BuildMode.RELEASE,
            sdk=sdk,
            sku="Ascend950DT_9582",
            flags=("-lineinfo",),
        ),
        tmp_path / "mix_elf_cache",
    )
    mix_ref = _load_ref(mix_dir / "verify_ref.py", "live_mix_verify_ref")

    m_dim, n_dim, k_dim, tile_m, tile_n = 11, 13, 48, 8, 8
    num_groups = (k_dim + 31) // 32
    block_dim = 2
    lhs_list = [[((m * 7 + k * 3) % 15) - 7 for k in range(k_dim)] for m in range(m_dim)]
    rhs_list = [[((n * 5 + k * 11) % 15) - 7 for k in range(k_dim)] for n in range(n_dim)]
    sa_list = [[0.03 * (g + 1) + 0.002 * m for g in range(num_groups)] for m in range(m_dim)]
    sb_list = [[0.025 * (g + 1) + 0.001 * n for g in range(num_groups)] for n in range(n_dim)]
    gate_list = [[0.5 + 0.05 * ((m + n) % 7) for n in range(n_dim)] for m in range(m_dim)]

    lhs_t = torch.tensor(lhs_list, device="npu", dtype=torch.int8)
    rhs_t = torch.tensor(rhs_list, device="npu", dtype=torch.int8)
    sa_t = torch.tensor(sa_list, device="npu", dtype=torch.float32)
    sb_t = torch.tensor(sb_list, device="npu", dtype=torch.float32)
    gate_t = torch.tensor(gate_list, device="npu", dtype=torch.float32)
    ws_t = torch.zeros((block_dim * 2 * tile_m * tile_n,), device="npu", dtype=torch.float32)
    out_t = torch.full((m_dim, n_dim), float("nan"), device="npu", dtype=torch.float32)
    ring_t = torch.zeros((block_dim * 3, 16, 3), device="npu", dtype=torch.int64)

    mix_kernel = load_direct_elf_kernel(
        mix_elf.elf,
        "mix_1c2v_gemm_epilogue_kernel",
        mix_res.abi_path,
        launcher_so=launcher_res.library_path,
        block_dim=block_dim,
        enable_torch_npu_queue=True,
    )
    try:
        mix_kernel(
            lhs_gm=lhs_t.data_ptr(),
            rhs_gm=rhs_t.data_ptr(),
            scale_a_gm=sa_t.data_ptr(),
            scale_b_gm=sb_t.data_ptr(),
            gate_gm=gate_t.data_ptr(),
            workspace_gm=ws_t.data_ptr(),
            out_gm=out_t.data_ptr(),
            cycle_ring_gm=ring_t.data_ptr(),
            lhs_alloc_bytes=lhs_t.numel(),
            rhs_alloc_bytes=rhs_t.numel(),
            m_dim=m_dim,
            n_dim=n_dim,
            k_dim=k_dim,
            tile_m=tile_m,
            tile_n=tile_n,
            ring_capacity=0,
        )
        torch.npu.synchronize()
        exp_mix = torch.tensor(
            mix_ref.reference_block32_gemm_epilogue(lhs_list, rhs_list, sa_list, sb_list, gate=gate_list),
            dtype=torch.float32,
        )
        assert float((out_t.cpu() - exp_mix).abs().max().item()) < 1e-4
    finally:
        mix_kernel.close()

    # 2. Motif 3: stateful_recurrence (R2-07 true two-phase shadow-write-set commit + per-value-head conv + rollback/partial + checked status).
    rec_dir = tmp_path / "motif_rec"
    rec_res = generate_motif_project("stateful_recurrence", rec_dir, sku="A5", force=False)
    assert rec_res.abi_path is not None
    rec_abi = KERNEL_CODEC.loads(rec_res.abi_path.read_bytes(), expect=ParameterABI)
    assert isinstance(rec_abi, ParameterABI)
    rec_elf = compile_device(
        BuildRequest(
            source=rec_res.kernel_source,
            entries=(
                "stateful_recurrence_kernel",
                "stateful_recurrence_prepare_shadow_kernel",
                "stateful_recurrence_commit_shadow_kernel",
            ),
            abi=rec_abi,
            mode=BuildMode.RELEASE,
            sdk=sdk,
            sku="Ascend950DT_9582",
            flags=("-lineinfo",),
        ),
        tmp_path / "rec_elf_cache",
    )
    rec_ref = _load_ref(rec_dir / "verify_ref.py", "live_rec_verify_ref")

    num_slots, num_reqs, num_heads, gqa_ratio, num_cands, conv_w, elems = 6, 3, 4, 2, 3, 2, 16
    init_pool = [
        [[float(s * 10 + h) + 0.1 * i for i in range(elems)] for h in range(num_heads)]
        for s in range(num_slots)
    ]
    slot_ids = [1, 3, 4]
    accept_lens = [0, 1, 3]
    commit_mask = [1, 1, 1]
    token_in = [
        [
            [[0.2 * (r + 1) + 0.1 * (c + 1) + 0.01 * (h + i) for i in range(elems)] for c in range(num_cands)]
            for h in range(num_heads)
        ]
        for r in range(num_reqs)
    ]
    conv_hist = [
        [[[0.05 * (h + 1) * (t + 1) + 0.01 * s for _ in range(elems)] for t in range(conv_w)] for h in range(num_heads)]
        for s in range(num_slots)
    ]

    pool_t = torch.tensor(init_pool, device="npu", dtype=torch.float32)
    shadow_pool_t = torch.full_like(pool_t, -99.0)
    tin_t = torch.tensor(token_in, device="npu", dtype=torch.float32)
    tout_t = torch.full_like(tin_t, float("nan"))
    cstates_t = torch.full_like(tin_t, float("nan"))
    conv_t = torch.tensor(conv_hist, device="npu", dtype=torch.float32)
    shadow_conv_t = torch.full_like(conv_t, -88.0)
    sids_t = torch.tensor(slot_ids, device="npu", dtype=torch.int32)
    acc_t = torch.tensor(accept_lens, device="npu", dtype=torch.int32)
    cmask_t = torch.tensor(commit_mask, device="npu", dtype=torch.int32)
    rec_ring = torch.zeros((4, 16, 3), device="npu", dtype=torch.int64)
    rec_status = torch.zeros((4, 8), device="npu", dtype=torch.int32)

    head_stride_bytes = elems * 4
    slot_stride_bytes = num_heads * head_stride_bytes
    rec_prepare_kernel = load_direct_elf_kernel(
        rec_elf.elf,
        "stateful_recurrence_prepare_shadow_kernel",
        rec_res.abi_path,
        launcher_so=launcher_res.library_path,
        block_dim=4,
        enable_torch_npu_queue=True,
    )
    rec_commit_kernel = load_direct_elf_kernel(
        rec_elf.elf,
        "stateful_recurrence_commit_shadow_kernel",
        rec_res.abi_path,
        launcher_so=launcher_res.library_path,
        block_dim=4,
        enable_torch_npu_queue=True,
    )
    try:
        step1_kwargs = {
            "state_pool_gm": pool_t.data_ptr(),
            "shadow_state_pool_gm": shadow_pool_t.data_ptr(),
            "token_in_gm": tin_t.data_ptr(),
            "token_out_gm": tout_t.data_ptr(),
            "cand_states_gm": cstates_t.data_ptr(),
            "conv_history_gm": conv_t.data_ptr(),
            "shadow_conv_pool_gm": shadow_conv_t.data_ptr(),
            "slot_ids_gm": sids_t.data_ptr(),
            "accept_len_gm": acc_t.data_ptr(),
            "commit_mask_gm": cmask_t.data_ptr(),
            "cycle_ring_gm": rec_ring.data_ptr(),
            "status_out_gm": rec_status.data_ptr(),
            "state_slot_stride_bytes": slot_stride_bytes,
            "state_head_stride_bytes": head_stride_bytes,
            "state_alloc_bytes": pool_t.numel() * 4,
            "conv_alloc_bytes": conv_t.numel() * 4,
            "step_epoch": 1,
            "phase1_verified_epoch": 0,
            "num_requests": num_reqs,
            "num_heads": num_heads,
            "num_candidates": num_cands,
            "conv_width": conv_w,
            "gqa_ratio": gqa_ratio,
            "state_payload_bytes": head_stride_bytes,
            "status_lane_capacity": 4,
            "ring_capacity": 0,
            "commit_phase": rec_ref.PHASE_PREPARE_SHADOW,
            "decay_scale": 0.8,
        }
        # R2-07 Live A5 veto: mismatched actual_addr_gen aborts AFTER Phase 1 WITHOUT running Phase 2 ->
        # live pool_t & conv_t remain 100% bit-for-bit untouched while shadow_pool_t received Phase 1 staged writes!
        pool_before_veto = pool_t.cpu().clone()
        conv_before_veto = conv_t.cpu().clone()
        with pytest.raises(RuntimeError, match="generation mismatch"):
            rec_ref.launch_checked(
                rec_prepare_kernel,
                commit_kernel=rec_commit_kernel,
                num_slots=num_slots,
                num_heads=num_heads,
                state_elems=elems,
                tok_elems=elems,
                slot_ids=slot_ids,
                status_out=rec_status,
                launch_kwargs=step1_kwargs,
                gqa_ratio=gqa_ratio,
                conv_width=conv_w,
                conv_num_slots=num_slots,
                conv_num_heads=num_heads,
                active_lanes=4,
                expected_epoch=1,
                expected_addr_gen=1,
                actual_addr_gen=2,
                launch_budget=2,
            )
        assert torch.equal(pool_t.cpu(), pool_before_veto), "R2-07: Phase 1 MUST NOT modify live state_pool_gm"
        assert torch.equal(conv_t.cpu(), conv_before_veto), "R2-07: Phase 1 MUST NOT modify live conv_history_gm"
        assert float((shadow_pool_t.cpu()[3] - (-99.0)).abs().max().item()) > 1.0, (
            "R2-07: Phase 1 must have staged accepted updates into shadow_state_pool_gm"
        )
        # Also verify Phase 2 kernel directly rejects unverified phase1_verified_epoch=0 with ZERO live writes!
        rec_status.zero_()
        rec_commit_kernel(
            **{
                **step1_kwargs,
                "phase1_verified_epoch": 0,
                "commit_phase": rec_ref.PHASE_COMMIT_SHADOW,
            }
        )
        torch.npu.synchronize()
        p2_bad = rec_ref.reduce_status_lanes_or(rec_status, active_lanes=4, expected_epoch=1)
        assert (p2_bad & (rec_ref.ERR_SHADOW_BATCH_ABORTED | rec_ref.ERR_EPOCH_MISMATCH)) == (
            rec_ref.ERR_SHADOW_BATCH_ABORTED | rec_ref.ERR_EPOCH_MISMATCH
        ), hex(p2_bad)
        assert torch.equal(pool_t.cpu(), pool_before_veto)
        assert torch.equal(conv_t.cpu(), conv_before_veto)

        # Valid two-phase commit: Phase 1 prepares shadow -> host verifies all 4 lanes -> Phase 2 commits shadow -> live!
        step1_launches: list[dict[str, object]] = []
        assert (
            rec_ref.launch_checked(
                rec_prepare_kernel,
                commit_kernel=rec_commit_kernel,
                num_slots=num_slots,
                num_heads=num_heads,
                state_elems=elems,
                tok_elems=elems,
                slot_ids=slot_ids,
                status_out=rec_status,
                launch_kwargs=step1_kwargs,
                gqa_ratio=gqa_ratio,
                conv_width=conv_w,
                conv_num_slots=num_slots,
                conv_num_heads=num_heads,
                active_lanes=4,
                expected_epoch=1,
                expected_addr_gen=1,
                actual_addr_gen=1,
                launch_budget=2,
                launch_records=step1_launches,
            )
            == rec_ref.STATUS_OK
        )
        assert len(step1_launches) == 2
        assert rec_ref.reduce_status_lanes_or(rec_status, active_lanes=4, expected_epoch=1) == 0
        exp_pool, exp_tout, exp_cstates, exp_conv = rec_ref.reference_stateful_recurrence(
            init_pool,
            token_in,
            slot_ids,
            conv_history=conv_hist,
            accept_lens=accept_lens,
            commit_mask=commit_mask,
            gqa_ratio=gqa_ratio,
            decay_scale=0.8,
        )
        assert exp_conv is not None
        pool_cpu = pool_t.cpu()
        conv_cpu = conv_t.cpu()
        init_t = torch.tensor(init_pool, dtype=torch.float32)
        init_conv_t = torch.tensor(conv_hist, dtype=torch.float32)
        # Rollback req0 (slot 1) & external sentinels (0, 2, 5) keep BOTH state AND per-head conv bit-for-bit untouched!
        assert torch.equal(pool_cpu[1], init_t[1])
        assert torch.equal(conv_cpu[1], init_conv_t[1])
        for untouched in (0, 2, 5):
            assert torch.equal(pool_cpu[untouched], init_t[untouched])
            assert torch.equal(conv_cpu[untouched], init_conv_t[untouched])
        assert float((pool_cpu - torch.tensor(exp_pool, dtype=torch.float32)).abs().max().item()) < 1e-4
        assert float((conv_cpu - torch.tensor(exp_conv, dtype=torch.float32)).abs().max().item()) < 1e-4
        assert float((tout_t.cpu() - torch.tensor(exp_tout, dtype=torch.float32)).abs().max().item()) < 1e-4
        assert float((cstates_t.cpu() - torch.tensor(exp_cstates, dtype=torch.float32)).abs().max().item()) < 1e-4

        # Second consecutive invocation verifies BOTH state AND per-value-head conv continuity across rollback/partial/full!
        token_in_2 = [
            [
                [[-0.15 * (r + 1) + 0.07 * (c + 1) + 0.02 * (h + i) for i in range(elems)] for c in range(num_cands)]
                for h in range(num_heads)
            ]
            for r in range(num_reqs)
        ]
        accept_lens_2 = [1, 2, 0]
        tin2_t = torch.tensor(token_in_2, device="npu", dtype=torch.float32)
        tout2_t = torch.full_like(tin2_t, float("nan"))
        cstates2_t = torch.full_like(tin2_t, float("nan"))
        acc2_t = torch.tensor(accept_lens_2, device="npu", dtype=torch.int32)
        assert (
            rec_ref.launch_checked(
                rec_prepare_kernel,
                commit_kernel=rec_commit_kernel,
                num_slots=num_slots,
                num_heads=num_heads,
                state_elems=elems,
                tok_elems=elems,
                slot_ids=slot_ids,
                status_out=rec_status,
                launch_kwargs={
                    **step1_kwargs,
                    "step_epoch": 2,
                    "token_in_gm": tin2_t.data_ptr(),
                    "token_out_gm": tout2_t.data_ptr(),
                    "cand_states_gm": cstates2_t.data_ptr(),
                    "accept_len_gm": acc2_t.data_ptr(),
                },
                gqa_ratio=gqa_ratio,
                conv_width=conv_w,
                conv_num_slots=num_slots,
                conv_num_heads=num_heads,
                active_lanes=4,
                expected_epoch=2,
                expected_addr_gen=1,
                actual_addr_gen=1,
            )
            == rec_ref.STATUS_OK
        )
        exp_pool_2, exp_tout_2, exp_cstates_2, exp_conv_2 = rec_ref.reference_stateful_recurrence(
            exp_pool,
            token_in_2,
            slot_ids,
            conv_history=exp_conv,
            accept_lens=accept_lens_2,
            commit_mask=commit_mask,
            gqa_ratio=gqa_ratio,
            decay_scale=0.8,
        )
        assert exp_conv_2 is not None
        assert torch.equal(pool_t.cpu()[4], pool_cpu[4])  # req2 (slot 4) rolled back in step 2
        assert torch.equal(conv_t.cpu()[4], conv_cpu[4])
        assert float((pool_t.cpu() - torch.tensor(exp_pool_2, dtype=torch.float32)).abs().max().item()) < 1e-4
        assert float((conv_t.cpu() - torch.tensor(exp_conv_2, dtype=torch.float32)).abs().max().item()) < 1e-4
        assert float((tout2_t.cpu() - torch.tensor(exp_tout_2, dtype=torch.float32)).abs().max().item()) < 1e-4
        assert float((cstates2_t.cpu() - torch.tensor(exp_cstates_2, dtype=torch.float32)).abs().max().item()) < 1e-4

        # P0-6: Real compiled Direct-ELF A5 split-vs-batched chunking invariance with distinct sibling value heads!
        # Exact reproduction: elems=8, num_heads=2, gqa_ratio=2, conv_width=1, decay=0.5, owner=2, sibling=4 then 0, 0.
        ch_elems, ch_heads = 8, 2
        b_pool_t = torch.zeros((1, ch_heads, ch_elems), device="npu", dtype=torch.float32)
        b_shadow_pool_t = torch.zeros_like(b_pool_t)
        b_conv_t = torch.zeros((1, ch_heads, 1, ch_elems), device="npu", dtype=torch.float32)
        b_shadow_conv_t = torch.zeros_like(b_conv_t)
        b_tin_t = torch.tensor(
            [[[[2.0] * ch_elems, [0.0] * ch_elems], [[4.0] * ch_elems, [0.0] * ch_elems]]],
            device="npu",
            dtype=torch.float32,
        )
        b_tout_t = torch.full_like(b_tin_t, float("nan"))
        ch_sid_t = torch.tensor([0], device="npu", dtype=torch.int32)
        ch_acc2_t = torch.tensor([2], device="npu", dtype=torch.int32)
        ch_acc1_t = torch.tensor([1], device="npu", dtype=torch.int32)
        ch_acc0_t = torch.tensor([0], device="npu", dtype=torch.int32)
        ch_cm_t = torch.tensor([1], device="npu", dtype=torch.int32)
        ch_status = torch.zeros((4, 8), device="npu", dtype=torch.int32)

        ch_base_kwargs = {
            "cand_states_gm": 0,
            "slot_ids_gm": ch_sid_t.data_ptr(),
            "commit_mask_gm": ch_cm_t.data_ptr(),
            "cycle_ring_gm": 0,
            "status_out_gm": ch_status.data_ptr(),
            "state_slot_stride_bytes": ch_heads * ch_elems * 4,
            "state_head_stride_bytes": ch_elems * 4,
            "state_alloc_bytes": b_pool_t.numel() * 4,
            "conv_alloc_bytes": b_conv_t.numel() * 4,
            "step_epoch": 1,
            "phase1_verified_epoch": 0,
            "num_requests": 1,
            "num_heads": ch_heads,
            "conv_width": 1,
            "gqa_ratio": 2,
            "state_payload_bytes": ch_elems * 4,
            "status_lane_capacity": 4,
            "ring_capacity": 0,
            "commit_phase": rec_ref.PHASE_PREPARE_SHADOW,
            "decay_scale": 0.5,
        }
        assert (
            rec_ref.launch_checked(
                rec_prepare_kernel,
                commit_kernel=rec_commit_kernel,
                num_slots=1,
                num_heads=ch_heads,
                state_elems=ch_elems,
                tok_elems=ch_elems,
                slot_ids=[0],
                status_out=ch_status,
                launch_kwargs={
                    **ch_base_kwargs,
                    "state_pool_gm": b_pool_t.data_ptr(),
                    "shadow_state_pool_gm": b_shadow_pool_t.data_ptr(),
                    "token_in_gm": b_tin_t.data_ptr(),
                    "token_out_gm": b_tout_t.data_ptr(),
                    "conv_history_gm": b_conv_t.data_ptr(),
                    "shadow_conv_pool_gm": b_shadow_conv_t.data_ptr(),
                    "accept_len_gm": ch_acc2_t.data_ptr(),
                    "num_candidates": 2,
                },
                gqa_ratio=2,
                conv_width=1,
                conv_num_slots=1,
                conv_num_heads=ch_heads,
                active_lanes=4,
                expected_epoch=1,
                expected_addr_gen=1,
                actual_addr_gen=1,
            )
            == rec_ref.STATUS_OK
        )

        # Equivalent split sequence: partial accept_len=1 (discarding 2nd cand [99, -99]) -> rollback(0) -> cand2 [0, 0]!
        s_pool_t = torch.zeros((1, ch_heads, ch_elems), device="npu", dtype=torch.float32)
        s_shadow_pool_t = torch.zeros_like(s_pool_t)
        s_conv_t = torch.zeros((1, ch_heads, 1, ch_elems), device="npu", dtype=torch.float32)
        s_shadow_conv_t = torch.zeros_like(s_conv_t)
        s_tin1_t = torch.tensor(
            [[[[2.0] * ch_elems, [99.0] * ch_elems], [[4.0] * ch_elems, [-99.0] * ch_elems]]],
            device="npu",
            dtype=torch.float32,
        )
        s_tout1_t = torch.full_like(s_tin1_t, float("nan"))
        assert (
            rec_ref.launch_checked(
                rec_prepare_kernel,
                commit_kernel=rec_commit_kernel,
                num_slots=1,
                num_heads=ch_heads,
                state_elems=ch_elems,
                tok_elems=ch_elems,
                slot_ids=[0],
                status_out=ch_status,
                launch_kwargs={
                    **ch_base_kwargs,
                    "state_pool_gm": s_pool_t.data_ptr(),
                    "shadow_state_pool_gm": s_shadow_pool_t.data_ptr(),
                    "token_in_gm": s_tin1_t.data_ptr(),
                    "token_out_gm": s_tout1_t.data_ptr(),
                    "conv_history_gm": s_conv_t.data_ptr(),
                    "shadow_conv_pool_gm": s_shadow_conv_t.data_ptr(),
                    "accept_len_gm": ch_acc1_t.data_ptr(),
                    "num_candidates": 2,
                },
                gqa_ratio=2,
                conv_width=1,
                conv_num_slots=1,
                conv_num_heads=ch_heads,
                active_lanes=4,
                expected_epoch=1,
                expected_addr_gen=1,
                actual_addr_gen=1,
            )
            == rec_ref.STATUS_OK
        )
        rb_tin_t = torch.full((1, ch_heads, 1, ch_elems), 7.0, device="npu", dtype=torch.float32)
        rb_tout_t = torch.full_like(rb_tin_t, float("nan"))
        assert (
            rec_ref.launch_checked(
                rec_prepare_kernel,
                commit_kernel=rec_commit_kernel,
                num_slots=1,
                num_heads=ch_heads,
                state_elems=ch_elems,
                tok_elems=ch_elems,
                slot_ids=[0],
                status_out=ch_status,
                launch_kwargs={
                    **ch_base_kwargs,
                    "state_pool_gm": s_pool_t.data_ptr(),
                    "shadow_state_pool_gm": s_shadow_pool_t.data_ptr(),
                    "token_in_gm": rb_tin_t.data_ptr(),
                    "token_out_gm": rb_tout_t.data_ptr(),
                    "conv_history_gm": s_conv_t.data_ptr(),
                    "shadow_conv_pool_gm": s_shadow_conv_t.data_ptr(),
                    "accept_len_gm": ch_acc0_t.data_ptr(),
                    "num_candidates": 1,
                },
                gqa_ratio=2,
                conv_width=1,
                conv_num_slots=1,
                conv_num_heads=ch_heads,
                active_lanes=4,
                expected_epoch=1,
                expected_addr_gen=1,
                actual_addr_gen=1,
            )
            == rec_ref.STATUS_OK
        )
        s_tin2_t = torch.zeros((1, ch_heads, 1, ch_elems), device="npu", dtype=torch.float32)
        s_tout2_t = torch.full_like(s_tin2_t, float("nan"))
        assert (
            rec_ref.launch_checked(
                rec_prepare_kernel,
                commit_kernel=rec_commit_kernel,
                num_slots=1,
                num_heads=ch_heads,
                state_elems=ch_elems,
                tok_elems=ch_elems,
                slot_ids=[0],
                status_out=ch_status,
                launch_kwargs={
                    **ch_base_kwargs,
                    "state_pool_gm": s_pool_t.data_ptr(),
                    "shadow_state_pool_gm": s_shadow_pool_t.data_ptr(),
                    "token_in_gm": s_tin2_t.data_ptr(),
                    "token_out_gm": s_tout2_t.data_ptr(),
                    "conv_history_gm": s_conv_t.data_ptr(),
                    "shadow_conv_pool_gm": s_shadow_conv_t.data_ptr(),
                    "accept_len_gm": ch_acc1_t.data_ptr(),
                    "num_candidates": 1,
                },
                gqa_ratio=2,
                conv_width=1,
                conv_num_slots=1,
                conv_num_heads=ch_heads,
                active_lanes=4,
                expected_epoch=1,
                expected_addr_gen=1,
                actual_addr_gen=1,
            )
            == rec_ref.STATUS_OK
        )
        assert float((b_pool_t.cpu() - s_pool_t.cpu()).abs().max().item()) < 1e-5
        assert float((b_conv_t.cpu() - s_conv_t.cpu()).abs().max().item()) < 1e-5
        assert float((b_tout_t.cpu()[0, :, 1, :] - s_tout2_t.cpu()[0, :, 0, :]).abs().max().item()) < 1e-5
        # Sibling head MUST equal 4.0 (NOT 3.0) and owner head MUST equal 2.0!
        assert float((s_pool_t.cpu()[0, 0] - 2.0).abs().max().item()) < 1e-5
        assert float((s_pool_t.cpu()[0, 1] - 4.0).abs().max().item()) < 1e-5

        # P0-5: Exact 16 KiB boundary (4096 fp32) passes; >16 KiB & duplicate slots rejected via launch_checked
        # AND raw Direct-ELF valid-to-invalid transitions over REUSED FINITE outputs report exact device status bits!
        elems_16k = 4096
        pool_16k = torch.linspace(-0.5, 0.5, 2 * elems_16k, device="npu", dtype=torch.float32).reshape(2, 1, elems_16k)
        shadow_16k = torch.zeros_like(pool_16k)
        tin_16k = torch.linspace(0.1, 0.9, 2 * elems_16k, device="npu", dtype=torch.float32).reshape(1, 1, 2, elems_16k)
        tout_16k = torch.full_like(tin_16k, float("nan"))
        cstates_16k = torch.full_like(tin_16k, float("nan"))
        sid_16k = torch.tensor([0], device="npu", dtype=torch.int32)
        acc_16k = torch.tensor([2], device="npu", dtype=torch.int32)
        cm_16k = torch.tensor([1], device="npu", dtype=torch.int32)
        status_16k = torch.zeros((4, 8), device="npu", dtype=torch.int32)
        assert (
            rec_ref.launch_checked(
                rec_prepare_kernel,
                commit_kernel=rec_commit_kernel,
                num_slots=2,
                num_heads=1,
                state_elems=elems_16k,
                tok_elems=elems_16k,
                slot_ids=[0],
                status_out=status_16k,
                launch_kwargs={
                    "state_pool_gm": pool_16k.data_ptr(),
                    "shadow_state_pool_gm": shadow_16k.data_ptr(),
                    "token_in_gm": tin_16k.data_ptr(),
                    "token_out_gm": tout_16k.data_ptr(),
                    "cand_states_gm": cstates_16k.data_ptr(),
                    "conv_history_gm": 0,
                    "shadow_conv_pool_gm": 0,
                    "slot_ids_gm": sid_16k.data_ptr(),
                    "accept_len_gm": acc_16k.data_ptr(),
                    "commit_mask_gm": cm_16k.data_ptr(),
                    "cycle_ring_gm": 0,
                    "status_out_gm": status_16k.data_ptr(),
                    "state_slot_stride_bytes": elems_16k * 4,
                    "state_head_stride_bytes": elems_16k * 4,
                    "state_alloc_bytes": pool_16k.numel() * 4,
                    "conv_alloc_bytes": 0,
                    "step_epoch": 1,
                    "phase1_verified_epoch": 0,
                    "num_requests": 1,
                    "num_heads": 1,
                    "num_candidates": 2,
                    "conv_width": 0,
                    "gqa_ratio": 1,
                    "state_payload_bytes": elems_16k * 4,
                    "status_lane_capacity": 4,
                    "ring_capacity": 0,
                    "commit_phase": rec_ref.PHASE_PREPARE_SHADOW,
                    "decay_scale": 0.75,
                },
                active_lanes=4,
                expected_epoch=1,
                expected_addr_gen=1,
                actual_addr_gen=1,
            )
            == rec_ref.STATUS_OK
        )
        exp_p16, exp_t16, _exp_c16, _exp_cv16 = rec_ref.reference_stateful_recurrence(
            torch.linspace(-0.5, 0.5, 2 * elems_16k, dtype=torch.float32).reshape(2, 1, elems_16k).tolist(),
            tin_16k.cpu().tolist(),
            [0],
            accept_lens=[2],
            decay_scale=0.75,
        )
        assert float((pool_16k.cpu() - torch.tensor(exp_p16, dtype=torch.float32)).abs().max().item()) < 1e-4
        assert float((tout_16k.cpu() - torch.tensor(exp_t16, dtype=torch.float32)).abs().max().item()) < 1e-4

        for over_elems in (4104, 8192):
            p_over = torch.full((1, 1, over_elems), 3.25, device="npu", dtype=torch.float32)
            sp_over = torch.zeros_like(p_over)
            t_over = torch.ones((1, 1, 1, over_elems), device="npu", dtype=torch.float32)
            # Reused FINITE output buffer (NOT NaN!)
            o_over = torch.full_like(t_over, 12.5)
            over_kwargs = {
                "state_pool_gm": p_over.data_ptr(),
                "shadow_state_pool_gm": sp_over.data_ptr(),
                "token_in_gm": t_over.data_ptr(),
                "token_out_gm": o_over.data_ptr(),
                "cand_states_gm": 0,
                "conv_history_gm": 0,
                "shadow_conv_pool_gm": 0,
                "slot_ids_gm": sid_16k.data_ptr(),
                "accept_len_gm": acc_16k.data_ptr(),
                "commit_mask_gm": cm_16k.data_ptr(),
                "cycle_ring_gm": 0,
                "status_out_gm": status_16k.data_ptr(),
                "state_slot_stride_bytes": over_elems * 4,
                "state_head_stride_bytes": over_elems * 4,
                "state_alloc_bytes": p_over.numel() * 4,
                "conv_alloc_bytes": 0,
                "step_epoch": 2,
                "phase1_verified_epoch": 0,
                "num_requests": 1,
                "num_heads": 1,
                "num_candidates": 1,
                "conv_width": 0,
                "gqa_ratio": 1,
                "state_payload_bytes": over_elems * 4,
                "status_lane_capacity": 4,
                "ring_capacity": 0,
                "commit_phase": rec_ref.PHASE_PREPARE_SHADOW,
                "decay_scale": 0.75,
            }
            with pytest.raises(ValueError, match="16 KiB"):
                rec_ref.launch_checked(
                    rec_prepare_kernel,
                    commit_kernel=rec_commit_kernel,
                    num_slots=2,
                    num_heads=1,
                    state_elems=over_elems,
                    tok_elems=over_elems,
                    slot_ids=[0],
                    status_out=status_16k,
                    launch_kwargs=over_kwargs,
                    active_lanes=4,
                    expected_epoch=2,
                    expected_addr_gen=1,
                    actual_addr_gen=1,
                )
            status_16k.zero_()
            rec_prepare_kernel(**over_kwargs)
            torch.npu.synchronize()
            assert (
                rec_ref.reduce_status_lanes_or(status_16k, active_lanes=4, expected_epoch=2)
                == rec_ref.ERR_PAYLOAD_TOO_LARGE
            )
            assert bool((o_over.cpu() == 12.5).all().item())
            assert bool((p_over.cpu() == 3.25).all().item())

        # Valid-to-invalid duplicate-slot & dynamic device status over REUSED FINITE outputs!
        p_dup = torch.full((4, 1, 16), 5.5, device="npu", dtype=torch.float32)
        sp_dup = torch.zeros_like(p_dup)
        t_dup = torch.ones((2, 1, 1, 16), device="npu", dtype=torch.float32)
        o_dup = torch.zeros_like(t_dup)
        s_ok = torch.tensor([1, 2], device="npu", dtype=torch.int32)
        s_dup = torch.tensor([2, 2], device="npu", dtype=torch.int32)
        a_dup = torch.tensor([1, 1], device="npu", dtype=torch.int32)
        c_dup = torch.tensor([1, 1], device="npu", dtype=torch.int32)
        dup_status = torch.zeros((4, 8), device="npu", dtype=torch.int32)
        dup_base_kwargs = {
            "state_pool_gm": p_dup.data_ptr(),
            "shadow_state_pool_gm": sp_dup.data_ptr(),
            "token_in_gm": t_dup.data_ptr(),
            "token_out_gm": o_dup.data_ptr(),
            "cand_states_gm": 0,
            "conv_history_gm": 0,
            "shadow_conv_pool_gm": 0,
            "accept_len_gm": a_dup.data_ptr(),
            "commit_mask_gm": c_dup.data_ptr(),
            "cycle_ring_gm": 0,
            "status_out_gm": dup_status.data_ptr(),
            "state_slot_stride_bytes": 64,
            "state_head_stride_bytes": 64,
            "state_alloc_bytes": p_dup.numel() * 4,
            "conv_alloc_bytes": 0,
            "step_epoch": 3,
            "phase1_verified_epoch": 0,
            "num_requests": 2,
            "num_heads": 1,
            "num_candidates": 1,
            "conv_width": 0,
            "gqa_ratio": 1,
            "state_payload_bytes": 64,
            "status_lane_capacity": 4,
            "ring_capacity": 0,
            "commit_phase": rec_ref.PHASE_PREPARE_SHADOW,
            "decay_scale": 0.8,
        }
        # First run VALID invocation -> o_dup holds finite non-zero results!
        assert (
            rec_ref.launch_checked(
                rec_prepare_kernel,
                commit_kernel=rec_commit_kernel,
                num_slots=4,
                num_heads=1,
                state_elems=16,
                tok_elems=16,
                slot_ids=[1, 2],
                status_out=dup_status,
                launch_kwargs={**dup_base_kwargs, "slot_ids_gm": s_ok.data_ptr()},
                active_lanes=4,
                expected_epoch=3,
                expected_addr_gen=1,
                actual_addr_gen=1,
            )
            == rec_ref.STATUS_OK
        )
        saved_dup_out = o_dup.cpu().clone()
        saved_slot2 = p_dup.cpu()[2].clone()
        assert bool(torch.isfinite(saved_dup_out).all().item())

        with pytest.raises(ValueError, match="duplicate positive slot_id in batch"):
            rec_ref.launch_checked(
                rec_prepare_kernel,
                commit_kernel=rec_commit_kernel,
                num_slots=4,
                num_heads=1,
                state_elems=16,
                tok_elems=16,
                slot_ids=[2, 2],
                status_out=dup_status,
                launch_kwargs={**dup_base_kwargs, "slot_ids_gm": s_dup.data_ptr()},
                active_lanes=4,
                expected_epoch=3,
                expected_addr_gen=1,
                actual_addr_gen=1,
            )
        dup_status.zero_()
        rec_prepare_kernel(**{**dup_base_kwargs, "slot_ids_gm": s_dup.data_ptr()})
        torch.npu.synchronize()
        assert (
            rec_ref.reduce_status_lanes_or(dup_status, active_lanes=4, expected_epoch=3)
            == rec_ref.ERR_DUPLICATE_SLOT
        )
        assert torch.equal(o_dup.cpu(), saved_dup_out)
        assert torch.equal(p_dup.cpu()[2], saved_slot2)

        # Real >2 GiB 64-bit high-slot two-phase test against the compiled prepare/commit Direct-ELFs!
        hi_slot_stride = 1 << 20  # 1 MiB per slot -> slot 2048 starts at exact 2^31 byte boundary
        hi_rec_pool = torch.zeros((2049, hi_slot_stride // 4), device="npu", dtype=torch.float32)
        hi_shadow_pool = torch.zeros((2049, hi_slot_stride // 4), device="npu", dtype=torch.float32)
        try:
            hi_rec_pool[0, :16] = 7.25  # Sentinel at slot 0 (must stay untouched!)
            hi_rec_pool[2048, :16] = 2.0
            hi_tin = torch.full((1, 1, 1, 16), 1.5, device="npu", dtype=torch.float32)
            hi_tout = torch.full_like(hi_tin, float("nan"))
            hi_sid = torch.tensor([2048], device="npu", dtype=torch.int32)
            hi_acc = torch.tensor([1], device="npu", dtype=torch.int32)
            hi_cm = torch.tensor([1], device="npu", dtype=torch.int32)
            hi_rec_status = torch.zeros((4, 8), device="npu", dtype=torch.int32)
            hi_kw = {
                "state_pool_gm": hi_rec_pool.data_ptr(),
                "shadow_state_pool_gm": hi_shadow_pool.data_ptr(),
                "token_in_gm": hi_tin.data_ptr(),
                "token_out_gm": hi_tout.data_ptr(),
                "cand_states_gm": 0,
                "conv_history_gm": 0,
                "shadow_conv_pool_gm": 0,
                "slot_ids_gm": hi_sid.data_ptr(),
                "accept_len_gm": hi_acc.data_ptr(),
                "commit_mask_gm": hi_cm.data_ptr(),
                "cycle_ring_gm": 0,
                "status_out_gm": hi_rec_status.data_ptr(),
                "state_slot_stride_bytes": hi_slot_stride,
                "state_head_stride_bytes": 64,
                "state_alloc_bytes": hi_rec_pool.numel() * 4,
                "conv_alloc_bytes": 0,
                "step_epoch": 4,
                "phase1_verified_epoch": 0,
                "num_requests": 1,
                "num_heads": 1,
                "num_candidates": 1,
                "conv_width": 0,
                "gqa_ratio": 1,
                "state_payload_bytes": 64,
                "status_lane_capacity": 4,
                "ring_capacity": 0,
                "commit_phase": rec_ref.PHASE_PREPARE_SHADOW,
                "decay_scale": 0.5,
            }
            rec_prepare_kernel(**hi_kw)
            torch.npu.synchronize()
            assert rec_ref.reduce_status_lanes_or(hi_rec_status, active_lanes=4, expected_epoch=4) == 0
            assert float((hi_rec_pool[2048, :16].cpu() - 2.0).abs().max().item()) < 1e-5
            assert float((hi_shadow_pool[2048, :16].cpu() - 2.5).abs().max().item()) < 1e-5
            hi_rec_status.zero_()
            rec_commit_kernel(
                **{
                    **hi_kw,
                    "phase1_verified_epoch": 4,
                    "commit_phase": rec_ref.PHASE_COMMIT_SHADOW,
                }
            )
            torch.npu.synchronize()
            assert rec_ref.reduce_status_lanes_or(hi_rec_status, active_lanes=4, expected_epoch=4) == 0
            assert float((hi_rec_pool[2048, :16].cpu() - 2.5).abs().max().item()) < 1e-5
            assert float((hi_tout.cpu() - 2.5).abs().max().item()) < 1e-5
            assert bool((hi_rec_pool[0, :16].cpu() == 7.25).all().item())
        finally:
            del hi_rec_pool, hi_shadow_pool
            torch.npu.empty_cache()
    finally:
        rec_prepare_kernel.close()
        rec_commit_kernel.close()

    record_live_npu_case_evidence(request, execution_mode="eager", backend="direct_elf")
