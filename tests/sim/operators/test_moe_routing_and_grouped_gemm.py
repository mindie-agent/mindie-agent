# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier 0 physics locks for MoE init-routing, gating top-k, Sort32/MrgSort4 topk, and gated activations."""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from _support.axes import SKUS
from mindie_agent.sim import operator_costs
from mindie_agent.sim.catalog.ops import vector_op
from mindie_agent.sim.prediction.operators.moe_routing.moe_gating_fusion import (
    SOFTMAX_NATIVE_KIND,
    TOPK_NATIVE_KIND,
    build_moe_gating_topk,
    is_arch22_softmax_v2_perf_tiling,
)
from mindie_agent.sim.prediction.operators.moe_routing.moe_init_instructions import (
    DOUBLE_COUTSORT_FILTER_CHUNK_SIZE,
    QUANT_MODE_DYNAMIC,
    QUANT_MODE_STATIC,
    QUANT_MODE_UNQUANT,
    _infer_routing_dims,
    build_moe_init_routing,
    select_moe_init_routing_tiling,
)
from mindie_agent.sim.prediction.operators.sparse_indexer.gqa_indexer import (
    FP32_SCORE_BYTES,
    _build_index_score_and_topk_ops,
    _build_msa_phase_pair,
    sort32_mrgsort4_topk_work,
)
from mindie_agent.sim.prediction.operators.vector.gated_activation import (
    clipped_swiglu_eager_chain,
    gated_activation,
)
from mindie_agent.sim.prediction.program.primitive_lowering import plan_sort32_mrgsort4
from mindie_agent.sim.prediction.structure import parse_case

pytestmark = pytest.mark.tier0

NON_REGBASE_SKU = "Ascend910_9362"
REGBASE_SKU = "Ascend950DT_9582"


@dataclass(frozen=True)
class _ActivationPlan:
    index: int = 0
    ffn_activation: str = "swigluoai"
    swiglu_limit: float = 7.0
    swiglu_alpha: float = 1.702
    swiglu_beta: float = 1.0
    activation_situ_beta: float = 1.0
    activation_situ_linear_beta: float | None = None


def _build_case(sku: str):
    return parse_case({
        "name": f"moe_routing_lock_{sku}",
        "machine": {"backend": "ascend", "sku": sku, "count": 1},
        "model": {
            "name": "moe_routing_lock",
            "layers": 1,
            "hidden_size": 4096,
            "num_heads": 32,
            "num_kv_heads": 8,
            "head_dim": 128,
            "intermediate_size": 12288,
            "vocab_size": 32000,
        },
        "runtime": {"parallel": {"tp": 1, "dp": 1, "pp": 1}},
        "workload": {"num_requests": 1, "prompt_len": 128, "output_tokens": 1},
    })


def _hbm_peak_bpms(case) -> float:
    dev = case.machine.device_for(0) if hasattr(case.machine, "device_for") else next(iter(case.machine.dies))
    return float(dict(dev.rates)["hbm"])


def _make_gating_op(tokens: int, experts: int, top_k: int, *, native_kind: str = SOFTMAX_NATIVE_KIND):
    return vector_op(
        op_id=f"gate_{tokens}_{experts}_{top_k}",
        deps=(),
        stage=0,
        layer=0,
        requests=(),
        elements=tokens * experts,
        ops_per_element=0.0,
        vector_ops_override=float(tokens * experts * 6),
        dtype="fp32",
        family="topk",
        phase="prefill",
        recipe="moe_gating_topk",
        shape=(tokens, top_k),
        read_bytes_override=float(tokens * experts * 4),
        write_bytes_override=float(tokens * top_k * 8),
        metadata=(
            ("native_kind", native_kind),
            ("norm_type", 0),
            ("input_format", "fp32"),
            ("output_format", "fp32"),
            ("score_function", "softmax"),
            ("renorm", False),
            ("noaux_tc", False),
            ("groups", 1),
            ("group_topk", 0),
            ("top_k", top_k),
            ("num_experts", experts),
            ("row_tokens", tokens),
            ("row_experts", experts),
        ),
    )


def _make_init_routing_op(
    tokens: int,
    top_k: int,
    cols: int,
    experts: int,
    *,
    recipe: str = "moe_init_routing_v3",
    native_kind: str = "aclnnMoeInitRoutingV3",
    quant_mode: int = QUANT_MODE_UNQUANT,
    dtype: str = "bf16",
):
    elem_b = 2 if dtype in {"bf16", "fp16"} else 4
    read_b = float(tokens * (cols * elem_b + top_k * 4))
    write_b = float(tokens * top_k * (cols * elem_b + 4))
    return vector_op(
        op_id=f"init_{recipe}_{tokens}_{cols}_{experts}",
        deps=(),
        stage=0,
        layer=0,
        requests=(),
        elements=tokens * top_k,
        ops_per_element=1.0,
        dtype=dtype,
        family="routing",
        phase="prefill",
        recipe=recipe,
        shape=(tokens, top_k),
        read_bytes_override=read_b,
        write_bytes_override=write_b,
        metadata=(
            ("native_kind", native_kind),
            ("num_experts", experts),
            ("top_k", top_k),
            ("cols", cols),
            ("quant_mode", quant_mode),
        ),
    )


def test_init_routing_final_tiling_modes_and_same_nk_ub_rejection() -> None:
    """Verify CANN 9.3 ordinary full-load exit, counting full-load priority, and cut-origin UB rejection."""
    # 1. Ordinary full-load exits early before counting sort is considered.
    ordinary_fl = select_moe_init_routing_tiling(
        tokens=1024, top_k=1, cols=128, experts=16, elem_bytes=2,
        arch_family="A5", aiv_core_num=64, total_ub_bytes=253_952,
    )
    assert ordinary_fl.emitted_mode == "arch35_ordinary_fullload"
    assert ordinary_fl.is_fullload is True
    assert ordinary_fl.counting_sort_mode == "none"
    assert ordinary_fl.counting_sort_rejected_reason == "ordinary_fullload_early_exit"
    assert ordinary_fl.sort_core_num == 1

    # 2. CountingSort full-load has priority over cut-origin when E <= 32 and UB fits.
    cs_fl = select_moe_init_routing_tiling(
        tokens=6400, top_k=1, cols=128, experts=16, elem_bytes=2,
        arch_family="A5", aiv_core_num=64, total_ub_bytes=253_952,
    )
    assert cs_fl.emitted_mode == "arch35_counting_sort_fullload"
    assert cs_fl.counting_sort_mode == "fullload"
    assert cs_fl.sort_core_num == 64

    # 3. Cut-origin admitted when n*k >= 8192, 2*n*cols*elem >= 3*totalUB, E <= 128, and final UB fits.
    cut_ok = select_moe_init_routing_tiling(
        tokens=DOUBLE_COUTSORT_FILTER_CHUNK_SIZE, top_k=1, cols=128, experts=128, elem_bytes=2,
        arch_family="A5", aiv_core_num=64, total_ub_bytes=253_952,
    )
    assert cut_ok.emitted_mode == "arch35_counting_sort_cutorigin"
    assert cut_ok.counting_sort_mode == "cutorigin"
    assert cut_ok.sort_core_num == 64
    assert 0 < cut_ok.cutorigin_ub_required_bytes <= cut_ok.avail_ub_bytes

    # 4. Same-n*k counterexample: both thresholds pass, yet persistent + max(phaseA, phaseB) > availUB rejects!
    cut_ub_rejected = select_moe_init_routing_tiling(
        tokens=DOUBLE_COUTSORT_FILTER_CHUNK_SIZE, top_k=1, cols=128, experts=128, elem_bytes=2,
        arch_family="A5", aiv_core_num=64, total_ub_bytes=147_456,
    )
    assert cut_ub_rejected.emitted_mode == "arch35_vbs_multi_core"
    assert cut_ub_rejected.counting_sort_mode == "none"
    assert cut_ub_rejected.counting_sort_rejected_reason == "cutorigin_ub_exceeded"
    assert cut_ub_rejected.cutorigin_ub_required_bytes > cut_ub_rejected.avail_ub_bytes
    assert cut_ub_rejected.sort_core_num == 4

    # 5. Same-n*k counterexample: small payload fails 2*n*cols*elem >= 3*totalUB threshold.
    cut_small_x = select_moe_init_routing_tiling(
        tokens=DOUBLE_COUTSORT_FILTER_CHUNK_SIZE, top_k=1, cols=16, experts=128, elem_bytes=2,
        arch_family="A5", aiv_core_num=64, total_ub_bytes=253_952,
    )
    assert cut_small_x.emitted_mode == "arch35_vbs_multi_core"
    assert cut_small_x.counting_sort_rejected_reason == "below_cutorigin_threshold"

    # 6. Static quant admits cut-origin, whereas dynamic quant is rejected as not applicable.
    cut_static = select_moe_init_routing_tiling(
        tokens=DOUBLE_COUTSORT_FILTER_CHUNK_SIZE, top_k=1, cols=128, experts=64, elem_bytes=2,
        arch_family="A5", aiv_core_num=64, total_ub_bytes=253_952, quant_mode=QUANT_MODE_STATIC,
    )
    cut_dynamic = select_moe_init_routing_tiling(
        tokens=DOUBLE_COUTSORT_FILTER_CHUNK_SIZE, top_k=1, cols=128, experts=64, elem_bytes=2,
        arch_family="A5", aiv_core_num=64, total_ub_bytes=253_952, quant_mode=QUANT_MODE_DYNAMIC,
    )
    assert cut_static.emitted_mode == "arch35_counting_sort_cutorigin"
    assert cut_dynamic.emitted_mode == "arch35_vbs_multi_core"
    assert cut_dynamic.counting_sort_rejected_reason == "not_applicable"


def test_init_routing_downward_cliff_and_multistage_conservation() -> None:
    """Verify both sides of the N=8192 downward cliff, V3 vs V2 separation, and pred >= L*."""
    regbase_case = _build_case(REGBASE_SKU)
    non_regbase_case = _build_case(NON_REGBASE_SKU)

    # Regbase V3: T=5120 runs single-core VBS while T=8192 flips to 64-AIV CountingSort -> strictly faster!
    op_5120 = _make_init_routing_op(5120, 1, 128, 64)
    op_8192 = _make_init_routing_op(8192, 1, 128, 64)
    op_16384 = _make_init_routing_op(16384, 1, 128, 64)
    op_32768 = _make_init_routing_op(32768, 1, 128, 64)
    durs = [
        operator_costs(regbase_case, [op])["operators"][0]["duration_ms"] * 1000.0
        for op in (op_5120, op_8192, op_16384, op_32768)
    ]
    assert durs[1] < durs[0], f"Expected downward cliff at N=8192 vs N=5120, got {durs[:2]}"
    assert durs[1] < durs[2] < durs[3]

    # Same-n*k UB-rejected op (cols=16 < 3*totalUB/2) runs slower VBS multi-core than cut-origin (cols=128).
    op_8192_small_x = _make_init_routing_op(8192, 1, 16, 64)
    dur_small_x = operator_costs(regbase_case, [op_8192_small_x])["operators"][0]["duration_ms"] * 1000.0
    assert dur_small_x > durs[1]

    # Non-regbase V3 vs V2: V3 multi-stage pipeline costs strictly more than simpler 3-stage V2.
    op_v3 = _make_init_routing_op(8192, 1, 16, 64, recipe="moe_init_routing_v3", native_kind="aclnnMoeInitRoutingV3")
    op_v2 = _make_init_routing_op(8192, 1, 16, 64, recipe="moe_init_routing_v2", native_kind="npu_moe_init_routing_v2")
    dur_v3 = operator_costs(non_regbase_case, [op_v3])["operators"][0]["duration_ms"] * 1000.0
    dur_v2 = operator_costs(non_regbase_case, [op_v2])["operators"][0]["duration_ms"] * 1000.0
    assert dur_v3 > 1.8 * dur_v2

    # HBM lower-bound conservation: pred >= hbm_bytes / hbm_peak on both SKUs with zero clamping.
    for case in (regbase_case, non_regbase_case):
        hbm_peak = _hbm_peak_bpms(case)
        for op in (op_5120, op_8192, op_32768):
            row = operator_costs(case, [op])["operators"][0]
            l_star_ms = op.hbm_bytes / hbm_peak
            assert row["duration_ms"] >= l_star_ms

    # Direct builder metadata exposes exact CANN tiling decision.
    dev = regbase_case.machine.device_for(0) if hasattr(regbase_case.machine, "device_for") else next(iter(regbase_case.machine.dies))
    plan_8192 = build_moe_init_routing(op_8192, dev)
    assert plan_8192.metadata["moe_init_tiling"]["emitted_mode"] == "arch35_counting_sort_cutorigin"


def test_gating_perf_tiling_predicate_and_non_regbase_cliff() -> None:
    """Verify exact PerfTiling::IsCapable() predicate and 2.5x+ non-regbase cliff at E=10,12."""
    # Exact predicate checks: (E < 8) or (E <= 1024 and E % 8 == 0 and K <= 8) on non-regbase only.
    assert is_arch22_softmax_v2_perf_tiling(arch_family="A3", native_kind=SOFTMAX_NATIVE_KIND, experts=6, top_k=6)
    assert is_arch22_softmax_v2_perf_tiling(arch_family="A3", native_kind=SOFTMAX_NATIVE_KIND, experts=8, top_k=8)
    assert is_arch22_softmax_v2_perf_tiling(arch_family="A3", native_kind=SOFTMAX_NATIVE_KIND, experts=1024, top_k=8)
    assert not is_arch22_softmax_v2_perf_tiling(arch_family="A3", native_kind=SOFTMAX_NATIVE_KIND, experts=10, top_k=8)
    assert not is_arch22_softmax_v2_perf_tiling(arch_family="A3", native_kind=SOFTMAX_NATIVE_KIND, experts=12, top_k=8)
    assert not is_arch22_softmax_v2_perf_tiling(arch_family="A3", native_kind=SOFTMAX_NATIVE_KIND, experts=16, top_k=10)
    assert not is_arch22_softmax_v2_perf_tiling(arch_family="A3", native_kind=SOFTMAX_NATIVE_KIND, experts=1032, top_k=8)
    assert not is_arch22_softmax_v2_perf_tiling(arch_family="A5", native_kind=SOFTMAX_NATIVE_KIND, experts=8, top_k=8)
    assert not is_arch22_softmax_v2_perf_tiling(arch_family="A3", native_kind=TOPK_NATIVE_KIND, experts=8, top_k=8)

    non_regbase_case = _build_case(NON_REGBASE_SKU)
    regbase_case = _build_case(REGBASE_SKU)

    # Non-regbase: E=6,8 take PerfTiling (~50 us at T=32768), while E=10,12 spill to EKFullLoad (~134 us).
    t_e6 = operator_costs(non_regbase_case, [_make_gating_op(32768, 6, 6)])["operators"][0]["duration_ms"] * 1000.0
    t_e8 = operator_costs(non_regbase_case, [_make_gating_op(32768, 8, 8)])["operators"][0]["duration_ms"] * 1000.0
    t_e10 = operator_costs(non_regbase_case, [_make_gating_op(32768, 10, 8)])["operators"][0]["duration_ms"] * 1000.0
    t_e12 = operator_costs(non_regbase_case, [_make_gating_op(32768, 12, 8)])["operators"][0]["duration_ms"] * 1000.0
    assert 40.0 < t_e6 < 60.0
    assert 40.0 < t_e8 < 60.0
    assert t_e10 / t_e8 > 2.4
    assert t_e12 / t_e8 > 2.4

    # Regbase: uniform across E=6,8,10,12 (~23 us, < 10% spread).
    reg_times = [
        operator_costs(regbase_case, [_make_gating_op(32768, e, min(e, 8))])["operators"][0]["duration_ms"] * 1000.0
        for e in (6, 8, 10, 12)
    ]
    assert max(reg_times) / min(reg_times) < 1.10

    # Verify plan metadata binds exact tiling_mode per geometry.
    dev_nr = non_regbase_case.machine.device_for(0) if hasattr(non_regbase_case.machine, "device_for") else next(iter(non_regbase_case.machine.dies))
    assert build_moe_gating_topk(_make_gating_op(4096, 8, 8), dev_nr).metadata["tiling_mode"] == "arch22_perf_tiling"
    assert build_moe_gating_topk(_make_gating_op(4096, 10, 8), dev_nr).metadata["tiling_mode"] == "arch22_ek_fullload"


@pytest.mark.parametrize("sku", SKUS)
def test_gating_and_init_routing_preserve_hbm_lower_bound_across_skus(sku: str) -> None:
    """Sweep hardware generations: pred >= L* (physical HBM ceiling) holds with zero clamping."""
    case = _build_case(sku)
    hbm_peak = _hbm_peak_bpms(case)
    gating_op = _make_gating_op(4096, 64, 8)
    init_op = _make_init_routing_op(4096, 8, 512, 64)
    for op in (gating_op, init_op):
        row = operator_costs(case, [op])["operators"][0]
        assert row["duration_ms"] >= op.hbm_bytes / hbm_peak


def test_gqa_indexer_topk_consumes_sort32_mrgsort4_lowering() -> None:
    """Verify gqa_indexer TopKV2 ops consume plan_sort32_mrgsort4 including tails, copyback, and sub-32B."""
    for width in (4, 32, 100, 160, 2048):
        ref = plan_sort32_mrgsort4(width, elem_bytes=FP32_SCORE_BYTES)
        vec_ops, meta = sort32_mrgsort4_topk_work(row_count=16, row_width=width, elem_bytes=FP32_SCORE_BYTES)
        md = dict(meta)
        assert md["sort_algorithm"] == "sort32_mrgsort4"
        assert md["sort_padded_width"] == ref.padded_n
        assert md["sort32_blocks"] == ref.sort32_blocks
        assert md["sort_merge_passes"] == ref.merge_passes
        assert md["sort_needs_copyback"] is ref.needs_copyback
        assert md["sort_tail_passes"] == ref.tail_passes
        assert md["sort_sub_32b_aligned"] is ref.sub_32b_aligned
        assert vec_ops > 0.0

    # Specifically verify tail groups (w=160 -> 5 blocks -> 2 merge passes + copyback + 2 tail passes)
    # and sub-32B alignment (w=4 fp32 = 16B < 32B).
    _, meta_160 = sort32_mrgsort4_topk_work(row_count=8, row_width=160)
    md_160 = dict(meta_160)
    assert md_160["sort_needs_copyback"] is True
    assert md_160["sort_tail_passes"] == 2
    _, meta_4 = sort32_mrgsort4_topk_work(row_count=8, row_width=4)
    assert dict(meta_4)["sort_sub_32b_aligned"] is True

    # Verify _build_msa_phase_pair and _build_index_score_and_topk_ops attach exact Sort32/MrgSort4 metadata.
    plan = SimpleNamespace(
        index=0, candidate_block_size=16, candidate_filter=False,
        index_kpool=1, index_compressor_kind="none", index_topk=64,
    )
    quant = SimpleNamespace(index_dtype="bf16")
    view = SimpleNamespace(
        request_id="r0", q_len=4, kv_len=2560, context=2556,
        physical_q_len=4, padding=False, phase="prefill", query_ranges=((0, 4),),
    )
    _, msa_topk = _build_msa_phase_pair(
        op_suffix="", prefix="l0", plan=plan, phase_views=(view,), stage=0, quant=quant,
        phase_mode="prefill", phys_q=4, idx_heads=4, idx_dim=64, row_bytes=128.0,
        phase_rows_by_view=[160], phase_shared_by_view=[0], phase_scored_rows=640,
        idx_wq_id="wq", idx_ready="wk", idx_ratio=16, sel_topk=64,
        user_pinned_idx=False, runtime=None,
    )
    msa_md = dict(msa_topk.metadata)
    assert msa_md["sort_algorithm"] == "sort32_mrgsort4"
    assert msa_md["sort_row_width"] == 160
    assert msa_md["sort_needs_copyback"] is True

    ops, _, _, fused_flag = _build_index_score_and_topk_ops(
        prefix="l0", plan=plan, views=(view,), stage=0, requests=("r0",), quant=quant,
        mode="prefill", valid=4, padded_tokens=4, idx_heads=4, idx_dim=64, row_bytes=128.0,
        rows_by_view=[160], shared_idx_by_view=[0], scored_rows=4 * 160,
        idx_wq_id="wq", idx_ready="wk", idx_ratio=16, sel_topk=64,
        user_pinned_idx=False, runtime=None,
    )
    assert fused_flag is False
    gqa_topk_md = dict(ops[1].metadata)
    assert gqa_topk_md["sort_algorithm"] == "sort32_mrgsort4"
    assert gqa_topk_md["sort_row_width"] == 160


def test_gated_activation_fused_vs_eager_three_pass_hbm_and_op_conservation() -> None:
    """Keep fused aclnnSwiGlu/aclnnClippedSwiglu distinct from 3-pass unfused clipped_swiglu_eager_chain."""
    oai_plan = _ActivationPlan()
    silu_plan = _ActivationPlan(ffn_activation="silu", swiglu_limit=0.0, swiglu_alpha=1.0, swiglu_beta=0.0)
    rows, width = 32768, 3072

    fused_silu = gated_activation(
        plan=silu_plan, op_id="l0.act", deps=("l0.up",), rows=rows, width=width,
        dtype="bf16", stage=0, requests=("r0",), phase="prefill", recipe="swiglu",
    )
    fused_oai = gated_activation(
        plan=oai_plan, op_id="l0.act", deps=("l0.up",), rows=rows, width=width,
        dtype="bf16", stage=0, requests=("r0",), phase="prefill", recipe="swiglu",
    )
    eager_chain = clipped_swiglu_eager_chain(
        plan=oai_plan, op_id="l0.act", deps=("l0.up",), rows=rows, width=width,
        dtype="bf16", stage=0, requests=("r0",), phase="prefill", recipe="swiglu",
    )

    assert dict(fused_silu.metadata)["activation_fusion_mode"] == "fused_aclnn_swiglu"
    assert dict(fused_oai.metadata)["activation_fusion_mode"] == "fused_aclnn_clipped_swiglu"
    assert len(eager_chain) == 4
    assert eager_chain[-1].op_id == "l0.act"
    assert all(
        dict(op.metadata)["activation_fusion_mode"] == "unfused_clipped_swiglu_eager_chain"
        for op in eager_chain
    )

    # Exact 3x HBM pass ratio (9*T*w*dt vs 3*T*w*dt) and 100% vector-op conservation.
    fused_hbm = fused_oai.hbm_bytes
    eager_hbm = sum(op.hbm_bytes for op in eager_chain)
    assert fused_hbm == fused_silu.hbm_bytes == float(3 * rows * width * 2)
    assert eager_hbm == float(9 * rows * width * 2)
    assert eager_hbm / fused_hbm == pytest.approx(3.0)
    assert sum(op.vector_ops for op in eager_chain) == pytest.approx(fused_oai.vector_ops)

    # Engine runtime check: unfused chain costs > 1.9x fused and both satisfy pred >= L*.
    case = _build_case(NON_REGBASE_SKU)
    hbm_peak = _hbm_peak_bpms(case)
    fused_ms = operator_costs(case, [fused_oai])["operators"][0]["duration_ms"]
    eager_rows = operator_costs(case, list(eager_chain))["operators"]
    eager_ms = sum(r["duration_ms"] for r in eager_rows)
    assert fused_ms >= fused_hbm / hbm_peak
    assert eager_ms >= eager_hbm / hbm_peak
    assert eager_ms / fused_ms > 1.9


def test_init_routing_dim_precedence_small_setup_and_multicore_merge() -> None:
    """Lock _infer_routing_dims precedence, small-N setup regime, and multi-core merge conservation."""
    # 1. Precedence: cols -> width -> shape[2] -> hidden_size.
    op_cols = SimpleNamespace(
        local_shape=(64, 1, 32), semantic_shape=(64, 1, 32), dtype="bf16",
        recipe="moe_init_routing_v3", mte2_bytes=0.0,
        metadata=(("cols", 6), ("width", 16), ("hidden_size", 7168), ("num_experts", 8)),
    )
    op_width = SimpleNamespace(
        local_shape=(64, 1, 32), semantic_shape=(64, 1, 32), dtype="bf16",
        recipe="moe_init_routing_v3", mte2_bytes=0.0,
        metadata=(("width", 16), ("hidden_size", 7168), ("num_experts", 8)),
    )
    op_shape2 = SimpleNamespace(
        local_shape=(64, 1, 32), semantic_shape=(64, 1, 32), dtype="bf16",
        recipe="moe_init_routing_v3", mte2_bytes=0.0,
        metadata=(("hidden_size", 7168), ("num_experts", 8)),
    )
    op_hidden = SimpleNamespace(
        local_shape=(64, 1), semantic_shape=(64, 1), dtype="bf16",
        recipe="moe_init_routing_v3", mte2_bytes=0.0,
        metadata=(("hidden_size", 7168), ("num_experts", 8)),
    )
    assert _infer_routing_dims(op_cols)[2] == 6
    assert _infer_routing_dims(op_width)[2] == 16
    assert _infer_routing_dims(op_shape2)[2] == 32
    assert _infer_routing_dims(op_hidden)[2] == 7168

    # 2. Small-N (<= 256) single-block setup regime vs full setup on regbase V3 & V2.
    regbase_case = _build_case(REGBASE_SKU)
    non_regbase_case = _build_case(NON_REGBASE_SKU)
    for recipe, native_kind in (
        ("moe_init_routing_v3", "aclnnMoeInitRoutingV3"),
        ("moe_init_routing_v2", "npu_moe_init_routing_v2"),
    ):
        op_small = _make_init_routing_op(16, 1, 16, 8, recipe=recipe, native_kind=native_kind)
        op_mid = _make_init_routing_op(1024, 1, 16, 64, recipe=recipe, native_kind=native_kind)
        t_small_us = operator_costs(regbase_case, [op_small])["operators"][0]["duration_ms"] * 1000.0
        t_mid_us = operator_costs(regbase_case, [op_mid])["operators"][0]["duration_ms"] * 1000.0
        assert 2.0 < t_small_us < 5.0
        assert t_mid_us > 2.5 * t_small_us

    # 3. Multi-core 4-way merge tree stays bounded (E > 128) and preserves pred >= L* across regimes.
    dev_reg = regbase_case.machine.device_for(0) if hasattr(regbase_case.machine, "device_for") else next(iter(regbase_case.machine.dies))
    op_mc_narrow = _make_init_routing_op(32768, 1, 16, 256)
    op_mc_wide = _make_init_routing_op(4096, 8, 7168, 256)
    plan_mc = build_moe_init_routing(op_mc_narrow, dev_reg)
    assert plan_mc.metadata["moe_init_tiling"]["emitted_mode"] == "arch35_vbs_multi_core"
    assert plan_mc.metadata["moe_init_tiling"]["sort_core_num"] == 16
    t_mc_narrow_us = operator_costs(regbase_case, [op_mc_narrow])["operators"][0]["duration_ms"] * 1000.0
    assert 50.0 < t_mc_narrow_us < 95.0

    for case in (regbase_case, non_regbase_case):
        hbm_peak = _hbm_peak_bpms(case)
        for op in (
            _make_init_routing_op(16, 1, 16, 8),
            _make_init_routing_op(16, 1, 16, 8, recipe="moe_init_routing_v2", native_kind="npu_moe_init_routing_v2"),
            op_mc_narrow,
            op_mc_wide,
        ):
            dur_ms = operator_costs(case, [op])["operators"][0]["duration_ms"]
            assert dur_ms >= op.hbm_bytes / hbm_peak


def test_grouped_gemm_fractal_nz_cold_padding_not_credited_as_l2_hit() -> None:
    """FRACTAL_NZ column padding stays compulsory on single-tile cold read and reuses across M-tiles."""
    from _support.linear_cases import sku_planning_context
    from mindie_agent.sim.prediction.operators.grouped_moe import common as g
    from mindie_agent.sim.schema.operators import OpSpec

    _, ctx = sku_planning_context("Ascend950DT_9582")

    def _gmm_op(shape: tuple[int, int, int], group_rows: tuple[int, ...], *, dtype: str = "bf16",
                transpose_weight: bool = False) -> OpSpec:
        return OpSpec(
            "probe", "grouped_moe", "decode", 0, 0, (), shape, shape, shape, shape, dtype=dtype,
            metadata=(
                ("mode", "grouped_gemm"),
                ("layout_b", "FRACTAL_NZ"),
                ("group_rows", group_rows),
                ("transpose_weight", transpose_weight),
            ),
        )

    # Single tile at N=17 (BF16): physical NZ width is 32 cols -> 2048B weight + 64B input = 2112B cold HBM.
    op_single = _gmm_op((1, 17, 32), (1,))
    c_single = g.validate_contract(op_single, ctx)
    s_single = g.matrix_schedule(c_single, ctx, c_single.group_rows, c_single.n, c_single.k)
    w_single = g.matrix_stages("gmm", (), c_single, s_single, c_single.k, "bf16", effective_l2_bytes=1 << 20)[0].work.resources
    assert sum(s_single.owner_tiles) == 1
    assert w_single["mte2_aic"] == 2112
    assert w_single["hbm"] == 2112

    # INT8 at N=33 for both non-transposed (k0=32 -> 64 cols) and transposed (FRACTAL_N=16 -> 48 cols).
    for transpose_weight, expected_cols in ((False, 64), (True, 48)):
        op_i8 = _gmm_op((1, 33, 32), (1,), dtype="int8", transpose_weight=transpose_weight)
        c_i8 = g.validate_contract(op_i8, ctx)
        s_i8 = g.matrix_schedule(c_i8, ctx, c_i8.group_rows, c_i8.n, c_i8.k)
        w_i8 = g.matrix_stages("gmm", (), c_i8, s_i8, c_i8.k, "bf16", effective_l2_bytes=1 << 20)[0].work.resources
        assert sum(s_i8.owner_tiles) == 1
        assert w_i8["mte2_aic"] == 32 + expected_cols * 32
        assert w_i8["hbm"] == w_i8["mte2_aic"]

    # Two M-tiles (rows=256, base_m=128) at N=17 genuinely reuse the 2048B physical NZ weight block once.
    op_two = _gmm_op((256, 17, 32), (256,))
    c_two = g.validate_contract(op_two, ctx)
    s_two = g.matrix_schedule(c_two, ctx, c_two.group_rows, c_two.n, c_two.k)
    read_stages = [
        st for st in g.matrix_stages("gmm", (), c_two, s_two, c_two.k, "bf16", effective_l2_bytes=1 << 20)
        if st.name.endswith(":read")
    ]
    total_hbm = sum(st.work.resources["hbm"] for st in read_stages)
    total_mte2 = sum(st.work.resources["mte2_aic"] for st in read_stages)
    # 256*32*2 = 16384B activations + 2048B compulsory physical NZ weights (second tile's 2048B hits L2).
    assert sum(s_two.owner_tiles) == 2
    assert total_mte2 == pytest.approx(16384.0 + 4096.0)
    assert total_hbm == pytest.approx(16384.0 + 2048.0)


@pytest.mark.parametrize("sku", (NON_REGBASE_SKU, REGBASE_SKU))
def test_hybrid_noaux_tc_router_fuses_all_moe_layers_to_gating_topk(sku: str) -> None:
    """All 92 MoE layers of KDA/MLA noaux_tc hybrid fuse cleanly into aclnnMoeGatingTopK."""
    from mindie_agent.sim import api
    from mindie_agent.sim.compose.runtime import resolve_step_contracts
    from mindie_agent.sim.prediction.spine import default_spine
    from mindie_agent.sim.schema.step import LoweringRequest, StepRequest

    case = api.compose_case("kimi-k3.1", sku, options=dict(
        tp=8, dp=1, pp=1, ep=8, num_devices=8,
        prompt_tokens=4096, output_tokens=16, concurrency=16,
    ))
    moe_plans = [p for p in case.model.layer_plans if p.ffn == "moe"]
    assert len(moe_plans) == 92
    assert case.model.layer_plans[0].router_dtype == ""
    if sku == REGBASE_SKU:
        assert all(p.router_dtype == "" and p.router_output_dtype == "fp32" for p in moe_plans)
    else:
        assert all(p.router_dtype == "fp32" for p in moe_plans)

    req = StepRequest("decode", 1, 4096, 16, scope="body")
    sc, qp, lp = resolve_step_contracts(case, req)
    prep = default_spine().lower(
        case, LoweringRequest(step=req),
        scenario_contract=sc, runtime_quant_plan=qp, stack_lowering_plan=lp,
    )
    ops = prep.graph.executable[0].ops
    fused_layers = {
        op.layer for op in ops
        if op.recipe == "moe_gating_topk"
        and dict(op.metadata).get("native_kind") == TOPK_NATIVE_KIND
        and dict(op.metadata).get("input_format") == "fp32"
    }
    unfused = [
        op.op_id for op in ops
        if op.recipe in {
            "router_sigmoid_scores", "router_group_score_top2",
            "router_group_topk", "router_expert_topk",
        }
    ]
    assert len(fused_layers) == 92
    assert unfused == []


def test_unquantized_bf16_situ_eager_chain_emits_canonical_aclnn_slice_not_clamp() -> None:
    """Unquantized BF16 SiTU emits SituAndMul.forward_native eager ops with canonical aclnnInplaceCopy slices."""
    from mindie_agent.sim import api
    from mindie_agent.sim.compose.runtime import resolve_step_contracts
    from mindie_agent.sim.prediction.spine import default_spine
    from mindie_agent.sim.schema.step import LoweringRequest, StepRequest

    case = api.compose_case("kimi-k3.1", REGBASE_SKU, options=dict(
        layers=2, tp=8, dp=1, pp=1, ep=8, num_devices=8,
        prompt_tokens=4096, output_tokens=16, concurrency=16,
    ))
    req = StepRequest("decode", 1, 4096, 16, scope="body")
    sc, qp, lp = resolve_step_contracts(case, req)
    prep = default_spine().lower(
        case, LoweringRequest(step=req),
        scenario_contract=sc, runtime_quant_plan=qp, stack_lowering_plan=lp,
    )
    ops = prep.graph.executable[0].ops
    expected_chain = [
        ("situ_cast_fp32", "cast", "Cast", "aclnnCast"),
        ("situ_gate_slice", "tensor_copy", "Slice", "aclnnInplaceCopy"),
        ("situ_gate_div", "elementwise", "RealDiv", "aclnnDivs"),
        ("situ_gate_tanh", "elementwise", "Tanh", "aclnnTanh"),
        ("situ_gate_scale", "elementwise", "Mul", "aclnnMuls"),
        ("situ_sig_slice", "tensor_copy", "Slice", "aclnnInplaceCopy"),
        ("situ_gate_sigmoid", "elementwise", "Sigmoid", "aclnnSigmoid"),
        ("situ_gate_mul", "elementwise", "Mul", "aclnnMul"),
        ("situ_up_slice", "tensor_copy", "Slice", "aclnnInplaceCopy"),
        ("situ_up_div", "elementwise", "RealDiv", "aclnnDivs"),
        ("situ_up_tanh", "elementwise", "Tanh", "aclnnTanh"),
        ("situ_up_scale", "elementwise", "Mul", "aclnnMuls"),
        ("situ_prod_mul", "elementwise", "Mul", "aclnnMul"),
        ("situ_cast_out", "cast", "Cast", "aclnnCast"),
    ]
    for layer_idx, prefix in ((0, "s0.l0.situ"), (1, "s0.l1.shared.situ")):
        chain = [
            op for op in ops
            if op.layer == layer_idx and (op.op_id == prefix or op.op_id.startswith(prefix + "."))
        ]
        got = [
            (op.recipe, op.family, dict(op.metadata).get("native_kind"), dict(op.metadata).get("aclnn_symbol"))
            for op in chain
        ]
        assert got == expected_chain
        for op in chain:
            md = dict(op.metadata)
            assert md.get("activation_fusion_mode") == "unfused_situ_eager_chain"
            assert md.get("situ_bf16_unfused") is True
            assert md.get("activation_abi_shipping") is False
            assert md.get("aclnn_symbol") not in {"aclnnClamp", "aclnnDequantSituQuant"}
            if op.recipe in {"situ_gate_slice", "situ_sig_slice", "situ_up_slice"}:
                assert md.get("tensor_copy_kind") == "strided_slice"
                assert md.get("slice_axis") == -1


