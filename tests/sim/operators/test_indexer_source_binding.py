# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier 0 source-binding and ABI locks for LightningIndexer V1/V2 consolidation (Wave 5.2 Baton D2)."""
from __future__ import annotations

from dataclasses import replace

import pytest

pytestmark = pytest.mark.tier0

from mindie_agent.sim.api import StepRequest, compose_case
from mindie_agent.sim.catalog.paired_sfa import (
    expand_index_block_ids,
    minimum_block_size,
    paired_sfa_group_descriptors,
)
from mindie_agent.sim.compose.operator_defaults import (
    LIGHTNING_INDEXER_IMPLEMENTATION,
    lightning_indexer_default,
)
from mindie_agent.sim.compose.runtime import resolve_step_contracts
from mindie_agent.sim.optimization.ladder import solve_five_level_ladder
from mindie_agent.sim.prediction.body_defaults import effective_body_declaration
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.prediction.evaluation import EvaluationContext
from mindie_agent.sim.prediction.mechanism import Geometry
from mindie_agent.sim.prediction.operator_analysis import operator_costs
from mindie_agent.sim.prediction.operators.mla.mla import mla as lower_mla_layer
from mindie_agent.sim.prediction.operators.sparse_indexer import (
    bf16_lightning,
    build as build_sparse_indexer,
    make_indexer_op,
)
from mindie_agent.sim.prediction.operators.sparse_indexer.common import (
    BF16_BYTES,
    FAMILY as SPARSE_INDEXER_FAMILY,
    FP32_BYTES,
    LIGHTNING_ABI,
    LIGHTNING_V1_TILER,
    SCORE_SLOTS,
    SparseIndexerContract,
    select_bf16_lightning_indexer_policy,
)
from mindie_agent.sim.prediction.program import PipelineProgram, RecipeContext
from mindie_agent.sim.primitives.loader import load_primitives
from mindie_agent.sim.public.errors import UnmodeledCapabilityError
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.stack import (
    DEFAULT_INDEX_KERNEL_BLOCK_SIZE,
    expand_manager_block_table,
    validate_index_cache_page_geometry,
)
from mindie_agent.sim.schema.workload import RequestView


def _geometry_for(sku: str, *, l2_override: int | None = None) -> Geometry:
    case = compose_case("kimi-k3.1", sku, options={"tp": 8})
    geom = Geometry.from_devices(
        case.machine.dies,
        links=case.machine.links,
        transfer_channels=case.machine.transfer_channels,
    )
    if l2_override is None:
        return geom
    buffers = dict(geom.buffers)
    buffers["l2"] = l2_override
    phys = geom.physical_mechanisms
    if phys is not None and getattr(phys, "memory_hierarchy", None) is not None:
        phys = replace(
            phys,
            memory_hierarchy=replace(
                phys.memory_hierarchy,
                l2_capacity_bytes=l2_override,
                l2_effective_fraction=1.0,
            ),
        )
    return replace(geom, buffers=buffers, physical_mechanisms=phys)


def _eval_v1_us(sku: str, pt_or_sku: object, contract: SparseIndexerContract) -> float:
    case = compose_case("kimi-k3.1", sku, options={"tp": 8})
    pt = load_primitives(pt_or_sku) if isinstance(pt_or_sku, str) else pt_or_sku
    ec = EvaluationContext.create(case, primitive_table=pt)
    phase = "decode" if contract.query_tokens == 1 else "prefill"
    op = make_indexer_op(contract, op_id="l0.index_lightning", phase=phase)
    res = operator_costs(case, (op,), evaluation=ec)
    return float(res["operator_sum_ms"]) * 1000.0


def _emit_first_indexer_op(case, *, phase: str, q_len: int, context: int):
    eff, _ = effective_body_declaration(case, phase)
    plan = next(p for p in eff.model.layer_plans if p.indexer)
    view = RequestView(request_id="req0", phase=phase, q_len=q_len, context=context, samples=1)
    res = lower_mla_layer(
        prefix="l0", plan=plan, views=(view,), stage=0, deps=(),
        model=eff.model, parallel=eff.runtime.parallel, quant=eff.model.quant,
        mode=phase, padded_tokens=q_len, cache_ids={}, topk_ids={},
        index_cache_ids={}, candidate_ids={}, stage_of=lambda _: 0,
        runtime=eff.runtime, machine=eff.machine,
    )
    return eff, next(
        op for op in res.ops
        if op.op_id.endswith(".index_lightning") or op.op_id.endswith(".index_scores")
    )


@pytest.mark.parametrize("sku", ["910_9362", "a5"])
def test_stack_compose_emit_v1_uncompressed_bf16_consistency(sku: str) -> None:
    case = compose_case("kimi-k3.1", sku, options={"tp": 8})
    # Stack must not install V2 lowering for comp==1 BF16 models.
    assert "lightning_indexer" not in (case.runtime.kernels.get("lowerings") or {})

    kernels = dict(case.runtime.kernels)
    default_rec = lightning_indexer_default(case, kernels)
    assert default_rec is not None
    assert default_rec["selection"] == "default_installed"
    assert default_rec["binding"] == SPARSE_INDEXER_FAMILY
    assert default_rec["native_kind"] == LIGHTNING_ABI
    assert "lightning_indexer" not in (kernels.get("lowerings") or {})

    _, op = _emit_first_indexer_op(case, phase="prefill", q_len=2048, context=0)
    meta = dict(op.metadata)
    assert op.recipe == SPARSE_INDEXER_FAMILY
    assert meta["native_kind"] == LIGHTNING_ABI
    assert meta["query_dtype"] == "bf16"
    assert meta["weight_dtype"] == "bf16"
    assert meta["selection_output_dtype"] == "int32"
    assert meta["sparse_mode"] == 3
    assert meta["invalid_sentinel"] == -1
    assert meta["outputs"] == ("sparse_indices",)
    assert meta["page_size"] > 0
    contract_dict = meta["indexer_contract"]
    assert contract_dict["native_split_core"] is True
    assert contract_dict["request_spans"] == ((2048, 2048),)


def test_v2_comp4_v2_at_1_raw_eager_quant_and_pooled_preserved() -> None:
    # comp==4 BF16 (deepseek-v4-flash-0731) keeps V2 across stack -> compose -> emit.
    v4_case = compose_case(
        "deepseek-v4-flash-0731", "a5",
        options={"tp": 8, "quant": "bf16", "indexer_kv_dtype": "bf16"},
    )
    assert v4_case.runtime.kernels["lowerings"]["lightning_indexer"] == LIGHTNING_INDEXER_IMPLEMENTATION
    _, v4_op = _emit_first_indexer_op(v4_case, phase="prefill", q_len=128, context=0)
    assert v4_op.recipe == bf16_lightning.RECIPE
    assert dict(v4_op.metadata)["lightning_indexer_work"]["compression"] == 4

    # Explicit V2@1 preserved on comp==1 models and standalone bf16_lightning.make_op(..., compression=1).
    k3_case = compose_case("kimi-k3.1", "a5", options={"tp": 8})
    explicit_low = {**dict(k3_case.runtime.kernels.get("lowerings") or {}), "lightning_indexer": LIGHTNING_INDEXER_IMPLEMENTATION}
    v2_at_1_case = replace(
        k3_case,
        runtime=replace(k3_case.runtime, kernels={**dict(k3_case.runtime.kernels), "lowerings": explicit_low}),
    )
    _, v2_at_1_op = _emit_first_indexer_op(v2_at_1_case, phase="decode", q_len=1, context=4096)
    assert v2_at_1_op.recipe == bf16_lightning.RECIPE
    assert dict(v2_at_1_op.metadata)["lightning_indexer_work"]["compression"] == 1
    standalone_v2_at_1 = bf16_lightning.make_op(
        query_rows=1, context=4096, heads=32, head_dim=128, topk=2048, compression=1, phase="decode",
    )
    assert bf16_lightning.recipes()[bf16_lightning.RECIPE].build(standalone_v2_at_1, _geometry_for("a5")).work.matrix

    # Raw eager stays analytical (neither V1 nor V2 installed).
    eager_meta = {**dict(k3_case.runtime.metadata), "execution_policy": {"raw_eager": True}, "raw_eager": True}
    eager_case = replace(k3_case, runtime=replace(k3_case.runtime, kernels={}, metadata=eager_meta))
    eager_rec = lightning_indexer_default(eager_case, dict(eager_case.runtime.kernels))
    assert eager_rec is not None and eager_rec["reason"] == "raw_eager_requested"
    _, eager_op = _emit_first_indexer_op(eager_case, phase="decode", q_len=1, context=4096)
    assert eager_op.recipe != SPARSE_INDEXER_FAMILY and eager_op.recipe != bf16_lightning.RECIPE

    # Quantized and pooled paths stay untouched by BF16 policy.
    q_case = compose_case("deepseek-v4-flash-0731", "a5", options={"tp": 8, "quant": "bf16"})
    assert "lightning_indexer" not in (q_case.runtime.kernels.get("lowerings") or {})
    pooled_layer = replace(next(p for p in k3_case.model.layer_plans if p.indexer), index_kpool=4)
    pooled_sel = select_bf16_lightning_indexer_policy(
        arch="a5", layers=(pooled_layer,), query_dtype="bf16", cache_dtype="bf16",
    )
    assert pooled_sel.mode == "none"


def test_v1_950dt_dtype_checks_and_arch22_fp32_weight_branch() -> None:
    geom_a5 = _geometry_for("a5")
    geom_a3 = _geometry_for("910_9362")
    base = SparseIndexerContract(
        query_tokens=4, scanned_rows=512, index_heads=32, index_dim=128,
        topk_items=2048, cache_dtype="bf16", query_dtype="bf16",
        head_weight_dtype="bf16", abi=LIGHTNING_ABI, native_split_core=True,
        request_spans=((4, 512),), output_dtype="int32",
    )
    plan_a5 = build_sparse_indexer(make_indexer_op(base, op_id="v1_a5_bf16"), geom_a5)
    assert plan_a5.metadata["head_weight_dtype"] == "bf16"
    assert plan_a5.metadata["output_dtype"] == "int32"

    # 950DT rejects FP32 weights with BF16 Q/K, Q!=K mismatch, and non-INT32 outputs.
    with pytest.raises(UnmodeledCapabilityError, match="v1_arch35_weight_dtype"):
        build_sparse_indexer(
            make_indexer_op(replace(base, head_weight_dtype="fp32"), op_id="v1_a5_fp32w"),
            geom_a5,
        )
    with pytest.raises(UnmodeledCapabilityError, match="v1_qk_dtype"):
        build_sparse_indexer(
            make_indexer_op(replace(base, query_dtype="fp16"), op_id="v1_a5_qk_mismatch"),
            geom_a5,
        )
    with pytest.raises(UnmodeledCapabilityError, match="v1_output_dtype"):
        make_indexer_op(replace(base, output_dtype="fp32"), op_id="v1_bad_out")

    # Arch22 accepts BOTH BF16 and FP32 weights; FP32 doubles head-weight bytes (32*4 == 2*(32*2)).
    plan_a3_bf16 = build_sparse_indexer(make_indexer_op(base, op_id="v1_a3_bf16w"), geom_a3)
    plan_a3_fp32 = build_sparse_indexer(
        make_indexer_op(replace(base, head_weight_dtype="fp32"), op_id="v1_a3_fp32w"),
        geom_a3,
    )
    assert plan_a3_fp32.metadata["head_weight_dtype"] == "fp32"
    aiv_read_bf16 = plan_a3_bf16.work.resources["mte2_aiv"]
    aiv_read_fp32 = plan_a3_fp32.work.resources["mte2_aiv"]
    expected_delta = base.query_tokens * base.index_heads * (FP32_BYTES - BF16_BYTES)
    assert aiv_read_fp32 - aiv_read_bf16 == expected_delta
    assert base.index_heads * FP32_BYTES == 2 * (base.index_heads * BF16_BYTES)


def test_v1_source_ref_binding_arch22_and_arch35() -> None:
    for sku, arch_tag in (("910_9362", "arch22"), ("a5", "arch35")):
        geom = _geometry_for(sku)
        for split_core in (True, False):
            contract = SparseIndexerContract(
                query_tokens=4, scanned_rows=512, index_heads=32, index_dim=128,
                topk_items=2048, cache_dtype="bf16", query_dtype="bf16",
                head_weight_dtype="bf16", abi=LIGHTNING_ABI, native_split_core=split_core,
                request_spans=((4, 512),),
            )
            plan = build_sparse_indexer(make_indexer_op(contract, op_id=f"src_{arch_tag}_{split_core}"), geom)
            rel_paths = {s.relative_path for s in plan.pipeline_spec.sources}
            assert LIGHTNING_V1_TILER.relative_path in rel_paths
            assert all("lightning_indexer_v2" not in path for path in rel_paths)


def test_v1_simultaneous_score_plus_weights_l2_score_slots_and_rebound_pt() -> None:
    contract = SparseIndexerContract(
        query_tokens=4, scanned_rows=1024, index_heads=32, index_dim=128,
        topk_items=2048, cache_dtype="bf16", query_dtype="bf16",
        head_weight_dtype="bf16", abi=LIGHTNING_ABI, native_split_core=True,
        request_spans=((4, 1024),),
    )
    score_ws = 4 * 1024 * FP32_BYTES
    weight_ws = 4 * 32 * BF16_BYTES
    exact_cap = score_ws + weight_ws

    op = make_indexer_op(contract, op_id="l2_boundary_a5")
    plan_fit = build_sparse_indexer(op, _geometry_for("a5", l2_override=exact_cap))
    plan_spill = build_sparse_indexer(op, _geometry_for("a5", l2_override=exact_cap - 1))
    assert plan_fit.metadata["score_l2_resident"] is True
    assert plan_fit.metadata["weights_l2_resident"] is True
    assert plan_spill.metadata["score_l2_resident"] is False
    assert plan_spill.metadata["weights_l2_resident"] is False
    assert plan_spill.work.resources["hbm"] > plan_fit.work.resources["hbm"]

    # SCORE_SLOTS == 2 governs Arch22 L2 score slot + weight simultaneous residency (2 active S2 owners for s2=1024).
    assert plan_fit.metadata["score_slots"] == SCORE_SLOTS == 2
    a3_active_owners = 2
    a3_slot_ws = a3_active_owners * SCORE_SLOTS * 512 * 4 * 32 * FP32_BYTES
    a3_weight_ws = a3_active_owners * 4 * 32 * BF16_BYTES
    a3_exact = a3_slot_ws + a3_weight_ws
    a3_fit = build_sparse_indexer(op, _geometry_for("910_9362", l2_override=a3_exact))
    a3_spill = build_sparse_indexer(op, _geometry_for("910_9362", l2_override=a3_exact - 1))
    assert a3_fit.metadata["score_l2_resident"] is True and a3_spill.metadata["score_l2_resident"] is False
    assert a3_fit.metadata["score_slots"] == SCORE_SLOTS == 2
    geom_a5 = _geometry_for("a5")
    rc = RecipeContext(
        op=op, work={}, resource_names={r: r for r in geom_a5.rates},
        rates=dict(geom_a5.rates), core_count=geom_a5.datapath.aic_count,
        resource_units=dict(geom_a5.resource_units),
        datapath=geom_a5.datapath, compute_arch=geom_a5.compute_arch,
    )
    prog = plan_fit.program(rc)
    assert isinstance(prog.programs[0], PipelineProgram)

    # Rebinding PrimitiveTable changes executed latency on the same contract.
    base_pt = load_primitives("Ascend950DT_9582")
    p12 = base_pt.primitives["P12_intracore_flag"]
    scaled_metrics = {
        k: replace(
            v, certified_upper_capacity=v.certified_upper_capacity * 1000.0,
            p05=v.p05 * 1000.0 if v.p05 is not None else None,
            p50=v.p50 * 1000.0 if v.p50 is not None else None,
            p95=v.p95 * 1000.0 if v.p95 is not None else None,
            p99=v.p99 * 1000.0 if v.p99 is not None else None,
            trimmed_mean=v.trimmed_mean * 1000.0 if v.trimmed_mean is not None else None,
        ) for k, v in p12.metrics.items()
    }
    rebound_pt = replace(
        base_pt, primitives={**base_pt.primitives, "P12_intracore_flag": replace(p12, metrics=scaled_metrics)}
    )
    dur_base = _eval_v1_us("a5", base_pt, contract)
    dur_rebound = _eval_v1_us("a5", rebound_pt, contract)
    assert dur_base > 0.0 and dur_rebound > dur_base

    with pytest.raises(ModelingError, match="sparse_indexer_invalid_page_size"):
        make_indexer_op(replace(contract, page_size=17), op_id="bad_page")


def test_decode_parity_controls_and_prefill_split_core() -> None:
    dec_contract = SparseIndexerContract(
        query_tokens=1, scanned_rows=8192, index_heads=32, index_dim=128,
        topk_items=2048, cache_dtype="bf16", query_dtype="bf16",
        head_weight_dtype="bf16", abi=LIGHTNING_ABI, native_split_core=True,
        request_spans=((1, 8192),),
    )
    a3_dec_us = _eval_v1_us("910_9362", "Ascend910_9362", dec_contract)
    a5_dec_us = _eval_v1_us("a5", "Ascend950DT_9582", dec_contract)
    assert abs(a3_dec_us - 24.15) < 0.25, f"A3 decode parity drift: {a3_dec_us:.2f} us"
    assert abs(a5_dec_us - 17.79) < 0.25, f"A5 decode parity drift: {a5_dec_us:.2f} us"

    pref_contract = SparseIndexerContract(
        query_tokens=2048, scanned_rows=2048, index_heads=32, index_dim=128,
        topk_items=2048, cache_dtype="bf16", query_dtype="bf16",
        head_weight_dtype="bf16", abi=LIGHTNING_ABI, native_split_core=True,
        request_spans=((2048, 2048),),
    )
    a5_pref_us = _eval_v1_us("a5", "Ascend950DT_9582", pref_contract)
    assert 80.0 <= a5_pref_us <= 180.0, f"A5 prefill 2048x2048 out of SplitCore range: {a5_pref_us:.2f} us"


def test_paired_sfa_manager_block_vs_index_kernel_page_expansion_and_ladder() -> None:
    """Paired-SFA manager block separates from kernel page size across ABI, receipt, view, and ladder."""
    sku = "Ascend910_9382"
    case = compose_case(
        "kimi-k3.1",
        sku,
        options={
            "layers": 4,
            "tp": 1,
            "dp": 1,
            "pp": 1,
            "ep": 1,
            "prompt_tokens": 128,
            "output_tokens": 16,
            "concurrency": 1,
        },
    )
    assert case.runtime.kv_block_size == 5760

    req = StepRequest(phase="decode", tokens=1, context=128, sequences=1, scope="body")
    _, quant_plan, _ = resolve_step_contracts(case, req)
    assert len(quant_plan.index_cache_abi) == 1
    idx_abi = quant_plan.index_cache_abi[0]
    assert idx_abi.kv_block_size == 5760
    assert idx_abi.kernel_block_size == DEFAULT_INDEX_KERNEL_BLOCK_SIZE == 128
    assert idx_abi.pages_per_manager_block == 45

    # One shared manager->kernel page expansion across ABI, paired-SFA descriptor, receipt, and V1 emitter.
    expected_expanded = tuple(range(0, 45)) + tuple(range(90, 135))
    assert idx_abi.expand_manager_blocks((0, 2)) == expected_expanded
    assert expand_index_block_ids((0, 2), manager_block_size=5760, kernel_block_size=128) == expected_expanded
    assert expand_manager_block_table(((0, 2),), manager_block_size=5760, kernel_block_size=128) == (expected_expanded,)
    assert idx_abi.physical_key_view_pages(2) == 90

    descs = paired_sfa_group_descriptors(case, (0, 0, 0, 0), 1)
    assert descs[0].tokens_per_page == 5760
    assert descs[0].index_kernel_block_size == 128
    assert descs[0].index_pages_per_manager_block == 45
    receipt = Memory(case).resident_memory_receipt(phase="decode", sequence_tokens=128, batch_per_dp=1)
    assert receipt.dies[0].kv_cache_allocated_bytes > 0

    _, op = _emit_first_indexer_op(case, phase="decode", q_len=1, context=128)
    meta = dict(op.metadata)
    assert op.op_id.endswith(".index_lightning")
    assert op.recipe == SPARSE_INDEXER_FAMILY
    assert meta["native_kind"] == LIGHTNING_ABI
    assert meta["page_size"] == 128
    assert meta["kernel_block_size"] == 128
    assert meta["manager_block_size"] == 5760
    assert meta["pages_per_manager_block"] == 45
    assert meta["key_view_shape"] == (45, 128, 1, 128)
    assert meta["block_table_columns"] == 45

    ladder = solve_five_level_ladder(case, req, primitive_table=load_primitives(sku), max_trials=0)
    bounds = ladder.dual_track_bounds
    assert 0 < bounds.l_global_ns <= bounds.l_cur_ship_ns <= bounds.u_cur_ns <= bounds.t_sim_ns
    assert bounds.l_global_ns <= bounds.l_cur_fused_ns <= bounds.u_fused_ns


def test_index_cache_page_geometry_validation_and_tp_divisibility() -> None:
    """TP-scaled paired-SFA manager blocks round cleanly to kernel-page multiples; invalid geometry fails."""
    base_case = compose_case("kimi-k3.1", "Ascend910_9362", options={"layers": 4, "tp": 8})
    for tp, proposals, raw_expected, aligned_expected in (
        (1, 0, 5664, 5760),
        (2, 0, 2832, 2944),
        (4, 0, 1424, 1536),
        (4, 5, 1504, 1536),
        (8, 0, 720, 768),
    ):
        assert minimum_block_size(base_case.model, tp=tp, proposals=proposals) == raw_expected
        assert (
            minimum_block_size(
                base_case.model, tp=tp, proposals=proposals, kernel_block_size=DEFAULT_INDEX_KERNEL_BLOCK_SIZE,
            )
            == aligned_expected
        )
        assert aligned_expected % DEFAULT_INDEX_KERNEL_BLOCK_SIZE == 0

    for tp, expected_mgr in ((4, 1536), (8, 768)):
        composed = compose_case("kimi-k3.1", "Ascend910_9362", options={"layers": 4, "tp": tp})
        assert composed.runtime.kv_block_size == expected_mgr
        _, qp, _ = resolve_step_contracts(composed, phase="decode")
        assert qp.index_cache_abi[0].kv_block_size == expected_mgr
        assert qp.index_cache_abi[0].kernel_block_size == DEFAULT_INDEX_KERNEL_BLOCK_SIZE
        assert qp.index_cache_abi[0].pages_per_manager_block == expected_mgr // DEFAULT_INDEX_KERNEL_BLOCK_SIZE

    with pytest.raises(ModelingError, match="index_manager_block_not_divisible_by_kernel_block"):
        compose_case("kimi-k3.1", "Ascend910_9382", options={"layers": 4, "tp": 1, "block_size": 5664})
    with pytest.raises(ModelingError, match="index_kernel_block_size_unsupported"):
        validate_index_cache_page_geometry(5760, 1040, require_v1_bounds=True)
    with pytest.raises(ModelingError, match="index_kernel_block_size_unsupported"):
        validate_index_cache_page_geometry(5760, 24, require_v1_bounds=True)
    with pytest.raises(ModelingError, match="sparse_indexer_invalid_page_size"):
        make_indexer_op(
            SparseIndexerContract(
                query_tokens=1, scanned_rows=128, index_heads=32, index_dim=128,
                topk_items=2048, cache_dtype="bf16", query_dtype="bf16",
                head_weight_dtype="bf16", abi=LIGHTNING_ABI, page_size=5664,
            ),
            op_id="illegal_v1_page_5664",
        )
