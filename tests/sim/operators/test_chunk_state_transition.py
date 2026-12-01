# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier 0 locks for the unified PCP GDN chunk state transition (hupdate) emitter and plan."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from mindie_agent.sim.prediction.engine import Engine, Resource
from mindie_agent.sim.prediction.lowering import Builder
from mindie_agent.sim.prediction.mechanism import Geometry
from mindie_agent.sim.prediction.operators import builtin_family_registry, linear_attention
from mindie_agent.sim.prediction.operators.contracts import OperatorPlanningContext
from mindie_agent.sim.prediction.operators.linear_attention import gdn_prefill
from mindie_agent.sim.prediction.operators.linear_attention.common import (
    PCP_GDN_HUPDATE_ABIS,
    PCP_GDN_HUPDATE_RECIPE,
)
from mindie_agent.sim.prediction.operators.recipe_book import build_recipe_book
from mindie_agent.sim.prediction.operators.recurrent import recurrent
from mindie_agent.sim.prediction.program import RecipeContext
from mindie_agent.sim.prediction.results import OpOccurrence
from mindie_agent.sim.public.errors import UnmodeledCapabilityError
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import ArchId, ComputeArchIdentity, DataPath, DatapathCapabilitySpec
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.workload import RequestView

pytestmark = pytest.mark.tier0
AIC_COUNT = 32
AIV_COUNT = 64
CUBE_PEAKS = {"bf16": 4.32e14, "fp32": 5.40e13}
RATES = {
    "hbm": 3.49e12, "mte2_aic": 3.80e12, "mte2_aiv": 3.80e12,
    "mte3": 3.49e12, "vector": 5.87e12, "cube": 4.32e14,
}


def _datapath() -> DatapathCapabilitySpec:
    return DatapathCapabilitySpec(
        compute_arch=ComputeArchIdentity(ArchId("npu_arch_3510"), None),
        aic_count=AIC_COUNT,
        aiv_count=AIV_COUNT,
        aic_aiv_pairs=tuple((i, (2 * i, 2 * i + 1)) for i in range(AIC_COUNT)),
        usable_paths=(
            DataPath("gm_to_ub", "gm", "ub", ("mte2_aiv",), "mte2_aiv", "aiv", (), "ub", "mte2", 32, (), None),
            DataPath("gm_to_l1", "gm", "l1", ("mte2_aic",), "mte2_aic", "aic", (), "l1", "mte2", 32, (), None),
            DataPath("ub_to_gm", "ub", "gm", ("mte3",), "mte3", "aiv", (), "ub", "mte3", 32, (), None),
        ),
        matrix_output_paths=frozenset({"fixpipe"}),
        ub_peer_edges=(),
        stars=None,
        buffers=(("ub", 262144), ("l1", 524288), ("l2", 134217728)),
        compute_peaks=tuple(CUBE_PEAKS.items()),
    )


def _planning_ctx(op: OpSpec) -> OperatorPlanningContext:
    dp = _datapath()
    units = {
        "hbm": 1,
        "cube": AIC_COUNT,
        "mte2_aic": AIC_COUNT,
        "mte2_aiv": AIV_COUNT,
        "mte3": AIV_COUNT,
        "vector": AIV_COUNT,
    }
    geom = Geometry(
        compute_units=AIC_COUNT,
        resource_units=units,
        buffers=dict(dp.buffers),
        rates=dict(RATES),
        compute_peaks=dict(CUBE_PEAKS),
        datapath=dp,
    )
    return OperatorPlanningContext(OpOccurrence(0, op.stage, 0, op.op_id), geom, dp)


def _run_hupdate_plan(op: OpSpec):
    ctx = _planning_ctx(op)
    resolved = linear_attention.resolve_operator_plan(op, ctx)
    plan = resolved.recipe
    rates_ms = {name: val / 1000.0 for name, val in ctx.geometry.rates.items()}
    peaks_ms = {name: val / 1000.0 for name, val in ctx.geometry.compute_peaks.items()}
    names = {name: name for name in ctx.geometry.rates}
    rc = RecipeContext(
        op=op,
        work={},
        rates=rates_ms,
        core_count=AIC_COUNT,
        resource_names=names,
        resource_units=dict(ctx.geometry.resource_units),
        compute_peaks=peaks_ms,
    )
    program = plan.program(rc)
    resources = [
        Resource(name, rate, units=ctx.geometry.resource_units.get(name, 1))
        for name, rate in rates_ms.items()
    ]
    engine = Engine(resources)
    ready = engine.submit("root")
    program.start(engine, "hupdate", ready)
    engine.advance()
    return plan, rc, engine


def _builder(views: tuple[RequestView, ...], *, heads: int = 4, dk: int = 128, dv: int = 128):
    lp = LayerPlan(
        index=0, attention="gdn", ffn="dense",
        linear_heads=heads, linear_key_heads=heads, linear_value_heads=heads,
        linear_head_dim=dv, linear_key_head_dim=dk,
        conv_kernel=4, conv_state_dtype="bf16", recurrent_state_dtype="fp32",
    )
    model = SimpleNamespace(
        hidden_size=512, activation_dtype="bf16", compute_dtype="bf16",
        quant=SimpleNamespace(weight_format="bf16", roles={}),
        layer_plans=(lp,),
    )
    return Builder("l0", lp, "prefill", views, model, "prefill"), lp, model


def _hupdate_op(
    shape: tuple[int, ...], *, recipe: str = PCP_GDN_HUPDATE_RECIPE,
    family: str = "recurrent_scan", metadata: tuple = (), requests: tuple = ("r0",),
) -> OpSpec:
    return OpSpec(
        op_id="l0.pcp_gdn_hupdate", recipe=recipe, family=family,
        phase="prefill", stage="prefill", layer=0, requests=requests,
        semantic_shape=shape, local_shape=shape, padded_shape=shape, launch_shape=shape,
        dtype="fp32", metadata=metadata,
    )


def test_pcp_hupdate_registry_and_single_canonical_emitter() -> None:
    spec = linear_attention.register_family()
    assert PCP_GDN_HUPDATE_RECIPE in spec.owned_recipe_ids
    assert PCP_GDN_HUPDATE_ABIS <= spec.owned_recipe_ids

    registry = builtin_family_registry()
    book = build_recipe_book()
    for recipe_id in sorted(PCP_GDN_HUPDATE_ABIS):
        for family in ("recurrent_scan", "tensor_fill", PCP_GDN_HUPDATE_RECIPE):
            op = _hupdate_op(
                (2, 4, 128, 128), recipe=recipe_id, family=family,
                metadata=(("sequences", 2), ("sequence_tokens", (64, 64)), ("heads", 4), ("dk", 128), ("dv", 128)),
            )
            assert registry.match(op).name == "linear_attention"
            assert book.select(op) is not None

    # Active prefill, idle prefill, and recurrent PCP all emit the same canonical schema.
    views = (
        RequestView("r0", q_len=0, context=0, samples=1, phase="prefill"),
        RequestView("r1", q_len=65, context=0, samples=1, phase="prefill"),
        RequestView("r2", q_len=1, context=0, samples=1, phase="prefill"),
    )
    b_pref, _, _ = _builder(views, heads=4)
    gdn_prefill._lower_gdn_pcp_prefix_sync(
        b_pref,
        composite=SimpleNamespace(states=("l0.gdn_state",), output="l0.gdn_output"),
        active=views, tokens=66, chunk=64, heads=4, dk=128, dv=128, pcp=2, pcp_rank=0,
    )
    b_rec, _, _ = _builder(views, heads=4)
    recurrent._emit_gdn_pcp_prefix_sync(
        b_rec, prefill_views=views, scan_deps=("l0.scan0",),
        heads=4, dk=128, dv=128, pcp=2, pcp_rank=0,
    )
    op_pref = next(op for op in b_pref.ops if op.op_id.endswith(".pcp_gdn_hupdate"))
    op_rec = next(op for op in b_rec.ops if op.op_id.endswith(".pcp_gdn_hupdate"))
    assert op_pref.recipe == op_rec.recipe == PCP_GDN_HUPDATE_RECIPE
    assert dict(op_pref.metadata) == dict(op_rec.metadata)
    assert op_pref.flops == op_rec.flops
    assert op_pref.mte2_bytes == op_rec.mte2_bytes
    assert op_pref.mte3_bytes == op_rec.mte3_bytes


def test_pcp_hupdate_ragged_per_sequence_chunk_count_and_partial_separation() -> None:
    views = (
        RequestView("r0", q_len=0, context=0, samples=1, phase="prefill"),
        RequestView("r1", q_len=65, context=0, samples=1, phase="prefill"),
        RequestView("r2", q_len=1, context=0, samples=1, phase="prefill"),
    )
    b, _, _ = _builder(views, heads=4)
    hupdate_id, pw = gdn_prefill.emit_pcp_gdn_hupdate(
        b, deps=("l0.state",), sequence_tokens=(0, 65, 1),
        heads=4, dk=128, dv=128, pcp=2, chunk=64, act_dtype="bf16",
    )
    assert hupdate_id is not None
    # sum(ceil(q_i / 64)) = 0 + 2 + 1 = 3, NOT ceil((0 + 65 + 1) / 64) = 2.
    assert pw["per_sequence_chunks"] == (0, 2, 1)
    assert pw["scan_chunks"] == 3
    assert pw["scan_tok"] == 66
    assert pw["full_chunks"] == 1
    assert pw["partial_chunks"] == 2
    assert pw["partial_chunk_lengths"] == (1, 1)
    assert pw["full_read_bytes"] != pw["partial_read_bytes"]

    op = b.ops[-1]
    plan, rc, engine = _run_hupdate_plan(op)
    bound_agg = rc.bind(plan.work)
    for res_name, expected in bound_agg.items():
        assert engine.serviced[res_name] == pytest.approx(expected, rel=1e-9, abs=1e-9)
    assert plan.metadata["chunks"] == 3
    assert plan.metadata["full_chunks"] == 1
    assert plan.metadata["partial_chunks"] == 2
    assert plan.metadata["partial_chunk_lengths"] == (1, 1)


def test_pcp_hupdate_zero_chunks_nonzero_sequences_writes_identity_and_gathers() -> None:
    idle_views = tuple(RequestView(f"r{i}", q_len=0, context=0, samples=1, phase="prefill") for i in range(3))
    b, lp, model = _builder(idle_views, heads=2)
    gdn_prefill._lower_idle_prefill_pcp_collectives(
        b, root_dep="l0.zero", prefill=idle_views, model=model, plan=lp,
        parallel=ParallelSpec(tp=1, pcp=2), heads=2, dk=128, dv=128,
        width=2 * 128 * 3, emit_conv_tail=False, pcp_rank=0,
    )
    hupdate = next(op for op in b.ops if op.op_id.endswith(".pcp_gdn_hupdate"))
    gather = next(op for op in b.ops if op.op_id.endswith(".pcp_gdn_hupdate_gather"))
    expected_write = 3 * 2 * (128 ** 2) * 4

    assert hupdate.recipe == PCP_GDN_HUPDATE_RECIPE
    assert hupdate.local_shape == (3, 2, 128, 128)
    assert hupdate.flops == 0.0
    assert hupdate.matrix_flops == ()
    assert hupdate.mte2_bytes == 0.0
    assert hupdate.mte3_bytes == expected_write
    assert dict(hupdate.metadata)["tokens"] == 0
    assert dict(hupdate.metadata)["chunks"] == 0
    assert dict(hupdate.metadata)["idle_pcp_hupdate"] is True
    assert gather.link_bytes == expected_write

    plan, rc, engine = _run_hupdate_plan(hupdate)
    assert plan.metadata["idle_pcp_hupdate"] is True
    assert engine.serviced["mte3"] == pytest.approx(expected_write)
    assert engine.serviced["hbm"] == pytest.approx(expected_write)
    assert engine.serviced.get("cube", 0.0) == 0.0
    assert engine.serviced.get("vector", 0.0) == 0.0
    assert engine.serviced.get("mte2_aic", 0.0) == 0.0


def test_pcp_hupdate_zero_sequences_skips_emission_and_plan_work() -> None:
    b, _, _ = _builder((), heads=4)
    hupdate_id, pw = gdn_prefill.emit_pcp_gdn_hupdate(
        b, deps=("l0.state",), sequence_tokens=(),
        heads=4, dk=128, dv=128, pcp=2, chunk=64, act_dtype="bf16",
    )
    assert hupdate_id is None
    assert b.ops == []
    assert pw["hupdate_flops"] == 0.0
    assert pw["hupdate_write"] == 0.0

    empty_op = _hupdate_op(
        (0, 4, 128, 128), family=PCP_GDN_HUPDATE_RECIPE, requests=(),
        metadata=(("sequences", 0), ("sequence_tokens", ()), ("heads", 4), ("dk", 128), ("dv", 128)),
    )
    plan, _, engine = _run_hupdate_plan(empty_op)
    assert plan.metadata["skipped_empty_sequences"] is True
    assert plan.metadata["launch_count"] == 0
    assert plan.work.resources == {} and plan.work.matrix == {}
    assert all(val == 0.0 for val in engine.serviced.values())


def test_pcp_hupdate_k128_slice_flops_and_rejects_k_gt_128() -> None:
    hw = gdn_prefill.pcp_gdn_hupdate_work(
        sequence_tokens=(64,), chunk=64, heads=2, dk=128, dv=128, act_dtype="bf16",
    )
    assert hw["k_slices"] == 2
    assert hw["local_gemm_count"] == 4
    assert hw["compose_gemm_count"] == 8
    # 4 * [64, BT] @ [BT, 64] act_dtype + 8 * [64, 64] @ [64, 64] fp32 per chunk-head.
    assert hw["hupdate_act_flops"] == 2 * 4 * (2 * 64 * 64 * 64)
    assert hw["hupdate_fp32_flops"] == 2 * 8 * (2 * 64 * 64 * 64)
    assert hw["hupdate_matrix_flops"] == (
        ("bf16", float(2 * 4 * 2 * 64 * 64 * 64)),
        ("fp32", float(2 * 8 * 2 * 64 * 64 * 64)),
    )
    assert hw["hupdate_write"] == (1 + 1) * 2 * (128 ** 2) * 4
    assert hw["hupdate_read"] == 2 * (128 * 128 * 4 + 64 * (2 * 128 * 2 + 4))

    # K > 128 is outside the 2x64 slice kernel and must fail closed at work, emit, and plan layers.
    for bad_k in (129, 192, 256):
        with pytest.raises(UnmodeledCapabilityError) as exc_work:
            gdn_prefill.pcp_gdn_hupdate_work(
                sequence_tokens=(64,), chunk=64, heads=2, dk=bad_k, dv=128,
            )
        assert isinstance(exc_work.value, ModelingError)
        assert exc_work.value.code == "pcp_gdn_hupdate_dk_unsupported"

        bad_op = _hupdate_op(
            (1, 2, bad_k, bad_k),
            metadata=(("sequences", 1), ("sequence_tokens", (64,)), ("heads", 2), ("dk", bad_k), ("dv", 128)),
        )
        with pytest.raises(UnmodeledCapabilityError) as exc_plan:
            _run_hupdate_plan(bad_op)
        assert exc_plan.value.code == "pcp_gdn_hupdate_dk_unsupported"


def _blockdim64_masked_reference(
    k_rows: list[list[float]],
    w_rows: list[list[float]],
    g_vals: list[float],
    *,
    dk: int,
    bt: int = 64,
) -> tuple[list[list[float]], list[list[float]]]:
    """Reference 2x64 masked-load chunk_delta_hupdate local transition and ungated K^T @ W."""
    valid_t = len(g_vals)
    g_last = g_vals[valid_t - 1]
    exp_g_last = math.exp(g_last)
    # Masked loads zero-fill lanes t >= valid_t and c >= dk across both 64-wide K slices.
    k_pad = [[k_rows[t][c] if (t < valid_t and c < dk) else 0.0 for c in range(128)] for t in range(bt)]
    w_pad = [[w_rows[t][c] if (t < valid_t and c < dk) else 0.0 for c in range(128)] for t in range(bt)]
    b_g = [math.exp(g_last - g_vals[t]) if t < valid_t else 0.0 for t in range(bt)]
    # Pre-dot input gating (chunk_delta_hupdate.py:105-107): multiply W by per-token b_g BEFORE dot.
    w_gated = [[w_pad[t][c] * b_g[t] for c in range(128)] for t in range(bt)]

    gated_dot = [[0.0] * dk for _ in range(dk)]
    ungated_dot = [[0.0] * dk for _ in range(dk)]
    for i in range(dk):
        for j in range(dk):
            s_gated = 0.0
            s_ungated = 0.0
            for t in range(bt):
                s_gated += k_pad[t][i] * w_gated[t][j]
                s_ungated += k_pad[t][i] * w_pad[t][j]
            gated_dot[i][j] = (exp_g_last if i == j else 0.0) - s_gated
            ungated_dot[i][j] = s_ungated
    return gated_dot, ungated_dot


@pytest.mark.parametrize("dk", (64, 128))
def test_pcp_hupdate_gate_scale_precedes_local_dot_for_partial_tile_and_nonuniform_gate(dk: int) -> None:
    valid_tokens = 63
    op = _hupdate_op(
        (1, 1, dk, dk),
        metadata=(("sequence_tokens", (valid_tokens,)), ("heads", 1), ("dk", dk), ("dv", dk)),
    )
    plan, rc, engine = _run_hupdate_plan(op)

    # 1. Verify per-chunk program DAG orders gate_scale strictly BEFORE local_dot, followed by
    #    local_state_update -> compose_dot -> store, preserving identity_init and partial-tile stage.
    root_stages = plan.program(rc).stages
    assert [stage.name for stage in root_stages] == ["identity_init", "hupdate_grid"]
    assert root_stages[1].after == ("identity_init",)
    owner_stages = root_stages[1].program.programs[0].stages
    assert [stage.name for stage in owner_stages] == ["p0_partial"]
    chunk_stages = owner_stages[0].program.stages
    assert [(stage.name, stage.after) for stage in chunk_stages] == [
        ("load", ()),
        ("gate_scale", ("load",)),
        ("local_dot", ("gate_scale",)),
        ("local_state_update", ("local_dot",)),
        ("compose_dot", ("local_state_update",)),
        ("store", ("compose_dot",)),
    ]
    stage_by_name = {stage.name: stage for stage in chunk_stages}
    assert stage_by_name["gate_scale"].work["vector"] > 0.0
    assert stage_by_name["local_state_update"].work["vector"] > 0.0
    assert stage_by_name["local_dot"].work["cube"] > 0.0
    assert stage_by_name["compose_dot"].work["cube"] > 0.0

    # 2. Verify aggregate PipelineSpec phases mirror the exact causal stage order and conserve work.
    assert [(phase.phase_id, phase.after) for phase in plan.pipeline_spec.phases] == [
        ("identity_init", ()),
        ("chunk_load", ("identity_init",)),
        ("gate_scale", ("chunk_load",)),
        ("local_dot", ("gate_scale",)),
        ("local_state_update", ("local_dot",)),
        ("compose_dot", ("local_state_update",)),
        ("chunk_store", ("compose_dot",)),
    ]
    bound_agg = rc.bind(plan.work)
    for res_name, expected in bound_agg.items():
        assert engine.serviced[res_name] == pytest.approx(expected, rel=1e-9, abs=1e-9)

    # 3. Verify nonuniform per-token gate on the partial BT=64 tile (63 valid tokens) cannot be
    #    reproduced by any scalar post-dot scaling of ungated K^T @ W.
    probe_dim = 4
    k_rows = [
        [1.0 if (t % probe_dim) == c else (0.25 if c < probe_dim else 0.0) for c in range(dk)]
        for t in range(valid_tokens)
    ]
    w_rows = [
        [(0.5 + 0.1 * c) if (t % probe_dim) == ((c + 1) % probe_dim) else (0.1 if c < probe_dim else 0.0) for c in range(dk)]
        for t in range(valid_tokens)
    ]
    nonuniform_g = [-0.04 * (t % 7) - 0.01 * t for t in range(valid_tokens)]
    phi_pre_gated, ungated_kw = _blockdim64_masked_reference(
        k_rows, w_rows, nonuniform_g, dk=probe_dim, bt=64,
    )
    g_last = nonuniform_g[-1]
    exp_g_last = math.exp(g_last)
    gated_kw = [
        [(exp_g_last if i == j else 0.0) - phi_pre_gated[i][j] for j in range(probe_dim)]
        for i in range(probe_dim)
    ]
    # Best-fit scalar c minimizing ||gated_kw - c * ungated_kw||_F^2 still leaves nonzero residual.
    num = sum(gated_kw[i][j] * ungated_kw[i][j] for i in range(probe_dim) for j in range(probe_dim))
    den = sum(ungated_kw[i][j] ** 2 for i in range(probe_dim) for j in range(probe_dim))
    best_scalar = num / den
    residual = math.sqrt(sum(
        (gated_kw[i][j] - best_scalar * ungated_kw[i][j]) ** 2
        for i in range(probe_dim) for j in range(probe_dim)
    ))
    assert residual > 1e-2


def test_pcp_hupdate_native_tile_geometry_masked_extents_and_compiled_evidence() -> None:
    # K=64 on a partial BT=64 tile (63 tokens): blockdim64 still declares 2x64 K slices with
    # 4 local and 8 composition dot sites unless explicit compiled evidence proves a reduction.
    hw_k64 = gdn_prefill.pcp_gdn_hupdate_work(
        sequence_tokens=(63,), chunk=64, heads=1, dk=64, dv=64, act_dtype="bf16",
    )
    assert hw_k64["k_slices"] == 2
    assert hw_k64["active_k_slices"] == 1
    assert hw_k64["slice_dim"] == 64
    assert hw_k64["native_k_tile"] == 64
    assert hw_k64["native_bt_tile"] == 64
    assert hw_k64["local_dot_tile_shape"] == (64, 64, 64)
    assert hw_k64["compose_dot_tile_shape"] == (64, 64, 64)
    assert hw_k64["k_slice_valid_extents"] == (64, 0)
    assert hw_k64["k_slice_masked_extents"] == (0, 64)
    assert hw_k64["k_masked_extent"] == 64
    assert hw_k64["partial_chunk_lengths"] == (63,)
    assert hw_k64["partial_chunk_masked_lengths"] == (1,)
    assert hw_k64["bt_tiled_tokens"] == 64
    assert hw_k64["bt_masked_tokens"] == 1
    assert hw_k64["source_local_gemm_count"] == 4
    assert hw_k64["source_compose_gemm_count"] == 8
    assert hw_k64["local_gemm_count"] == 4
    assert hw_k64["compose_gemm_count"] == 8
    assert hw_k64["dot_count_evidence"] == "source_declared"
    assert hw_k64["compiled_dot_reduction_applied"] is False
    assert hw_k64["useful_act_flops"] == float(2 * 64 * 64 * 63)
    assert hw_k64["useful_fp32_flops"] == float(2 * 64 * 64 * 64)
    assert hw_k64["source_act_flops"] == float(4 * 2 * 64 * 64 * 64)
    assert hw_k64["source_fp32_flops"] == float(8 * 2 * 64 * 64 * 64)
    assert hw_k64["hupdate_act_flops"] == hw_k64["source_act_flops"]
    assert hw_k64["hupdate_fp32_flops"] == hw_k64["source_fp32_flops"]
    assert hw_k64["useful_flops"] < hw_k64["hupdate_flops"]
    assert hw_k64["hupdate_read"] == float(64 * 64 * 4 + 63 * (2 * 64 * 2 + 4))

    # K=128 on a partial BT=64 tile (63 tokens): both K slices are live; only 1 BT row is masked.
    hw_k128 = gdn_prefill.pcp_gdn_hupdate_work(
        sequence_tokens=(63,), chunk=64, heads=1, dk=128, dv=128, act_dtype="bf16",
    )
    assert hw_k128["k_slices"] == 2
    assert hw_k128["active_k_slices"] == 2
    assert hw_k128["k_slice_valid_extents"] == (64, 64)
    assert hw_k128["k_slice_masked_extents"] == (0, 0)
    assert hw_k128["k_masked_extent"] == 0
    assert hw_k128["partial_chunk_masked_lengths"] == (1,)
    assert hw_k128["bt_masked_tokens"] == 1
    assert hw_k128["local_gemm_count"] == 4
    assert hw_k128["compose_gemm_count"] == 8
    assert hw_k128["useful_act_flops"] == float(2 * 128 * 128 * 63)
    assert hw_k128["useful_act_flops"] < hw_k128["source_act_flops"]
    assert hw_k128["useful_fp32_flops"] == hw_k128["source_fp32_flops"]

    # Explicit compiled evidence can reduce executed dot counts for K=64 while preserving source counts.
    evidence = {
        "local_gemm_count": 1,
        "compose_gemm_count": 1,
        "evidence_ref": "triton_ir://chunk_delta_hupdate_blockdim64_k64_dce",
    }
    views = (RequestView("r0", q_len=63, context=0, samples=1, phase="prefill"),)
    b, _, _ = _builder(views, heads=1, dk=64, dv=64)
    hupdate_id, pw_compiled = gdn_prefill.emit_pcp_gdn_hupdate(
        b, deps=("l0.state",), sequence_tokens=(63,), heads=1, dk=64, dv=64,
        pcp=2, chunk=64, act_dtype="bf16", compiled_dot_evidence=evidence,
    )
    assert hupdate_id is not None
    assert pw_compiled["source_local_gemm_count"] == 4
    assert pw_compiled["source_compose_gemm_count"] == 8
    assert pw_compiled["local_gemm_count"] == 1
    assert pw_compiled["compose_gemm_count"] == 1
    assert pw_compiled["dot_count_evidence"] == "compiled_evidence"
    assert pw_compiled["compiled_dot_reduction_applied"] is True
    assert pw_compiled["useful_act_flops"] < pw_compiled["hupdate_act_flops"] < pw_compiled["source_act_flops"]
    assert pw_compiled["useful_fp32_flops"] == pw_compiled["hupdate_fp32_flops"] < pw_compiled["source_fp32_flops"]

    plan, rc, engine = _run_hupdate_plan(b.ops[-1])
    assert plan.metadata["source_local_gemm_count"] == 4
    assert plan.metadata["source_compose_gemm_count"] == 8
    assert plan.metadata["local_gemm_count"] == 1
    assert plan.metadata["compose_gemm_count"] == 1
    assert plan.metadata["dot_count_evidence"] == "compiled_evidence"
    assert plan.metadata["compiled_dot_reduction_applied"] is True
    bound_agg = rc.bind(plan.work)
    for res_name, expected in bound_agg.items():
        assert engine.serviced[res_name] == pytest.approx(expected, rel=1e-9, abs=1e-9)

    # Invalid compiled evidence fails closed: missing ref or dropping live K=128 slices.
    with pytest.raises(ModelingError, match="pcp_gdn_hupdate_compiled_dot_evidence_ref_required"):
        gdn_prefill.pcp_gdn_hupdate_work(
            sequence_tokens=(63,), heads=1, dk=64, dv=64,
            compiled_dot_evidence={"local_gemm_count": 1, "compose_gemm_count": 1, "evidence_ref": "  "},
        )
    with pytest.raises(ModelingError, match="pcp_gdn_hupdate_compiled_dot_counts_out_of_range"):
        gdn_prefill.pcp_gdn_hupdate_work(
            sequence_tokens=(63,), heads=1, dk=128, dv=128,
            compiled_dot_evidence=evidence,
        )
