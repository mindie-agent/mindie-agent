# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier 0 locks for unified GDN gating store partition and BF16 prefill/decode reuse."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from mindie_agent.sim.prediction.engine import Engine, Resource
from mindie_agent.sim.prediction.operators import builtin_family_registry
from mindie_agent.sim.prediction.operators.linear_attention import (
    call_gdn,
    classify_gating_store_slice,
    gating_plan,
    gdn_prefill,
)
from mindie_agent.sim.prediction.operators.linear_attention._gdn_decode_programs import (
    BF16_BYTES,
    FP32_BYTES,
    GATING,
    GATING_DMA_ALIGN_BYTES,
)
from mindie_agent.sim.prediction.operators.recipe_book import build_recipe_book
from mindie_agent.sim.prediction.operators.recurrent import recurrent
from mindie_agent.sim.prediction.mechanism import Geometry
from mindie_agent.sim.prediction.program import ParallelProgram, PipelineProgram, RecipeContext
from mindie_agent.sim.prediction.transactions import QueuedStore
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model import LayerPlan, QuantSpec
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.workload import RequestView

pytestmark = pytest.mark.tier0
AIC_UNITS = 32
AIV_UNITS = 64
A5_QUEUE = {
    "element_bytes": 2, "outstanding": 8, "granule_bytes": 128,
    "response_ms": 9.125e-5, "row_control_ms": 7e-6,
}
A5_RATES = {
    "hbm": 3.49e12, "mte2_aic": 3.80e12, "mte2_aiv": 3.80e12,
    "mte3": 3.49e12, "vector": 5.87e12, "scalar_store_issue": 5.657e9,
}
A3_RATES = {
    "hbm": 1.42e12, "mte2_aic": 1.60e12, "mte2_aiv": 1.60e12,
    "mte3": 1.42e12, "vector": 2.40e12,
}


def _geometry(*, with_queue: bool) -> Geometry:
    rates = A5_RATES if with_queue else A3_RATES
    units = {
        "vector": AIV_UNITS, "mte2_aic": AIC_UNITS, "mte2_aiv": AIV_UNITS,
        "mte3": AIV_UNITS, "hbm": 1,
    }
    if with_queue:
        units["scalar_store_issue"] = AIV_UNITS
    return Geometry(compute_units=AIV_UNITS, resource_units=units, rates=rates)


def _recipe_context(op: OpSpec, geom: Geometry, *, with_queue: bool) -> RecipeContext:
    rates_ms = {name: val / 1000.0 for name, val in geom.rates.items()}
    names = {name: name for name in geom.rates}
    queues = {"scalar_store_issue": dict(A5_QUEUE)} if with_queue else {}
    return RecipeContext(
        op=op,
        work={},
        rates=rates_ms,
        core_count=AIV_UNITS,
        resource_names=names,
        resource_units=dict(geom.resource_units),
        store_queues=queues,
    )


def _collect_queued_stores(program) -> list[QueuedStore]:
    found: list[QueuedStore] = []

    def walk(node) -> None:
        if isinstance(node, QueuedStore):
            found.append(node)
        elif isinstance(node, ParallelProgram):
            for child in node.programs:
                walk(child)
        elif isinstance(node, PipelineProgram):
            for idx in range(node.count):
                for stage in node.tile(idx):
                    if stage.program is not None:
                        walk(stage.program)
        elif hasattr(node, "stages"):
            for stage in node.stages:
                if stage.program is not None:
                    walk(stage.program)

    walk(program)
    return found


def _execute_plan(plan, op: OpSpec, geom: Geometry, *, with_queue: bool):
    ctx = _recipe_context(op, geom, with_queue=with_queue)
    program = plan.program(ctx)
    resources = [
        Resource(name, rate, units=geom.resource_units.get(name, 1))
        for name, rate in ctx.rates.items()
    ]
    engine = Engine(resources)
    ready = engine.submit("root")
    program.start(engine, "gating", ready)
    engine.advance()
    return program, engine


def _gating_op(rows: int, heads: int, *, beta_store: dict, extra_meta: tuple = ()) -> OpSpec:
    shape = (rows, heads)
    return OpSpec(
        op_id="layer0.delta_gates", recipe=GATING, family="gdn_gating",
        phase="prefill", stage="prefill", layer=0, requests=("r0",),
        semantic_shape=shape, local_shape=shape, padded_shape=shape, launch_shape=shape,
        dtype="bf16", metadata=(("beta_store", beta_store), *extra_meta),
    )


@pytest.mark.parametrize("heads", (4, 8, 12, 16, 24, 32, 64, 128))
@pytest.mark.parametrize("rows", (1, 2, 65))
def test_gating_aggregate_matches_emitted_and_serviced_across_head_counts(heads: int, rows: int) -> None:
    geom = _geometry(with_queue=True)
    op = _gating_op(rows, heads, beta_store={"resource": "scalar_store_issue", "from_hardware": True})
    plan = gating_plan(op, geom)
    program, engine = _execute_plan(plan, op, geom, with_queue=True)
    queued_stores = _collect_queued_stores(program)

    for res_name, agg_amount in plan.work.resources.items():
        assert engine.serviced[res_name] == pytest.approx(agg_amount, rel=1e-9, abs=1e-9)
    assert set(plan.work.resources) == {k for k, v in engine.serviced.items() if v > 0.0}

    if heads % 8 == 0:
        assert queued_stores == []
        assert plan.metadata["p12_issued"] is False
        assert "scalar_store_issue" not in plan.work.resources
        assert engine.serviced.get("scalar_store_issue", 0.0) == 0.0
        assert plan.work.resources["mte3"] == rows * heads * (FP32_BYTES + BF16_BYTES)
    else:
        assert len(queued_stores) > 0
        assert plan.metadata["p12_issued"] is True
        emitted_scalar = sum(qs.rows * qs.cols * qs.participants for qs in queued_stores)
        assert emitted_scalar == plan.work.resources["scalar_store_issue"]


def test_gating_misaligned_row_one_on_twelve_heads_and_strided_offsets() -> None:
    geom = _geometry(with_queue=True)
    hw_store = {"resource": "scalar_store_issue", "from_hardware": True}

    # H=12, rows=1: row-0 col0 offset 0%16==0 -> 16B beta DMA + 48B g DMA = 64B DMA; col1 -> 4 scalar.
    op_r1 = _gating_op(1, 12, beta_store=hw_store)
    plan_r1 = gating_plan(op_r1, geom)
    prog_r1, eng_r1 = _execute_plan(plan_r1, op_r1, geom, with_queue=True)
    assert plan_r1.work.resources["mte3"] == 64
    assert plan_r1.work.resources["scalar_store_issue"] == 4
    assert eng_r1.serviced["mte3"] == 64
    assert eng_r1.serviced["scalar_store_issue"] == 4
    assert sum(q.rows * q.cols * q.participants for q in _collect_queued_stores(prog_r1)) == 4

    # H=12, rows=2: row-1 col0 offset (1*12*2)%16 == 8 -> misaligned QueuedStore (8 scalar),
    # row-0 col0 -> 16B beta DMA, col1 (2 rows x 4 cols) -> 8 scalar. Total: 112B DMA + 16 scalar.
    col0 = classify_gating_store_slice(
        first_row=0, row_count=2, first_head=0, valid_cols=8,
        row_stride_bytes=12 * BF16_BYTES, offset_bytes=0, queued=True,
    )
    assert col0.dma_rows == 1 and col0.scalar_rows == 1
    assert len(col0.queued_runs) == 1
    assert col0.queued_runs[0].offset_bytes == 24
    assert col0.queued_runs[0].offset_bytes % GATING_DMA_ALIGN_BYTES == 8

    op_r2 = _gating_op(2, 12, beta_store=hw_store)
    plan_r2 = gating_plan(op_r2, geom)
    _, eng_r2 = _execute_plan(plan_r2, op_r2, geom, with_queue=True)
    assert plan_r2.work.resources["mte3"] == 2 * 12 * FP32_BYTES + 1 * 8 * BF16_BYTES == 112
    assert plan_r2.work.resources["scalar_store_issue"] == 16
    assert eng_r2.serviced["mte3"] == 112
    assert eng_r2.serviced["scalar_store_issue"] == 16
    assert eng_r2.serviced["hbm"] == pytest.approx(plan_r2.work.resources["hbm"], rel=1e-9, abs=1e-9)

    # H=16 with misaligned base offset 8B: all rows fall back to QueuedStore.
    op_off = _gating_op(2, 16, beta_store=hw_store, extra_meta=(("beta_offset_bytes", 8),))
    plan_off = gating_plan(op_off, geom)
    _, eng_off = _execute_plan(plan_off, op_off, geom, with_queue=True)
    assert plan_off.work.resources["scalar_store_issue"] == 32
    assert eng_off.serviced["scalar_store_issue"] == 32
    assert eng_off.serviced["mte3"] == 2 * 16 * FP32_BYTES

    # H=16 with non-16B row stride 40B (40%16==8): odd row misaligned, even rows aligned.
    op_stride = _gating_op(3, 16, beta_store=hw_store, extra_meta=(("beta_row_stride_bytes", 40),))
    plan_stride = gating_plan(op_stride, geom)
    _, eng_stride = _execute_plan(plan_stride, op_stride, geom, with_queue=True)
    assert plan_stride.work.resources["scalar_store_issue"] == 16
    assert eng_stride.serviced["scalar_store_issue"] == 16
    assert eng_stride.serviced["mte3"] == 3 * 16 * FP32_BYTES + 2 * 16 * BF16_BYTES


def _dummy_model(*, activation_dtype: str = "bf16", heads: int = 12):
    plan = LayerPlan(
        index=0, attention="gdn", ffn="dense",
        linear_heads=heads, linear_key_heads=4, linear_value_heads=heads,
        linear_head_dim=128, linear_key_head_dim=128,
        conv_kernel=4, conv_state_dtype=activation_dtype, recurrent_state_dtype="fp32",
    )
    model = SimpleNamespace(
        hidden_size=512, activation_dtype=activation_dtype, compute_dtype=activation_dtype,
        quant=QuantSpec(name=activation_dtype, weight_format=activation_dtype, activation_format=activation_dtype),
        layer_plans=(plan,), metadata=(),
    )
    return plan, model


def _dummy_runtime(*, raw_eager: bool = False):
    meta = (("raw_eager", True),) if raw_eager else ()
    return SimpleNamespace(kernels={}, tensor_layouts={}, metadata=meta, capture_policy=None)


def test_gating_bf16_prefill_and_recurrent_reuse_decode_gating_recipe() -> None:
    plan, model = _dummy_model(activation_dtype="bf16", heads=12)
    runtime = _dummy_runtime()
    parallel = ParallelSpec(tp=1, pcp=1)
    prefill_views = (
        RequestView("r0", q_len=5, context=0, samples=1, phase="prefill"),
        RequestView("r1", q_len=7, context=0, samples=1, phase="prefill"),
    )
    decode_views = (RequestView("d0", q_len=1, context=16, samples=1, phase="decode"),)

    pref_res = gdn_prefill.lower(
        prefix="l0", plan=plan, views=prefill_views, stage="prefill", deps="in0",
        model=model, parallel=parallel, mode="prefill", padded_tokens=16,
        policy=None, runtime=runtime,
    )
    rec_pref = recurrent.linear(
        prefix="l0", plan=plan, views=prefill_views, stage="prefill", deps="in0",
        model=model, parallel=parallel, quant=model.quant, mode="prefill",
        padded_tokens=16, policy=None, runtime=runtime,
    )
    rec_dec = recurrent.linear(
        prefix="l0", plan=plan, views=decode_views, stage="decode", deps="in0",
        model=model, parallel=parallel, quant=model.quant, mode="decode",
        padded_tokens=4, policy=None, runtime=runtime,
    )

    book = build_recipe_book()
    registry = builtin_family_registry()
    for res, expected_rows in ((pref_res, 12), (rec_pref, 12), (rec_dec, 1)):
        gate_ops = [op for op in res.ops if op.op_id.endswith(".delta_gates")]
        assert len(gate_ops) == 1
        gate_op = gate_ops[0]
        assert gate_op.recipe == GATING
        assert gate_op.dtype == "bf16"
        assert gate_op.local_shape == (expected_rows, 12)
        assert dict(gate_op.metadata)["beta_row_stride_bytes"] == 12 * BF16_BYTES
        assert registry.match(gate_op).name == "linear_attention"
        assert book.select(gate_op) is not None
        # Auto-hardware activates QueuedStore on A5 geometry and pure DMA on A3 geometry.
        a5_plan = gating_plan(gate_op, _geometry(with_queue=True))
        a3_plan = gating_plan(gate_op, _geometry(with_queue=False))
        assert a5_plan.metadata["p12_issued"] is True
        assert a3_plan.metadata["p12_issued"] is False
        assert "scalar_store_issue" not in a3_plan.work.resources


def test_gating_fp32_standalone_call_and_raw_eager_chain_preserved() -> None:
    # FP32 standalone call_gdn gating remains untouched and rejects BF16.
    fp32_call = call_gdn.make_call(
        "gating", {"rows": 8, "heads": 16, "a_dtype": "fp32", "b_dtype": "fp32"},
    )
    assert fp32_call.ops[0].recipe == call_gdn.GATING_RECIPE
    with pytest.raises(ModelingError, match="gdn_gating_call_requires_fp32_arguments"):
        call_gdn.make_call(
            "gating", {"rows": 8, "heads": 16, "a_dtype": "bf16", "b_dtype": "bf16"},
        )

    # Raw-eager GDN preserves the 7-kernel PyTorch chain ending in Mul.
    plan, model = _dummy_model(activation_dtype="bf16", heads=12)
    views = (RequestView("r0", q_len=4, context=0, samples=1, phase="prefill"),)
    raw_res = recurrent.linear(
        prefix="l0", plan=plan, views=views, stage="prefill", deps="in0",
        model=model, parallel=ParallelSpec(tp=1, pcp=1), quant=model.quant,
        mode="prefill", padded_tokens=4, policy=None, runtime=_dummy_runtime(raw_eager=True),
    )
    gate_op = next(op for op in raw_res.ops if op.op_id.endswith(".delta_gates"))
    assert gate_op.recipe != GATING
    assert gate_op.dtype == "fp32"
    assert dict(gate_op.metadata).get("native_kind") == "Mul"
    assert any(op.op_id.endswith(".gate_alpha_softplus") for op in raw_res.ops)

    # Non-BF16 (FP32) GDN stays off BF16 Triton gating.
    fp32_plan, fp32_model = _dummy_model(activation_dtype="fp32", heads=12)
    fp32_res = recurrent.linear(
        prefix="l0", plan=fp32_plan, views=views, stage="prefill", deps="in0",
        model=fp32_model, parallel=ParallelSpec(tp=1, pcp=1), quant=fp32_model.quant,
        mode="prefill", padded_tokens=4, policy=None, runtime=_dummy_runtime(),
    )
    fp32_gate = next(op for op in fp32_res.ops if op.op_id.endswith(".delta_gates"))
    assert fp32_gate.recipe != GATING
