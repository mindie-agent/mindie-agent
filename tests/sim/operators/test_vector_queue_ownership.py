# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier 0 locks for M6c vector queue ownership, per-AIV P08 SwiGLU, MX tails, and row caps."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil
import pytest

from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.catalog.ops import vector_op
from mindie_agent.sim.prediction.network.cost import CostModel
from mindie_agent.sim.prediction.evaluation import ExecutionBindings
from mindie_agent.sim.prediction.execution.runner import Execution
from mindie_agent.sim.prediction.operators.vector import family_ascend_norm
from mindie_agent.sim.prediction.operators.vector.gated_activation import gated_activation
from mindie_agent.sim.prediction.operators.vector.vector_pipeline import (
    AIVTiledVectorAndGatherRecipe,
    _active_aiv_counts,
    _quantization_group_geometry,
)
from mindie_agent.sim.prediction.physical_recipe_registry import physical_family_bindings
from mindie_agent.sim.prediction.program.pipeline import PipelineProgram
from mindie_agent.sim.prediction.program.recipes import RecipeBook
from mindie_agent.sim.prediction.runtime.l2_residency import AdmissionMemoryView, admit_memory_ledger
from mindie_agent.sim.prediction.runtime.memory_physics import (
    AddressRun,
    AddressRunPlan,
    MemoryAccessPattern,
    ReuseKey,
)
from mindie_agent.sim.primitives.loader import load_primitives

pytestmark = pytest.mark.tier0

A3_SKU = "Ascend910_9362"
A5_SKU = "Ascend950DT_9582"


@dataclass(frozen=True)
class _DummyPlan:
    ffn_activation: str = "silu"
    swiglu_limit: float = 0.0
    swiglu_alpha: float = 1.0
    swiglu_beta: float = 0.0
    activation_situ_beta: float = 1.0
    activation_situ_linear_beta: float | None = None
    index: int = 0


def _simulate_op(sku: str, op, *, admission_memory_view=None):
    case = parse_case({
        "name": f"vec_lock_{sku}",
        "machine": {"backend": "ascend", "sku": sku, "count": 1},
        "model": {
            "name": "vec_lock", "layers": 1, "hidden_size": 5376, "num_heads": 32,
            "num_kv_heads": 8, "head_dim": 128, "intermediate_size": 14336, "vocab_size": 32000,
        },
        "runtime": {"parallel": {"tp": 1, "dp": 1, "pp": 1}},
        "workload": {"num_requests": 1, "prompt_len": 128, "output_tokens": 1},
    })
    pt = load_primitives(sku, require_calibrated=True)
    rb = RecipeBook(families=physical_family_bindings())
    bindings = ExecutionBindings.create(case, recipes=rb, primitive_table=pt)
    ex = Execution(case, CostModel(case), recipes=rb, bindings=bindings)
    if admission_memory_view is not None:
        ex.engine.attach_admission_memory_view(admission_memory_view)
        ex.admission_memory_view = admission_memory_view
    op_prep, recipe = ex.prepare(op)
    ctx = ex._context(op_prep, 0, "vec_lock", recipe=recipe)
    prog = recipe.lower(ctx)
    done = prog.start(ex.engine, "vec_lock", ex.engine.submit("start", latency=0.0))
    ex.engine.advance()
    return op_prep, recipe, ctx, prog, done.time * 1000.0, pt


def _make_int8_add_rmsnorm_quant(rows: int, width: int, dtype: str = "bf16"):
    elem_b = 2 if dtype in {"bf16", "fp16"} else 4
    raw = vector_op(
        op_id=f"dqv2_{rows}x{width}", deps=(), stage=0, layer=0, requests=(),
        elements=rows * width, ops_per_element=10, dtype=dtype, family="add_rmsnorm_quant",
        phase="prefill", recipe="add_rmsnorm_quant", shape=(rows, width),
        read_bytes_override=rows * width * 2 * elem_b + width * elem_b,
        write_bytes_override=rows * width * elem_b + rows * width + rows * 4,
        metadata=(
            ("norm_has_weight", True), ("output_format", "int8"),
            ("activation_group_size", width), ("activation_scale_format", "fp32"),
            ("activation_scale_shape", (rows,)), ("activation_scale_bytes", rows * 4),
        ),
    )
    return family_ascend_norm.lower_op(replace(raw, vector_ops=10 * rows * width + 2 * rows))[-1]


def test_arch35_int8_queue_ownership_and_no_slot3_promotion() -> None:
    op = _make_int8_add_rmsnorm_quant(32768, 5376, "bf16")
    op_prep, _recipe, ctx, prog, dur_us, _pt = _simulate_op(A5_SKU, op)
    ub_bytes = int(ctx.pool_capacities["ub"])

    meta = dict(op_prep.metadata)
    assert meta["arch35_regbase_kernel"] == "add_rms_norm_dynamic_quant_regbase_perf"
    q_depths = meta["arch35_queue_depths"]
    assert q_depths == {
        "inQueueX1": 1, "inQueueX2": 1, "inQueueGamma": 1,
        "outQueueX": 1, "outQueueY1": 2, "outQueueScale1": 2,
    }
    ledger = family_ascend_norm.select_arch35_int8_regbase_perf(
        op, is_arch35=True, ub_capacity_bytes=ub_bytes,
    )
    assert ledger is not None
    assert sum(ledger["stage_ops"].values()) == ledger["total_ops"]
    assert op_prep.vector_ops == float(ledger["total_ops"])

    stage_by_name = {st.name: st for st in prog.stages}
    assert "gamma_load" in stage_by_name
    pipe = stage_by_name["tiles"].program
    assert isinstance(pipe, PipelineProgram) and pipe.slots == 2
    tile_stages = {st.name: st for st in pipe.tile(0)}
    assert tile_stages["x_load"].previous == ("residual_store", "quant_div_cast")
    assert tile_stages["quant_div_cast"].previous_lags == (("quant_store", 2),)
    assert 1050.0 <= dur_us <= 1350.0

    # Oversized row that cannot fit hardware UB must not select regbase_perf.
    huge_op = _make_int8_add_rmsnorm_quant(64, 24576, "bf16")
    assert family_ascend_norm.select_arch35_int8_regbase_perf(
        huge_op, is_arch35=True, ub_capacity_bytes=ub_bytes,
    ) is None

    # Ordinary 3-phase norm with P01 service_caps stays at slots==2 (no L382 promotion to 3).
    norm_op = vector_op(
        op_id="rmsnorm_slots", deps=(), stage=0, layer=0, requests=(),
        elements=1024 * 5376, ops_per_element=5, dtype="bf16", family="rmsnorm",
        phase="prefill", recipe="rmsnorm", shape=(1024, 5376),
        read_bytes_override=1024 * 5376 * 2 + 5376 * 2,
        write_bytes_override=1024 * 5376 * 2 + 1024 * 4,
        metadata=(("norm_has_weight", True),),
    )
    _, _, norm_ctx, norm_prog, _, _ = _simulate_op(A5_SKU, norm_op)
    assert norm_ctx.service_caps
    norm_pipe = {st.name: st for st in norm_prog.stages}["tiles"].program
    assert isinstance(norm_pipe, PipelineProgram) and norm_pipe.slots == 2


def test_mx_group32_e8m0_tails_width_65_preserved() -> None:
    rows, width = 8, 65
    groups, padded, scale_shape = 3, 4, (8, 2, 2)
    raw = vector_op(
        op_id="mx_tail_65", deps=(), stage=0, layer=0, requests=(),
        elements=rows * width, ops_per_element=10, dtype="bf16", family="add_rmsnorm_quant",
        phase="prefill", recipe="add_rmsnorm_quant", shape=(rows, width),
        read_bytes_override=rows * width * 4 + width * 2,
        write_bytes_override=rows * width * 2 + rows * width + rows * padded,
        metadata=(
            ("norm_has_weight", True), ("output_format", "fp8_e4m3"),
            ("activation_group_size", 32), ("activation_scale_format", "fp8_e8m0"),
            ("activation_scale_shape", scale_shape), ("activation_scale_bytes", rows * padded),
        ),
    )
    mx_op = family_ascend_norm.lower_op(
        replace(raw, vector_ops=6 * rows * width + 4 * rows * width + 2 * rows * groups)
    )[-1]
    meta = dict(mx_op.metadata)

    assert meta["native_norm_kind"] == "AddRmsNormDynamicMxQuant"
    assert meta["native_norm_quant_groups"] == 3
    assert meta["native_norm_quant_padded_groups"] == 4
    assert meta["native_norm_quant_scale_shape"] == scale_shape
    assert _quantization_group_geometry(mx_op) == (rows, width, 32, 3, rows * 3)

    op_prep, _, ctx, _prog, dur_us, _ = _simulate_op(A5_SKU, mx_op)
    assert family_ascend_norm.select_arch35_int8_regbase_perf(
        mx_op, is_arch35=True, ub_capacity_bytes=int(ctx.pool_capacities["ub"]),
    ) is None
    assert "arch35_regbase_kernel" not in dict(op_prep.metadata)
    assert ctx.work[ctx.resource_names["hbm"]] == pytest.approx(mx_op.hbm_bytes)
    assert dur_us > 0.0


def test_swiglu_per_aiv_p08_and_single_p01_binding() -> None:
    op_full = gated_activation(
        plan=_DummyPlan(), op_id="swiglu_full", deps=(), rows=1024, width=4096,
        dtype="bf16", stage=0, requests=(), phase="prefill", recipe="swiglu",
    )
    meta = dict(op_full.metadata)
    assert "invocation_class" not in meta
    assert meta["vector_sfu_primitive"] == "P08_vec_sfu"

    _, recipe, ctx_full, _, _, pt = _simulate_op(A5_SKU, op_full)
    p01_rw21_ms = pt.cell("P01_datacopy").band("hbm_rw21_bytes_per_s").p50 / 1000.0
    p08_aiv_ms = pt.cell("P08_vec_sfu").band("vec_sfu_ops_per_s_per_aiv").p50 / 1000.0
    hbm_name, vec_name = ctx_full.resource_names["hbm"], ctx_full.resource_names["vector"]

    assert ctx_full.service_caps[hbm_name] == pytest.approx(p01_rw21_ms)
    assert ctx_full.service_caps[vec_name] == pytest.approx(64 * p08_aiv_ms)
    assert ctx_full.work[hbm_name] == pytest.approx(op_full.hbm_bytes)
    assert ctx_full.invocation_timing is not None

    rebound = recipe.bind_context(ctx_full)
    assert rebound.service_caps == ctx_full.service_caps and rebound.work == ctx_full.work

    op_one = gated_activation(
        plan=_DummyPlan(), op_id="swiglu_row1", deps=(), rows=1, width=4096,
        dtype="bf16", stage=0, requests=(), phase="prefill", recipe="swiglu",
    )
    _, _, ctx_one, _, _, _ = _simulate_op(A5_SKU, op_one)
    assert ctx_one.service_caps[vec_name] == pytest.approx(p08_aiv_ms)


def test_row_owned_aiv_launch_capping_and_exact_hbm_work() -> None:
    aiv = 64
    vec_caps: list[float] = []
    for rows in (1, aiv - 1, aiv, aiv + 1):
        op = vector_op(
            op_id=f"rms_r{rows}", deps=(), stage=0, layer=0, requests=(),
            elements=rows * 4096, ops_per_element=5, dtype="bf16", family="rmsnorm",
            phase="prefill", recipe="rmsnorm", shape=(rows, 4096),
            read_bytes_override=rows * 4096 * 2 + 4096 * 2,
            write_bytes_override=rows * 4096 * 2 + rows * 4,
            metadata=(("norm_has_weight", True),),
        )
        _, _, ctx, prog, _, _ = _simulate_op(A5_SKU, op)
        active, total = _active_aiv_counts(ctx, op, AIVTiledVectorAndGatherRecipe.submode(op))
        assert total == aiv and active == min(rows, aiv)
        assert ctx.work[ctx.resource_names["hbm"]] == pytest.approx(op.hbm_bytes)
        vec_caps.append(ctx.service_caps.get(ctx.resource_names["vector"], ctx.rates[ctx.resource_names["vector"]]))
        if rows == 1:
            assert all(not isinstance(st.program, PipelineProgram) for st in prog.stages)

    assert vec_caps[0] < vec_caps[1] < vec_caps[2]
    assert vec_caps[2] == pytest.approx(vec_caps[3])


def test_a3_large_add_rmsnorm_dqv2_control_non_regression() -> None:
    op = _make_int8_add_rmsnorm_quant(32768, 7168, "bf16")
    op_prep, _, ctx, _, dur_us, _ = _simulate_op(A3_SKU, op)
    assert family_ascend_norm.select_arch35_int8_regbase_perf(
        op, is_arch35=False, ub_capacity_bytes=int(ctx.pool_capacities["ub"]),
    ) is None
    assert "arch35_regbase_kernel" not in dict(op_prep.metadata)
    assert op_prep.vector_ops == pytest.approx(10 * 32768 * 7168 + 2 * 32768)
    assert ctx.work[ctx.resource_names["hbm"]] == pytest.approx(op.hbm_bytes)
    assert 0.93 <= (dur_us / 1818.54) <= 1.01


def _collect_stage_work(prog, resource_name: str) -> float:
    total = 0.0
    for st in prog.stages:
        total += float(st.work.get(resource_name, 0.0))
        sub = st.program
        if isinstance(sub, PipelineProgram):
            for idx in range(sub.count):
                total += sum(float(ts.work.get(resource_name, 0.0)) for ts in sub.tile(idx))
        elif sub is not None and hasattr(sub, "stages"):
            total += _collect_stage_work(sub, resource_name)
    return total


def test_regbase_row_partition_private_gamma_and_cache_ledger() -> None:
    width = 5376
    gamma_bytes = width * 2
    for rows, exp_used, exp_m_per_core, exp_last, exp_gamma_mte2 in (
        (65, 33, 2, 1, 354816),
        (128, 64, 2, 2, 688128),
        (193, 49, 4, 1, 49 * gamma_bytes),
    ):
        raw_op = _make_int8_add_rmsnorm_quant(rows, width, "bf16")
        op_prep, _, ctx, prog, _, _ = _simulate_op(A5_SKU, raw_op)
        active, total = _active_aiv_counts(ctx, op_prep, AIVTiledVectorAndGatherRecipe.submode(op_prep))
        native = ceil(rows / ceil(rows / total))
        assert active == native == exp_used

        meta = dict(op_prep.metadata)
        part = meta["arch35_regbase_partition"]
        assert part["m_per_core"] == exp_m_per_core
        assert part["used_core_num"] == exp_used
        assert part["m_last_core"] == exp_last

        mte2_name = ctx.resource_names["mte2_aiv"]
        hbm_name = ctx.resource_names["hbm"]
        gamma_stage = next(st for st in prog.stages if st.name == "gamma_load")
        assert gamma_stage.work[mte2_name] == pytest.approx(float(exp_gamma_mte2))
        assert gamma_stage.work[hbm_name] == pytest.approx(float(gamma_bytes))
        assert gamma_stage.placement[mte2_name] == tuple(range(exp_used))
        assert _collect_stage_work(prog, mte2_name) == pytest.approx(ctx.work[mte2_name])
        assert _collect_stage_work(prog, hbm_name) == pytest.approx(ctx.work[hbm_name])

    # Shared cache ledger controls DRAM misses for private gamma copies:
    # zero effective L2 misses on every launched AIV; warm L2 incurs zero gamma DRAM bytes.
    op65 = _make_int8_add_rmsnorm_quant(65, width, "bf16")
    zero_l2 = AdmissionMemoryView({0: 0}, arch_id="npu_arch_3510")
    _, _, ctx_zero, prog_zero, _, _ = _simulate_op(A5_SKU, op65, admission_memory_view=zero_l2)
    gamma_zero = next(st for st in prog_zero.stages if st.name == "gamma_load")
    assert gamma_zero.work[ctx_zero.resource_names["mte2_aiv"]] == pytest.approx(354816.0)
    assert gamma_zero.work[ctx_zero.resource_names["hbm"]] == pytest.approx(354816.0)

    warm_l2 = AdmissionMemoryView({0: 192 * 1024 * 1024}, arch_id="npu_arch_3510")
    pat = MemoryAccessPattern(
        f"{op65.op_id}:gamma", 0, 0, 0, "read", "mte2_aiv", gamma_bytes,
        AddressRunPlan((AddressRun(0, 1, gamma_bytes, gamma_bytes),)),
        reuse_key=ReuseKey(0, f"{op65.op_id}:gamma", 0, reuse_stream="arch35_regbase_gamma"),
    )
    admit_memory_ledger(pat, warm_l2, commit=True)
    _, _, ctx_warm, prog_warm, _, _ = _simulate_op(A5_SKU, op65, admission_memory_view=warm_l2)
    gamma_warm = next(st for st in prog_warm.stages if st.name == "gamma_load")
    assert gamma_warm.work[ctx_warm.resource_names["mte2_aiv"]] == pytest.approx(354816.0)
    assert float(gamma_warm.work.get(ctx_warm.resource_names["hbm"], 0.0)) == pytest.approx(0.0)


def test_disjoint_three_stage_streaming_preserves_hbm_ceiling() -> None:
    copy_op = vector_op(
        op_id="streaming_copy_cap", deps=(), stage=0, layer=0, requests=(),
        elements=65536 * 6144, ops_per_element=0, dtype="bf16", family="copy",
        phase="prefill", recipe="kv_b_split_copy", shape=(65536, 6144),
        read_bytes_override=65536 * 6144 * 2, write_bytes_override=65536 * 6144 * 2,
    )
    _, _, copy_ctx, copy_prog, copy_us, copy_pt = _simulate_op(A5_SKU, copy_op)
    copy_pipe = {st.name: st for st in copy_prog.stages}["tiles"].program
    assert isinstance(copy_pipe, PipelineProgram) and copy_pipe.slots == 3
    p01_rw11 = copy_pt.cell("P01_datacopy").band("hbm_rw11_bytes_per_s").p50
    exact_copy_us = copy_op.hbm_bytes / p01_rw11 * 1e6
    assert copy_us == pytest.approx(exact_copy_us, rel=0.01)

    swiglu_op = gated_activation(
        plan=_DummyPlan(), op_id="streaming_swiglu_cap", deps=(),
        rows=14336, width=25600, dtype="bf16", stage=0, requests=(), phase="prefill", recipe="swiglu",
    )
    _, _, sw_ctx, sw_prog, sw_us, sw_pt = _simulate_op(A3_SKU, swiglu_op)
    sw_pipe = {st.name: st for st in sw_prog.stages}["tiles"].program
    assert isinstance(sw_pipe, PipelineProgram) and sw_pipe.slots == 3
    p01_rw21 = sw_pt.cell("P01_datacopy").band("hbm_rw21_bytes_per_s").p50
    exact_sw_us = swiglu_op.hbm_bytes / p01_rw21 * 1e6
    assert sw_us >= exact_sw_us * 0.995
    assert sw_us <= exact_sw_us * 1.03

    # Coupled 2-pass reduction keeps slots==2 AND still obeys P01 HBM sustainable ceiling.
    norm_op = vector_op(
        op_id="coupled_norm_cap", deps=(), stage=0, layer=0, requests=(),
        elements=4096 * 5376, ops_per_element=5, dtype="bf16", family="rmsnorm",
        phase="prefill", recipe="rmsnorm", shape=(4096, 5376),
        read_bytes_override=4096 * 5376 * 2 + 5376 * 2,
        write_bytes_override=4096 * 5376 * 2 + 4096 * 4,
        metadata=(("norm_has_weight", True),),
    )
    _, _, norm_ctx, norm_prog, norm_us, norm_pt = _simulate_op(A5_SKU, norm_op)
    norm_pipe = {st.name: st for st in norm_prog.stages}["tiles"].program
    assert isinstance(norm_pipe, PipelineProgram) and norm_pipe.slots == 2
    exact_norm_us = norm_op.hbm_bytes / norm_pt.cell("P01_datacopy").band("hbm_rw11_bytes_per_s").p50 * 1e6
    assert norm_us >= exact_norm_us * 0.995


def test_regbase_gamma_repricing_preserves_zero_receipt_across_transitions() -> None:
    """Warm->cold, cold->warm->cold, repeated cold, and zero-MTE2 repricing match fresh cold per resource."""
    rows, width = 65, 5376
    gamma_bytes = width * 2
    op = _make_int8_add_rmsnorm_quant(rows, width, "bf16")
    warm_view = AdmissionMemoryView({0: 192 << 20}, arch_id="npu_arch_3510")
    tag = f"{op.op_id}:gamma"
    pat = MemoryAccessPattern(
        tag, 0, 0, 0, "read", "mte2_aiv", gamma_bytes,
        AddressRunPlan((AddressRun(0, 1, gamma_bytes, gamma_bytes),)),
        reuse_key=ReuseKey(0, tag, 0, reuse_stream="arch35_regbase_gamma"),
    )
    admit_memory_ledger(pat, warm_view, commit=True)

    fresh_cold, _, ctx_fresh, prog_fresh, _, _ = _simulate_op(A5_SKU, op)
    repeat_cold, _, _, prog_repeat, _, _ = _simulate_op(A5_SKU, fresh_cold)
    warm_from_raw, _, _, _, _, _ = _simulate_op(A5_SKU, op, admission_memory_view=warm_view)
    warm_to_cold, _, ctx_w2c, prog_w2c, _, _ = _simulate_op(A5_SKU, warm_from_raw)
    warm_from_cold, _, _, _, _, _ = _simulate_op(A5_SKU, fresh_cold, admission_memory_view=warm_view)
    cold_warm_cold, _, ctx_cwc, prog_cwc, _, _ = _simulate_op(A5_SKU, warm_from_cold)

    assert warm_from_raw.hbm_bytes == 2446340.0
    assert warm_from_cold.hbm_bytes == 2446340.0
    assert fresh_cold.hbm_bytes == 2457092.0
    assert dict(warm_from_raw.metadata)["arch35_regbase_gamma_hbm_bytes"] == 0.0

    hbm_name = ctx_fresh.resource_names["hbm"]
    mte2_name = ctx_fresh.resource_names["mte2_aiv"]
    for repriced, prog in (
        (repeat_cold, prog_repeat),
        (warm_to_cold, prog_w2c),
        (cold_warm_cold, prog_cwc),
    ):
        assert repriced.hbm_bytes == fresh_cold.hbm_bytes == 2457092.0
        assert repriced.mte2_bytes == fresh_cold.mte2_bytes
        assert repriced.mte3_bytes == fresh_cold.mte3_bytes
        assert repriced.vector_ops == fresh_cold.vector_ops
        assert _collect_stage_work(prog, hbm_name) == pytest.approx(fresh_cold.hbm_bytes)
        assert _collect_stage_work(prog, mte2_name) == pytest.approx(fresh_cold.mte2_bytes)

    # Identical missing-vs-zero semantics for MTE2: stored 0.0 prior gamma survives repricing.
    zero_meta = dict(warm_from_raw.metadata)
    zero_meta["arch35_regbase_gamma_mte2_bytes"] = 0.0
    zero_meta["arch35_regbase_gamma_hbm_bytes"] = 0.0
    zero_mte2_op = replace(
        warm_from_raw,
        mte2_bytes=fresh_cold.mte2_bytes - float(dict(fresh_cold.metadata)["arch35_regbase_gamma_mte2_bytes"]),
        metadata=tuple(zero_meta.items()),
    )
    re_zero_mte2, _, _, _, _, _ = _simulate_op(A5_SKU, zero_mte2_op)
    assert re_zero_mte2.mte2_bytes == fresh_cold.mte2_bytes
    assert re_zero_mte2.hbm_bytes == fresh_cold.hbm_bytes == 2457092.0
