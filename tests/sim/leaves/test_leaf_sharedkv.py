# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared-KV typed geometry, directional traffic, and replay conservation."""

from dataclasses import replace
from math import isfinite

import pytest
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.evaluator import evaluate_plan
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, SharedKvParams
from mindie_agent.sim.prediction.operators.sharedkv.leaf import (
    ANALYTIC_IMPLEMENTATION,
    SCFA_IMPLEMENTATION,
    SHAREDKV_DESCRIPTOR,
)
from mindie_agent.sim.schema.step import StepRequest

pytestmark = pytest.mark.tier0


@pytest.fixture(scope="module")
def pipeline():
    case = compose_case("qwen3-32b", "Ascend910_9362", layers=1, prompt_tokens=16, output_tokens=2)
    registry = DefaultLeafFamilyRegistry((SHAREDKV_DESCRIPTOR,))
    spine = CanonicalOriginSpine(case, leaf_registry=registry)
    step = StepRequest("prefill", scope="model")
    env = spine.resolve_environment(step)
    graph = spine.build_logical_graph(step, env)
    plan = spine.compile_physical_plan(graph, env.hardware)
    return spine, graph, plan


def _op(plan, *, dtype="bf16", scratch="offchip", sequence=(1, 8), ratio=2,
        implementation=SCFA_IMPLEMENTATION):
    _, ops = plan.kernels_by_rank[0]
    base = ops[0]
    abi = replace(base.abi_binding, implementation_id=implementation, aclnn_symbol="SparseAttnSharedkv",
                  active_feature_flags=frozenset())
    spec = AttentionKernelSpec(variant="sharedkv", phase="prefill", query_tokens=sequence[0],
                               num_q_heads=8, head_dim=512, v_head_dim=512, sequences=(sequence,),
                               window_size=4, kv_dtype=dtype, query_dtype=dtype, output_dtype=dtype,
                               sharedkv=SharedKvParams(4, 4, 1, scratch_policy=scratch, cmp_ratio=ratio))
    return replace(base, family="sharedkv", abi_binding=abi, spec=spec, data_deps=(), control_deps=(),
                   input_ports=(), output_ports=(), stream_overlap=None, workspace_bytes=0)


def _evaluate(pipeline, op, *, hw=None):
    spine, graph, plan = pipeline
    execution = spine._physical[plan.physical_plan_sha256]
    plan = replace(plan, hardware_env=plan.hardware_env if hw is None else hw,
                   kernels_by_rank=((op.occurrence_key[2], (op,)),))
    return evaluate_plan(plan, graph, execution.case, execution.rewritten, "model",
                         primitives=spine.primitives, primitive_table=spine.primitive_table,
                         registry=spine.leaf_registry, lower=spine.lower_kernel)


def _with_l2(hw):
    # Bind the calibrated P05 rate to the L2 row required by typed replay.
    l2_rate = hw.primitive_band("P05_l2_residency_reuse", "l2_die_bytes_per_s")
    assert l2_rate is not None
    rates = dict(hw.microarch.pipe_rates_per_s)
    rates["l2"] = l2_rate
    return replace(hw, microarch=replace(hw.microarch, pipe_rates_per_s=tuple(sorted(rates.items()))))


@pytest.mark.parametrize(("scratch", "read", "write", "hits"), [
    ("offchip", 88_288, 97_280, 0),
    ("resident", 28_768, 8_192, 148_608),
])
def test_scfa_exact_work_and_roofline(pipeline, scratch, read, write, hits):
    _, _, plan = pipeline
    op = _op(plan, scratch=scratch)
    hw = _with_l2(plan.hardware_env) if scratch == "resident" else plan.hardware_env
    program = SHAREDKV_DESCRIPTOR.kernel.build_program(op, hw)
    assert program.total_work.aic_flops == (("bf16", 1_048_576),)
    assert program.total_work.aiv_ops_by_dtype == (("fp32", 25_504),)
    assert program.total_work.fixpipe_bytes == 67_584
    assert program.memory_delta.l2_hit_bytes == hits
    assert program.memory_delta.l2_miss_bytes == read + write
    assert sum(stage.work.total_aic_flops * count for stage, count in program.stage_runs()) == 1_048_576
    assert sum(access.aligned_bytes * count for stage, count in program.stage_runs()
               for access in stage.hbm_accesses if access.copy_pipe == "fixpipe") == 67_584
    row, = _evaluate(pipeline, op, hw=hw).kernels
    assert (row.hbm_read_bytes, row.hbm_write_bytes, row.l2_hit_bytes, row.link_bytes) == (read, write, hits, 0)
    assert row.issued_work.fixpipe_bytes == 67_584
    assert row.link_util == 0
    assert row.fabric_tier == "none"
    assert program.lineage.theoretical_bound.l_star_us <= row.l_star_us <= row.duration_us
    assert row.mfu == pytest.approx(1_048_576 / (hw.native_cube_peak_tflops("bf16") * 1e6 * row.duration_us))
    vec_us = program.total_work.vector_time_us(dict(hw.vector_peaks_tflops))
    assert row.vec_mfu == pytest.approx(vec_us / row.duration_us)
    assert row.read_mbu == pytest.approx(read / (hw.microarch.hbm_read_gbps * 1_000 * row.duration_us))
    assert row.write_mbu == pytest.approx(write / (hw.microarch.hbm_write_gbps * 1_000 * row.duration_us))
    alpha = hw.microarch.hbm_rw_alpha
    assert row.mbu == pytest.approx(max(row.read_mbu + alpha * row.write_mbu, row.write_mbu + alpha * row.read_mbu))
    assert row.l2_hit_bytes / (row.hbm_total_bytes + row.l2_hit_bytes) == pytest.approx(hits / 185_568)


def test_ff18_uses_typed_geometry_and_program_lineage(pipeline):
    _, _, plan = pipeline
    op = _op(plan, ratio=4.5, sequence=(1, 8))
    changed = replace(op, spec=replace(op.spec, sharedkv=replace(op.spec.sharedkv, cmp_ratio=9.5)))
    program = SHAREDKV_DESCRIPTOR.kernel.build_program(op, plan.hardware_env)
    no_selection = SHAREDKV_DESCRIPTOR.kernel.build_program(changed, plan.hardware_env)
    assert program.total_work.total_aic_flops == 2 * no_selection.total_work.total_aic_flops
    assert program.implementation_id == op.abi_binding.implementation_id
    assert program.lineage.source_logical_ids == op.source_logical_ids
    assert program.emitted_ports == op.output_ports
    assert [wave.owner_cores for branch in program.branches for wave in branch.tile_waves] == [(0,)]
    assert _evaluate(pipeline, changed).kernels[0].compute_ops == no_selection.total_work.total_aic_flops
    with pytest.raises(ValueError, match="sharedkv_requires_local_sequence_lengths"):
        SHAREDKV_DESCRIPTOR.kernel.build_program(replace(op, spec=replace(op.spec, sequences=())), plan.hardware_env)


@pytest.mark.parametrize(("sku", "dtype", "precision"), [
    ("A2", "bf16", "bf16"), ("A2", "w8a8", "int8"), ("A3", "fp16", "fp16"),
    ("A3", "w8a8", "int8"), ("A5", "fp8", "fp8_e4m3"), ("A5", "mxfp4", "mxfp4"),
])
def test_law1_across_native_precisions(pipeline, sku, dtype, precision):
    _, _, plan = pipeline
    case = compose_case("qwen3-32b", sku, layers=1, prompt_tokens=16, output_tokens=2)
    spine = CanonicalOriginSpine(case)
    hw = spine.resolve_environment(StepRequest("prefill", scope="model")).hardware
    op = _op(plan, dtype=dtype, sequence=(33, 130), implementation=ANALYTIC_IMPLEMENTATION)
    program = SHAREDKV_DESCRIPTOR.kernel.build_program(op, hw)
    assert program.total_work.aic_flops[0][0] == precision
    row, = _evaluate(pipeline, op, hw=hw).kernels
    assert row.l_star_us <= row.duration_us
    assert all(isfinite(x) and 0 <= x <= 1 for x in (row.mfu, row.vec_mfu, row.mbu, row.link_util))


def test_saturated_query_geometry_has_bounded_stage_descriptors(pipeline):
    _, _, plan = pipeline
    op = _op(plan, sequence=(100_000, 101_000))
    program = SHAREDKV_DESCRIPTOR.kernel.build_program(op, plan.hardware_env)
    assert len(tuple(program.stage_runs())) <= len(program.branches) * 32
    assert sum(wave.wave_repeats for branch in program.branches for wave in branch.tile_waves) == 100_000


def test_shared_prefix_is_loaded_once_per_group(pipeline):
    _, _, plan = pipeline
    hw = _with_l2(plan.hardware_env)
    op = _op(plan, ratio=1, implementation=ANALYTIC_IMPLEMENTATION)
    spec = replace(op.spec, batch_size=2, query_tokens=2, sequences=((1, 8), (1, 8)),
                   sharedkv=replace(op.spec.sharedkv, shared_batch_size=2))
    op = replace(op, spec=spec)
    program = SHAREDKV_DESCRIPTOR.kernel.build_program(op, hw)
    no_reuse = replace(op, spec=replace(spec, sharedkv=replace(spec.sharedkv, prefix_reuse_applied=False)))
    cold = SHAREDKV_DESCRIPTOR.kernel.build_program(no_reuse, hw)
    assert program.total_work.aic_flops == cold.total_work.aic_flops
    assert program.total_work.fixpipe_bytes == cold.total_work.fixpipe_bytes
    assert program.memory_delta.l2_working_set_bytes == 4_096
    assert program.memory_delta.l2_hit_bytes == 4 * 4_096
    assert cold.total_work.hbm_read_bytes - program.total_work.hbm_read_bytes == 3 * 4_096
    row, = _evaluate(pipeline, op, hw=hw).kernels
    assert row.l2_hit_bytes == 4 * 4_096
    assert row.l_star_us <= row.duration_us
