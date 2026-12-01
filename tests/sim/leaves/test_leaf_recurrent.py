# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Typed recurrent work and evaluated-receipt regressions."""

from dataclasses import replace
from functools import partial
from math import isfinite

import pytest
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.evaluator import evaluate_plan
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.feature_plan import (
    GraphCaptureFeatureConfig,
    ParallelShardingFeatureConfig,
)
from mindie_agent.sim.ir.leaf_linkage import SpeculativeStepContract
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import (
    CacheCommitKernelSpec,
    GdnParams,
    KdaParams,
    RecoverSsmParams,
    RecurrentKernelSpec,
)
from mindie_agent.sim.ir.physical_plan import HcclCommGroup
from mindie_agent.sim.model_catalog import load_model
from mindie_agent.sim.prediction.operators.recurrent.recurrent import linear
from mindie_agent.sim.prediction.operators.recurrent.state_program import RECURRENT_DESCRIPTOR
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView


@pytest.fixture(scope="module")
def compiled():
    registry = DefaultLeafFamilyRegistry((RECURRENT_DESCRIPTOR,))
    spine = CanonicalOriginSpine(compose_case("qwen3-32b", "A3", tp=2, layers=1), leaf_registry=registry)
    request = StepRequest("decode", context=16, scope="model")
    env = spine.resolve_environment(request)
    graph = spine.build_logical_graph(request, env)
    plan = spine.compile_physical_plan(graph, env.hardware)
    step = spine._physical[plan.physical_plan_sha256]
    return spine, graph, plan, step, registry


def _op(compiled, spec, implementation="recurrent_composite"):
    _, _, plan, _, _ = compiled
    rank, kernels = plan.kernels_by_rank[0]
    base = kernels[0]
    return replace(base, family="recurrent", spec=spec, occurrence_key=(0, 0, rank, "recurrence"),
                   abi_binding=replace(base.abi_binding, implementation_id=implementation,
                                       active_feature_flags=frozenset()),
                   data_deps=(), control_deps=(), capture_mode="eager", capture_eligibility=None,
                   declared_work=ResourceWorkTerms(), hccl_group=None)


def _program(compiled, spec, implementation="recurrent_composite"):
    op = _op(compiled, spec, implementation)
    hw = compiled[2].hardware_env
    return RECURRENT_DESCRIPTOR.kernel.build_program(op, hw)


def _prefill(**params):
    return RecurrentKernelSpec(variant="gdn_prefill_chunk64", lengths=(65,),
                               gdn=GdnParams(12, 12, 12, 128, 128, **params))


def _speculation(*, enabled=False, aligned=False):
    return SpeculativeStepContract("mtp", "cache_commit", 5, 6, 4, 6, 2,
                                   recover_ssm_enabled=enabled, mrv2_aligned_ssm_copy=aligned)


def test_fla_arch22_state_layout_and_external_qk_norm_h1_2_02(compiled):
    spec = _prefill()
    native = _program(compiled, spec, "gdn_prefill_fla_chunk64_external_qk_kv")
    ref = _program(compiled, spec)
    state = 12 * 128 * 128 * 4
    qk = 65 * 2 * 12 * 128 * 2
    assert native.total_work.hbm_read_bytes - ref.total_work.hbm_read_bytes == 2 * state + qk
    assert native.total_work.hbm_write_bytes - ref.total_work.hbm_write_bytes == 2 * state + qk
    assert [s.stage_id for s in native.stages][:2] == ["external_qk_l2norm", "initial_kv_state_transpose"]
    assert native.stages[-1].stage_id == "final_kv_state_transpose"


def test_mrv2_aligned_copy_independent_of_replay_h1_2_04(compiled):
    row = 524288 + 36864
    spec = CacheCommitKernelSpec(variant="ssm_state_commit", state_plane="ssm_state", row_bytes=row,
                                 slot_count=1, speculative=_speculation(aligned=True))
    physical = _program(compiled, spec, "ssm_state_commit")
    assert physical.total_work.hbm_read_bytes == row
    assert physical.total_work.hbm_write_bytes == row
    assert not _program(compiled, replace(spec, slot_count=0), "ssm_state_commit").stages
    assert not _program(compiled, replace(spec, speculative=_speculation()), "ssm_state_commit").stages


def test_interleaved_gdn_prefill_reshape_h1_2_07(compiled):
    spec = replace(_prefill(qkvz_ba_reshape=True), lengths=(1024,), gdn=GdnParams(4, 4, 8, 128, 128,
                                                                                  qkvz_ba_reshape=True))
    split, *_ = _program(compiled, spec).stages
    assert split.stage_id == "qkvz_ba_split_reshape"
    assert split.work.hbm_read_bytes == split.work.hbm_write_bytes == 6_324_224


def test_padded_kkt_and_masked_fp32_scores_h1_2_08(compiled):
    program = _program(compiled, _prefill())
    kkt = program.stages[0].work
    assert kkt.aic_flops == (("bf16", 25_165_824),)
    assert kkt.fixpipe_bytes == kkt.hbm_write_bytes == 199_680
    assert program.total_work.fixpipe_bytes == sum(stage.work.fixpipe_bytes for stage in program.stages)


def test_glm_kda_norm_stays_in_kernel_h1_2_09(compiled):
    params = KdaParams(8, 8, 128, 128, caller_variant="glm", use_qk_l2norm_in_kernel=True)
    spec = RecurrentKernelSpec(variant="kda_chunk_prefill", lengths=(1024,), kda=params)
    on = _program(compiled, spec)
    off = _program(compiled, replace(spec, kda=replace(params, use_qk_l2norm_in_kernel=False)))
    assert on.total_work.total_aiv_ops - off.total_work.total_aiv_ops == 10_485_760
    assert on.total_work.total_hbm_bytes == off.total_work.total_hbm_bytes


def test_kimi_prefill_selected_rows_h1_2_10(compiled):
    params = KdaParams(12, 12, 128, 128, caller_variant="kimi")
    spec = RecurrentKernelSpec(variant="kda_chunk_prefill", lengths=(64, 64, 0), kda=params,
                               cache_indices=(1, -1, 2), has_initial_state=(True, True, True))
    warm = _program(compiled, spec)
    cold = _program(compiled, replace(spec, has_initial_state=(False, True, True)))
    state = 12 * 128 * 128 * 4
    assert warm.total_work.hbm_read_bytes - cold.total_work.hbm_read_bytes == 2 * state
    assert warm.total_work.hbm_write_bytes - cold.total_work.hbm_write_bytes == state
    assert warm.stages[0].stage_id == "gather_selected_rows"
    assert warm.stages[-1].stage_id == cold.stages[-1].stage_id == "scatter_selected_rows"


def test_fused_recover_ssm_has_a_causal_on_off_delta(compiled):
    params = GdnParams(2, 2, 2, 64, 64)
    spec = RecurrentKernelSpec(variant="recover_ssm_verify", lengths=(6,), gdn=params,
                               speculative=_speculation(enabled=True), recover_ssm=RecoverSsmParams(2))
    on = _program(compiled, spec, "gdn_recoverssm_verify")
    off = _program(compiled, replace(spec, speculative=_speculation()), "gdn_recoverssm_verify")
    assert off.total_work.hbm_write_bytes - on.total_work.hbm_write_bytes == 5 * 32768 - 6 * 1032
    commit = replace(spec, variant="recover_ssm_commit", lengths=(4, 0))
    replay = _program(compiled, commit, "gdn_recoverssm_commit")
    assert replay.total_work.hbm_read_bytes == 32768 + 4 * 1032
    assert replay.total_work.hbm_write_bytes == 32768
    assert replay.total_work.total_aiv_ops == 2 * (4 + 1) * 8192 + 4 * 2 * 64 * 2
    assert not _program(compiled, replace(commit, speculative=_speculation()), "gdn_recoverssm_commit").stages


@pytest.mark.parametrize("sku", ("Ascend910B4", "Ascend910_9362", "Ascend950DT_9582"))
@pytest.mark.parametrize("dtype", ("bf16", "fp16", "w8a8", "fp8", "mxfp4"))
def test_evaluated_directional_and_precision_conservation(compiled, sku, dtype):
    spine, graph, plan, step, registry = compiled
    spec = replace(_prefill(), dtype=dtype)
    op = _op(compiled, spec)
    hw = resolve_hardware_env(sku)
    plan = replace(plan, hardware_env=hw, kernels_by_rank=((op.occurrence_key[2], (op,)),))
    receipt, = evaluate_plan(plan, graph, step.case, step.rewritten, "model", primitives=spine.primitives,
                             primitive_table=spine.primitive_table, registry=registry,
                             lower=partial(spine.lower_kernel, registry=registry)).kernels
    work = receipt.issued_work
    assert receipt.traffic_basis == "executed_leaf"
    assert 0 < receipt.l_star_us <= receipt.duration_us
    assert work.fixpipe_bytes > 0
    assert receipt.hbm_read_bytes == work.hbm_read_bytes
    assert receipt.hbm_write_bytes == work.hbm_write_bytes
    expected_hits = 65 * 12 * (64 * 4 + (128 + 128) * 2) if sku == "Ascend950DT_9582" else 0
    assert receipt.l2_hit_bytes == work.l2_bytes == expected_hits
    l2_hit_ratio = receipt.l2_hit_bytes / (receipt.l2_hit_bytes + receipt.hbm_total_bytes)
    assert 0 <= l2_hit_ratio < 1
    assert receipt.link_util == 0
    assert receipt.mfu * receipt.duration_us == pytest.approx(
        sum(ops / (1e6 * hw.native_cube_peak_tflops(tag)) for tag, ops in work.aic_flops))
    for value in (receipt.mfu, receipt.vec_mfu, receipt.read_mbu, receipt.write_mbu, receipt.mbu):
        assert isfinite(value) and 0 < value <= 1


def test_explicit_peer_fabric_and_link_util(compiled):
    spine, graph, plan, step, registry = compiled
    op = _op(compiled, RecurrentKernelSpec(gdn=GdnParams(1, 1, 1, 64, 64)))
    group = HcclCommGroup("pcp", (0, 1), "HCCS", fabric_tier="d2d_intra_node", effective_rank_peak_gbps=80)
    op = replace(op, hccl_group=group, declared_work=ResourceWorkTerms(hccl_bytes=800_000))
    plan = replace(plan, kernels_by_rank=((op.occurrence_key[2], (op,)),))
    receipt, = evaluate_plan(plan, graph, step.case, step.rewritten, "model", primitives=spine.primitives,
                             primitive_table=spine.primitive_table, registry=registry,
                             lower=spine.lower_kernel).kernels
    assert receipt.fabric_tier == "d2d_intra_node"
    assert receipt.link_bytes == 800_000
    assert receipt.link_util * receipt.duration_us == pytest.approx(10)
    assert 0 < receipt.l_star_us <= receipt.duration_us



def test_kimi_pcp_exclusion_and_eager_sp_h1_2_06(compiled):
    model = load_model("kimi-k3")
    layer = next(layer for layer in model.layer_plans if layer.attention == "kda")
    source = compiled[2].feature_plan
    config = ParallelShardingFeatureConfig(sp_enabled=True, kda_pcp_head_sharding=True)
    plan = replace(source, parallel=config, capture=GraphCaptureFeatureConfig(raw_eager_baseline=True))
    parallel = ParallelSpec(tp=4, pcp=4)
    view = RequestView("r", 1024, 0, False, "prefill", global_q_len=4096)
    kwargs = dict(prefix="kda", plan=layer, views=(view,), stage=0, deps="input", model=model,
                  parallel=parallel, quant=model.quant, mode="prefill", padded_tokens=1024)
    enabled = {op.recipe: op for op in linear(**kwargs, feature_plan=plan).ops}
    disabled = {op.recipe: op for op in linear(**kwargs, feature_plan=replace(
        plan, parallel=replace(config, kda_pcp_head_sharding=False))).ops}
    ag, rs = enabled["kda_sp_allgather"], enabled["kda_sp_reduce_scatter"]
    assert (ag.family, rs.family) == ("allgather", "reduce_scatter")
    assert ag.link_bytes == rs.link_bytes == 3 * 256 * model.hidden_size * 2
    assert rs.local_shape == (256, model.hidden_size)
    assert "linear_reduce" not in enabled
    assert "kda_pcp_gather" not in disabled
    assert "linear_reduce" in disabled
