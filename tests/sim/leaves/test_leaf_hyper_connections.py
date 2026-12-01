# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


from dataclasses import replace
from math import isfinite

import pytest
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.evaluator import evaluate_plan
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import (
    AttnResParams,
    EngramGateParams,
    HyperConnKernelSpec,
    MhcParams,
    TextGatedResidualParams,
)
from mindie_agent.sim.prediction.operators.hyper_connections import (
    HYPER_CONNECTIONS_DESCRIPTOR,
    family_attnres,
)
from mindie_agent.sim.prediction.operators.hyper_connections.native_fusion import (
    _check_required_roles,
)
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import StepRequest


@pytest.fixture(scope="module")
def execution():
    case = compose_case("qwen3-32b", "A3", tp=2, layers=1, prompt_tokens=16, output_tokens=2)
    registry = DefaultLeafFamilyRegistry((HYPER_CONNECTIONS_DESCRIPTOR,))
    spine = CanonicalOriginSpine(case, leaf_registry=registry)
    request = StepRequest("decode", context=16, scope="model")
    environment = spine.resolve_environment(request)
    graph = spine.build_logical_graph(request, environment)
    plan = spine.compile_physical_plan(graph, environment.hardware)
    state = spine._physical[plan.physical_plan_sha256]
    return spine, plan, state


def _kernel(plan, spec, *, implementation="hyper_connections_composite", flags=frozenset()):
    _, (template, *_) = plan.kernels_by_rank[0]
    abi = replace(template.abi_binding, implementation_id=implementation, active_feature_flags=flags)
    return replace(template, family="hyper_connections", spec=spec, abi_binding=abi, hccl_group=None,
                   data_deps=(), control_deps=(), declared_work=ResourceWorkTerms(), capture_eligibility=None)


def _evaluate(execution, hw, op):
    spine, plan, state = execution
    plan = replace(plan, hardware_env=hw, kernels_by_rank=((op.occurrence_key[2], (op,)),))
    result = evaluate_plan(plan, state.logical, state.case, state.rewritten, "model", primitives=None,
                           primitive_table=None, registry=spine.leaf_registry, lower=spine.lower_kernel)
    receipt, = result.kernels
    return receipt


@pytest.mark.parametrize("sku", ["Ascend910B4", "Ascend910_9362", "Ascend950DT_9582"])
@pytest.mark.parametrize("dtype", ["bf16", "fp16", "w8a8", "fp8", "mxfp4"])
def test_split_k_projection_conserves_precision_work_and_directional_traffic(execution, sku, dtype):
    spine, plan, _ = execution
    hw = resolve_hardware_env(sku)
    op = _kernel(plan, HyperConnKernelSpec(tokens=3, hidden_size=512, dtype=dtype,
                                          mhc=MhcParams(4, sinkhorn_iters=20, split_k=2)))
    program = spine.lower_kernel(op, hw).source
    result = _evaluate(execution, hw, op)
    precision, flops = program.total_work.aic_flops[0]
    expected_precision = {"bf16": "bf16", "fp16": "fp16", "w8a8": "int8", "fp8": "fp8_e4m3", "mxfp4": "mxfp4"}
    assert precision == ("bf16" if hw.soc_arch != "A5" and dtype in {"fp8", "mxfp4"} else expected_precision[dtype])
    assert flops == result.compute_ops == 2 * 3 * 512 * 4 * 24
    assert result.issued_work == program.total_work
    assert result.issued_work.fixpipe_bytes == 600 + (-600 % hw.microarch.l2_sector_bytes)
    assert result.hbm_read_bytes == program.memory_delta.hbm_read_bytes
    assert result.hbm_write_bytes == program.memory_delta.hbm_write_bytes
    assert result.l2_hit_bytes == program.memory_delta.l2_hit_bytes
    assert result.l2_hit_bytes == (result.issued_work.fixpipe_bytes if "l2" in dict(hw.microarch.pipe_rates_per_s) else 0)
    assert result.traffic_basis == "executed_leaf"
    assert result.link_bytes == result.link_util == 0
    assert result.fabric_tier == "none"
    assert result.mfu == pytest.approx(flops / (hw.native_cube_peak_tflops(precision) * 1e6 * result.duration_us))
    assert result.vec_mfu == pytest.approx(program.total_work.vector_time_us(dict(hw.vector_peaks_tflops)) / result.duration_us)
    arch = hw.microarch
    read = result.hbm_read_bytes / (arch.hbm_read_gbps * 1000 * result.duration_us)
    write = result.hbm_write_bytes / (arch.hbm_write_gbps * 1000 * result.duration_us)
    assert result.read_mbu == pytest.approx(read)
    assert result.write_mbu == pytest.approx(write)
    assert result.mbu == pytest.approx(max(read + arch.hbm_rw_alpha * write, write + arch.hbm_rw_alpha * read))
    assert all(isfinite(x) and 0 <= x <= 1 for x in (result.mfu, result.vec_mfu, result.mbu, result.link_util))
    assert 0 < result.l_star_us <= result.duration_us


def test_attn_res_prefix_fusion_elides_materialization_from_typed_flag(execution):
    spine, plan, _ = execution
    hw = plan.hardware_env
    spec = HyperConnKernelSpec(variant="attn_res_prefix", tokens=2, hidden_size=128,
                               attn_res=AttnResParams(8, 3, fuse_add=True, output_norm=True, cached_rows=3))
    flag = "attn_res_prefix_fusion"
    off = _kernel(plan, spec, implementation="attn_res_prefix_composite")
    on = replace(off, abi_binding=replace(off.abi_binding, active_feature_flags=frozenset({flag})))
    off_program, on_program = (spine.lower_kernel(op, hw).source for op in (off, on))
    assert spine.leaf_registry.feature_owner(flag) is HYPER_CONNECTIONS_DESCRIPTOR
    assert len(on_program.stages) < len(off_program.stages)
    assert on_program.total_work.aiv_ops == off_program.total_work.aiv_ops > 0
    assert on_program.memory_delta.workspace_peak_bytes == 0 < off_program.memory_delta.workspace_peak_bytes
    on_receipt, off_receipt = (_evaluate(execution, hw, op) for op in (on, off))
    assert on_receipt.active_feature_flags == {flag}
    assert on_receipt.hbm_write_bytes < off_receipt.hbm_write_bytes
    assert 0 < on_receipt.l_star_us <= on_receipt.duration_us < off_receipt.duration_us


@pytest.mark.parametrize(("spec", "cube", "vector"), [
    (HyperConnKernelSpec(variant="mhc_post_mix", tokens=2, hidden_size=128, mhc=MhcParams(4)), 0, 9216),
    (HyperConnKernelSpec(variant="mhc_sinkhorn", tokens=1, hidden_size=128, mhc=MhcParams(4)), 0, 1095),
    (HyperConnKernelSpec(variant="engram_gate", tokens=2, hidden_size=128,
                         engram_gate=EngramGateParams(1, 64, 2)), 0, 5192),
    (HyperConnKernelSpec(variant="text_gated_residual", tokens=1, hidden_size=128,
                         text_gated=TextGatedResidualParams(4, 512, 64)), 135168, 5472),
])
def test_variant_work_is_conserved(execution, spec, cube, vector):
    _, plan, _ = execution
    result = _evaluate(execution, plan.hardware_env, _kernel(plan, spec))
    assert (result.compute_ops, result.vector_ops) == (cube, vector)
    assert result.hbm_read_bytes > result.hbm_write_bytes > 0
    assert result.l_star_us <= result.duration_us


def test_idle_ep_rank_preserves_routed_work_and_omits_local_prolog(execution):
    spine, plan, _ = execution
    roles = {"hc_pre", "hc_post", "situ_quant", "mla_prolog", "grouped_gate_up_situ_quant"}
    _check_required_roles(roles, {"grouped_gate_up_situ_quant"}, (), (), 0)
    with pytest.raises(ModelingError, match="roles_unmatched:grouped_gate_up_situ_quant$"):
        _check_required_roles(roles, set(), (), (), 0)
    with pytest.raises(ModelingError, match="roles_unmatched:mla_prolog$"):
        _check_required_roles(roles, roles - {"mla_prolog"}, (), (), 1)
    op = _kernel(plan, HyperConnKernelSpec(tokens=0))
    program = spine.lower_kernel(op, plan.hardware_env).source
    assert program.total_work == ResourceWorkTerms()
    assert program.stages == program.sync_edges == ()
    receipt = _evaluate(execution, plan.hardware_env, op)
    assert receipt.l_star_us == receipt.compute_ops == receipt.hbm_total_bytes == receipt.link_bytes == 0


def test_explicit_attn_res_binding_respects_caller_exclusion():
    runtime = Software(
        kernels={"lowerings": {"attention_residual": family_attnres.IMPLEMENTATION}},
        metadata=(("feature_track_report", {"explicit_excluded": ("attn_res_prefix_fusion",)}),),
    )
    assert family_attnres.selection(runtime) is None
    assert family_attnres.selection(replace(runtime, metadata=())) == {"optimize_prefill": False}


def test_tilekernels_postprocess_consumes_split_partials_without_cube(execution):
    spine, plan, _ = execution
    hw = resolve_hardware_env("Ascend950DT_9582")
    tokens, hidden, splits = 5, 4096, 16
    spec = HyperConnKernelSpec(tokens=tokens, hidden_size=hidden, mhc=MhcParams(4, split_k=splits))
    op = _kernel(plan, spec, implementation="tilekernels.mhc_pre_big_fuse_fwd")
    program = spine.lower_kernel(op, hw).source
    assert sum(a.logical_bytes for a in program.stages[0].hbm_accesses) == 100 * splits * tokens
    assert sum(a.logical_bytes for a in program.stages[-1].hbm_accesses) == (80 + 2 * hidden) * tokens
    receipt = _evaluate(execution, hw, op)
    assert receipt.compute_ops == receipt.issued_work.fixpipe_bytes == 0
    assert 0 < receipt.l_star_us <= receipt.duration_us
