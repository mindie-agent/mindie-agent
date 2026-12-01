# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""GDN work, state traffic and roofline regressions through the canonical registry."""

from dataclasses import replace
from math import isfinite

import pytest
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.evaluator import evaluate_plan
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir import ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_linkage import (
    SpeculativeStepContract,
    StreamOverlapContract,
    TensorPortContract,
)
from mindie_agent.sim.ir.leaf_specs import GdnParams, RecoverSsmParams, RecurrentKernelSpec
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.prediction.operators.linear_attention import LINEAR_ATTENTION_DESCRIPTOR
from mindie_agent.sim.schema.step import StepRequest


@pytest.fixture(scope="module", params=("A2", "A3", "A5"))
def pipeline(request):
    registry = DefaultLeafFamilyRegistry((LINEAR_ATTENTION_DESCRIPTOR,))
    case = compose_case("qwen3-32b", request.param, layers=1, prompt_tokens=16, output_tokens=2)
    spine = CanonicalOriginSpine(case, leaf_registry=registry)
    step = StepRequest("decode", context=16, scope="model")
    env = spine.resolve_environment(step)
    graph = spine.build_logical_graph(step, env)
    plan = spine.compile_physical_plan(graph, env.hardware)
    execution = spine._physical[plan.physical_plan_sha256]
    return spine, graph, plan, execution, registry


def _op(spec, *, implementation="vllm_ascend_gdn_decode", flags=(), ports=()):
    abi = ResolvedAbiCapability(
        implementation,
        "GatedDeltaRule",
        True,
        None,
        "aclnn",
        "caller",
        None,
        active_feature_flags=frozenset(flags),
    )
    return PhysicalKernelOp(
        (0, 0, 0, "gdn"),
        (),
        "linear_attention",
        abi,
        (),
        (),
        spec,
        0,
        None,
        0,
        "eager",
        (),
        (),
        input_ports=ports,
        stream_overlap=StreamOverlapContract(0, "compute_main"),
    )


def _program(op, pipeline):
    spine, _, plan, _, _ = pipeline
    return spine.lower_kernel(op, plan.hardware_env).source


def _evaluate(op, pipeline):
    spine, graph, base, execution, registry = pipeline
    plan = replace(base, kernels_by_rank=((0, (op,)),), persistent_buffers=())
    result = evaluate_plan(
        plan,
        graph,
        execution.case,
        execution.rewritten,
        "model",
        primitives=spine.primitives,
        primitive_table=spine.primitive_table,
        registry=registry,
        lower=spine.lower_kernel,
    )
    (receipt,) = result.kernels
    assert result.summary.l_star_step_us <= result.summary.step_span_us
    return receipt


@pytest.mark.parametrize("dtype", ("bf16", "fp16", "w8a8", "fp8", "mxfp4"))
@pytest.mark.parametrize("variant", ("gdn_decode", "gdn_prefill_chunk64"))
def test_directional_roofline_conservation(pipeline, dtype, variant):
    decode = variant == "gdn_decode"
    spec = RecurrentKernelSpec(
        variant=variant,
        lengths=(2, 0, 1) if decode else (130, 33),
        dtype=dtype,
        gdn=GdnParams(1, 1, 2, 32, 48),
        has_initial_state=(True, False, False) if decode else (),
    )
    op = _op(
        spec,
        implementation="vllm_ascend_gdn_decode"
        if decode
        else "gdn_prefill_fla_chunk64_external_qk_kv",
    )
    program = _program(op, pipeline)
    receipt = _evaluate(op, pipeline)
    hw = pipeline[2].hardware_env
    work = program.total_work
    assert receipt.traffic_basis == "executed_leaf"
    assert receipt.issued_work == work
    assert receipt.l_star_us <= receipt.duration_us
    assert program.lineage.theoretical_bound.l_star_us <= receipt.duration_us
    assert receipt.compute_ops == work.total_aic_flops
    assert receipt.vector_ops == work.total_aiv_ops
    assert receipt.hbm_read_bytes == work.hbm_read_bytes == program.memory_delta.hbm_read_bytes
    assert receipt.hbm_write_bytes == work.hbm_write_bytes == program.memory_delta.hbm_write_bytes
    assert receipt.l2_hit_bytes == program.memory_delta.l2_hit_bytes == 0
    assert receipt.link_bytes == receipt.link_util == work.hccl_bytes == 0
    assert receipt.fabric_tier == "none"
    for value in (receipt.mfu, receipt.vec_mfu, receipt.mbu, receipt.read_mbu, receipt.write_mbu):
        assert isfinite(value) and 0 <= value <= 1
    assert receipt.vec_mfu == pytest.approx(
        work.vector_time_us(dict(hw.vector_peaks_tflops)) / receipt.duration_us
    )
    cube_us = sum(
        flops / (1e6 * hw.native_cube_peak_tflops(precision)) for precision, flops in work.aic_flops
    )
    assert receipt.mfu == pytest.approx(cube_us / receipt.duration_us)
    assert receipt.read_mbu == pytest.approx(
        receipt.hbm_read_bytes / (1e3 * hw.microarch.hbm_read_gbps * receipt.duration_us)
    )
    assert receipt.write_mbu == pytest.approx(
        receipt.hbm_write_bytes / (1e3 * hw.microarch.hbm_write_gbps * receipt.duration_us)
    )
    alpha = hw.microarch.hbm_rw_alpha
    assert receipt.mbu == pytest.approx(
        max(
            receipt.read_mbu + alpha * receipt.write_mbu,
            receipt.write_mbu + alpha * receipt.read_mbu,
        )
    )
    assert work.fixpipe_bytes == sum(
        stage.work.fixpipe_bytes * n for stage, n in program.stage_runs()
    )
    assert (work.fixpipe_bytes > 0) == (not decode)
    assert program.use_c11_wave_accel == (not decode)


def test_h1_2_01_state_precision_and_padding(pipeline):
    spec = RecurrentKernelSpec(
        lengths=(2, 1, 4, 0),
        cache_indices=(5, None, -1, None),
        has_initial_state=(True, False, True, True),
        gdn=GdnParams(1, 1, 2, 16, 16),
    )
    fp32 = _program(_op(spec), pipeline)
    bf16 = _program(_op(replace(spec, state_dtype="bf16")), pipeline)
    assert (
        fp32.total_work.hbm_read_bytes == 3 * (2 * (2 * 16 + 16) * 2 + 2 * (4 + 2)) + 2 * 16**2 * 4
    )
    assert fp32.total_work.hbm_write_bytes == 3 * (2 * 16 * 2 + 2 * 16**2 * 4)
    assert fp32.total_work.hbm_read_bytes - bf16.total_work.hbm_read_bytes == 2 * 16**2 * 2
    assert fp32.total_work.hbm_write_bytes - bf16.total_work.hbm_write_bytes == 3 * 2 * 16**2 * 2


@pytest.mark.parametrize("prefix_cache", (False, True))
def test_h1_2_05_ff06_ff22_ff28_compact_record(pipeline, prefix_cache):
    step = SpeculativeStepContract(
        "mtp",
        "target_verify",
        8,
        9,
        4,
        9,
        5,
        recover_ssm_enabled=True,
        mrv2_aligned_ssm_copy=prefix_cache,
    )
    recover = RecoverSsmParams(64, align_mode="mrv2_aligned" if prefix_cache else "none")
    spec = RecurrentKernelSpec(
        variant="recover_ssm_verify",
        lengths=(8, 1),
        gdn=GdnParams(1, 1, 2, 16, 16),
        speculative=step,
        recover_ssm=recover,
    )
    plain = _op(spec, flags=("fused_recover_ssm",))
    wy = _op(spec, flags=("fused_recover_ssm", "wy_cube_speculative_verify"))
    plain_work = _program(plain, pipeline)
    wy_work = _program(wy, pipeline)
    record = 2 * (16 + 16 + 1) * 4
    assert plain_work.memory_delta.persistent_delta_bytes == 64 * 9 * record
    assert plain_work.total_work.hbm_write_bytes == 8 * record + 2 * 16**2 * 4 + 9 * 2 * 16 * 2
    assert plain_work.total_work.total_aic_flops == plain_work.total_work.fixpipe_bytes == 0
    assert wy_work.total_work.total_aic_flops == 4 * 16**3 * 2
    assert wy_work.total_work.fixpipe_bytes == 2 * 16**2 * 2 * 4
    assert wy_work.total_work.hbm_write_bytes == plain_work.total_work.hbm_write_bytes
    receipt = _evaluate(wy, pipeline)
    assert receipt.active_feature_flags == wy.abi_binding.active_feature_flags
    assert receipt.l_star_us <= receipt.duration_us
    with pytest.raises(ValueError, match="alignment_mismatch"):
        _program(
            replace(
                plain,
                spec=replace(
                    spec, speculative=replace(step, mrv2_aligned_ssm_copy=not prefix_cache)
                ),
            ),
            pipeline,
        )
    with pytest.raises(ValueError, match="requires_recover_ssm_contract"):
        _program(
            replace(
                plain, spec=replace(spec, speculative=replace(step, recover_ssm_enabled=False))
            ),
            pipeline,
        )


def test_chunk32_rebind_changes_work(pipeline):
    base = RecurrentKernelSpec(
        variant="gdn_prefill_chunk64", lengths=(97,), gdn=GdnParams(1, 1, 2, 128, 128)
    )
    chunk32 = replace(
        base, variant="gdn_prefill_chunk32", gdn=replace(base.gdn, chunk_size=32, bt=32)
    )
    op = _op(chunk32, implementation="gdn_prefill_arch35", flags=("gdn_chunk32_prefill",))
    with pytest.raises(ValueError, match="chunk_binding_mismatch"):
        _program(
            replace(op, abi_binding=replace(op.abi_binding, active_feature_flags=frozenset())),
            pipeline,
        )
    if pipeline[2].hardware_env.soc_arch != "A5":
        with pytest.raises(ValueError, match="chunk_binding_mismatch"):
            _program(op, pipeline)
        return
    work32 = _program(op, pipeline).total_work
    work64 = _program(
        _op(base, implementation="gdn_prefill_fla_chunk64_external_qk_kv"), pipeline
    ).total_work
    assert work32.total_aic_flops != work64.total_aic_flops
    assert work32.fixpipe_bytes != work64.fixpipe_bytes
    assert work32.total_hbm_bytes == work64.total_hbm_bytes
    receipt = _evaluate(op, pipeline)
    assert receipt.l_star_us <= receipt.duration_us


def test_ff18_retired_gate_switches_and_resident_gate_order(pipeline):
    spec = RecurrentKernelSpec(lengths=(2,), gdn=GdnParams(1, 1, 4, 32, 32))
    gate = TensorPortContract("gate", "ND", "fp32", (2, 4), (2, 4), 32, 32, onchip_ub_resident=True)
    binding = _op(spec, ports=(gate,))
    base = _program(_op(spec), pipeline)
    resident = _program(binding, pipeline)
    assert base.total_work.hbm_read_bytes - resident.total_work.hbm_read_bytes == 32
    assert base.total_work.total_aiv_ops == resident.total_work.total_aiv_ops
    for flag in ("gdn_strided_gate_zero_copy", "in_kernel_gdn_decode_gate", "recoverssm_gdn"):
        assert pipeline[-1].feature_owner(flag) is None
        bad = replace(
            binding,
            abi_binding=replace(binding.abi_binding, active_feature_flags=frozenset({flag})),
        )
        with pytest.raises(ValueError, match="leaf_feature_ownership_mismatch"):
            _program(bad, pipeline)
