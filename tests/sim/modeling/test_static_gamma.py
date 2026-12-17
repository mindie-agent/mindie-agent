# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Re-admit actual decode programs and verify parameter-only gamma substitution."""

from __future__ import annotations

import os
from dataclasses import replace

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.modeling.opportunity_engine import ModelingReplay, validate_replay_pair
from mindie_agent.sim.modeling.static_gamma import _edges, _prove, build_static_gamma_candidate
from mindie_agent.sim.prediction.operators.vector.leaf import VECTOR_DESCRIPTOR
from mindie_agent.sim.resolve.deployment import deployment_primitives
from mindie_agent.sim.spec import DecodeRequest
from tests.profiler.live_npu_bench_support import require_live_npu, visible_live_phy_ids
from tests.sim.modeling._helpers import build_modeling_spec, compile_modeling_step

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_WIDTH = 2048


def _resolve(batch=1, *, level=0, target="qwen3.6-35b-a3b", a3=False, layers=1):
    if a3:
        spec = build_modeling_spec(
            target,
            "Ascend910_9382",
            layers=layers,
            tp=2,
            dp=1,
            ep=2,
            quant="bf16",
            stack_pin=StackReleasePin.ASCEND_V0340RC1.value,
            admission_mode=_PROBE,
        )
        req = DecodeRequest(bs=batch, ctx=4096)
    else:
        spec = build_modeling_spec(
            target,
            "Ascend950DT_9582",
            layers=layers,
            tp=1,
            dp=2,
            ep=2,
            sp=False,
            concurrency=2 * batch,
            prompt_tokens=4096,
            output_tokens=8,
            quant="w8a8_mxfp8",
            fused_mc2=level,
            installed_providers=("cann_ops_transformer",),
            moe_comm_mode="dynamic",
            capture="full",
            multistream_shared_expert=False,
            stack_pin=StackReleasePin.ASCEND_NIGHTLY.value,
            admission_mode=_PROBE,
        )
        req = DecodeRequest(bs=batch, ctx=4096)
    compiled = compile_modeling_step(spec, req)
    built_graph = compiled.compiled.build_result
    spine = CanonicalOriginSpine(built_graph.deployment, primitive_table=Slot.of(deployment_primitives(built_graph.step.scenario)), resource_fusion=False)
    inv = spine.resolve_invocation(
        built_graph.request,
        environment=compiled.compiled.environment,
        program=compiled.verified_program,
        request_views=dict(built_graph.request.requests_by_replica),
        scenario=built_graph.deployment.contract,
    )
    return spine, inv


def _ops(plan):
    return {k.occurrence_key: k for _, group in plan.kernels_by_rank for k in group}


@pytest.mark.parametrize(("batch", "level"), [(1, 0), (16, 2)])
def test_static_gamma_readmits_and_replays_the_complete_model_step(batch, level):
    spine, inv = _resolve(batch, level=level)
    original = spine.compile_physical_plan(inv.program, inv)
    prior = inv.logical_graph.logical_graph_sha256, original.physical_plan_sha256
    candidate = build_static_gamma_candidate(spine, inv).value
    graph, trial = candidate.logical_graph, candidate.physical_plan
    assert prior == (inv.logical_graph.logical_graph_sha256, original.physical_plan_sha256)
    assert graph.logical_graph_sha256 != prior[0] and trial.physical_plan_sha256 != prior[1]
    assert trial.verify_work_conservation().value.is_clean
    trial.validate_executable_abis()
    validate_replay_pair(ModelingReplay(original, inv.logical_graph, "model"), trial, graph)
    # Two immutable post-residual scales on each of two replicas. The
    # separate pre-attention RMSNorm is outside the requested rewrite.
    assert len(candidate.preparations) == 4
    assert candidate.changed_kernels == 8
    assert candidate.preparation_adds == 4 * _WIDTH
    assert candidate.preparation_read_bytes == candidate.preparation_write_bytes == 4 * _WIDTH * 2
    before, after = _ops(original), _ops(trial)
    assert set(before) - set(after) == {p.producer_key for p in candidate.preparations}
    assert {k for k in after if after[k] != before[k]} == {p.consumer_key for p in candidate.preparations}
    for prep in candidate.preparations:
        assert prep.offset == 1.0 and prep.element_bits == 16
        shift, norm = before[prep.producer_key], before[prep.consumer_key]
        new = after[prep.consumer_key]
        assert shift.abi_binding.abi_id == "aclnnAdds"
        assert norm.abi_binding.device_kernel_expansion == ("AddRmsNorm",)
        assert norm.spec.has_residual_add and not norm.spec.has_norm_weight_offset
        assert norm.abi_binding == new.abi_binding and norm.spec == new.spec
        assert norm.input_ports[:2] == new.input_ports[:2] and norm.output_ports == new.output_ports
        assert new.input_ports[-1] == shift.input_ports[0] and new.input_ports[-1].producer_port_name == "weight"
        assert new.data_deps == norm.data_deps[:-1]
        add = VECTOR_DESCRIPTOR.kernel.build_program(shift, original.hardware_env).total_work
        old = VECTOR_DESCRIPTOR.kernel.build_program(norm, original.hardware_env).total_work
        assert add.aiv_ops == _WIDTH
        assert add.hbm_read_bytes == add.hbm_write_bytes == _WIDTH * 2
        assert old == VECTOR_DESCRIPTOR.kernel.build_program(new, trial.hardware_env).total_work
        # Each row adds the residual, squares, scales and multiplies by gamma.
        # Reduction and reciprocal square root contribute width more operations.
        assert old.aiv_ops == batch * (5 * _WIDTH + 2)
        assert old.hbm_read_bytes == (2 * batch + 1) * _WIDTH * 2
    for item in (original, trial):
        replay = spine.evaluate(item, inv.request.scope)
        assert {k.occurrence_key for k in replay.kernels} == set(_ops(item))


def test_matching_only_tracks_the_parameter_add_and_rejects_other_users():
    spine, inv = _resolve()
    nodes = inv.logical_graph.nodes_by_rank[0][1]
    edges = _edges(nodes)
    norm = next(n for n in nodes if n.op_id in edges)
    shift = next(n for n in nodes if n.op_id == edges[norm.op_id])
    # Neither the model name nor the spelling of the producer is a selector.
    renamed = replace(shift, op_id="constant")
    consumer = replace(
        norm, data_deps=(*norm.data_deps[:-1], renamed.op_id),
        input_producers=tuple((i, renamed.op_id if src == shift.op_id else src, port)
                              for i, src, port in norm.input_producers),
    )
    assert _edges((renamed, consumer)) == {norm.op_id: renamed.op_id}
    assert not _edges((replace(renamed, data_deps=("activation",)), consumer))
    assert not _edges((replace(renamed, control_deps=("writer",)), consumer))
    assert not _edges((replace(renamed, quant=replace(renamed.quant, weight_offset=Slot.of(2.0))), consumer))
    assert not _edges((renamed, consumer, replace(consumer, op_id="also_uses_gamma")))
    assert not _edges((renamed, consumer, replace(consumer, op_id="observer", data_deps=(),
                                                 input_producers=(), control_deps=(renamed.op_id,))))
    other, invocation = _resolve(16, level=2)
    first = build_static_gamma_candidate(spine, inv).value
    second = build_static_gamma_candidate(other, invocation).value
    assert first.physical_plan.physical_plan_sha256 != second.physical_plan.physical_plan_sha256
    assert first.substitution_sha256 == second.substitution_sha256


def test_static_gamma_preserves_implicit_inline_offsets_and_excludes_plain_weights():
    spine, inv = _resolve(a3=True)
    plan = spine.compile_physical_plan(inv.program, inv)
    candidate = build_static_gamma_candidate(spine, inv).value
    after = _ops(candidate.physical_plan)
    inline = [n for n in _ops(plan).values() if n.abi_binding.device_kernel_expansion == ("GemmaRmsNorm",)]
    assert inline
    for op in inline:
        assert op == after[op.occurrence_key]
        assert op.spec.has_norm_weight_offset and not op.spec.has_residual_add
        work = VECTOR_DESCRIPTOR.kernel.build_program(op, plan.hardware_env).total_work
        assert work.aiv_ops == 5 * _WIDTH + 2
        assert work.hbm_read_bytes == 2 * _WIDTH * 2
    other, plain = _resolve(target="qwen3-30b-a3b", a3=True)
    assert not build_static_gamma_candidate(other, plain).present


def test_changed_residual_or_mutable_input_fails_the_kernel_equivalence_proof():
    spine, inv = _resolve()
    plan = spine.compile_physical_plan(inv.program, inv)
    candidate = build_static_gamma_candidate(spine, inv).value
    weights = {(p.producer_key[0], p.producer_key[-1]): p.weight for p in candidate.preparations}
    trial = candidate.physical_plan
    rank, kernels = trial.kernels_by_rank[0]
    key = candidate.preparations[0].consumer_key
    corrupted = tuple(replace(op, input_ports=(op.input_ports[0], *op.input_ports)) if op.occurrence_key == key
                      else op for op in kernels)
    broken = replace(trial, kernels_by_rank=((rank, corrupted), *trial.kernels_by_rank[1:]))
    assert not _prove(plan, broken, weights)


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned Ascend die")
def test_live_prepared_static_gamma_matches_runtime_add_including_residual() -> None:
    visible_live_phy_ids()
    torch, npu = require_live_npu()
    device = torch.device("npu", torch.npu.current_device())
    # Include values near cancellation and BF16 ties at one.
    parameter = torch.tensor([-1, -0.5, -1 / 256, 0, 1 / 256, 3 / 256, 0.5, 1],
                             dtype=torch.bfloat16).repeat(_WIDTH // 8).to(device)
    saved = parameter.clone()
    prepared = 1.0 + parameter
    torch.testing.assert_close(prepared.cpu(), (saved.cpu().float() + 1.0).bfloat16(), atol=0, rtol=0)
    for rows in (1, 16):
        index = torch.arange(rows * _WIDTH).reshape(rows, _WIDTH)
        x = ((index % 53 - 26) / 16).bfloat16().to(device)
        residual = ((index % 37 - 18) / 8).bfloat16().to(device)
        baseline = npu.npu_add_rms_norm(x, residual.clone(), 1.0 + parameter, 1e-6)
        trial = npu.npu_add_rms_norm(x, residual.clone(), prepared, 1e-6)
        for a, b in zip(baseline, trial, strict=True):
            torch.testing.assert_close(a.cpu(), b.cpu(), atol=0, rtol=0)
        torch.testing.assert_close(trial[2].cpu(), (x.cpu() + residual.cpu()), atol=0, rtol=0)
    torch.testing.assert_close(parameter.cpu(), saved.cpu(), atol=0, rtol=0)
