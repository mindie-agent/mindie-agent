# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock real-artifact regressions for DeepSeek-V4.1 DSpark embedding and shared quantize."""

from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import NodeId
from mindie_agent.sim.ir.domain_types import AxisName
from mindie_agent.sim.ir.op_contracts import ControlEdgeRecord
from mindie_agent.sim.ir.op_execution_contracts import OpTokenWorkContract
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.driver import Frontend
from mindie_agent.sim.prediction.frontend.speculation import lower_draft_regions_logical
from mindie_agent.sim.prediction.rewrite import RewritePipeline
from mindie_agent.sim.prediction.transforms import activation_quantization_logical
from mindie_agent.sim.prediction.values.typed import produced_values_logical
from mindie_agent.sim.schema.step import OriginStepEvaluation, StepRequest
from mindie_agent.sim.schema.workload import RequestView

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3_SKU = "Ascend910_9362"
_DSV41_FLASH = "deepseek-v4.1-flash"
_QWEN36 = "qwen3.6-35b-a3b"
_KIMI_K31 = "kimi-k3.1"

_REDUCED_LAYERS = 4
_PROMPT_TOKENS = 512
_OUTPUT_TOKENS = 32
_DSPARK_PROPOSALS = 7
_DSPARK_ACCEPTANCE = 4.0
_PADDED_PROPOSALS = 3
_PADDED_ACCEPTANCE = 2.0
_ACTIVE_ROWS = 2
_PHYSICAL_BUCKET_ROWS = 4
_TP_SHARD = 4
_DP_TWO_REPLICAS = 2
_SHARED_GATE_WIDTH_TP1 = 4608
_SHARED_GATE_WIDTH_TP4 = 1152
_ROUTED_EXPECTED_ROWS = 3.5


def _compose(model: str, **options: object):
    return api.compose_case(model, _A3_SKU, options={
        "layers": _REDUCED_LAYERS, "prompt_tokens": _PROMPT_TOKENS,
        "output_tokens": _OUTPUT_TOKENS, "admission_mode": _PROBE, **options,
    })


def test_dsv41_dspark_fc1_emits_embedding_allreduce_and_conserves_sp_shard() -> None:
    case = _compose(
        _DSV41_FLASH, quant="w8a8", dp=1, tp=_TP_SHARD, ep=_TP_SHARD, pp=1,
        sp=True, enable_flashcomm1=True, concurrency=1, spec_method="dspark",
        mtp_proposal_tokens=_DSPARK_PROPOSALS, mtp_acceptance_length=_DSPARK_ACCEPTANCE,
        graph_capture_mode="full",
    )
    spine = CanonicalOriginSpine(case)
    request = StepRequest("decode", 1, _PROMPT_TOKENS, 1, scope="model", admission_mode=_PROBE)
    invocation = spine.resolve_invocation(request)
    ops_by_id = {op.op_id: op for op in invocation.logical_graph.nodes_by_rank[0][1]}
    draft = case.model.auxiliary.value.dspark.value

    embedding = ops_by_id["draft0.embedding"]
    reduction = ops_by_id["draft0.embedding_allreduce"]
    shard = ops_by_id["draft0.sp_shard"]
    assert embedding.semantic_kind == "embedding"
    assert embedding.data_deps == ()
    assert embedding.control_deps == ("draft0.l2.context_kv_store",)
    assert embedding.ports.control_edges.present
    assert embedding.ports.control_edges.value == (
        ControlEdgeRecord(NodeId("draft0.l2.context_kv_store")),
    )
    assert embedding.logical_outputs[0].shape == (_DSPARK_PROPOSALS + 1, draft.hidden_size)
    assert reduction.semantic_kind == "allreduce"
    assert ops_by_id["draft0.embedding.mask"].data_deps == ("draft0.embedding",)
    assert reduction.data_deps == ("draft0.embedding.mask",)
    assert reduction.logical_outputs[0].shape == embedding.logical_outputs[0].shape
    assert reduction.sharding.group_axis == Slot.of(AxisName("tp"))
    assert "draft0.embedding_allreduce" in shard.data_deps

    plan = spine.compile_physical_plan(invocation.program, invocation)
    plan.validate_executable_abis()
    conservation = plan.verify_work_conservation()
    assert conservation.present and conservation.value.is_clean
    kernels_by_id = {k.occurrence_key[-1]: k for k in plan.kernels_by_rank[0][1]}
    assert kernels_by_id["draft0.embedding"].abi_binding.device_kernel_expansion == ("GatherV2",)
    assert kernels_by_id["draft0.embedding.mask"].abi_binding.device_kernel_expansion == ("MaskedFill",)
    assert "hcom_allReduce_" in kernels_by_id["draft0.embedding_allreduce"].abi_binding.device_kernel_expansion
    assert isinstance(api.evaluate_step(case, request), OriginStepEvaluation)


def test_dsv41_dspark_tp1_emits_embedding_without_allreduce() -> None:
    case = _compose(
        _DSV41_FLASH, quant="w8a8", dp=1, tp=1, ep=1, pp=1, sp=False, concurrency=1,
        spec_method="dspark", mtp_proposal_tokens=_DSPARK_PROPOSALS,
        mtp_acceptance_length=_DSPARK_ACCEPTANCE, graph_capture_mode="full",
    )
    spine = CanonicalOriginSpine(case)
    request = StepRequest("decode", 1, _PROMPT_TOKENS, 1, scope="model", admission_mode=_PROBE)
    invocation = spine.resolve_invocation(request)
    ops_by_id = {op.op_id: op for op in invocation.logical_graph.nodes_by_rank[0][1]}
    draft = case.model.auxiliary.value.dspark.value

    embedding = ops_by_id["draft0.embedding"]
    assert embedding.logical_outputs[0].shape == (_DSPARK_PROPOSALS + 1, draft.hidden_size)
    assert embedding.control_deps == ("draft0.l2.context_kv_store",)
    assert "draft0.embedding.mask" not in ops_by_id
    assert "draft0.embedding_allreduce" not in ops_by_id

    plan = spine.compile_physical_plan(invocation.program, invocation)
    plan.validate_executable_abis()
    conservation = plan.verify_work_conservation()
    assert conservation.present and conservation.value.is_clean


def test_dsv41_dspark_idle_dp_rank_conserves_sp_shard_under_capture() -> None:
    case = _compose(
        _DSV41_FLASH, quant="w8a8", dp=_DP_TWO_REPLICAS, tp=_TP_SHARD,
        ep=_DP_TWO_REPLICAS * _TP_SHARD, pp=1, sp=True, enable_flashcomm1=True,
        concurrency=1, spec_method="dspark", mtp_proposal_tokens=_DSPARK_PROPOSALS,
        mtp_acceptance_length=_DSPARK_ACCEPTANCE, graph_capture_mode="full",
    )
    spine = CanonicalOriginSpine(case)
    request = StepRequest("decode", 1, _PROMPT_TOKENS, 1, scope="model", admission_mode=_PROBE)
    invocation = spine.resolve_invocation(request)
    nodes_by_replica = dict(invocation.logical_graph.nodes_by_rank)
    for replica in range(_DP_TWO_REPLICAS):
        ids = {op.op_id for op in nodes_by_replica[replica]}
        assert {"draft0.embedding", "draft0.embedding_allreduce", "draft0.sp_shard"} <= ids

    plan = spine.compile_physical_plan(invocation.program, invocation)
    plan.validate_executable_abis()
    conservation = plan.verify_work_conservation()
    assert conservation.present and conservation.value.is_clean


def test_dflash_and_external_dspark_preserve_single_embedding_contract() -> None:
    view = RequestView.create(
        "req0", 1, _PROMPT_TOKENS, True, "decode", draft_verify=True,
        draft_proposal_tokens=_DSPARK_PROPOSALS,
        next_draft_proposal_tokens=Slot.of(_DSPARK_PROPOSALS),
    )
    for tp in (1, _TP_SHARD):
        dflash_case = _compose(
            _QWEN36, quant="bf16", tp=tp, ep=tp, concurrency=1, spec_method="dflash",
            mtp_proposal_tokens=_DSPARK_PROPOSALS, mtp_acceptance_length=_DSPARK_ACCEPTANCE,
            graph_capture_mode="none",
        )
        regions = lower_draft_regions_logical(
            Frontend(), dflash_case.model, dflash_case.runtime, (view,), "target_ready",
            machine=dflash_case.machine, replay_scope="none",
        )[0]
        by_id = {op.op_id: op for region in regions for op in region.nodes}
        assert "draft0.embedding" in by_id and "draft0.query_embedding" not in by_id
        assert ("draft0.embedding_allreduce" in by_id) is (tp > 1)

    kimi_case = _compose(
        _KIMI_K31, quant="bf16", dp=1, tp=_TP_SHARD, ep=_TP_SHARD,
        sp=True, enable_flashcomm1=True, concurrency=1, spec_method="dspark",
        mtp_proposal_tokens=_PADDED_PROPOSALS + 1, mtp_acceptance_length=_PADDED_ACCEPTANCE,
        graph_capture_mode="none",
    )
    kimi_spine = CanonicalOriginSpine(kimi_case)
    kimi_inv = kimi_spine.resolve_invocation(
        StepRequest("decode", 1, _PROMPT_TOKENS, 1, scope="model", admission_mode=_PROBE),
    )
    kimi_ids = {op.op_id for op in kimi_inv.logical_graph.nodes_by_rank[0][1]}
    assert "draft0.query_embedding" in kimi_ids and "draft0.embedding" not in kimi_ids
    kimi_plan = kimi_spine.compile_physical_plan(kimi_inv.program, kimi_inv)
    kimi_plan.validate_executable_abis()
    assert kimi_plan.verify_work_conservation().value.is_clean


@pytest.mark.parametrize(
    ("tp", "expected_gate_width"),
    [(1, _SHARED_GATE_WIDTH_TP1), (_TP_SHARD, _SHARED_GATE_WIDTH_TP4)],
)
def test_aclgraph_padded_shared_down_quantize_clamps_scales_and_resolves_abi(
    tp: int, expected_gate_width: int,
) -> None:
    case = _compose(
        _DSV41_FLASH, quant="w8a8", dp=1, tp=tp, ep=tp, pp=1, sp=False,
        concurrency=_ACTIVE_ROWS, spec_method="dspark",
        mtp_proposal_tokens=_PADDED_PROPOSALS, mtp_acceptance_length=_PADDED_ACCEPTANCE,
        graph_capture_mode="full",
    )
    spine = CanonicalOriginSpine(case)
    request = StepRequest("decode", 1, _PROMPT_TOKENS, _ACTIVE_ROWS, scope="body", admission_mode=_PROBE)
    invocation = spine.resolve_invocation(request)
    rewritten = RewritePipeline().apply_logical(invocation.base)
    ops_by_id = {op.op_id: op for op in rewritten.executable_nodes[0][1]}

    gate_quant = ops_by_id["s0.l0.shared.gate_up.quantize"]
    gate_up = ops_by_id["s0.l0.shared.gate_up"]
    assert not gate_quant.execution.token_work.expected_rows.present
    assert gate_quant.capture.present
    assert gate_quant.capture.value.graph_active_query_rows == Slot.of(_ACTIVE_ROWS)
    assert gate_quant.capture.value.graph_physical_query_rows == Slot.of(_PHYSICAL_BUCKET_ROWS)

    quant_outputs = {item["output"]: item for item in produced_values_logical(gate_quant)}
    assert tuple(quant_outputs["payload"]["logical_shape"]) == (_ACTIVE_ROWS, case.model.hidden_size)
    assert tuple(quant_outputs["payload"]["storage_shape"]) == (_PHYSICAL_BUCKET_ROWS, case.model.hidden_size)
    assert tuple(quant_outputs["activation_scales"]["logical_shape"]) == (_ACTIVE_ROWS,)
    assert tuple(quant_outputs["activation_scales"]["storage_shape"]) == (_PHYSICAL_BUCKET_ROWS,)
    gate_outputs = {item["output"]: item for item in produced_values_logical(gate_up)}
    assert tuple(gate_outputs["output"]["logical_shape"]) == (_ACTIVE_ROWS, expected_gate_width)

    plan = spine.compile_physical_plan(invocation.program, invocation)
    plan.validate_executable_abis()
    conservation = plan.verify_work_conservation()
    assert conservation.present and conservation.value.is_clean
    shared_down_q = next(
        k for k in plan.kernels_by_rank[0][1]
        if k.occurrence_key[-1] == "s0.l0.shared.down.quantize"
    )
    assert [(p.port_name, p.logical_shape) for p in shared_down_q.input_ports] == [
        ("output", (_ACTIVE_ROWS, expected_gate_width)),
        ("weight_scale", (expected_gate_width,)),
        ("activation_scales", (_ACTIVE_ROWS,)),
    ]
    assert [(p.port_name, p.logical_shape) for p in shared_down_q.output_ports] == [
        ("output", (_ACTIVE_ROWS, expected_gate_width // 2)),
        ("activation_scales", (_ACTIVE_ROWS,)),
    ]


def test_activation_quantization_preserves_parent_expected_rows_contract() -> None:
    case = _compose(
        _DSV41_FLASH, layers=1, quant="w8a8", dp=1, tp=1, ep=1, sp=False,
        concurrency=_ACTIVE_ROWS, graph_capture_mode="none",
    )
    views = tuple(
        RequestView.create(f"req{idx}", 1, _PROMPT_TOKENS, True, "decode")
        for idx in range(_ACTIVE_ROWS)
    )
    body_ops, _ = Frontend().body_logical(
        case.model, case.runtime, views, ready="analysis_input", tokens=_ACTIVE_ROWS, mode="decode",
        machine=case.machine,
    )
    norm_op = next(op for op in body_ops if op.op_id == "s0.l0.norm2")
    shared_gate = next(op for op in body_ops if op.op_id == "s0.l0.shared.gate_up")
    routed_copy = replace(
        shared_gate, op_id="s0.l0.routed_expected_probe",
        execution=replace(
            shared_gate.execution,
            token_work=OpTokenWorkContract(expected_rows=Slot.of(_ROUTED_EXPECTED_ROWS)),
        ),
    )
    transformed = activation_quantization_logical(
        (norm_op, shared_gate, routed_copy), case.model.activation_dtype,
    )
    by_id = {op.op_id: op for op in transformed}
    assert by_id["s0.l0.shared.gate_up.quantize"].execution.token_work.expected_rows == EMPTY_SLOT
    assert by_id["s0.l0.routed_expected_probe.quantize"].execution.token_work.expected_rows == Slot.of(
        _ROUTED_EXPECTED_ROWS,
    )
