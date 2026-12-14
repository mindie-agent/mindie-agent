# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock SSA and typed-layout regression tests for frontend/body.py and body_spec.py."""

from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.feature_plan import (
    EngineFeatureEssenceIR,
    SpeculativeExecutionPolicy,
)
from mindie_agent.sim.ir.leaf_specs import HyperConnKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    AttentionTensorView,
    OpPortContract,
    OpQuantContract,
    PhysicalCaptureDeclaration,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.body_spec import (
    LowRankHyperConnection,
    describe_included_components,
    pad_draft_attention_ports_logical,
)
from mindie_agent.sim.prediction.frontend.matrix_replay import matrix_kernel_spec_logical
from mindie_agent.sim.prediction.values.typed import produced_values_logical
from mindie_agent.sim.schema.case import RuntimeSpeculativeInput
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import LayerPlan, LayerSequence, QuantSpec
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.tensors import TensorLayout

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A5 = "Ascend950DT_9582"
_SWA_DRAFT = "Inferact/Kimi-K3.1-Pro-DSpark"
_BF16_BYTES = 2
_ACTIVE_ROWS = 3
_PHYSICAL_ROWS = 8
_HEADS_SWA = 24
_HEAD_DIM_SWA = 64
_HEADS_STD = 16
_HEAD_DIM_STD = 128
_SWA_STRIDES = (_HEADS_SWA * _HEAD_DIM_SWA, _HEAD_DIM_SWA, 1)
_STD_STRIDES = (_HEADS_STD * _HEAD_DIM_STD, _HEAD_DIM_STD, 1)
_HC_TOKENS = 8
_HC_HIDDEN = 256
_HC_MULT = 4
_HC_LOWRANK = 16
_HC_DOWN_WIDTH = _HC_LOWRANK + _HC_MULT
_HC_PADDED_DOWN = 32
_HC_EXPANDED = _HC_MULT * _HC_HIDDEN
_HC_FLOPS_FACTOR = 2
_EXPECTED_TENSOR_OUTPUT_COUNT = 2
_EXPECTED_SPLIT_COMBINES = 2
_ACTIVE_STD_ELEMENTS = _ACTIVE_ROWS * _HEADS_STD * _HEAD_DIM_STD
_PHYSICAL_STD_ELEMENTS = _PHYSICAL_ROWS * _HEADS_STD * _HEAD_DIM_STD
_MTP_K = 3
_DSPARK_K = 7
_K31_LAYERS = 13
_K31_TP = 4
_K31_EP = 4
_K31_DCP = 4
_K31_PROMPT = 4096
_K31_OUTPUT = 8
_K31_CONTEXT = 1024
_K31_ACCEPT = 4.5
_GLM_LAYERS = 4
_GLM_TP = 2
_GLM_EP = 4
_GLM_DP = 2
_GLM_PROMPT = 512
_GLM_OUTPUT = 16
_GLM_CONCURRENCY = 4
_GLM_ACCEPT = 2.0
_QWEN_LAYERS = 1
_QWEN_TP = 2
_QWEN_EP = 2
_QWEN_PROMPT = 128
_QWEN_OUTPUT = 4
_K31_PP_LAYERS = 8
_K31_PP_STAGES = 2
_K31_PP_SEQ = 2


def _make_draft_attention_op(
    *,
    active_rows: int,
    heads: int,
    head_dim: int,
    ports: OpPortContract,
    query_layout: Slot[TensorLayoutDeclaration] = EMPTY_SLOT,
    output_layout: Slot[TensorLayoutDeclaration] = EMPTY_SLOT,
) -> LogicalOpNode:
    shape = (active_rows, heads, head_dim)
    view = AttentionTensorView(
        kind=Slot.of("paged_gqa"),
        query_layout=Slot.of("TND"),
        query=Slot.of(TensorGeometry(
            PortName("query"), Slot.of(DTypeCode.BF16), Slot.of(shape), query_layout,
        )),
        output=Slot.of(TensorGeometry(
            PortName("output"), Slot.of(DTypeCode.BF16), Slot.of(shape), output_layout,
        )),
    )
    return LogicalOpNode(
        op_id="draft0.s0.l0.attention", semantic_kind="attention", layer_idx=0, role="draft",
        logical_inputs=(),
        logical_outputs=(),
        data_deps=("draft0.s0.l0.rope",), control_deps=(), quant_role="attention",
        stage=0, requests=("r0",), ports=ports,
        quant=OpQuantContract(output_dtype=Slot.of(DTypeCode.BF16)),
        execution=OpExecutionContract(
            attention=OpAttentionContract(
                attention_tensor_view=Slot.of(view),
                query_rows=Slot.of(active_rows),
                physical_query_rows=Slot.of(active_rows),
            ),
        ),
    )


def test_pad_draft_attention_ports_clears_stale_output_shape_and_preserves_narrowed_layout() -> None:
    narrowed = TensorLayout.contiguous((_PHYSICAL_ROWS, _HEADS_SWA, _HEAD_DIM_SWA)).narrow(0, 0, _ACTIVE_ROWS)
    declared_layout = TensorLayoutDeclaration(
        shape=Slot.of(narrowed.shape),
        strides=narrowed.strides,
        storage_shape=Slot.of(narrowed.storage_shape),
    )
    stale_ports = OpPortContract(
        output_shape=Slot.of((_ACTIVE_ROWS, _HEADS_SWA, _HEAD_DIM_SWA)),
        output_layout=Slot.of(declared_layout),
    )
    op = _make_draft_attention_op(
        active_rows=_ACTIVE_ROWS, heads=_HEADS_SWA, head_dim=_HEAD_DIM_SWA, ports=stale_ports,
    )

    (padded,) = pad_draft_attention_ports_logical((op,), _PHYSICAL_ROWS)

    assert not padded.ports.output_shape.present
    assert padded.ports.output_layout.present
    assert padded.ports.output_layout.value == declared_layout
    assert padded.ports.output_layout.value.strides == _SWA_STRIDES
    assert padded.execution.attention.physical_query_rows.value == _PHYSICAL_ROWS
    view = padded.execution.attention.attention_tensor_view.value
    assert view.query.value.shape.value == (_PHYSICAL_ROWS, _HEADS_SWA, _HEAD_DIM_SWA)
    assert view.output.value.shape.value == (_PHYSICAL_ROWS, _HEADS_SWA, _HEAD_DIM_SWA)
    assert view.output.value.layout.value == declared_layout

    (value,) = produced_values_logical(padded)
    assert value["logical_shape"] == [_ACTIVE_ROWS, _HEADS_SWA, _HEAD_DIM_SWA]
    assert value["storage_shape"] == [_PHYSICAL_ROWS, _HEADS_SWA, _HEAD_DIM_SWA]
    assert value["write_bytes"] == float(_PHYSICAL_ROWS * _HEADS_SWA * _HEAD_DIM_SWA * _BF16_BYTES)
    assert value["layout_name"] == "TND"


def test_pad_draft_attention_ports_without_preexisting_layout_keeps_capture_row_split() -> None:
    op = _make_draft_attention_op(
        active_rows=_ACTIVE_ROWS, heads=_HEADS_STD, head_dim=_HEAD_DIM_STD, ports=OpPortContract(),
    )
    (padded,) = pad_draft_attention_ports_logical((op,), _PHYSICAL_ROWS)

    assert not padded.ports.output_shape.present
    assert padded.ports.output_layout.present
    out_layout = padded.ports.output_layout.value
    assert out_layout.shape.value == (_PHYSICAL_ROWS, _HEADS_STD, _HEAD_DIM_STD)
    assert out_layout.storage_shape.value == (_PHYSICAL_ROWS, _HEADS_STD, _HEAD_DIM_STD)
    assert out_layout.strides == _STD_STRIDES

    view = padded.execution.attention.attention_tensor_view.value
    assert not view.output.value.layout.present
    assert view.output.value.shape.value == (_PHYSICAL_ROWS, _HEADS_STD, _HEAD_DIM_STD)

    (uncaptured_val,) = produced_values_logical(padded)
    assert uncaptured_val["logical_shape"] == [_PHYSICAL_ROWS, _HEADS_STD, _HEAD_DIM_STD]
    assert uncaptured_val["storage_shape"] == [_PHYSICAL_ROWS, _HEADS_STD, _HEAD_DIM_STD]

    captured = replace(padded, capture=Slot.of(PhysicalCaptureDeclaration(
        graph_active_query_rows=Slot.of(_ACTIVE_ROWS),
        graph_physical_query_rows=Slot.of(_PHYSICAL_ROWS),
    )))
    (captured_val,) = produced_values_logical(captured)
    assert captured_val["logical_shape"] == [_ACTIVE_ROWS, _HEADS_STD, _HEAD_DIM_STD]
    assert captured_val["storage_shape"] == [_PHYSICAL_ROWS, _HEADS_STD, _HEAD_DIM_STD]
    assert captured_val["write_bytes"] == float(_PHYSICAL_ROWS * _HEADS_STD * _HEAD_DIM_STD * _BF16_BYTES)


def test_pad_draft_attention_ports_syncs_tensor_outputs_and_view_layouts_preserving_format() -> None:
    active_shape = (_ACTIVE_ROWS, _HEADS_STD, _HEAD_DIM_STD)
    active_layout = TensorLayoutDeclaration(
        shape=Slot.of(active_shape),
        strides=_STD_STRIDES,
        storage_shape=Slot.of(active_shape),
        format="TND",
        storage_elements=Slot.of(_ACTIVE_STD_ELEMENTS),
    )
    lse_shape = (_ACTIVE_ROWS, _HEADS_STD)
    primary_geom = TensorGeometry(
        PortName("output"), Slot.of(DTypeCode.BF16), Slot.of(active_shape), Slot.of(active_layout),
        storage_bytes=Slot.of(_ACTIVE_ROWS * _HEADS_STD * _HEAD_DIM_STD * _BF16_BYTES),
    )
    lse_geom = TensorGeometry(PortName("lse"), Slot.of(DTypeCode.FP32), Slot.of(lse_shape))
    op = _make_draft_attention_op(
        active_rows=_ACTIVE_ROWS, heads=_HEADS_STD, head_dim=_HEAD_DIM_STD,
        ports=OpPortContract(tensor_outputs=(primary_geom, lse_geom)),
        query_layout=Slot.of(active_layout),
        output_layout=Slot.of(active_layout),
    )
    non_attention = LogicalOpNode(
        op_id="draft0.s0.l0.norm", semantic_kind="rmsnorm", layer_idx=0, role="draft",
        logical_inputs=(),
        logical_outputs=(TensorSpec("output", (_ACTIVE_ROWS, _HEAD_DIM_STD), DTypeCode.BF16, _ACTIVE_ROWS * _HEAD_DIM_STD * _BF16_BYTES),),
        data_deps=(), control_deps=(), quant_role="norm", stage=0, requests=("r0",),
    )

    padded_ops = pad_draft_attention_ports_logical((non_attention, op), _PHYSICAL_ROWS)
    assert padded_ops[0] == non_attention
    padded = padded_ops[1]
    assert not padded.ports.output_shape.present
    view = padded.execution.attention.attention_tensor_view.value
    q_layout = view.query.value.layout.value
    o_layout = view.output.value.layout.value
    assert q_layout.shape.value == active_shape
    assert q_layout.storage_shape.value == (_PHYSICAL_ROWS, _HEADS_STD, _HEAD_DIM_STD)
    assert q_layout.format == "TND"
    assert q_layout.storage_elements.value == _PHYSICAL_STD_ELEMENTS
    assert o_layout.shape.value == active_shape
    assert o_layout.storage_shape.value == (_PHYSICAL_ROWS, _HEADS_STD, _HEAD_DIM_STD)
    assert o_layout.format == "TND"
    assert o_layout.storage_elements.value == _PHYSICAL_STD_ELEMENTS
    assert padded.ports.output_layout.value == o_layout

    assert len(padded.ports.tensor_outputs) == _EXPECTED_TENSOR_OUTPUT_COUNT
    assert padded.ports.tensor_outputs[0].shape.value == active_shape
    assert padded.ports.tensor_outputs[0].layout.value == o_layout
    assert padded.ports.tensor_outputs[1] == lse_geom

    primary_val, lse_val = produced_values_logical(padded)
    assert primary_val["logical_shape"] == list(active_shape)
    assert primary_val["storage_shape"] == [_PHYSICAL_ROWS, _HEADS_STD, _HEAD_DIM_STD]
    assert primary_val["bytes"] == float(_ACTIVE_ROWS * _HEADS_STD * _HEAD_DIM_STD * _BF16_BYTES)
    assert primary_val["storage_bytes"] == float(_PHYSICAL_ROWS * _HEADS_STD * _HEAD_DIM_STD * _BF16_BYTES)
    assert lse_val["logical_shape"] == list(lse_shape)

    # No-op when already padded to physical_rows.
    assert pad_draft_attention_ports_logical((padded,), _PHYSICAL_ROWS) == (padded,)


def test_pad_draft_attention_ports_tensor_outputs_capture_split_and_item_only_layout() -> None:
    active_shape = (_ACTIVE_ROWS, _HEADS_STD, _HEAD_DIM_STD)
    padded_shape = (_PHYSICAL_ROWS, _HEADS_STD, _HEAD_DIM_STD)

    # (1a) tensor_outputs without any preexisting layout keeps _row_shape split under capture.
    bare_primary = TensorGeometry(
        PortName("output"), Slot.of(DTypeCode.BF16), Slot.of(active_shape),
        storage_bytes=Slot.of(_ACTIVE_STD_ELEMENTS * _BF16_BYTES),
    )
    bare_op = _make_draft_attention_op(
        active_rows=_ACTIVE_ROWS, heads=_HEADS_STD, head_dim=_HEAD_DIM_STD,
        ports=OpPortContract(tensor_outputs=(bare_primary,)),
    )
    (padded_bare,) = pad_draft_attention_ports_logical((bare_op,), _PHYSICAL_ROWS)
    assert not padded_bare.ports.output_shape.present
    assert not padded_bare.ports.tensor_outputs[0].layout.present
    assert padded_bare.ports.tensor_outputs[0].shape.value == padded_shape
    assert padded_bare.ports.tensor_outputs[0].storage_bytes.value == _PHYSICAL_STD_ELEMENTS * _BF16_BYTES

    captured_bare = replace(padded_bare, capture=Slot.of(PhysicalCaptureDeclaration(
        graph_active_query_rows=Slot.of(_ACTIVE_ROWS),
        graph_physical_query_rows=Slot.of(_PHYSICAL_ROWS),
    )))
    (captured_val,) = produced_values_logical(captured_bare)
    assert captured_val["logical_shape"] == list(active_shape)
    assert captured_val["storage_shape"] == list(padded_shape)
    assert captured_val["storage_bytes"] == float(_PHYSICAL_STD_ELEMENTS * _BF16_BYTES)

    # (1b) Layout declared only on ports.tensor_outputs[i].layout preserves format, logical shape, and refreshes storage_elements.
    item_only_layout = TensorLayoutDeclaration(
        shape=Slot.of(active_shape),
        strides=_STD_STRIDES,
        storage_shape=Slot.of(active_shape),
        format="TND",
        storage_elements=Slot.of(_ACTIVE_STD_ELEMENTS),
    )
    layout_primary = TensorGeometry(
        PortName("output"), Slot.of(DTypeCode.BF16), Slot.of(active_shape), Slot.of(item_only_layout),
    )
    item_layout_op = _make_draft_attention_op(
        active_rows=_ACTIVE_ROWS, heads=_HEADS_STD, head_dim=_HEAD_DIM_STD,
        ports=OpPortContract(tensor_outputs=(layout_primary,)),
    )
    (padded_item,) = pad_draft_attention_ports_logical((item_layout_op,), _PHYSICAL_ROWS)
    expected_layout = TensorLayoutDeclaration(
        shape=Slot.of(active_shape),
        strides=_STD_STRIDES,
        storage_shape=Slot.of(padded_shape),
        format="TND",
        storage_elements=Slot.of(_PHYSICAL_STD_ELEMENTS),
    )
    assert not padded_item.ports.output_shape.present
    assert padded_item.ports.output_layout.value == expected_layout
    assert padded_item.execution.attention.attention_tensor_view.value.output.value.layout.value == expected_layout
    assert padded_item.ports.tensor_outputs[0].shape.value == active_shape
    assert padded_item.ports.tensor_outputs[0].layout.value == expected_layout

    (item_val,) = produced_values_logical(padded_item)
    assert item_val["logical_shape"] == list(active_shape)
    assert item_val["storage_shape"] == list(padded_shape)
    assert item_val["layout_name"] == "TND"


def test_lowrank_hc_down_inject_retains_semantic_shape_for_textgr_and_split_combine() -> None:
    plan_layer = LayerPlan(
        index=0, attention="gqa", ffn="dense", num_heads=_HEADS_STD, num_kv_heads=_HEADS_STD,
        head_dim=_HEAD_DIM_STD, intermediate_size=_HC_HIDDEN, hyper_connections=True,
        hc_mult=_HC_MULT, hc_lowrank=_HC_LOWRANK,
    )
    model = ModelSpec(
        name="synthetic-lowrank-hc", layers=1, hidden_size=_HC_HIDDEN,
        num_heads=_HEADS_STD, head_dim=_HEAD_DIM_STD, intermediate_size=_HC_HIDDEN,
        vocab_size=_HC_HIDDEN, activation_dtype="bf16", weight_dtype="bf16",
        quant=Slot.of(QuantSpec(name="bf16", weight_format="bf16", activation_format="bf16")),
        layer_plans=LayerSequence.from_layers((plan_layer,)),
    )
    ops, _, _ = LowRankHyperConnection().before_logical(
        {
            "prefix": "s0.l0.attention", "plan": plan_layer, "stage": 0, "requests": ("r0",),
            "tokens": _HC_TOKENS, "model": model, "mode": "decode", "structure_block": "attention",
        },
        "input_hidden",
    )
    (down_op,) = (op for op in ops if op.execution.pointwise.hc_role == Slot.of("lowrank_down_inject"))
    geom = down_op.logical_attrs.matrix_geometry.value
    assert (geom.m, geom.n, geom.k) == (_HC_TOKENS, _HC_DOWN_WIDTH, _HC_EXPANDED)
    assert (
        down_op.ports.output_layout.value.storage_shape.value,
        down_op.logical_inputs[0].shape,
    ) == ((_HC_TOKENS, _HC_PADDED_DOWN), (_HC_TOKENS, _HC_EXPANDED))
    down_spec = matrix_kernel_spec_logical(down_op, down_op.execution.matrix.value)
    assert float(_HC_FLOPS_FACTOR * down_spec.m * down_spec.n * down_spec.k) == float(
        _HC_FLOPS_FACTOR * _HC_TOKENS * _HC_DOWN_WIDTH * _HC_EXPANDED
    )

    qwen_case = api.compose_case("qwen3.8-flash-next", _A5, options={
        "admission_mode": _PROBE, "layers": _QWEN_LAYERS, "quant": "w8a8",
        "tp": _QWEN_TP, "ep": _QWEN_EP, "dp": 1,
        "prompt_tokens": _QWEN_PROMPT, "output_tokens": _QWEN_OUTPUT, "concurrency": 1,
    })
    req = StepRequest("decode", 1, _QWEN_PROMPT, (1,), scope="model", admission_mode=_PROBE)
    fused_spine = CanonicalOriginSpine(qwen_case, resource_fusion=True)
    fused_inv = fused_spine.resolve_invocation(req)
    fused_plan = fused_spine.compile_physical_plan(fused_inv.program, fused_inv)
    assert fused_plan.verify_work_conservation().value.is_clean
    fused_symbols = {k.abi_binding.aclnn_symbol for k in fused_plan.kernels_by_rank[0][1]}
    assert symbols.TextGatedResidual in fused_symbols

    split_spine = CanonicalOriginSpine(qwen_case, resource_fusion=False)
    split_inv = split_spine.resolve_invocation(req)
    split_plan = split_spine.compile_physical_plan(split_inv.program, split_inv)
    assert split_plan.verify_work_conservation().value.is_clean
    combines = [
        k for k in split_plan.kernels_by_rank[0][1]
        if k.abi_binding.implementation_id == "_hc_combine_kernel"
    ]
    assert len(combines) == _EXPECTED_SPLIT_COMBINES
    for combine in combines:
        _, _, inject = combine.input_ports
        assert isinstance(combine.spec, HyperConnKernelSpec)
        assert inject.producer_op_id.endswith(".hc_down_inject")
        assert inject.logical_shape == (combine.spec.tokens, combine.spec.mhc.value.hc_mult)


def test_describe_included_components_prefers_typed_engine_feature_essence() -> None:
    glm_case = api.compose_case("glm-5.3-flash", _A5, options={
        "admission_mode": _PROBE, "layers": _GLM_LAYERS, "quant": "w8a8_mxfp8",
        "tp": _GLM_TP, "ep": _GLM_EP, "dp": _GLM_DP,
        "prompt_tokens": _GLM_PROMPT, "output_tokens": _GLM_OUTPUT, "concurrency": _GLM_CONCURRENCY,
        "spec_method": "mtp", "mtp_proposal_tokens": _MTP_K, "mtp_acceptance_length": _GLM_ACCEPT,
    })
    # Unresolved compose_case retains typed speculative_input resolution until L2 seals essence.
    assert not glm_case.runtime.engine_feature_essence.present
    assert describe_included_components(glm_case, scope="model")["draft_kind"] == "mtp"
    assert describe_included_components(glm_case, scope="body")["draft_kind"] is None

    # Typed engine_feature_essence takes strict precedence over conflicting speculative_input.
    mtp_essence = EngineFeatureEssenceIR(speculative=SpeculativeExecutionPolicy(
        method="mtp", draft_mode="mtp", num_speculative_tokens=_MTP_K, acceptance_mode="uniform_geometric",
    ))
    mtp_typed_case = replace(
        glm_case,
        runtime=replace(
            glm_case.runtime,
            speculative_input=replace(
                glm_case.runtime.speculative_input,
                draft_proposal_tokens=0,
                draft_proposal_tokens_declared=True,
                draft_mode="dspark",
            ),
            engine_feature_essence=Slot.of(mtp_essence),
        ),
    )
    assert describe_included_components(mtp_typed_case, scope="model")["draft_kind"] == "mtp"
    assert describe_included_components(mtp_typed_case, scope="body")["draft_kind"] is None

    disabled_essence = EngineFeatureEssenceIR(speculative=SpeculativeExecutionPolicy(
        method="none", draft_mode="none", num_speculative_tokens=0,
    ))
    disabled_case = replace(
        glm_case,
        runtime=replace(
            glm_case.runtime,
            speculative_input=replace(
                glm_case.runtime.speculative_input,
                draft_proposal_tokens=_MTP_K,
                draft_proposal_tokens_declared=True,
                draft_mode="mtp",
            ),
            engine_feature_essence=Slot.of(disabled_essence),
        ),
    )
    assert describe_included_components(disabled_case, scope="model")["draft_kind"] is None

    dspark_essence = EngineFeatureEssenceIR(speculative=SpeculativeExecutionPolicy(
        method="dspark", draft_mode="dspark", num_speculative_tokens=_DSPARK_K,
        acceptance_mode="uniform_geometric",
    ))
    dspark_typed_case = replace(
        glm_case,
        runtime=replace(
            glm_case.runtime,
            speculative_input=RuntimeSpeculativeInput(),
            engine_feature_essence=Slot.of(dspark_essence),
        ),
    )
    assert describe_included_components(dspark_typed_case, scope="model")["draft_kind"] == "dspark"

    bad_spec_case = {
        **glm_case.to_dict(),
        "runtime": {**glm_case.runtime.to_dict(), "speculative_input": ["bad"]},
    }
    with pytest.raises(ModelingError, match="runtime_speculative_input_invalid"):
        describe_included_components(bad_spec_case, scope="model")


def test_live_k31_dspark_swa_and_pp2_attnres_compile_with_typed_padded_ports() -> None:
    dspark_case = api.compose_case("kimi-k3.1", _A5, options={
        "admission_mode": _PROBE, "layers": _K31_LAYERS, "quant": "w4a8_mxfp",
        "kv_cache_dtype": "fp8_e4m3", "tp": _K31_TP, "ep": _K31_EP, "dcp": _K31_DCP,
        "enable_force_eplb": False, "prompt_tokens": _K31_PROMPT, "output_tokens": _K31_OUTPUT,
        "concurrency": 1, "spec_method": "dspark", "draft_model": _SWA_DRAFT,
        "mtp_proposal_tokens": _DSPARK_K, "mtp_acceptance_length": _K31_ACCEPT,
    })
    dspark_spine = CanonicalOriginSpine(dspark_case)
    dspark_req = StepRequest("decode", 1, _K31_CONTEXT, (1,), scope="model", admission_mode=_PROBE)
    dspark_inv = dspark_spine.resolve_invocation(dspark_req)
    dspark_plan = dspark_spine.compile_physical_plan(dspark_inv.program, dspark_inv)
    dspark_plan.validate_executable_abis()
    assert dspark_plan.verify_work_conservation().value.is_clean

    (draft_attn,) = (
        k for k in dspark_plan.kernels_by_rank[0][1]
        if k.occurrence_key[-1] == "draft0.s0.l0.attention"
    )
    (out_port,) = draft_attn.output_ports
    assert out_port.storage_format == "TND"
    assert out_port.logical_shape == (_ACTIVE_ROWS, _HEADS_SWA, _HEAD_DIM_SWA)
    assert out_port.physical_shape == (_PHYSICAL_ROWS, _HEADS_SWA, _HEAD_DIM_SWA)
    assert out_port.physical_bytes == _PHYSICAL_ROWS * _HEADS_SWA * _HEAD_DIM_SWA * _BF16_BYTES

    pp2_case = api.compose_case("kimi-k3.1", _A5, options={
        "admission_mode": _PROBE, "layers": _K31_PP_LAYERS, "quant": "bf16",
        "tp": _K31_PP_STAGES, "pp": _K31_PP_STAGES, "ep": _K31_PP_STAGES, "dp": 1,
        "prompt_tokens": _GLM_PROMPT, "output_tokens": _K31_OUTPUT, "concurrency": _K31_PP_SEQ,
    })
    pp2_spine = CanonicalOriginSpine(pp2_case)
    pp2_req = StepRequest("decode", 1, _GLM_PROMPT, (_K31_PP_SEQ,), scope="model", admission_mode=_PROBE)
    pp2_inv = pp2_spine.resolve_invocation(pp2_req)
    pp2_plan = pp2_spine.compile_physical_plan(pp2_inv.program, pp2_inv)
    pp2_plan.validate_executable_abis()
    assert pp2_plan.verify_work_conservation().value.is_clean
    assert len(pp2_plan.kernels_by_rank) == _K31_PP_STAGES
