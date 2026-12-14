# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock SSA/Affine migration regressions for MLA core, cache, epilog, and request builders."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.catalog.cache_format import CacheFormat
from mindie_agent.sim.catalog.ops import _cache_store_logical, _comm_logical
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.op_contracts import PhysicalCaptureDeclaration
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionPolicy
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend.driver import Frontend
from mindie_agent.sim.prediction.frontend.mla_cache_builders import (
    paired_mla_pool_operands_logical,
    paired_mla_pool_writer_logical,
)
from mindie_agent.sim.prediction.frontend.mla_epilog_builders import (
    native_fusion_active,
    raw_eager_requested,
    restore_sparse_decode_query_logical,
)
from mindie_agent.sim.prediction.frontend.mla_tensor_declarations import (
    absorption_matrix_logical,
    batched_matrix_metadata,
)
from mindie_agent.sim.prediction.frontend.mla_window_dispatch import (
    build_nope_c8_kv_store_chain_logical,
    reconcile_kv_store_format_logical,
)
from mindie_agent.sim.prediction.values.typed import produced_values_logical
from mindie_agent.sim.prediction.values.uses import consumer_value_uses_logical
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.case import RuntimeExecutionOverrides, RuntimeStackContext, Software
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.model_types import LayerSequence, QuantSpec
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"
_TOKENS_PHYSICAL = 4
_TOKENS_ACTIVE = 2
_HEADS = 32
_NOPE_DIM = 128
_LATENT_DIM = 512
_ROPE_DIM = 64
_KV_WIDTH = _LATENT_DIM + _ROPE_DIM
_C8_GROUP = 128
_C8_ROW_BYTES = 544
_BF16_ROW_BYTES = _KV_WIDTH * 2
_BF16_BITS = 16
_CONTEXT_1K = 1024
_CONTEXT_4K = 4096
_PREFILL_ROWS = 16
_MIXED_DECODE_HEADS = 64
_MIXED_DECODE_V_DIM = 128
_MTP_PROPOSALS = 3
_MTP_QUERY_TOKENS = 4
_MTP_ACCEPT = 2.0


def _compile_rank0(case, req: StepRequest):
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(req)
    plan = spine.compile_physical_plan(invocation.program, invocation)
    plan.validate_executable_abis()
    work_check = plan.verify_work_conservation()
    assert work_check.present and work_check.value.is_clean
    return invocation, plan, plan.kernels_by_rank[0][1]


@pytest.mark.parametrize("quant_kind", ["bf16", "w8a8", "fp8"])
def test_absorption_matrix_uses_typed_tensor_ports_and_inferred_matmul_shapes(quant_kind: str) -> None:
    case = compose_case("deepseek-v3.2", _A5, options={
        "admission_mode": _PROBE, "layers": 1, "tp": 4, "quant": quant_kind,
        "graph_capture_mode": "none",
    })
    (node,) = absorption_matrix_logical(
        prefix="s0.l0", plan=case.model.layer_plans[0], model=case.model,
        quant=case.model.quant.value, stage=0, requests=("req0",), phase="decode",
        name="q_absorb", deps=("s0.l0.q_b",), tokens=_TOKENS_PHYSICAL, heads=_HEADS,
        input_width=_NOPE_DIM, output_width=_LATENT_DIM, role="key_absorption",
    )
    assert node.op_id == "s0.l0.q_absorb"
    assert not node.ports.input_shape.present
    assert not node.ports.output_shape.present
    assert tuple((p.port.value, p.shape.value) for p in node.ports.tensor_inputs) == (
        ("input", (_TOKENS_PHYSICAL, _HEADS, _NOPE_DIM)),
        ("weight", (_HEADS, _NOPE_DIM, _LATENT_DIM)),
    )
    assert len(node.ports.tensor_outputs) == 1
    out_geom = node.ports.tensor_outputs[0]
    assert out_geom.port == PortName("output")
    assert out_geom.shape == Slot.of((_TOKENS_PHYSICAL, _HEADS, _LATENT_DIM))
    assert out_geom.dtype == Slot.of(DTypeCode.BF16)
    matrix = node.execution.matrix.value
    assert matrix.matrix_input_capacity_shape == Slot.of((_TOKENS_PHYSICAL, _HEADS, _NOPE_DIM))
    assert matrix.matrix_output_capacity_shape == Slot.of((_TOKENS_PHYSICAL, _HEADS, _LATENT_DIM))

    # Graph capture narrowing active < physical must remain exact through produced_values_logical.
    captured = replace(
        node,
        capture=Slot.of(PhysicalCaptureDeclaration(
            graph_active_query_rows=Slot.of(_TOKENS_ACTIVE),
            graph_physical_query_rows=Slot.of(_TOKENS_PHYSICAL),
        )),
    )
    (produced,) = produced_values_logical(captured)
    assert tuple(produced["logical_shape"]) == (_TOKENS_ACTIVE, _HEADS, _LATENT_DIM)
    assert tuple(produced["storage_shape"]) == (_TOKENS_PHYSICAL, _HEADS, _LATENT_DIM)
    assert produced["dtype"] == "bf16"

    meta = batched_matrix_metadata(
        tokens=_TOKENS_PHYSICAL, heads=_HEADS, input_width=_NOPE_DIM,
        output_width=_LATENT_DIM, role="grouped_output",
    )
    assert meta.matrix.value.matrix_output_capacity_shape == Slot.of((_TOKENS_PHYSICAL, _HEADS, _LATENT_DIM))


@pytest.mark.parametrize(("alias_dtype", "canonical_dtype"), [("float16", "fp16"), ("bfloat16", "bf16")])
def test_absorption_matrix_preserves_non_canonical_dtype_alias_alignment(
    alias_dtype: str, canonical_dtype: str,
) -> None:
    case = compose_case("deepseek-v3.2", _A5, options={
        "admission_mode": _PROBE, "layers": 1, "tp": 4, "quant": "bf16", "graph_capture_mode": "none",
    })
    alias_quant = QuantSpec(
        name=alias_dtype, weight_format=alias_dtype, activation_format=alias_dtype,
        output_format=alias_dtype, native_format=alias_dtype,
    )
    model = replace(case.model, quant=Slot.of(alias_quant), activation_dtype=alias_dtype)
    (node,) = absorption_matrix_logical(
        prefix="s0.l0", plan=model.layer_plans[0], model=model, quant=alias_quant,
        stage=0, requests=("req0",), phase="decode", name="q_absorb", deps=("s0.l0.q_b",),
        tokens=_TOKENS_PHYSICAL, heads=_HEADS, input_width=_NOPE_DIM,
        output_width=_LATENT_DIM, role="key_absorption",
    )
    (produced,) = produced_values_logical(node)
    assert produced["dtype"] == canonical_dtype
    assert node.logical_outputs[0].dtype == DTypeCode(canonical_dtype)


def test_mixed_batch_v_expand_preserves_padding_view_for_gated_output() -> None:
    case = compose_case("deepseek-r1", _A3, options={
        "admission_mode": _PROBE, "layers": 1, "tp": 2, "ep": 1, "quant": "bf16",
        "graph_capture_mode": "none",
    })
    gated_plans = LayerSequence.from_layers(
        replace(plan, mla_output_gate=True) for plan in case.model.layer_plans
    )
    model = replace(case.model, layer_plans=gated_plans)
    runtime = Software(parallel=case.runtime.parallel)
    views = (
        RequestView("pf0", _PREFILL_ROWS, 0, True, "prefill"),
        RequestView("dec0", 1, _NOPE_DIM, True, "decode"),
        RequestView("pad0", 1, 0, False, "decode", padding=True),
    )
    nodes, _ = Frontend().body_logical(model, runtime, views, mode="mixed", machine=case.machine)
    v_expand = next(node for node in nodes if node.op_id.endswith(".v_expand"))
    gated = next(node for node in nodes if node.op_id.endswith(".gated_output"))
    assert v_expand.ports.output_layout.present
    assert v_expand.ports.tensor_outputs[0].layout == v_expand.ports.output_layout
    (produced,) = produced_values_logical(v_expand)
    assert tuple(produced["logical_shape"]) == (1, _MIXED_DECODE_HEADS, _MIXED_DECODE_V_DIM)
    assert tuple(produced["storage_shape"]) == (_TOKENS_ACTIVE, _MIXED_DECODE_HEADS, _MIXED_DECODE_V_DIM)
    by_id = {node.op_id: node for node in nodes}
    values_by_id = {node.op_id: produced_values_logical(node) for node in nodes}
    uses = consumer_value_uses_logical(gated, by_id, values_by_id)
    assert (v_expand.op_id, "output") in uses


def test_paired_mla_pool_operands_builds_barrier_pool_and_affine_bindings() -> None:
    case = compose_case("kimi-k3.1", _A5, options={
        "admission_mode": _PROBE, "layers": 4, "tp": 4, "ep": 4, "quant": "bf16",
        "kv_cache_dtype": "bf16", "graph_capture_mode": "none",
    })
    env = CanonicalOriginSpine(case).resolve_environment(
        StepRequest("decode", 1, _LATENT_DIM, 1, scope="model", admission_mode=_PROBE),
    )
    abi = next(item for item in env.cache_state_abis if item.component_role == "mla_latent")
    writer_node = _cache_store_logical(
        op_id="s0.l0.kv_store", deps=("s0.l0.kv_a",), stage=0, layer=0,
        requests=("req0",), phase="decode",
        rows=_TOKENS_ACTIVE, row_bytes=_BF16_ROW_BYTES, dtype="bf16", kind="latent",
    )
    assert paired_mla_pool_writer_logical(writer_node)
    pool_node, bound_writer = paired_mla_pool_operands_logical(
        writer_node, abi, arch="A5", flat_slab=False, version=3,
    )
    assert pool_node.semantic_kind == "barrier"
    assert pool_node.logical_outputs[0].logical_bytes == 0
    assert pool_node.data_deps == ()
    assert pool_node.control_deps == ()
    assert not pool_node.execution.lowering.resource_work.present
    assert pool_node.ports.alias_of.present
    assert len(pool_node.ports.tensor_outputs) == 1
    assert pool_node.ports.tensor_outputs[0].port == PortName("pool")
    assert pool_node.ports.tensor_outputs[0].data_version == Slot.of(3)
    assert bound_writer.semantic_kind == "cache_store"
    assert bound_writer.execution.lowering.native_kind.value.value == symbols.KvRmsNormRopeCacheV2
    assert tuple(real.port_name for real in bound_writer.ports.affine_realizations) == ("k_cache", "ckv_cache")
    assert all(real.intent == "view_write" and real.accepts_strided for real in bound_writer.ports.affine_realizations)
    assert bound_writer.logical_outputs[0].dtype == DTypeCode.BF16
    assert bound_writer.logical_outputs[0].shape[0] == _TOKENS_ACTIVE
    assert pool_node.op_id in bound_writer.data_deps


def test_restore_sparse_decode_query_uses_output_layout_and_ssa_permute_view() -> None:
    case = compose_case("deepseek-v3.2", _A5, options={
        "admission_mode": _PROBE, "layers": 1, "tp": 2, "dcp": 2, "quant": "bf16",
        "graph_capture_mode": "none", "enable_sfa_dcp_sharded_indexer": True, "indexer_kv_dtype": "bf16",
    })
    runtime = replace(
        case.runtime,
        sharding_overrides=replace(case.runtime.sharding_overrides, sfa_dcp_force_tmajor_restore=True),
    )
    gather_node = _comm_logical(
        op_id="s0.l0.dcp_query_allgather", deps=("s0.l0.dcp_query_pack",),
        stage=0, layer=0, requests=("r0", "r1"), family="allgather", phase="decode",
        shape=(_TOKENS_ACTIVE, _HEADS, _KV_WIDTH), dtype="bf16",
    )
    restored = restore_sparse_decode_query_logical(gather_node)
    assert restored is not None
    updated_gather, view_node = restored
    assert view_node.op_id == "s0.l0.dcp_query_allgather.token_major"
    assert not updated_gather.ports.output_shape.present
    assert updated_gather.ports.output_layout.present
    assert updated_gather.ports.output_layout.value.shape == Slot.of((_HEADS, _TOKENS_ACTIVE, _KV_WIDTH))
    assert view_node.semantic_kind == "view"
    assert view_node.ports.materialized == Slot.of(False)
    assert len(view_node.ports.affine_realizations) == 1
    real = view_node.ports.affine_realizations[0]
    assert real.port_name == "output"
    assert real.source.present
    assert real.source.value.domain_shape == (_TOKENS_ACTIVE, _HEADS, _KV_WIDTH)
    assert real.source.value.stride_bits == (_BF16_BITS * _KV_WIDTH, _BF16_BITS * _TOKENS_ACTIVE * _KV_WIDTH, _BF16_BITS)

    # End-to-end compilation lowers the SSA permute view into a conserved Transpose feeding SparseFlashAttention.
    full_case = replace(case, runtime=runtime)
    _, _, kernels = _compile_rank0(
        full_case, StepRequest("decode", 1, _NOPE_DIM, _TOKENS_ACTIVE, scope="model", admission_mode=_PROBE),
    )
    (transpose,) = (k for k in kernels if k.abi_binding.device_kernel_expansion == ("Transpose",))
    assert transpose.spec.affine_transfer.value.destination.shape == (_TOKENS_ACTIVE, _NOPE_DIM, _KV_WIDTH)


def test_kv_store_reconcile_and_nope_c8_scatter_use_cache_store_op() -> None:
    case = compose_case("kimi-k3.1", _A3, options={
        "admission_mode": _PROBE, "layers": 1, "tp": 2, "quant": "bf16",
        "kv_cache_dtype": "int8", "indexer_kv_dtype": "int8", "graph_capture_mode": "none",
    })
    plan = case.model.layer_plans[0]
    initial = _cache_store_logical(
        op_id="s0.l0.kv_store", deps=("s0.l0.kv_norm",), stage=0, layer=0,
        requests=("req0",), phase="decode",
        rows=_TOKENS_PHYSICAL, row_bytes=_BF16_ROW_BYTES, dtype="bf16", kind="latent",
    )
    ungrouped_fmt = CacheFormat(
        dtype="bf16", group_size=0, packed_elements=1, scale_dtype="none",
        suffix_elements=0, suffix_dtype="none",
    )
    reconciled_plain = reconcile_kv_store_format_logical(
        initial, model=case.model, cache_fmt=ungrouped_fmt, cache_region="mla_kv",
        rows=_TOKENS_PHYSICAL, width=_LATENT_DIM, row_bytes=_LATENT_DIM * 2,
    )
    assert reconciled_plain.semantic_kind == "cache_store"
    assert reconciled_plain.logical_outputs[0].shape == (_TOKENS_PHYSICAL, _LATENT_DIM * 2)
    assert reconciled_plain.logical_outputs[0].logical_bytes == _TOKENS_PHYSICAL * _LATENT_DIM * 2 * 2
    assert len(reconciled_plain.execution.memory.memory_accesses) == 1
    assert reconciled_plain.execution.memory.memory_accesses[0].bytes == float(_TOKENS_PHYSICAL * _LATENT_DIM * 2)

    c8_fmt = CacheFormat(
        dtype="int8", group_size=_C8_GROUP, packed_elements=1, scale_dtype="fp32",
        suffix_elements=0, suffix_dtype="none",
    )
    quant_node, concat_node, scatter_node = build_nope_c8_kv_store_chain_logical(
        initial, prefix="s0.l0", model=case.model, plan=plan, cache_fmt=c8_fmt,
        store_rows=_TOKENS_PHYSICAL, expected_row_bytes=_C8_ROW_BYTES,
        stage=0, layer=0, requests=("req0",), phase="decode",
    )
    assert quant_node.execution.lowering.native_kind.value.value == "DynamicBlockQuant"
    assert concat_node.execution.lowering.native_kind.value.value == "ConcatD"
    assert scatter_node.semantic_kind == "cache_store"
    assert scatter_node.logical_outputs[0].dtype == DTypeCode.INT8
    assert scatter_node.logical_outputs[0].shape == (_TOKENS_PHYSICAL, _C8_ROW_BYTES)
    assert scatter_node.logical_outputs[0].logical_bytes == _TOKENS_PHYSICAL * _C8_ROW_BYTES
    assert len(scatter_node.execution.memory.memory_accesses) == 1
    assert scatter_node.execution.memory.memory_accesses[0].bytes == float(_TOKENS_PHYSICAL * _C8_ROW_BYTES)
    assert scatter_node.execution.lowering.native_kind.value.value == "ScatterNdUpdateSk"


def test_epilog_policy_helpers_prefer_typed_feature_plan_and_hardware() -> None:
    case = compose_case("deepseek-v3.2", _A5, options={
        "admission_mode": _PROBE, "layers": 1, "tp": 1, "quant": "bf16", "graph_capture_mode": "none",
    })
    base_plan = CanonicalOriginSpine(case).resolve_environment(
        StepRequest("decode", 1, _NOPE_DIM, 1, scope="model", admission_mode=_PROBE),
    ).feature_plan
    eager_plan = replace(
        base_plan,
        capture=replace(base_plan.capture, capture_mode="NONE", enable_torch_compile=False, raw_eager_baseline=True),
    )
    non_eager_plan = replace(base_plan, capture=replace(base_plan.capture, raw_eager_baseline=False))
    rt_eager = Software(stack_context=RuntimeStackContext(raw_eager=True))
    rt_plain = Software()
    hw_a5 = Hardware(name="test-a5", arch_family="A5", dies=(), links=())

    assert raw_eager_requested(rt_plain, feature_plan=eager_plan) is True
    assert raw_eager_requested(rt_eager, feature_plan=non_eager_plan) is False
    assert native_fusion_active(rt_plain, hw_a5, feature_plan=non_eager_plan) is True
    assert native_fusion_active(rt_plain, hw_a5, feature_plan=eager_plan) is False
    assert native_fusion_active(
        Software(
            execution_overrides=RuntimeExecutionOverrides(
                execution_policy=Slot.of(OpExecutionPolicy(automatic_optional_fusions=Slot.of(False))),
            ),
        ),
        hw_a5, feature_plan=non_eager_plan,
    ) is False
    hw_non_ascend = Hardware(name="test-gpu", arch_family="NVIDIA", dies=(), links=())
    rt_a5_meta = Software(stack_context=RuntimeStackContext(target_arch="A5"))
    assert native_fusion_active(rt_a5_meta, hw_non_ascend, feature_plan=non_eager_plan) is False


@pytest.mark.parametrize(
    ("model", "hw", "opts", "req"),
    [
        pytest.param(
            "glm-5.3-flash", _A5,
            {"layers": 4, "tp": 2, "dp": 2, "ep": 4, "quant": "w8a8_mxfp8", "kv_cache_dtype": "int8"},
            StepRequest("decode", 1, _CONTEXT_1K, _TOKENS_PHYSICAL, scope="model", admission_mode=_PROBE),
            id="glm53-a5-c8kv-decode",
        ),
        pytest.param(
            "glm-5.3-flash", _A3,
            {"layers": 4, "tp": 2, "dp": 2, "ep": 4, "quant": "w8a8", "kv_cache_dtype": "int8",
             "spec_method": "mtp", "mtp_proposal_tokens": _MTP_PROPOSALS, "mtp_acceptance_length": _MTP_ACCEPT},
            StepRequest("decode", _MTP_QUERY_TOKENS, _CONTEXT_1K, _TOKENS_PHYSICAL, scope="model", admission_mode=_PROBE),
            id="glm53-a3-c8kv-mtp3",
        ),
        pytest.param(
            "kimi-k3.1-pro-w4a8-mxfp", _A5,
            {"layers": 4, "tp": 2, "dp": 1, "ep": 2, "dcp": 2, "kv_cache_dtype": "fp8",
             "indexer_kv_dtype": "fp8", "stack_version": StackReleasePin.ASCEND_NIGHTLY.value,
             "graph_capture_mode": "none"},
            StepRequest("decode", 1, _CONTEXT_1K, _TOKENS_PHYSICAL, scope="model", admission_mode=_PROBE),
            id="k31-a5-dcp2-fp8kv",
        ),
        pytest.param(
            "kimi-k3.1", _A3,
            {"layers": 4, "tp": 2, "dp": 1, "ep": 2, "quant": "bf16", "kv_cache_dtype": "int8",
             "indexer_kv_dtype": "int8", "graph_capture_mode": "none"},
            StepRequest("decode", 1, _CONTEXT_1K, _TOKENS_PHYSICAL, scope="model", admission_mode=_PROBE),
            id="k31-a3-c8kv-decode",
        ),
        pytest.param(
            "deepseek-v3.2", _A5,
            {"layers": 1, "tp": 2, "dp": 1, "ep": 1, "dcp": 2, "quant": "bf16", "graph_capture_mode": "none"},
            StepRequest("decode", 1, _CONTEXT_4K, 1, scope="model", admission_mode=_PROBE),
            id="dsv32-a5-dcp2-decode",
        ),
    ],
)
def test_live_glm53_and_k31_mla_pipelines_preserve_single_source_request_geometry(
    model: str, hw: str, opts: Mapping[str, str | int | float | bool], req: StepRequest,
) -> None:
    case = compose_case(model, hw, options={"admission_mode": _PROBE, **opts})
    invocation, _, kernels = _compile_rank0(case, req)
    attn_nodes = [
        node for node in invocation.logical_graph.nodes_by_rank[0][1]
        if node.op_id.endswith((".latent_attention0", ".latent_attention_batch"))
    ]
    assert attn_nodes
    assert any(k.occurrence_key[-1].endswith(("latent_attention0", "latent_attention_batch")) for k in kernels)
    single_mla = [node for node in attn_nodes if node.op_id.endswith(".latent_attention0")]
    assert all(
        node.execution.attention.context_rows.value <= sum(seq.context for seq in node.execution.attention.sequences)
        for node in single_mla
    )
    if model == "deepseek-v3.2":
        assert len(single_mla) == 1
        assert len(single_mla[0].logical_outputs[0].shape) == 3
        assert single_mla[0].execution.attention.sequences[0].context == _CONTEXT_4K + 1
        assert (
            single_mla[0].execution.attention.context_rows.value
            < single_mla[0].execution.attention.sequences[0].context
        )
