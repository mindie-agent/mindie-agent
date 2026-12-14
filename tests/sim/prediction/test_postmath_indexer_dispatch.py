# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression coverage for independent index precision and TurboQuant KV packets."""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import replace
from typing import Literal

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.abi_registry.vllm_ascend_csrc import SHARDED_QUANT_INDEXER_ABI
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog import load_model
from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry
from mindie_agent.sim.hub.lowering import project_logical_nodes
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import CacheDtypeBinding, DTypeCode, PortName
from mindie_agent.sim.ir.leaf_specs import (
    SparseIndexerKernelSpec,
    index_score_selection_work,
    sort32_topk_work,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import OpPortContract
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import OpAttentionContract, OpExecutionContract
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend.driver import Frontend
from mindie_agent.sim.prediction.frontend.mla_head_builders import LogicalMlaBuilder
from mindie_agent.sim.prediction.frontend.mla_indexer_geometry import (
    index_arithmetic_dtype,
    index_cache_format,
    index_cache_is_packed,
    index_operands_quantized,
)
from mindie_agent.sim.prediction.frontend.mla_indexer_selection import (
    build_semantic_index_selection_logical,
)
from mindie_agent.sim.prediction.frontend.quant_indexer_builders import (
    _span_metrics,
)
from mindie_agent.sim.prediction.frontend.quant_indexer_builders import (
    declare_logical as declare_quant_indexer_logical,
)
from mindie_agent.sim.prediction.values.typed import produced_values_logical
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.case import RuntimeStackContext, Software
from mindie_agent.sim.schema.checkpoint import (
    CacheQuantRule,
    CheckpointProvenance,
    CheckpointQuantMap,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import JsonValue
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import (
    CacheRegionFormatSpec,
    LayerCacheRegionEntry,
    QuantSpec,
)
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.stack import CacheStateABI, ResolvedStackOptions
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.stacks.vllm_ascend.profiles import normalize_hw_family
from mindie_agent.sim.stacks.vllm_ascend.quant_policy import (
    _detect_kv_mode,
    _resolve_index_dtype,
    _schema_kv_tag,
    build_cache_state_abis,
    instantiate_runtime_quant_plan,
)
from tests.profiler.live_npu_bench_support import require_live_npu

_A3 = "Ascend910_9362"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_PHASE: Literal["decode"] = "decode"
_ROLE = "colocated"
_W8A8 = QuantSpec(
    "W8A8", weight_format="int8", activation_format="int8", expert_weight_format="int8",
    kv_dtype="int8", index_dtype="bf16", index_scale_dtype="none",
)


def _model(quant: QuantSpec = _W8A8, *, layers: int = 1) -> ModelSpec:
    model = load_model("deepseek-v3.2")
    return replace(model, layers=layers, layer_plans=tuple(model.layer_plans)[:layers], quant=Slot.of(quant))


def _checkpoint(rule: CacheQuantRule) -> CheckpointQuantMap:
    return CheckpointQuantMap(
        CheckpointProvenance("explicit-preset/w8a8", "explicit_synthetic_preset", origin="explicit_synthetic_preset"),
        native_float_dtype="bf16", model_quant_type="W8A8", cache_rule=rule,
    )


def _cache_abis(
    model: ModelSpec, rule: CacheQuantRule, hw: str, opts: Mapping[str, JsonValue],
    *, speculative_k: int = 0,
) -> tuple[tuple[CacheStateABI, ...], tuple[CacheStateABI, ...]]:
    kv, index, _, _, _, _ = build_cache_state_abis(
        model, _checkpoint(rule), hw=hw, parallel=ParallelSpec(),
        effective_opts=opts, role=_ROLE, phase=_PHASE,
        speculative_k=speculative_k, recoverssm_active=False,
    )
    return kv, index


def _select(
    model: ModelSpec, hw: str, *, layer: int = 0, sharded_wrapper: bool = False,
) -> LogicalOpNode:
    plan = model.layer_plans[layer]
    quant = model.quant.value
    dtype = index_arithmetic_dtype(model, quant, plan=plan, phase=_PHASE)
    dtype_code = DTypeCode(dtype)
    elem_bytes = 1 if dtype == "int8" else 2
    views = (RequestView("request", 1, 128, True, _PHASE),)
    query_shape = (1, plan.index_heads, plan.index_dim)
    query_ports = OpPortContract()
    prior_nodes: list[LogicalOpNode] = []
    key_deps: tuple[str, ...] = ()
    if sharded_wrapper:
        query_ports = OpPortContract(tensor_outputs=(
            TensorGeometry(PortName("payload"), Slot.of(DTypeCode.INT8), Slot.of(query_shape)),
            TensorGeometry(PortName("index_scales"), Slot.of(DTypeCode.FP16), Slot.of((1, plan.index_heads))),
        ))
        scale_node = LogicalOpNode(
            op_id="mla.index_key_scale", semantic_kind="vector", layer_idx=plan.index, role=_PHASE,
            logical_inputs=(), logical_outputs=(TensorSpec("output", (1,), DTypeCode.FP16, 2),),
            data_deps=(), control_deps=(), quant_role="vector", stage=0, requests=("request",),
            execution=OpExecutionContract(attention=OpAttentionContract(cache_kind=Slot.of("index_scale_store"))),
        )
        prior_nodes.append(scale_node)
        key_deps = (scale_node.op_id,)
    query = LogicalOpNode(
        op_id="mla.index_query", semantic_kind="vector", layer_idx=plan.index, role=_PHASE,
        logical_inputs=(),
        logical_outputs=(TensorSpec("payload", query_shape, dtype_code, plan.index_heads * plan.index_dim * elem_bytes),),
        data_deps=(), control_deps=(), quant_role="vector", ports=query_ports, stage=0, requests=("request",),
    )
    weights = LogicalOpNode(
        op_id="mla.index_weights", semantic_kind="vector", layer_idx=plan.index, role=_PHASE,
        logical_inputs=(),
        logical_outputs=(TensorSpec("output", (1, plan.index_heads), DTypeCode.BF16, plan.index_heads * 2),),
        data_deps=(), control_deps=(), quant_role="vector", stage=0, requests=("request",),
    )
    key = LogicalOpNode(
        op_id="mla.index_store", semantic_kind="vector", layer_idx=plan.index, role=_PHASE,
        logical_inputs=(),
        logical_outputs=(TensorSpec("output", (1, plan.index_dim), dtype_code, plan.index_dim * elem_bytes),),
        data_deps=key_deps, control_deps=(), quant_role="vector", stage=0, requests=("request",),
    )
    prior_nodes.extend((query, weights, key))
    emitted, _, op_id, _ = build_semantic_index_selection_logical(
        prior_nodes,
        prefix="mla", stage=0, layer=plan.index, requests=("request",), phase=_PHASE,
        deps=(query.op_id, weights.op_id, key.op_id), views=views, plan=plan, model=model, quant=quant,
        parallel=ParallelSpec(), shard=1,
        runtime=Software(stack_context=RuntimeStackContext(target_arch=hw.upper())), score_rows=views[0].kv_len,
    )
    return next(node for node in emitted if node.op_id == op_id)


def _assert_selection(op: LogicalOpNode, dtype: str, symbol: str, score_dtype: str, topk: int) -> None:
    assert op.execution.lowering.native_kind.value.value == symbol
    kernel = op.execution.kernels.value.sparse_indexer.value
    assert (kernel.query_dtype, kernel.cache_dtype) == (dtype, dtype)
    indices, scores = op.ports.tensor_outputs
    score_item_bytes = {"bf16": 2, "fp32": 4}[score_dtype]
    assert (indices.port.value, indices.dtype.value.value) == ("sparse_indices", "int32")
    assert (scores.port.value, scores.dtype.value.value) == ("candidate_scores", score_dtype)
    assert scores.storage_bytes.value == topk * score_item_bytes
    assert sum(v["write_bytes"] for v in produced_values_logical(op)) == topk * (4 + score_item_bytes)


def test_compressed_index_work_matches_source_and_bound_kernel() -> None:
    spec = SparseIndexerKernelSpec(query_tokens=4, scanned_rows=266, compress_ratio=2,
                                  request_spans=((4, 532),))
    assert spec.visible_pairs() == _span_metrics(((4, 528, 532),), 2, 2048)[0] == 1060
    assert sort32_topk_work(4, 272) == 4864
    assert index_score_selection_work(32771, 4, 32771) == 524336


def test_complete_quant_indexer_lowers_its_indices_native_view() -> None:
    model = load_model("deepseek-v4-flash-0731")
    plan = next(layer for layer in model.layer_plans if layer.indexer)
    views = (RequestView("request", 1, 128, True, _PHASE),)
    builder = LogicalMlaBuilder("mla", plan, 0, views, model, _PHASE)
    builder.add(declare_quant_indexer_logical(
        arch="A3", prefix=builder.prefix, stage=builder.common["stage"], layer=builder.common["layer"],
        requests=builder.common["requests"], phase=builder.common["phase"],
        model=model, deps=(), views=views, plan=plan, quant=model.quant.value, parallel=ParallelSpec(),
    ))
    node, = project_logical_nodes(
        tuple(builder.nodes), _PHASE, CacheDtypeBinding(DTypeCode.INT8, Slot(), Slot(), "", "", False, "ND", "none"),
    )
    assert node.logical_attrs.abi.value.native_tensor_view_kind.value == "indices"


@pytest.mark.tier0
@pytest.mark.parametrize("kv_tag", ["C8", "BF16", "FP8_E4M3"])
@pytest.mark.parametrize("index_tag", ["", "auto", "none", "BFLOAT16"])
def test_unquantized_index_has_independent_native_planes(kv_tag: str, index_tag: str) -> None:
    model = _model()
    arch = "a5" if kv_tag == "FP8_E4M3" else "a3"
    kv, index = _cache_abis(model, CacheQuantRule(kv_tag=kv_tag, index_tag=index_tag), arch, {})
    assert kv[0].planes[0].dtype == {"C8": "int8", "BF16": "bf16", "FP8_E4M3": "fp8_e4m3"}[kv_tag]
    assert tuple(plane.dtype for plane in index[0].planes) == ("bf16",)
    assert not index_operands_quantized(model.quant.value, model, plan=model.layer_plans[0], phase=_PHASE)
    assert index_cache_format(model).dtype == "bf16"
    _assert_selection(_select(model, arch), "bf16", "npu_lightning_indexer", "fp32", model.layer_plans[0].index_topk)


@pytest.mark.tier1
@pytest.mark.parametrize("kv_dtype", ["int8", "bf16"])
def test_a3_w8a8_sparse_mla_lowers_without_index_quantization(kv_dtype: str) -> None:
    case = compose_case("deepseek-v3.2", _A3, options={
        "admission_mode": _PROBE, "quant": _W8A8.to_dict(), "kv_cache_dtype": kv_dtype,
        "indexer_kv_dtype": "auto", "layers": 1, "tp": 2, "dp": 1, "ep": 1,
        "graph_capture_mode": "none", "enable_force_eplb": False,
    })
    spine = CanonicalOriginSpine(case)
    request = StepRequest(_PHASE, 1, 256, 1, scope="model", admission_mode=_PROBE)
    _, quant_plan, _ = spine._ingest_step_contracts(request)
    index_abis = quant_plan.index_cache_abi
    assert index_abis and all(abi.planes[0].dtype == "bf16" for abi in index_abis)
    from mindie_agent.sim.schema.workload import IterationPlan

    work = Frontend().lower_iteration_logical(
        IterationPlan((RequestView("r0", 1, 256, True, _PHASE),)),
        case.model, case.runtime, case.machine, resource_fusion=False,
    )
    assert work.nodes
    nodes = work.nodes
    selection, = (node for node in nodes if node.op_id.endswith(".index_lightning"))
    assert selection.execution.lowering.native_kind.value.value in {symbols.LightningIndexer, "npu_lightning_indexer"}
    kernel = selection.execution.kernels.value.sparse_indexer.value
    assert (kernel.query_dtype, kernel.cache_dtype) == ("bf16", "bf16")
    assert not [
        (node.op_id, node.semantic_kind) for node in nodes
        if "quant_lightning" in node.op_id
        or node.op_id.endswith((".index_query_quantize", ".index_key_quantize", ".index_weights_fp16",
                                ".index_weights_fp32"))
    ]


@pytest.mark.tier0
@pytest.mark.parametrize(("arch", "dtype", "scale", "sharded_wrapper", "score_dtype"), [
    ("a3", "int8", "fp16", False, "bf16"),
    ("a3", "int8", "fp16", True, "fp32"),
    ("a5", "fp8_e4m3", "fp32", False, "bf16"),
])
def test_explicit_quantized_index_retains_its_score_abi(
    arch: str, dtype: str, scale: str, sharded_wrapper: bool, score_dtype: str,
) -> None:
    model = _model(replace(_W8A8, index_dtype=dtype, index_scale_dtype=scale))
    for rule, opts in (
        (CacheQuantRule(kv_tag="BF16"), {}),
        (CacheQuantRule(kv_tag="BF16", index_tag="BF16"), {"indexer_kv_dtype": dtype, "indexer_kv_dtype_explicit": True}),
        (CacheQuantRule(kv_tag="BF16", index_tag=dtype, index_scale_dtype=scale), {}),
    ):
        _, index = _cache_abis(model, rule, arch, opts)
        assert tuple(plane.dtype for plane in index[0].planes) == (dtype, scale)
    assert index_operands_quantized(model.quant.value, model, plan=model.layer_plans[0], phase=_PHASE)
    assert index_cache_format(model).dtype == dtype
    op = _select(model, arch, sharded_wrapper=sharded_wrapper)
    _assert_selection(op, dtype, symbols.QuantLightningIndexerV2, score_dtype, model.layer_plans[0].index_topk)
    abi = SHARDED_QUANT_INDEXER_ABI if sharded_wrapper else symbols.QuantLightningIndexerV2
    assert {
        output for entry in resolve_abi_registry().lookup(abi, arch.upper(), available_only=False)
        for outputs in entry.allowed_output_tuples for output in outputs if output.startswith("sparse_values:")
    } == {f"sparse_values:{score_dtype}:ND"}


@pytest.mark.tier0
def test_index_region_overrides_are_owner_and_phase_specific() -> None:
    model = _model(layers=3)
    packed = CacheRegionFormatSpec(
        region_key="index_k:decode", dtype="uint8", packed_elements=2, group_size=32, scale_dtype="e8m0",
    )
    model = replace(model, cache_policy=replace(
        model.cache_policy,
        cache_representations=(
            CacheRegionFormatSpec(region_key="index_k", dtype="int8", group_size=128, scale_dtype="fp16"),
        ),
        layer_cache_representations=(
            LayerCacheRegionEntry(layer_index=1, regions=(packed,)),
            LayerCacheRegionEntry(layer_index=2, regions=(CacheRegionFormatSpec(region_key="index_k:decode", dtype="bf16"),)),
        ),
    ))
    first, second, third = model.layer_plans
    _, index = _cache_abis(model, CacheQuantRule(kv_tag="BF16"), "a5", {})
    assert tuple(abi.planes[0].dtype for abi in index) == ("int8", "uint8", "bf16")
    assert index_cache_is_packed(model, plan=second, phase="decode")
    assert index_cache_format(model, plan=second, phase="prefill").dtype == "int8"
    assert index_operands_quantized(model.quant.value, model, plan=second, phase="decode")
    assert index_arithmetic_dtype(model, model.quant.value, plan=second, phase="decode") == "bf16"
    _assert_selection(_select(model, "a5", layer=1), "bf16", symbols.QuantLightningIndexerV2, "bf16", second.index_topk)
    assert not index_operands_quantized(model.quant.value, model, plan=third, phase="decode")
    _assert_selection(_select(model, "a5", layer=2), "bf16", "npu_lightning_indexer", "fp32", third.index_topk)
    consumer = replace(second, index_k_owner_layer_id=first.index, owns_index_k=False)
    assert index_cache_format(model, plan=consumer, phase="decode").dtype == "int8"


@pytest.mark.tier0
def test_target_scoped_index_tag_preserves_native_and_quantized_layers() -> None:
    model = _model(layers=2)
    rule = CacheQuantRule(kv_tag="C8", index_tag="INT8", layer_scoped_index=((1, "auto"),))
    _, index = _cache_abis(model, rule, "a3", {})
    assert tuple(abi.planes[0].dtype for abi in index) == ("int8", "bf16")
    _, explicit_index = _cache_abis(
        model, rule, "a3", {"indexer_kv_dtype": "float16", "indexer_kv_dtype_explicit": True},
    )
    assert tuple(abi.planes[0].dtype for abi in explicit_index) == ("fp16", "fp16")


@pytest.mark.tier0
def test_auto_va_weight_projection_keeps_index_native() -> None:
    case = compose_case("deepseek-v3.2", _A3, options={"admission_mode": _PROBE, "layers": 1})
    options = ResolvedStackOptions(
        "vllm-ascend", "shipping", effective_mechanisms=(("target_quant_projection", "auto_va"),),
    )
    runtime_quant = instantiate_runtime_quant_plan(
        _model(), _checkpoint(CacheQuantRule()), case.machine, ParallelSpec(), options,
        role=_ROLE, phase=_PHASE,
    )
    assert runtime_quant.index_cache_abi[0].planes[0].dtype == "bf16"


@pytest.mark.tier0
@pytest.mark.parametrize(("kv_tag", "recipe"), [("C8", "mla_int8_fp32"), ("TURBOQUANT_4BIT_NC", "turboquant_sfa")])
def test_draft_index_tag_is_independent_of_draft_kv(kv_tag: str, recipe: str) -> None:
    model = replace(_model(), name="deepseek-v3.2-draft-policy")
    draft = model.auxiliary.value.mtp.value.layer_plans[0]
    native_id = draft.native_layer_id if draft.native_layer_id >= 0 else draft.index
    rule = CacheQuantRule(
        kv_tag="BF16", index_tag="INT8",
        draft_layer_scoped_kv=((native_id, kv_tag),),
        draft_layer_scoped_index=((native_id, "auto"),),
    )
    kv, index = _cache_abis(model, rule, "a3", {"spec_method": "mtp"}, speculative_k=1)
    target_idx, draft_idx = index
    assert (target_idx.scope, target_idx.planes[0].dtype) == ("target", "int8")
    assert (draft_idx.scope, tuple(plane.dtype for plane in draft_idx.planes)) == ("draft", ("bf16",))
    draft_kv, = (abi for abi in kv if abi.scope == "draft")
    assert draft_kv.recipe_abi_id == recipe


@pytest.mark.tier0
@pytest.mark.parametrize(("variant", "recipe", "row_bytes"), [
    ("latent_mqa", "turboquant_v4", 258),
    ("latent_mla", "turboquant_sfa", 386),
])
def test_turboquant_packet_planes_and_index_dtype(variant: str, recipe: str, row_bytes: int) -> None:
    model = _model()
    plan = replace(model.layer_plans[0], mla_variant=variant)
    model = replace(model, layer_plans=(plan,))
    rule = CacheQuantRule(kv_tag="TuRbOqUaNt_4BiT_Nc")
    options: dict[str, JsonValue] = {"indexer_kv_dtype": "auto"}
    mode, scale, faquant, dispositions = _detect_kv_mode(
        _checkpoint(rule), hw="a3", native_float="bf16", effective_opts=options, is_mla=True,
    )
    assert (mode, scale, faquant, dispositions) == ("turboquant_4bit_nc", "", False, [])
    assert _schema_kv_tag(mode, scale, is_mla=True, has_faquant=faquant, native_float="bf16") == "FLOAT"
    with pytest.raises(ModelingError, match="^turboquant_requires_latent_attention$"):
        _detect_kv_mode(_checkpoint(rule), hw="a3", native_float="bf16", effective_opts=options, is_mla=False)
    kv, index = _cache_abis(model, rule, "a3", options)
    assert kv
    for abi in kv:
        assert abi.recipe_abi_id == recipe
        packet, = abi.planes
        assert (packet.plane_id, packet.dtype, packet.physical_shape) == ("turboquant_packet", "uint8", (row_bytes,))
        assert packet.bytes_per_unit == packet.exact_bytes() == row_bytes
    assert index[0].planes[0].dtype == _resolve_index_dtype("auto", hw="a3", native_float="bf16") == "bf16"
    assert _resolve_index_dtype("INT8", hw="a3", native_float="bf16") == "int8"


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_live_native_indexer_with_w8a8_c8_policy() -> None:
    torch, torch_npu = require_live_npu()
    arch = normalize_hw_family(torch.npu.get_device_name(torch.npu.current_device()))
    model = _model()
    plan = model.layer_plans[0]
    _, index = _cache_abis(model, CacheQuantRule(kv_tag="C8"), arch, {})
    assert index[0].planes[0].dtype == "bf16"
    selection = _select(model, arch)
    assert selection.execution.lowering.native_kind.value.value == "npu_lightning_indexer"

    device = torch.device("npu", torch.npu.current_device())
    rows = 128
    query = torch.ones((1, plan.index_heads, plan.index_dim), dtype=torch.bfloat16, device=device)
    weights = torch.ones((1, plan.index_heads), dtype=torch.bfloat16, device=device)
    key = torch.arange(rows, dtype=torch.bfloat16, device=device).view(rows, 1, 1)
    key = key.expand(rows, 1, plan.index_dim).contiguous()
    indices, *_ = torch_npu.npu_lightning_indexer(
        query, key, weights,
        actual_seq_lengths_query=torch.tensor([1], dtype=torch.int32, device=device),
        actual_seq_lengths_key=torch.tensor([rows], dtype=torch.int32, device=device),
        layout_query="TND", layout_key="TND", sparse_count=1, sparse_mode=0,
    )
    assert indices.dtype == torch.int32
    assert indices.item() == rows - 1
