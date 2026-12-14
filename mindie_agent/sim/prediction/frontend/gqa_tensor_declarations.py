# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Declare GQA tensor views, normalization, rotary, and cache stores."""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, TypeAlias, TypedDict

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.cache_format import CacheFormat, gqa_kv_formats
from mindie_agent.sim.catalog.npu_checkpoints import (
    DENSE_C8_NZ_D0,
    declared_kv_quant_tag,
    dense_c8_channel_quantization,
)
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import NodeId, SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import AttentionTensorView, OpPortContract
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    NativeSelection,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.prediction.cache_representation import store as representation_store
from mindie_agent.sim.prediction.frontend.gqa_fia_geometry import paged_fia_plan
from mindie_agent.sim.prediction.frontend.indexer_call_geometry import is_qsa_pooled_indexer
from mindie_agent.sim.prediction.frontend.partial_attention_builders import (
    _vector_node_logical,
)
from mindie_agent.sim.prediction.fusion_regions import (
    node_primary_shape,
)
from mindie_agent.sim.prediction.memory_traffic import require_machine_memory_hierarchy
from mindie_agent.sim.prediction.ssa_builder import (
    LogicalGraphBuilder,
    build_affine_realization,
)
from mindie_agent.sim.prediction.structure_groups import _DeclaredSubgraph
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_codec import freeze_json
from mindie_agent.sim.schema.stack import StackValue
from mindie_agent.sim.schema.tensors import TensorLayout

if TYPE_CHECKING:
    from mindie_agent.sim.ir.affine_legalize import AffinePortRealization
    from mindie_agent.sim.ir.logical_graph import LogicalRole
    from mindie_agent.sim.prediction.operators.attention.leaf import AttentionPolicy
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import CacheRegionFormatSpec, LayerPlan, QuantSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.physical_mechanisms import MemoryHierarchySpec
    from mindie_agent.sim.schema.tensors import TensorLayoutFields
    from mindie_agent.sim.schema.workload import RequestView

    class _NormRopeView(TypedDict):
        input_shape: tuple[int, ...]
        dtype: str
        input_views: dict[str, TensorLayoutFields]
        output_shapes: dict[str, tuple[int, int]]
        required_output_slots: int | tuple[str, ...]


class _FiaPort(TypedDict, total=False):
    role: str
    direction: str
    shape: tuple[int, ...]
    dtype: str
    layout: str
    required: bool


class _FiaPlan(TypedDict):
    ports: dict[str, _FiaPort | None]
    layouts: dict[str, str]


_GqaField: TypeAlias = "StackValue | Mapping[str, StackValue | _FiaPlan]"
_GqaFields = tuple[tuple[str, _GqaField], ...]

_CALLER_ASCEND_CALLER_REPOSITORY = SourceRef('vllm-ascend', '', '', '')


_CALLER_OPS_TRITON_LINEARNORM_SPLIT_QKV_RMSNORM_MROPE_PY = SourceRef(
    '', '', 'vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_mrope.py', '',
)


QKV_OUTPUT_SLOTS: int = 4


_QKV_NORM_ROPE_SOURCE = MappingProxyType({
    "repository": _CALLER_ASCEND_CALLER_REPOSITORY.repository,
    "revision": "175ef4d49c2072f9233619636f0309f4f88b4e2c",
    "path": _CALLER_OPS_TRITON_LINEARNORM_SPLIT_QKV_RMSNORM_MROPE_PY.relative_path,
    "sha256": "ba3c7e740c3a2a9c8850733d3be77fefac79bc3ed02a45b4be076b58d6f7632d",
    "symbol": "triton_split_qkv_rmsnorm_mrope",
    "lines": "29-57,83-110,262-278,282-366",
    "source_state": "clean_at_revision",
    "scope": "independent_source_semantics; not_capture_binary_identity",
})


def _memory_hierarchy(
    machine: Hardware | None, *, hierarchy: MemoryHierarchySpec | None = None,
) -> MemoryHierarchySpec:
    """Declared device hierarchy for traffic planning; fails closed when absent."""
    return require_machine_memory_hierarchy(machine, hierarchy=hierarchy)


def uses_mrope_qkv_kernel(model: ModelSpec | None, plan: LayerPlan | None) -> bool:
    """True only when the layer uses AscendMRotaryEmbedding (split_qkv_rmsnorm_mrope)."""
    if (plan.q_output_gate if plan is not None else False) and not (plan.q_gate_separate if plan is not None else False):
        return True
    facts = dict((model.catalog_facts if model is not None else ()) or {})
    if facts.get("vision_config") or facts.get("has_vision_tower"):
        return True
    rope_params = facts.get("rope_parameters") or {}
    return isinstance(rope_params, Mapping) and bool(
        rope_params.get("mrope_section") or rope_params.get("mrope_interleaved"))


def _declare_group_logical(
    nodes: list[LogicalOpNode], *, key: str, role: str, family: str,
    members: Sequence[str], entries: Sequence[str], anchor: str,
    output_shapes: Mapping[str, tuple[int, ...]], native_kind: str,
    fusion_status: str = "declared", fusion_reason: str = "",
    native_fusion_eligible: bool = True,
) -> None:
    """Attach typed ``_DeclaredSubgraph`` membership directly onto SSA ``LogicalOpNode``s."""
    selected = set(members)
    outputs = tuple(
        TensorGeometry(PortName(name), shape=Slot.of(tuple(dims)))
        for name, dims in output_shapes.items()
    )
    selection = NativeSelection(
        implementation=native_kind,
        selector_label=fusion_status if native_fusion_eligible else "ineligible",
        reason=fusion_reason,
    )
    group_source = Slot.of(DeclarationSource(
        name=key,
        repository=_QKV_NORM_ROPE_SOURCE["repository"],
        revision=_QKV_NORM_ROPE_SOURCE["revision"],
        path="",
        symbol=_QKV_NORM_ROPE_SOURCE["symbol"],
        sha256="",
    ))
    membership = _DeclaredSubgraph(
        key=key,
        role=Slot.of(op_enums.parse_structure_role(role)),
        block=Slot.of(op_enums.parse_structure_block("attention")),
        kind=Slot.of(op_enums.parse_structure_kind(family)),
        member_ids=tuple(NodeId(member) for member in members),
        output_ports=tuple(output.port for output in outputs),
        entry_ids=tuple(NodeId(entry) for entry in entries),
        outputs=outputs,
        selection=Slot.of(selection),
        source=group_source,
        native_fusion_eligible=native_fusion_eligible,
    )
    for index, node in enumerate(nodes):
        if node.op_id not in selected:
            continue
        lowering = node.execution.lowering
        updated_lowering = replace(
            lowering,
            structure_block=Slot.of(op_enums.parse_structure_block("attention")),
            structure_subgraph_memberships=(*lowering.structure_subgraph_memberships, membership),
            structure_subgraph_entries=(*lowering.structure_subgraph_entries, membership)
            if node.op_id in entries else lowering.structure_subgraph_entries,
            structure_subgraphs=(*lowering.structure_subgraphs, membership)
            if node.op_id == anchor else lowering.structure_subgraphs,
        )
        nodes[index] = replace(node, execution=replace(node.execution, lowering=updated_lowering))


def _declare_ordinary_qk_norm_rope_logical(
    nodes: list[LogicalOpNode], qkv: LogicalOpNode, norm_ids: Sequence[str], rope: LogicalOpNode,
    views: Mapping[str, TensorLayout],
) -> None:
    """Declare the text Q/K outputs consumed by the compiled norm/RoPE pass on ``LogicalOpNode``."""
    _declare_group_logical(
        nodes, key=qkv.op_id + ".norm_rope", role="qkv_norm_rope", family="qkv_preprocess",
        members=(*norm_ids, rope.op_id), entries=tuple(norm_ids), anchor=rope.op_id,
        output_shapes={
            name: (views[name].shape[0], math.prod(views[name].shape[1:]))
            for name in ("query", "key")
        },
        native_kind="RmsNorm+Rotary",
        fusion_status="fused_existing",
        fusion_reason="ordinary_text_qkv_norm_rope_fx_pass",
        native_fusion_eligible=True,
    )


def _qkv_views(
    tokens: int, heads: int, kv_heads: int, width: int, has_gate: bool, k_eq_v: bool = False, *,
    v_width: int | None = None, gate_width: int | None = None,
) -> dict[str, TensorLayout]:
    """Q and gate alternate by head; all slices retain the projected row pitch."""
    eff_v_width = width if v_width is None else int(v_width)
    eff_gate_width = (width if gate_width is None else int(gate_width)) if has_gate else 0
    query, key = heads * width, kv_heads * width
    value = kv_heads * eff_v_width
    gate = heads * eff_gate_width if has_gate else 0
    pitch = query + gate + key + (0 if k_eq_v else value)
    storage = (tokens, pitch)
    val_dim = width if k_eq_v else eff_v_width
    q_head_stride = width + eff_gate_width if has_gate else width
    views = {
        "query": TensorLayout(
            (tokens, heads, width), (pitch, q_head_stride, 1),
            storage_shape=storage),
        "key": TensorLayout(
            (tokens, kv_heads, width), (pitch, width, 1),
            offset=query + gate, storage_shape=storage),
        "value": TensorLayout(
            (tokens, kv_heads, val_dim), (pitch, val_dim, 1),
            offset=query + gate if k_eq_v else query + gate + key, storage_shape=storage),
    }
    if has_gate:
        views["gate"] = TensorLayout(
            (tokens, heads, eff_gate_width), (pitch, q_head_stride, 1),
            offset=width, storage_shape=storage)
    return views


def _qkv_affine_realization(
    *, ready: str, port: str, suffix: str, prefix: str, layout: TensorLayout,
    dtype: str, stage: int, layer: int, requests: tuple[str, ...], role: LogicalRole,
    force_slice: bool,
) -> tuple[AffinePortRealization, ...]:
    """Bind one packed QKV operand view via SSA narrow/reshape for affine legalization."""
    if layout.elements <= 0 or not layout.storage_shape:
        return ()
    dtype_code = parse_dtype_code(dtype)
    builder = LogicalGraphBuilder(
        prefix="", layer_idx=layer, role=role, stage=stage, requests=requests,
    )
    packed = builder.input("packed", layout.storage_shape, dtype_code, producer=NodeId(ready))
    tokens, head_count, head_dim = layout.shape
    head_stride = layout.strides[1]
    temporary = f"{prefix}.{suffix}_slice"
    if head_stride == head_dim:
        pitch = layout.storage_shape[1]
        if (not force_slice and head_count > 1
                and pitch % head_dim == 0 and layout.offset % head_dim == 0):
            reshaped = builder.reshape(packed, (tokens, pitch // head_dim, head_dim))
            view = builder.narrow(
                reshaped, axis=1, start=layout.offset // head_dim, length=head_count,
                shared_temporary=temporary,
            )
        else:
            view = builder.narrow(
                packed, axis=1, start=layout.offset, length=head_count * head_dim,
                shared_temporary=temporary,
            )
    else:
        grouped = builder.narrow(packed, axis=1, start=layout.offset, length=head_count * head_stride)
        reshaped = builder.reshape(grouped, (tokens, head_count, head_stride))
        view = builder.narrow(reshaped, axis=2, start=0, length=head_dim, shared_temporary=temporary)
    realization = build_affine_realization(view, PortName(port), shared_temporary=temporary)
    if force_slice:
        realization = replace(realization, intent="slice")
    return (realization,)


def _tensor_layout(layout: TensorLayout) -> TensorLayoutDeclaration:
    return TensorLayoutDeclaration(
        shape=Slot.of(layout.shape), strides=layout.strides,
        storage_shape=Slot.of(layout.storage_shape), offset=layout.offset,
    )


def _materialize_qkv_output_logical(
    qkv: LogicalOpNode, layout: TensorLayout, output: str, dtype: str,
) -> LogicalOpNode:
    """Build a pure SSA ``tensor_copy`` ``LogicalOpNode`` for native V/gate split outputs."""
    return _vector_node_logical(
        op_id=qkv.op_id + "." + output, deps=(qkv.op_id,), stage=qkv.stage,
        layer=qkv.layer_idx, requests=qkv.requests, phase=qkv.role, family="tensor_copy",
        dtype=dtype, shape=layout.shape,
        ports=OpPortContract(
            source_layout=Slot.of(_tensor_layout(layout)),
            target_layout=Slot.of(_tensor_layout(TensorLayout.contiguous(layout.shape))),
            source_output=Slot.of(PortName(output)),
            materialization_reason=Slot.of("split_qkv_native_output"),
        ),
        execution=OpExecutionContract(lowering=OpLoweringContract(native_source=Slot.of(DeclarationSource(
            name=_QKV_NORM_ROPE_SOURCE["symbol"], repository=_QKV_NORM_ROPE_SOURCE["repository"],
            revision=_QKV_NORM_ROPE_SOURCE["revision"], path=_QKV_NORM_ROPE_SOURCE["path"],
            sha256=_QKV_NORM_ROPE_SOURCE["sha256"], symbol=_QKV_NORM_ROPE_SOURCE["symbol"],
        )))),
    )


def _declare_qkv_norm_rope_logical(
    nodes: list[LogicalOpNode], qkv: LogicalOpNode, normalized: LogicalOpNode, rope: LogicalOpNode,
    copies: Sequence[LogicalOpNode], views: Mapping[str, TensorLayout],
) -> None:
    """Declare the MRoPE split_qkv_rmsnorm_mrope subgraph directly on ``LogicalOpNode``."""
    _declare_group_logical(
        nodes, key=qkv.op_id + ".norm_rope", role="qkv_norm_rope", family="qkv_preprocess",
        members=(normalized.op_id, rope.op_id, *(node.op_id for node in copies)),
        entries=(normalized.op_id, *(node.op_id for node in copies)),
        anchor=rope.op_id,
        output_shapes={
            name: (layout.shape[0], math.prod(layout.shape[1:]))
            for name, layout in views.items()
        },
        native_kind="split_qkv_rmsnorm_mrope_kernel",
        fusion_status="declared",
        fusion_reason="",
        native_fusion_eligible=True,
    )


def _format_dict(fmt: CacheFormat) -> JsonObject:
    """Serialize one resolved ``CacheFormat`` for layer-exact downstream ``kv_access``."""
    return {
        "dtype": fmt.dtype,
        "group_size": fmt.group_size,
        "scale_dtype": fmt.scale_dtype,
        "suffix_elements": fmt.suffix_elements,
        "suffix_dtype": fmt.suffix_dtype,
        "packed_elements": fmt.packed_elements,
    }


def _resolved_cache_regions(
    key_fmt: CacheFormat, value_fmt: CacheFormat, shared: bool, regions: Sequence[CacheRegionFormatSpec],
) -> JsonObject:
    """Emit layer/phase-resolved cache representations without losing scoped overrides."""
    has_nondefault = any(
        fmt.group_size or fmt.suffix_elements or fmt.packed_elements > 1
        for fmt in (key_fmt, value_fmt)
    )
    if not regions and not has_nondefault and key_fmt == value_fmt:
        return {}
    if shared:
        return {"gqa_kv": _format_dict(key_fmt)}
    return {"gqa_kv_key": _format_dict(key_fmt), "gqa_kv_value": _format_dict(value_fmt)}


def _gqa_formats(
    model: ModelSpec, *, plan: LayerPlan | None = None, phase: str | None = None,
) -> tuple[CacheFormat, CacheFormat, tuple[CacheRegionFormatSpec, ...], bool]:
    """Resolve shared or independent K/V cache formats once."""
    regions = model.cache_policy.cache_representations
    owner = Slot.of(plan) if plan is not None else EMPTY_SLOT
    key_fmt, value_fmt, shared = gqa_kv_formats(model, plan=owner, phase=phase or "")
    return key_fmt, value_fmt, regions, shared


def _contiguous_tensor_view(
    views: Sequence[RequestView], heads: int, kv_heads: int, width: int,
    model: ModelSpec, quant: QuantSpec, parallel: ParallelSpec, *,
    cacheless: bool = False, v_width: int | None = None,
) -> tuple[tuple[str, dict[str, str | int | tuple[int, ...]]], ...]:
    """Fresh prefill has explicit TND operands, before any paged-cache reuse."""
    if parallel.cp != 1 or parallel.pcp != 1 or any(
        (not cacheless and view.phase != "prefill") or view.context
        for view in views if int(view.logical_q_len) > 0
    ):
        return ()
    eff_v_width = width if v_width is None else int(v_width)
    q_total = sum(int(view.logical_q_len) for view in views)
    kv_total = sum(int(view.kv_len) for view in views if int(view.logical_q_len) > 0)
    query = (q_total, heads, width)
    output = (q_total, heads, eff_v_width)
    key = (kv_total, kv_heads, width)
    value = (kv_total, kv_heads, eff_v_width)
    return (("attention_tensor_view", {
        "query_shape": query, "key_shape": key, "value_shape": value, "output_shape": output,
        "query_dtype": model.activation_dtype, "key_dtype": quant.kv_dtype,
        "value_dtype": quant.kv_dtype, "output_dtype": model.activation_dtype,
        "head_dim": width, "v_head_dim": eff_v_width,
        "logical_layout": "TND", "kv_storage": "contiguous",
    }),)


def _cache_write_version(views: Sequence[RequestView]) -> Slot[int]:
    versions = {view.state_version + 1 for view in views if view.logical_q_len}
    if len(versions) != 1:
        return EMPTY_SLOT
    version, = versions
    return Slot.of(version)


def _attention_tensor_view(
    views: Sequence[RequestView], heads: int, kv_heads: int, width: int,
    model: ModelSpec, quant: QuantSpec, parallel: ParallelSpec, policy: AttentionPolicy,
    runtime: Software | None, causal: bool = True, cacheless: bool = False, *,
    plan: LayerPlan | None = None, phase: str | None = None,
) -> _GqaFields:
    """A paged ABI requires an explicit storage declaration, not a query length."""
    v_width = int((plan.v_head_dim if plan is not None else 0) or width)
    cached = any(view.context or view.phase != "prefill" for view in views if view.logical_q_len)
    if cacheless:
        return _contiguous_tensor_view(
            views, heads, kv_heads, width, model, quant, parallel,
            cacheless=True, v_width=v_width,
        )
    eff_phase = phase or (views[0].phase if views else None)
    key_fmt, value_fmt, regions, _shared = _gqa_formats(model, plan=plan, phase=eff_phase)
    page_size = runtime.kv_block_size if runtime is not None else 0
    channel_quant_slot = (
        dense_c8_channel_quantization(
            plan, declared_kv_quant_tag(quant, plan), model.activation_dtype,
            kv_heads, page_size,
        )
        if plan is not None and page_size and key_fmt == value_fmt and key_fmt.dtype == "int8"
        and not key_fmt.group_size else EMPTY_SLOT
    )
    channel_quant = channel_quant_slot.value if channel_quant_slot.present else None
    if channel_quant is not None and not cached:
        fresh_view = _contiguous_tensor_view(
            views, heads, kv_heads, width, model, replace(quant, kv_dtype=model.activation_dtype),
            parallel, v_width=v_width,
        )
        return tuple(
            (name, {**fields, "kv_cache_dtype": model.activation_dtype, "kv_layout": "ND",
                    "local_kv_heads": kv_heads}) for name, fields in fresh_view
        )
    if policy.kv_storage != "paged" and not cached:
        return _contiguous_tensor_view(
            views, heads, kv_heads, width, model, quant, parallel,
            cacheless=cacheless, v_width=v_width)
    if runtime is None or parallel.cp != 1 or parallel.pcp != 1:
        return ()
    active_views = tuple(view for view in views if int(view.logical_q_len) > 0)
    q_total = sum(int(view.logical_q_len) for view in active_views)
    query = (q_total, heads, width)
    output = (q_total, heads, v_width)
    key_tail = (runtime.kv_block_size, kv_heads * width)
    value_tail = (runtime.kv_block_size, kv_heads * v_width)
    window = int((plan.window if plan is not None else 0) or 0)
    native: _FiaPlan | None = None
    if page_size > 0 and active_views:
        requests = tuple((int(view.logical_q_len), int(view.context) + int(view.logical_q_len))
                         for view in active_views)
        query_lengths = tuple(int(view.logical_q_len) for view in active_views)
        kv_lengths = tuple(int(view.context) + int(view.logical_q_len) for view in active_views)
        native = paged_fia_plan(
            requests=requests, query_lengths=query_lengths, kv_lengths=kv_lengths,
            page_size=page_size, query_heads=heads, kv_heads=kv_heads, head_dim=width,
            v_head_dim=v_width, window=window, shared_format=_shared,
            query_dtype=model.activation_dtype, output_dtype=model.activation_dtype,
            key_format=key_fmt, value_format=value_fmt,
            phase=active_views[0].phase,
            mask="causal" if causal else "none", return_lse=False, output_prepare=None,
        )
    kv_layout = "PA_BSND"
    c8_meta: tuple[tuple[str, StackValue], ...] = ()
    if channel_quant is not None and native is not None:
        if all(view.phase != "prefill" and view.logical_q_len == 1 for view in active_views):
            kv_layout = "PA_NZ"
            ports = native["ports"]
            batch = len(active_views)
            query_port = ports["query"]
            output_port = ports["output"]
            lengths_port = ports["sequence_lengths"]
            assert query_port is not None and output_port is not None and lengths_port is not None
            query_port.update({"shape": (batch, heads, 1, width), "layout": "ND"})
            output_port.update({"shape": (batch, heads, 1, v_width), "layout": "ND"})
            ports["mask"] = None
            for side, plane in zip(("key", "value"), channel_quant, strict=True):
                local_heads, dim = plane.parameter_shape
                cache = ports[f"{side}_cache"]
                assert cache is not None
                cache.update({
                    "shape": (cache["shape"][0], local_heads, dim // DENSE_C8_NZ_D0,
                              page_size, DENSE_C8_NZ_D0),
                    "layout": kv_layout,
                })
                ports[f"{side}_antiquant_scale"] = {
                    "role": f"{side}_antiquant_scale", "direction": "in", "shape": (local_heads, 1, dim),
                    "dtype": plane.compute_dtype, "layout": "ND", "required": True,
                }
            lengths_port["dtype"] = "int64"
            native["layouts"] = {"query": "BNSD", "key": kv_layout, "value": kv_layout, "output": "BNSD"}
            c8_meta = (("channel_quantization", tuple(freeze_json(plane.to_dict()) for plane in channel_quant)),)
        elif all(view.phase == "prefill" for view in active_views):
            c8_meta = (("prefix_tokens", max(view.context for view in active_views)),)
    residency = model.cache_policy.cache_source_residency or "unresolved"
    resolved_regions = _resolved_cache_regions(key_fmt, value_fmt, _shared, regions)
    tensor_view: dict[str, StackValue | _FiaPlan] = {
        "kind": "paged_gqa", "logical_layout": "BNSD" if kv_layout == "PA_NZ" else "TND", "kv_storage": "paged",
        "kv_layout": kv_layout, "kv_cache_dtype": key_fmt.dtype,
        "query_shape": query, "output_shape": output,
        "key_tail_shape": key_tail, "value_tail_shape": value_tail,
        "query_dtype": model.activation_dtype, "output_dtype": model.activation_dtype,
        "key_dtype": key_fmt.dtype, "value_dtype": value_fmt.dtype,
        "batch_count": len(active_views) or len(views), "kv_block_size": runtime.kv_block_size,
        "local_kv_heads": kv_heads, "head_dim": width, "v_head_dim": v_width,
        "cache_row_width": kv_heads * (width + v_width), "cache_head_width": width,
        "cache_source_residency": residency,
        **({"cache_representations": resolved_regions} if resolved_regions else {}),
        **({"native_paged_fia": native} if native is not None else {}),
    }
    version = _cache_write_version(active_views)
    if kv_layout == "PA_NZ" and version.present:
        tensor_view["cache_data_version"] = version.value
    return (("attention_tensor_view", tensor_view), *c8_meta)


def _typed_attention_view(
    view: Mapping[str, StackValue | _FiaPlan],
) -> AttentionTensorView:
    """Read the FIA geometry shared with the batch builder's wire projection."""
    native = view.get("native_paged_fia")
    if view.get("kv_layout") == "PA_NZ" and isinstance(native, dict):
        ports = native.get("ports")
        if isinstance(ports, dict):
            version = view.get("cache_data_version")

            def native_tensor(name: str, role: str) -> Slot[TensorGeometry]:
                port = ports.get(name)
                if not isinstance(port, dict):
                    return EMPTY_SLOT
                shape, dtype = port.get("shape"), port.get("dtype")
                layout = port.get("layout")
                if not isinstance(shape, (list, tuple)) or not isinstance(dtype, str) or not isinstance(layout, str):
                    return EMPTY_SLOT
                geometry = tuple(dimension for dimension in shape if isinstance(dimension, int))
                dense = TensorLayout.contiguous(geometry)
                return Slot.of(TensorGeometry(
                    PortName(role), Slot.of(DTypeCode(canonical_format(dtype))), Slot.of(geometry),
                    Slot.of(replace(_tensor_layout(dense), format=op_enums.parse_tensor_layout(layout))),
                    data_version=Slot.of(version) if layout == "PA_NZ" and isinstance(version, int) else EMPTY_SLOT,
                ))

            return AttentionTensorView(
                kind=Slot.of("paged_gqa"), query_layout=Slot.of("BNSD"), kv_layout=Slot.of("PA_NZ"),
                query=native_tensor("query", "query"), output=native_tensor("output", "output"),
                key=native_tensor("key_cache", "key"), value=native_tensor("value_cache", "value"),
            )

    def tensor(name: str, fallback_shape: str = "") -> Slot[TensorGeometry]:
        shape = view.get(name + "_shape") or view.get(fallback_shape)
        dtype = view.get(name + "_dtype")
        if not isinstance(shape, (tuple, list)) or not isinstance(dtype, str):
            return EMPTY_SLOT
        return Slot.of(TensorGeometry(
            PortName(name), Slot.of(DTypeCode(canonical_format(dtype))),
            Slot.of(tuple(value for value in shape if isinstance(value, int))),
        ))

    kind, layout, kv_layout = view.get("kind"), view.get("logical_layout"), view.get("kv_layout")
    return AttentionTensorView(
        kind=Slot.of(op_enums.parse_attention_view_kind(kind)) if isinstance(kind, str) else EMPTY_SLOT,
        query_layout=Slot.of(op_enums.parse_tensor_layout(layout)) if isinstance(layout, str) else EMPTY_SLOT,
        kv_layout=Slot.of(op_enums.parse_tensor_layout(kv_layout)) if isinstance(kv_layout, str) else EMPTY_SLOT,
        query=tensor("query"), key=tensor("key", "key_tail_shape"),
        value=tensor("value", "value_tail_shape"), output=tensor("output"),
    )


def _prefill_request_spans(views: Sequence[RequestView]) -> tuple[tuple[int, int], ...]:
    """Expand per-view PCP ``query_ranges`` into ``(q_span, global_context)`` pairs."""
    spans: list[tuple[int, int]] = []
    for view in views:
        q_len = int(view.logical_q_len)
        if q_len <= 0:
            spans.append((0, 0))
            continue
        context = int(view.context)
        ranges = tuple(
            (int(lo), int(hi))
            for lo, hi in (view.query_ranges or ())
            if int(hi) > int(lo)
        )
        if ranges:
            for lo, hi in ranges:
                spans.append((hi - lo, context + lo))
        else:
            spans.append((q_len, context))
    return tuple(spans)


class _CacheProducer:
    """Pure SSA producer adapter for ``cache_representation.store``."""

    def __init__(
        self, nodes: list[LogicalOpNode], *, prefix: str, stage: int, layer: int,
        requests: tuple[str, ...], phase: str, model: ModelSpec, plan: LayerPlan | None = None,
    ) -> None:
        self.nodes, self.prefix, self.model, self.plan = nodes, prefix, model, plan
        self.common: dict[str, int | str | tuple[str, ...]] = {
            "stage": stage, "layer": layer, "requests": requests, "phase": phase,
        }

    def add_logical(self, node: LogicalOpNode, /) -> str:
        self.nodes.append(node)
        return node.op_id


def _store_cache_logical(
    nodes: list[LogicalOpNode], *, prefix: str, deps: Iterable[str], rows: int, width: int,
    region: str, stage: int, layer: int, requests: tuple[str, ...], phase: str,
    model: ModelSpec, views: Sequence[RequestView], kv_heads: int, head_width: int,
    parallel: ParallelSpec, quant: QuantSpec, key_fmt: CacheFormat, value_fmt: CacheFormat,
    shared_format: bool, name: str = "cache", v_head_width: int | None = None,
    plan: LayerPlan | None = None,
) -> str:
    """Emit T07 cache store onto ``nodes`` as strongly-typed pure SSA ``LogicalOpNode``."""
    producer = _CacheProducer(
        nodes, prefix=prefix, stage=stage, layer=layer,
        requests=requests, phase=phase, model=model, plan=plan,
    )
    stored = representation_store(producer, name, deps, rows, width, region)
    if (shared_format and region == "gqa_kv" and key_fmt == value_fmt
            and key_fmt.dtype == model.activation_dtype == "bf16" and not key_fmt.group_size):
        node = nodes[-1]
        cache_symbol = "_store_qsa_rows_kernel" if is_qsa_pooled_indexer(plan) else cann_symbols.ScatterPaKvCache
        nodes[-1] = replace(node, execution=replace(node.execution, lowering=replace(
            node.execution.lowering, native_kind=Slot.of(SymbolName(cache_symbol)),
        )))
    if (plan is not None and plan.attention == "gqa" and not plan.indexer
            and parallel.cp == parallel.pcp == 1 and key_fmt == value_fmt
            and key_fmt.dtype == "int8" and not key_fmt.group_size and shared_format and kv_heads
            and declared_kv_quant_tag(quant, plan).casefold() in {"c8", "kv_c8"}
            and head_width % DENSE_C8_NZ_D0 == (v_head_width or head_width) % DENSE_C8_NZ_D0 == 0):
        node = nodes[-1]
        nodes[-1] = replace(
            node,
            ports=replace(node.ports, tensor_outputs=(TensorGeometry(
                PortName("output"), Slot.of(DTypeCode.INT8), Slot.of(node_primary_shape(node)),
                data_version=_cache_write_version(views),
            ),)),
            execution=replace(
                node.execution,
                attention=replace(node.execution.attention, kv_layout=Slot.of("PA_NZ")),
                lowering=replace(node.execution.lowering, native_kind=Slot.of(SymbolName(cann_symbols.ScatterPaKvCache))),
            ),
        )
    return stored


def _store_cache(
    nodes: list[LogicalOpNode], *, prefix: str, deps: Iterable[str], rows: int, width: int,
    region: str, stage: int, layer: int, requests: tuple[str, ...], phase: str,
    model: ModelSpec, views: Sequence[RequestView], kv_heads: int, head_width: int,
    parallel: ParallelSpec, quant: QuantSpec, key_fmt: CacheFormat, value_fmt: CacheFormat,
    shared_format: bool, name: str = "cache", v_head_width: int | None = None,
    plan: LayerPlan | None = None,
) -> str:
    """Emit T07 cache store directly onto ``nodes`` via ``_store_cache_logical`` (pure SSA)."""
    return _store_cache_logical(
        nodes, prefix=prefix, deps=deps, rows=rows, width=width, region=region,
        stage=stage, layer=layer, requests=requests, phase=phase, model=model, views=views,
        kv_heads=kv_heads, head_width=head_width, parallel=parallel, quant=quant,
        key_fmt=key_fmt, value_fmt=value_fmt, shared_format=shared_format,
        name=name, v_head_width=v_head_width, plan=plan,
    )
