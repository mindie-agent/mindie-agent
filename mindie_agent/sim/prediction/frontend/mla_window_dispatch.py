# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Cohesive structural dispatch helpers for window-compressed MLA frontend calls."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from math import prod
from typing import TYPE_CHECKING, Protocol

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_signatures import lookup_abi_signature
from mindie_agent.sim.catalog.cache_format import CacheFormat, cache_format
from mindie_agent.sim.compose.bindings import binding_origin
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.affine_legalize import AffinePortRealization
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_specs import (
    KV_COMPRESS_OPS_PER_ELEMENT,
    grouped_cache_conversion_work,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    CacheRepresentation,
    ControlEdgeRecord,
    OpPortContract,
    OpQuantContract,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    MemoryAccessDeclaration,
    NativeCallDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
from mindie_agent.sim.ir.op_semantics import VectorTermBinding
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.prediction.frontend.mla_compression_builders import (
    resolve_quant_matmul_contracts_logical,
)
from mindie_agent.sim.prediction.frontend.mla_head_builders import build_resource_work
from mindie_agent.sim.prediction.frontend.mqsmla_builders import (
    resolve_mqsmla_cache_representations_logical as resolve_mqsmla_cache_representations_logical,
)
from mindie_agent.sim.prediction.frontend.mqsmla_builders import (
    resolve_sparse_mla_kernel_name as resolve_sparse_mla_kernel_name,
)
from mindie_agent.sim.prediction.frontend.mqsmla_builders import (
    synthesize_mqsmla_cache_inputs_logical as synthesize_mqsmla_cache_inputs_logical,
)
from mindie_agent.sim.prediction.frontend.software_bindings import Selection, select
from mindie_agent.sim.prediction.fusion_regions import (
    node_matrix_shape,
    node_primary_dtype,
    node_primary_shape,
)
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder, SsaBridgePhase
from mindie_agent.sim.prediction.tensors import affine_index
from mindie_agent.sim.prediction.values.typed import produced_values_logical
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.tensors import TensorLayout

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView

    class _MixedQuantSupport(Protocol):
        def __call__(
            self, *, views: tuple[RequestView, ...], plan: LayerPlan, parallel: ParallelSpec,
            model: ModelSpec, padded_tokens: int, cores: int | None, topk_present: bool,
            implementation: str, **options: JsonValue,
        ) -> str | None: ...


_NEG_SIN_KERNEL = "Neg"


def parse_bridge_phase(phase: str) -> SsaBridgePhase:
    """Validate and narrow a phase string to ``SsaBridgePhase``."""
    match phase:
        case (
            "prefill" | "decode" | "mixed" | "denoise" | "text_encode" | "vae_decode"
            | "vision_encode" | "draft" | "verify" | "denoise_step" | "draft_prefill"
        ):
            return phase
        case _:
            raise ModelingError(f"unsupported_ssa_bridge_phase:{phase}")


def _logical_role(phase: SsaBridgePhase) -> LogicalRole:
    if phase == "draft_prefill":
        return "draft"
    if phase == "denoise_step":
        return "denoise"
    return phase


def _required_neg_abi_id() -> str:
    signature = lookup_abi_signature(name=_NEG_SIN_KERNEL)
    if signature is None:
        raise ModelingError(f"neg_abi_signature_missing:{_NEG_SIN_KERNEL}")
    return signature.abi_id


_NEG_SIN_ABI_ID = _required_neg_abi_id()
_SCATTER_ND_SK_ABI_ID = "_C_ascend.npu_scatter_nd_update_sk"
_SCATTER_ND_SK_KERNEL = "ScatterNdUpdateSk"
_SCATTER_ND_KERNEL = "ScatterNdUpdate"
_SCATTER_COORD_COLS = 2


def uses_v41_partial_rotary(runtime: Software | None, plan: LayerPlan, model: ModelSpec) -> bool:
    """Return True when window-compressed BF16 partial rotary is structurally eligible."""
    return (
        runtime is not None
        and str(model.activation_dtype).strip().lower() == "bf16"
        and plan.mla_variant == "latent_mqa"
        and plan.cache_kind == "window_compressed"
    )


def build_inverse_rotary_neg_sin_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...],
    phase: SsaBridgePhase, deps: tuple[str, ...], tokens: int, rope_dim: int,
) -> tuple[LogicalOpNode, ...]:
    """Emit unary ``aclnnNeg`` for ``-sin`` ahead of inverse partial rotary (``dsa_v41.py:605``)."""
    sin_shape = (tokens, 1, 1, rope_dim)
    self_geom = TensorGeometry(PortName("self"), Slot.of(DTypeCode.FP32), Slot.of(sin_shape))
    out_geom = TensorGeometry(PortName("out"), Slot.of(DTypeCode.FP32), Slot.of(sin_shape))
    ssa = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests,
    )
    self_val = ssa.input("self", sin_shape, DTypeCode.FP32)
    neg_val = ssa.vector_ssa(
        (VectorTermBinding("out", "unary", "neg", ("self",), sin_shape, DTypeCode.FP32),),
        ((PortName("self"), self_val),),
        output_bindings=((PortName("out"), PortName("out")),),
        independent_rows=tokens,
        family=OpFamilyId("elementwise"),
        native_call=Slot.of(NativeCallDeclaration(
            abi_id=Slot.of(_NEG_SIN_ABI_ID), native_kinds=(_NEG_SIN_KERNEL,),
            inputs=(self_geom,), outputs=(out_geom,),
        )),
        extra_deps=tuple(NodeId(dep) for dep in deps),
        name="output_inverse_rotary_neg_sin",
    )
    for dep in deps:
        ssa.add_control_dep(neg_val, NodeId(dep))
    (node,) = ssa.emit_logical_nodes()
    return (replace(node, source_boundary="kernel"),)


def attach_control_predecessor_logical(node: LogicalOpNode, predecessor: str) -> LogicalOpNode:
    """Append ``predecessor`` as a pure control-edge scheduling dependency on ``node``."""
    existing = node.ports.control_edges.value_or(())
    edge = ControlEdgeRecord(NodeId(predecessor))
    edges = existing if edge in existing else (*existing, edge)
    deps = node.data_deps if predecessor in node.data_deps else (*node.data_deps, predecessor)
    controls = node.control_deps if predecessor in node.control_deps else (*node.control_deps, predecessor)
    return replace(node, data_deps=deps, control_deps=controls, ports=replace(node.ports, control_edges=Slot.of(edges)))


def build_window_compressed_scatter_logical(
    node: LogicalOpNode, *, rows: int, width: int, arch: str = "",
) -> LogicalOpNode:
    """Bind BF16 window-compressed KV store per ``dsa_attn_kv_plan.py:114-126`` & ``dsa_v41.py:226``.

    A5 BF16 uses ``torch_npu.npu_scatter_nd_update_`` (``int64`` ``[T, 2]`` indices);
    A3 BF16 uses ``_C_ascend.npu_scatter_nd_update_sk`` (``int32`` ``[T, 2]`` indices).
    """
    is_a5 = str(arch or "").strip().upper() == "A5"
    abi_id = cann_symbols.ScatterNdUpdate if is_a5 else _SCATTER_ND_SK_ABI_ID
    kernel = _SCATTER_ND_KERNEL if is_a5 else _SCATTER_ND_SK_KERNEL
    index_dtype = DTypeCode.INT64 if is_a5 else DTypeCode.INT32
    shape = (rows, width)
    dtype = node_primary_dtype(node)
    cache = TensorGeometry(PortName("var"), Slot.of(dtype), Slot.of(shape))
    indices = TensorGeometry(PortName("indices"), Slot.of(index_dtype), Slot.of((rows, _SCATTER_COORD_COLS)))
    producer = Slot.of(NodeId(node.data_deps[0])) if node.data_deps else EMPTY_SLOT
    inputs = (cache, indices, replace(cache, port=PortName("updates"), producer=producer))
    outputs = (cache,)
    declaration = NativeCallDeclaration(
        abi_id=Slot.of(abi_id), native_kinds=(kernel,), inputs=inputs, outputs=outputs,
    )
    return replace(
        node, ports=replace(node.ports, tensor_inputs=inputs, tensor_outputs=outputs),
        execution=replace(node.execution, lowering=replace(
            node.execution.lowering, native_kind=Slot.of(SymbolName(kernel)),
            native_implementation=Slot.of(declaration),
        )),
    )


_DSA_KV_STREAM, _DSA_INDEXER_AUX_STREAM = "dsa_kv_stream", "dsa_indexer_aux"
_DSA_BASE_KV_SUFFIXES = frozenset({"kv_a", "kv_norm", "kv_rotary"})
_DSA_INDEX_WEIGHT_SUFFIXES = frozenset({"index_weights", "index_weights_fp32", "index_weights_scale"})
_DSA_V4_COMPRESS_SUFFIXES = frozenset({
    "compress_input_cast", "compress_values", "compress_gates", "compress_pool", "compress_norm", "compress_rotary", "compressed_store",
})
_SPARSE_INDEXER_AUX_SUFFIXES = frozenset({"index_q", "index_query_hadamard", "index_key_hadamard"})


def apply_window_mla_kv_stream_logical(
    nodes: Sequence[LogicalOpNode], *, prefix: str, plan: LayerPlan, mode: str,
    parallel: ParallelSpec, is_v41: bool, runtime: Software | None,
) -> tuple[LogicalOpNode, ...]:
    """Assign window-compressed MLA KV/indexer-weight branch nodes to ``dsa_kv_stream``."""
    if (plan.mla_variant != "latent_mqa" or plan.cache_kind != "window_compressed"
            or mode in {"draft", "draft_prefill"} or plan.scope == "draft"
            or (not is_v41 and int(parallel.pcp or 1) > 1)):
        return tuple(nodes)
    if runtime is not None:
        dsa_overlap = runtime.execution_overrides.multistream_dsv4_dsa_overlap
        if dsa_overlap.present and not dsa_overlap.value:
            return tuple(nodes)
    has_pcp_gather = any(node.op_id == f"{prefix}.pcp_kv_gather" for node in nodes)
    suffixes = set(_DSA_BASE_KV_SUFFIXES) | (set() if has_pcp_gather else {"kv_store"})
    if plan.indexer or plan.owns_index_k or plan.index_query_per_layer:
        suffixes |= _DSA_INDEX_WEIGHT_SUFFIXES
    if not is_v41 and plan.compressor_kind != "gated_ring":
        suffixes |= _DSA_V4_COMPRESS_SUFFIXES
    target_ids = {f"{prefix}.{suffix}" for suffix in suffixes}
    kv_rotary_id, has_kv_rotary = f"{prefix}.kv_rotary", False
    updated = list(nodes)
    for index, node in enumerate(updated):
        if node.op_id in target_ids and not node.stream:
            updated[index] = replace(node, stream=_DSA_KV_STREAM)
            has_kv_rotary |= node.op_id == kv_rotary_id
    if has_pcp_gather and has_kv_rotary:
        restore_idx = next((i for i, node in enumerate(updated) if node.op_id == f"{prefix}.pcp_kv_restore"), None)
        if restore_idx is not None and kv_rotary_id not in updated[restore_idx].data_deps:
            updated[restore_idx] = attach_control_predecessor_logical(updated[restore_idx], kv_rotary_id)
    return tuple(updated)


def apply_sparse_indexer_aux_stream_logical(
    nodes: Sequence[LogicalOpNode], *, prefix: str, plan: LayerPlan, mode: str,
    layer_dcp: int, runtime: Software | None,
) -> tuple[LogicalOpNode, ...]:
    """Assign no-RoPE dense sparse-MLA indexer Q/Hadamard projections to ``dsa_indexer_aux``."""
    mso = bool(runtime is not None and runtime.multistream_overlap_shared_expert)
    if (plan.mla_variant != "latent_mla" or plan.cache_kind != "dense"
            or not plan.indexer or plan.index_kpool != 1 or plan.mla_do_rope
            or mode in {"draft", "draft_prefill"} or plan.scope == "draft"
            or (int(layer_dcp) <= 1 and not mso)):
        return tuple(nodes)
    target_ids = {f"{prefix}.{suffix}" for suffix in _SPARSE_INDEXER_AUX_SUFFIXES}
    updated = list(nodes)
    for index, node in enumerate(updated):
        if node.op_id in target_ids and not node.stream:
            updated[index] = replace(node, stream=_DSA_INDEXER_AUX_STREAM)
    key_had_id, q_aux_ids = f"{prefix}.index_key_hadamard", (f"{prefix}.index_q", f"{prefix}.index_query_hadamard")
    key_idx = next((i for i, node in enumerate(updated) if node.op_id == key_had_id and node.stream == _DSA_INDEXER_AUX_STREAM), None)
    if key_idx is not None:
        moved_ids = {node.op_id for node in updated[key_idx + 1:] if node.op_id in q_aux_ids and node.stream == _DSA_INDEXER_AUX_STREAM}
        if moved_ids:
            moved, kept = [node for node in updated if node.op_id in moved_ids], [node for node in updated if node.op_id not in moved_ids]
            insert_at = next(i for i, node in enumerate(kept) if node.op_id == key_had_id)
            kept[insert_at] = attach_control_predecessor_logical(kept[insert_at], moved[-1].op_id)
            updated = kept[:insert_at] + moved + kept[insert_at:]
    store_id, q_quant_id = f"{prefix}.index_store", f"{prefix}.index_query_quantize"
    store_idx = next((i for i, node in enumerate(updated) if node.op_id == store_id), None)
    q_quant_idx = next((i for i, node in enumerate(updated) if node.op_id == q_quant_id), None)
    if (store_idx is not None and q_quant_idx is not None and q_quant_idx > store_idx
            and store_id not in updated[q_quant_idx].data_deps):
        updated.insert(store_idx, updated.pop(q_quant_idx))
    consumed_ids = {dep for node in updated for dep in node.data_deps}
    aux_tails = [
        node.op_id for node in updated
        if node.stream == _DSA_INDEXER_AUX_STREAM
        and node.op_id.endswith(("_hadamard", ".index_q"))
        and node.op_id not in consumed_ids
    ]
    idx_pos = next((i for c in (f"{prefix}.index_quant_lightning", f"{prefix}.index_lightning") for i, node in enumerate(updated) if node.op_id == c), None)
    if aux_tails and idx_pos is not None:
        anchor = updated[idx_pos]
        for tail_id in aux_tails:
            if tail_id != anchor.op_id and tail_id not in anchor.data_deps:
                anchor = attach_control_predecessor_logical(anchor, tail_id)
        updated[idx_pos] = anchor
    return tuple(updated)


_C8_BLOCK_QUANT_OPS_PER_ELEM = 4


def reconcile_kv_store_format_logical(
    node: LogicalOpNode, *, model: ModelSpec, cache_fmt: CacheFormat, cache_region: str,
    rows: int, width: int, row_bytes: int,
) -> LogicalOpNode:
    """Align kv_store typed cache contracts with the resolved layer/phase CacheFormat."""
    attention = node.execution.attention
    stored = rows * row_bytes
    representation = attention.cache_representation
    current_row = node.execution.memory.cache_row_bytes.value_or(0.0) or (
        representation.value.row_bytes.value_or(0) if representation.present else 0
    )
    writes = tuple(a for a in node.execution.memory.memory_accesses if a.direction == "write")
    shape = node_primary_shape(node)
    cur_stored = int(writes[-1].bytes) if writes else (int(shape[0] * current_row) if shape and current_row else -1)
    if cur_stored == stored and current_row == row_bytes:
        return node
    cache = CacheRepresentation(
        region=cache_region, dtype=DTypeCode(cache_fmt.dtype),
        group_size=Slot.of(cache_fmt.group_size), packed_elements=Slot.of(cache_fmt.packed_elements),
        suffix_elements=Slot.of(cache_fmt.suffix_elements),
        scale_dtype=Slot.of(DTypeCode(cache_fmt.scale_dtype)) if cache_fmt.group_size else EMPTY_SLOT,
        suffix_dtype=Slot.of(DTypeCode(cache_fmt.suffix_dtype)) if cache_fmt.suffix_elements else EMPTY_SLOT,
        row_bytes=Slot.of(row_bytes),
    )
    rep_slot = Slot.of(replace(
        representation.value, dtype=cache.dtype, group_size=cache.group_size,
        scale_dtype=cache.scale_dtype, row_bytes=cache.row_bytes,
    )) if representation.present else EMPTY_SLOT
    updated_exec = replace(
        node.execution,
        memory=replace(node.execution.memory, cache_row_bytes=Slot.of(float(row_bytes))),
        attention=replace(attention, cache_format=Slot.of(cache), cache_representation=rep_slot),
    )
    ssa = LogicalGraphBuilder(layer_idx=node.layer_idx, role=node.role, stage=node.stage, requests=node.requests)
    stored_f = float(stored)
    if not cache_fmt.group_size:
        kind = attention.cache_kind.value_or("latent")
        cache_dt = parse_dtype_code(cache_fmt.dtype)
        ssa.cache_store(
            ssa.input("x", (max(1, rows), max(1, int(row_bytes))), cache_dt), kind="cache_store",
            cache_format=Slot.of(cache), cache_kind=Slot.of(kind), row_bytes=Slot.of(row_bytes),
            output_dtype=Slot.of(cache_dt), name=node.op_id,
        )
        rw = build_resource_work(
            mte2_aiv_bytes=stored_f, write_bytes=stored_f, hbm_read_bytes=stored_f, hbm_write_bytes=stored_f,
        )
        updated_exec = replace(
            updated_exec,
            lowering=replace(updated_exec.lowering, resource_work=Slot.of(rw)),
            attention=replace(updated_exec.attention, cache_kind=Slot.of(kind), cache_visible=Slot.of(True)),
            memory=replace(updated_exec.memory, memory_accesses=(
                MemoryAccessDeclaration(kind, "write", rows * row_bytes, residency=Slot.of("cache")),
            )),
        )
    else:
        act_dt = parse_dtype_code(model.activation_dtype)
        mte2_f = float(rows * width * dtype_bytes(model.activation_dtype))
        vec_ops = (
            float(rows * width) * KV_COMPRESS_OPS_PER_ELEMENT
            if node.semantic_kind == "kv_compress_epilog" and rows > 0 and width > 0
            else grouped_cache_conversion_work(rows, width - cache_fmt.suffix_elements, cache_fmt.group_size)
        )
        rw = build_resource_work(
            aiv_ops=vec_ops, mte2_aiv_bytes=mte2_f, write_bytes=stored_f,
            hbm_read_bytes=mte2_f, hbm_write_bytes=stored_f,
        )
        updated_exec = replace(updated_exec, lowering=replace(updated_exec.lowering, resource_work=Slot.of(rw)))
        ssa.cache_store(
            ssa.input("x", (rows, width), act_dt), kind="cache_store", cache_format=Slot.of(cache),
            cache_kind=attention.cache_kind, row_bytes=Slot.of(row_bytes), output_dtype=Slot.of(act_dt),
            name=node.op_id,
        )
    (rebuilt,) = ssa.emit_logical_nodes()
    return replace(
        rebuilt, data_deps=node.data_deps, control_deps=node.control_deps, stream=node.stream,
        source_boundary=node.source_boundary, semantics=node.semantics, capture=node.capture,
        provenance=node.provenance, ports=node.ports, quant=node.quant, sharding=node.sharding,
        execution=updated_exec,
    )


def build_unabsorbed_kv_b_input_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], phase: SsaBridgePhase,
    kv_norm: str, store: str | None, rows: int, norm_rows: int, kv_lora_rank: int, dtype: str, cache_read: bool,
) -> tuple[tuple[LogicalOpNode, ...], str]:
    """Emit pure SSA view or tensor-copy input for unabsorbed MLA KV-B projection."""
    shape, dt = (rows, kv_lora_rank), parse_dtype_code(dtype)
    if not cache_read:
        if rows == norm_rows:
            return (), kv_norm
        view_id = f"{prefix}.kv_b_latent_view"
        return (LogicalOpNode(
            op_id=view_id, semantic_kind="barrier", layer_idx=layer, role=_logical_role(phase),
            logical_inputs=(), logical_outputs=(TensorSpec("output", shape, dt, 0),),
            data_deps=(kv_norm,), control_deps=(), quant_role="barrier",
            ports=OpPortContract(materialization=Slot.of("view")), stage=stage, requests=requests,
        ),), view_id
    deps = tuple(dict.fromkeys((dep for dep in (kv_norm, store) if dep), False))
    layout = TensorLayout.contiguous(shape)
    ssa = LogicalGraphBuilder(prefix=prefix, layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests)
    in_val = ssa.input("x", shape, dt, producer=NodeId(deps[0])) if deps else ssa.input("x", shape, dt)
    (out_val,) = ssa.native_vector(
        ((PortName("x"), in_val),), family=OpFamilyId("tensor_copy"), output_dtype=Slot.of(dt),
        output_layout=Slot.of(layout), extra_deps=tuple(NodeId(dep) for dep in deps), name="kv_b_latent_load",
    )
    for dep in deps:
        ssa.add_control_dep(out_val, NodeId(dep))
    (node,) = ssa.emit_logical_nodes()
    fmt = Slot.of(op_enums.parse_numeric_format(dtype))
    return (replace(
        node,
        ports=replace(
            node.ports, source_input=Slot.of(PortName("normalized_kv_cache")),
            source_layout=Slot.of(TensorLayoutDeclaration(
                shape=Slot.of(layout.shape), strides=layout.strides, storage_shape=Slot.of(layout.storage_shape),
            )),
        ),
        quant=replace(node.quant, input_format=fmt, output_format=fmt),
    ),), node.op_id


def _view_node_logical(
    op_id: str, producer: str, layout: TensorLayout, dtype: DTypeCode, *,
    layer_idx: int, role: LogicalRole, stage: int, requests: tuple[str, ...],
    realization: AffinePortRealization | None = None,
) -> LogicalOpNode:
    target = TensorLayout.contiguous(layout.shape) if realization is not None else layout
    geom = TensorGeometry(
        PortName("output"), dtype=Slot.of(dtype), shape=Slot.of(target.shape),
        producer=Slot.of(NodeId(producer)) if realization is None else EMPTY_SLOT,
        producer_port=Slot.of(PortName("output")) if realization is None else EMPTY_SLOT,
        layout=Slot.of(TensorLayoutDeclaration(
            shape=Slot.of(target.shape), strides=target.strides,
            offset=target.offset, storage_shape=Slot.of(target.storage_shape),
        )),
    )
    ports = OpPortContract(
        tensor_outputs=(geom,), materialization=Slot.of("view"),
        alias_of=Slot.of(NodeId(producer)) if realization is None else EMPTY_SLOT,
        materialized=Slot.of(False) if realization is None else EMPTY_SLOT,
        affine_realizations=(realization,) if realization is not None else (),
    )
    return LogicalOpNode(
        op_id=op_id, semantic_kind="view", layer_idx=layer_idx, role=role,
        logical_inputs=(), logical_outputs=(TensorSpec("output", target.shape, dtype, 0),),
        data_deps=(producer,), control_deps=(), quant_role="view",
        ports=ports, stage=stage, requests=requests,
    )


def _dense_affine_node_logical(
    node: LogicalOpNode, shape: tuple[int, ...], target_dtype: DTypeCode, realization: AffinePortRealization,
) -> LogicalOpNode:
    dense = TensorLayout.contiguous(shape)
    out = TensorGeometry(
        PortName("output"), dtype=Slot.of(target_dtype), shape=Slot.of(shape),
        layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of(shape), strides=dense.strides, storage_shape=Slot.of(shape))),
    )
    existing = node.ports.affine_realizations
    reals = existing if realization in existing else (*existing, realization)
    return replace(
        node, logical_outputs=(TensorSpec("output", shape, target_dtype, 0),),
        ports=replace(node.ports, tensor_outputs=(out,), materialization=Slot.of("view"), affine_realizations=reals),
    )


def build_fused_projection_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], phase: SsaBridgePhase,
    name: str, deps: tuple[str, ...], hidden: int, left: tuple[str, int, int], right: tuple[str, int, int],
    quant: QuantSpec, category: str, dtype: str,
) -> tuple[LogicalOpNode, LogicalOpNode, LogicalOpNode]:
    """Emit fused MLA matmul and its two narrowed SSA view nodes."""
    left_name, left_rows, left_width = left
    right_name, right_rows, right_width = right
    rows, width = max(left_rows, right_rows), left_width + right_width
    role = _logical_role(phase)
    act_dt, w_dt, out_dt, comp_dt, mm_quant, mm_exec = resolve_quant_matmul_contracts_logical(
        quant, category, rows, width, hidden, output_dtype=dtype, prequant_dtype=dtype,
    )
    ssa = LogicalGraphBuilder(prefix=prefix, layer_idx=layer, role=role, stage=stage, requests=requests)
    x_val = ssa.input("x", (rows, hidden), act_dt, producer=NodeId(deps[0])) if deps else ssa.input("x", (rows, hidden), act_dt)
    ssa.matmul(
        x_val, weight_shape=(width, hidden), transpose_b=True,
        output_dtype=Slot.of(out_dt), weight_dtype=Slot.of(w_dt), compute_dtype=Slot.of(comp_dt), name=name,
    )
    (mm_node,) = ssa.emit_logical_nodes()
    mm_node = replace(
        mm_node, data_deps=deps, quant=mm_quant, execution=mm_exec,
        ports=EMPTY_OP_PORT_CONTRACT,
    )
    base, dt_code = TensorLayout.contiguous((rows, width)), parse_dtype_code(dtype)
    left_node = _view_node_logical(
        f"{prefix}.{left_name}", mm_node.op_id, base.narrow(1, 0, left_width).narrow(0, 0, left_rows),
        dt_code, layer_idx=layer, role=role, stage=stage, requests=requests,
    )
    right_node = _view_node_logical(
        f"{prefix}.{right_name}", mm_node.op_id, base.narrow(1, left_width, right_width).narrow(0, 0, right_rows),
        dt_code, layer_idx=layer, role=role, stage=stage, requests=requests,
    )
    return mm_node, left_node, right_node


def fuse_index_projections_logical(
    nodes: Sequence[LogicalOpNode], deps: str, plan: LayerPlan, *, prefix: str, model: ModelSpec,
) -> tuple[LogicalOpNode, ...]:
    """Fuse sibling ``index_k`` and ``index_weights`` projections into ``k_weights_proj`` in SSA."""
    positions = {node.op_id: i for i, node in enumerate(nodes)}
    key_pos, w_pos = positions.get(f"{prefix}.index_k"), positions.get(f"{prefix}.index_weights")
    if key_pos is None or w_pos is None:
        return tuple(nodes)
    key, weights = nodes[key_pos], nodes[w_pos]
    if key.data_deps != (deps,) or weights.data_deps != key.data_deps or weights.ports.affine_realizations:
        return tuple(nodes)
    key_rows, _, hidden = node_matrix_shape(key)
    w_rows, dtype = node_primary_shape(weights)[0], model.activation_dtype
    flt_quant = QuantSpec(name=dtype, weight_format=dtype, activation_format=dtype, native_format=dtype)
    fused, key_view, w_view = build_fused_projection_logical(
        prefix=prefix, stage=key.stage, layer=key.layer_idx, requests=key.requests, phase=key.role,
        name="k_weights_proj", deps=key.data_deps, hidden=hidden,
        left=("index_k", key_rows, plan.index_dim), right=("index_weights", w_rows, plan.index_heads),
        quant=flt_quant, category="indexer.wk", dtype=dtype,
    )
    w_decl = w_view.ports.tensor_outputs[0].layout.value
    w_layout = TensorLayout(w_decl.shape.value, w_decl.strides, w_decl.offset, w_decl.storage_shape.value)
    w_dt = node_primary_dtype(w_view)
    w_view = _dense_affine_node_logical(
        w_view, w_decl.shape.value, w_dt,
        AffinePortRealization("output", Slot.of(affine_index(w_layout, w_dt.value)), accepts_strided=False),
    )
    updated = list(nodes)
    updated[key_pos], updated[w_pos] = key_view, w_view
    updated.insert(min(key_pos, w_pos), fused)
    return tuple(updated)


def attach_mla_slice_realization_logical(
    nodes: Sequence[LogicalOpNode], source_id: str, role: str, width: int, *,
    prefix: str, activation_dtype: str, wrap_view: bool = False,
) -> tuple[tuple[LogicalOpNode, ...], str]:
    """Attach dense slice legalization for MLA fused ``qkv_a`` / ``qkv_a_proj`` views in pure SSA."""
    idx = next((i for i in range(len(nodes) - 1, -1, -1) if nodes[i].op_id == source_id), None)
    if idx is None:
        return tuple(nodes), source_id
    producer = nodes[idx]
    if producer.semantic_kind == "view" and producer.ports.tensor_outputs and producer.ports.tensor_outputs[0].layout.present:
        geom = producer.ports.tensor_outputs[0]
        decl = geom.layout.value
        rows = decl.shape.value[0] if decl.shape.present else 0
        dtype = geom.dtype.value_or(parse_dtype_code(activation_dtype))
        layout = TensorLayout((rows, width), decl.strides, decl.offset, decl.storage_shape.value_or(decl.shape.value))
        in_place = True
    else:
        part = next((item for item in producer.ports.packed_projection_slices if item.port.value == role), None)
        if part is None:
            return tuple(nodes), source_id
        rows = part.rows.stop - part.rows.start
        total_width = max(item.columns.stop for item in producer.ports.packed_projection_slices)
        dtype = parse_dtype_code(activation_dtype)
        layout = TensorLayout.contiguous((rows, total_width)).narrow(1, part.columns.start, width)
        in_place = False
    realization = AffinePortRealization("output", Slot.of(affine_index(layout, dtype.value)), accepts_strided=False)
    updated = list(nodes)
    if wrap_view:
        if in_place:
            updated[idx] = _dense_affine_node_logical(producer, (rows, width), dtype, realization)
            return tuple(updated), source_id
        view_id = f"{prefix}.{role}_slice"
        updated.append(_view_node_logical(
            view_id, source_id, layout, dtype, layer_idx=producer.layer_idx, role=producer.role,
            stage=producer.stage, requests=producer.requests, realization=realization,
        ))
        return tuple(updated), view_id
    updated[-1] = replace(updated[-1], ports=replace(updated[-1].ports, affine_realizations=(realization,)))
    return tuple(updated), source_id


def split_mla_q_views_logical(
    nodes: Sequence[LogicalOpNode], q_ready: str, rotary: str, *, prefix: str, tokens: int, abs_m: int,
    proj_heads: int, post_q_heads: int, width: int, nope_dim: int, rope_dim: int, do_rope: bool,
) -> tuple[tuple[LogicalOpNode, ...], str, str]:
    """Emit unary affine ``q_nope`` / ``q_rope`` slice views off unfused ``q_b`` in pure SSA."""
    if nope_dim + rope_dim != width or abs_m <= 0 or post_q_heads <= 0 or abs_m > tokens or post_q_heads > proj_heads:
        return tuple(nodes), q_ready, rotary
    producer = next((item for item in reversed(nodes) if item.op_id == q_ready), None)
    outputs = produced_values_logical(producer) if producer is not None else ()
    if not outputs or prod(outputs[0]["storage_shape"]) != tokens * proj_heads * width:
        return tuple(nodes), q_ready, rotary
    assert producer is not None
    port, dtype = str(outputs[0]["output"]), parse_dtype_code(str(outputs[0]["dtype"]))
    base = TensorLayout.contiguous((tokens, proj_heads, width)).narrow(0, 0, abs_m).narrow(1, 0, post_q_heads)
    slices: tuple[tuple[str, TensorLayout], ...] = (("q_nope", base.narrow(2, 0, nope_dim)),)
    if not do_rope:
        slices += (("q_rope", base.narrow(2, nope_dim, rope_dim)),)
    new_views = tuple(
        _view_node_logical(
            f"{prefix}.{name}", q_ready, part, dtype, layer_idx=producer.layer_idx, role=producer.role,
            stage=producer.stage, requests=producer.requests,
            realization=AffinePortRealization(port, Slot.of(affine_index(part, dtype.value)), accepts_strided=False),
        )
        for name, part in slices
    )
    return (*nodes, *new_views), new_views[0].op_id, (rotary if do_rope else new_views[1].op_id)


def _native_tensor_call_logical(
    node: LogicalOpNode, symbol: str, kernel: str,
    inputs: tuple[TensorGeometry, ...], outputs: tuple[TensorGeometry, ...],
) -> LogicalOpNode:
    declaration = NativeCallDeclaration(abi_id=Slot.of(symbol), native_kinds=(kernel,), inputs=inputs, outputs=outputs)
    return replace(
        node, ports=replace(node.ports, tensor_inputs=inputs, tensor_outputs=outputs),
        execution=replace(node.execution, lowering=replace(
            node.execution.lowering, native_kind=Slot.of(SymbolName(kernel)), native_implementation=Slot.of(declaration),
        )),
    )


def _nope_scatter_logical(
    node: LogicalOpNode, symbol: str, kernel: str, shape: tuple[int, int], index_dtype: DTypeCode, source: str,
) -> LogicalOpNode:
    cache = TensorGeometry(PortName("var"), Slot.of(node_primary_dtype(node)), Slot.of(shape))
    indices = TensorGeometry(PortName("indices"), Slot.of(index_dtype), Slot.of((shape[0], 1)))
    updates = replace(cache, port=PortName("updates"), producer=Slot.of(NodeId(source)))
    return _native_tensor_call_logical(node, symbol, kernel, (cache, indices, updates), (cache,))


def build_nope_bf16_kv_store_logical(item: LogicalOpNode, rows: int, width: int) -> LogicalOpNode:
    """Bind native BF16 NoPE ScatterNdUpdate onto ``item`` in pure SSA."""
    return _nope_scatter_logical(
        item, cann_symbols.ScatterNdUpdate, "ScatterNdUpdate", (rows, width), DTypeCode.INT32, item.data_deps[0],
    )


def build_nope_c8_kv_store_chain_logical(
    item: LogicalOpNode, *, prefix: str, model: ModelSpec, plan: LayerPlan, cache_fmt: CacheFormat,
    store_rows: int, expected_row_bytes: int, stage: int, layer: int,
    requests: tuple[str, ...], phase: SsaBridgePhase,
) -> tuple[LogicalOpNode, LogicalOpNode, LogicalOpNode]:
    """Emit pure SSA NoPE C8 block-quant + concat + scatter chain."""
    if not cache_fmt.scale_dtype:
        raise ModelingError("nope_c8_requires_explicit_scale_dtype")
    scale_dtype = cache_fmt.scale_dtype
    scale_cols = (plan.kv_lora_rank + cache_fmt.group_size - 1) // cache_fmt.group_size
    quant_deps = tuple(dep for dep in item.data_deps if dep and dep.endswith(".kv_norm")) or item.data_deps[:1]
    extra_deps = tuple(dep for dep in item.data_deps if dep and dep not in quant_deps)
    in_dt, payload_shape = parse_dtype_code(canonical_format(model.activation_dtype)), (store_rows, plan.kv_lora_rank)
    payload = TensorGeometry(PortName("y"), Slot.of(DTypeCode.INT8), Slot.of(payload_shape))
    scale = TensorGeometry(PortName("scale"), Slot.of(DTypeCode(scale_dtype)), Slot.of((store_rows, scale_cols)))
    q_name = f"{prefix}.kv_c8_block_quant"
    source, tail_bytes = Slot.of(NodeId(q_name)), expected_row_bytes - plan.kv_lora_rank
    tail_port = Slot.of(scale.port) if tail_bytes == scale_cols * int(dtype_bytes(scale_dtype)) else EMPTY_SLOT
    concat_inputs = (
        replace(payload, port=PortName("x"), producer=source, producer_port=Slot.of(payload.port)),
        TensorGeometry(PortName("z"), Slot.of(DTypeCode.INT8), Slot.of((store_rows, tail_bytes)), producer=source, producer_port=tail_port),
    )
    concat_outputs = (TensorGeometry(PortName("out"), Slot.of(DTypeCode.INT8), Slot.of((store_rows, expected_row_bytes))),)
    concat_decl = NativeCallDeclaration(abi_id=Slot.of(cann_symbols.Cat), native_kinds=("ConcatD",), inputs=concat_inputs, outputs=concat_outputs)
    ssa = LogicalGraphBuilder(layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests)
    x_val = ssa.input("x", payload_shape, in_dt, producer=NodeId(quant_deps[0]))
    (q_val,) = ssa.native_vector(
        ((PortName("x"), x_val),), family=OpFamilyId("quantize"), output_dtype=Slot.of(DTypeCode.INT8),
        output_layout=Slot.of(TensorLayout.contiguous(payload_shape)),
        extra_deps=tuple(NodeId(dep) for dep in quant_deps), name=q_name,
    )
    (c_val,) = ssa.native_vector(
        ((PortName("x"), q_val),), family=OpFamilyId("tensor_materialization"), output_dtype=Slot.of(DTypeCode.INT8),
        native_call=Slot.of(concat_decl),
        extra_deps=tuple(NodeId(dep) for dep in extra_deps), name=f"{prefix}.kv_c8_pack_concat",
    )
    kind = item.execution.attention.cache_kind.value_or("latent")
    ssa.cache_store(
        c_val, kind="cache_store", cache_kind=Slot.of(kind), row_bytes=Slot.of(expected_row_bytes),
        output_dtype=Slot.of(DTypeCode.INT8), name=item.op_id,
    )
    quant_n, concat_n, scatter_n = ssa.emit_logical_nodes()
    bf16_b = float(store_rows * plan.kv_lora_rank * dtype_bytes(model.activation_dtype))
    int8_b = float(store_rows * plan.kv_lora_rank)
    scale_b = float(store_rows * scale_cols * dtype_bytes(scale_dtype))
    packed_b = float(store_rows * expected_row_bytes)
    quant_rw = build_resource_work(
        aiv_ops=float(store_rows * plan.kv_lora_rank * _C8_BLOCK_QUANT_OPS_PER_ELEM),
        mte2_aiv_bytes=bf16_b, write_bytes=int8_b + scale_b,
        hbm_read_bytes=bf16_b, hbm_write_bytes=int8_b + scale_b,
    )
    packed_rw = build_resource_work(
        mte2_aiv_bytes=packed_b, write_bytes=packed_b, hbm_read_bytes=packed_b, hbm_write_bytes=packed_b,
    )
    quant_n = replace(
        quant_n,
        quant=OpQuantContract(
            input_format=Slot.of(op_enums.parse_numeric_format(model.activation_dtype)),
            input_dtype=Slot.of(in_dt), output_format=Slot.of(DTypeCode.INT8), output_dtype=Slot.of(DTypeCode.INT8),
            group_size=Slot.of(cache_fmt.group_size), activation_group_size=Slot.of(cache_fmt.group_size),
            scale_dtype=Slot.of(DTypeCode(scale_dtype)),
        ),
        execution=OpExecutionContract(lowering=OpLoweringContract(
            semantic_family=Slot.of(OpFamilyId("quantize")), resource_work=Slot.of(quant_rw),
        )),
    )
    quant_n = _native_tensor_call_logical(
        quant_n, cann_symbols.DynamicBlockQuantV2, "DynamicBlockQuant",
        (TensorGeometry(PortName("x"), Slot.of(in_dt), Slot.of(payload_shape), producer=Slot.of(NodeId(quant_deps[0]))),),
        (payload, scale),
    )
    concat_n = replace(
        concat_n,
        execution=OpExecutionContract(lowering=OpLoweringContract(
            semantic_family=Slot.of(OpFamilyId("tensor_materialization")), resource_work=Slot.of(packed_rw),
        )),
    )
    concat_n = _native_tensor_call_logical(concat_n, cann_symbols.Cat, "ConcatD", concat_inputs, concat_outputs)
    scatter_exec = replace(
        item.execution,
        lowering=replace(item.execution.lowering, resource_work=Slot.of(packed_rw)),
        attention=replace(item.execution.attention, cache_kind=Slot.of(kind), cache_visible=Slot.of(True)),
        memory=replace(item.execution.memory, memory_accesses=(
            MemoryAccessDeclaration(kind, "write", store_rows * expected_row_bytes, residency=Slot.of("cache")),
        )),
    )
    scatter_n = replace(
        scatter_n, ports=item.ports, quant=item.quant, sharding=item.sharding,
        execution=scatter_exec, semantics=item.semantics, capture=item.capture, provenance=item.provenance,
    )
    scatter_n = _nope_scatter_logical(
        scatter_n, _SCATTER_ND_SK_ABI_ID, _SCATTER_ND_SK_KERNEL,
        (store_rows, expected_row_bytes), DTypeCode.INT64, concat_n.op_id,
    )
    return quant_n, concat_n, scatter_n


_A5_WINDOW_SMLA_HEAD_DIM = 512
_A5_WINDOW_SMLA_ROPE_DIM = 64
_A5_WINDOW_SMLA_MIN_HEADS = 64
_A5_WINDOW_SMLA_HEAD_ALIGN = 16
_A5_WINDOW_SMLA_SMALL_HEADS = frozenset({16, 32})
_A5_BF16_CACHE_FORMAT = CacheFormat("bf16")
_A5_WINDOW_SMLA_RECIPE = "cann_mixed_quant_sparse_flash_mla"


def select_a5_bf16_window_sparse_mla_lowering(
    *, runtime: Software | None, plan: LayerPlan, parallel: ParallelSpec, model: ModelSpec,
    views: tuple[RequestView, ...], padded_tokens: int, machine: Hardware | None,
    arch: str, native_fusion: bool,
) -> Selection | None:
    """Bind A5 BF16 window-compressed decode/draft MLA to ``SparseFlashMla`` structurally."""
    lowerings = runtime.kernels.get("lowerings") if runtime is not None else None
    if (
        runtime is None or not native_fusion or arch != "A5"
        or binding_origin(runtime, "lowerings", "mqsmla_attention") == "caller"
        or (isinstance(lowerings, Mapping) and "mqsmla_attention" in lowerings)
        or plan.mla_variant != "latent_mqa" or plan.cache_kind != "window_compressed"
        or int(parallel.cp or 1) != 1 or plan.num_kv_heads != 1
        or plan.head_dim != _A5_WINDOW_SMLA_HEAD_DIM
        or plan.qk_rope_head_dim != _A5_WINDOW_SMLA_ROPE_DIM
        or str(model.activation_dtype).strip().lower() != "bf16"
    ):
        return None
    tp = max(1, int(parallel.tp or 1))
    heads = plan.num_heads // tp
    heads_ok = heads in _A5_WINDOW_SMLA_SMALL_HEADS or (
        heads >= _A5_WINDOW_SMLA_MIN_HEADS and heads % _A5_WINDOW_SMLA_HEAD_ALIGN == 0
    )
    if (
        not heads_ok or (plan.o_groups and plan.o_groups % tp != 0)
        or cache_format(model, "window") != _A5_BF16_CACHE_FORMAT
        or cache_format(model, "compressed_kv") != _A5_BF16_CACHE_FORMAT
    ):
        return None
    valid_rows = sum(int(v.q_len) for v in views)
    if valid_rows < 1 or padded_tokens < valid_rows or any(
        v.phase not in {"decode", "draft"} or v.padding
        or (v.query_ranges and v.query_ranges != ((0, v.q_len),))
        for v in views
    ):
        return None
    selection = select({"mqsmla_attention": _A5_WINDOW_SMLA_RECIPE}, "mqsmla_attention")
    if selection is None:
        return None
    dies = tuple((machine.dies if machine is not None else ()) or ())
    cores = min(die.compute_units for die in dies) if dies else None
    unsupported: _MixedQuantSupport = selection.module.unsupported_reason
    if unsupported(
        views=views, plan=plan, parallel=parallel, model=model,
        padded_tokens=padded_tokens, cores=cores, topk_present=bool(plan.index_topk),
        implementation=selection.name, **selection.options,
    ):
        return None
    return selection
