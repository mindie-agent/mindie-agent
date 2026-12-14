# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit sparse MLA metadata calls."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    ContextParallelParams,
    MlaParams,
    PagedAttentionParams,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole
from mindie_agent.sim.ir.op_contracts import (
    OpPortContract,
    PortBindingRecord,
    RequestShapeRecord,
    SequenceLengthPair,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    AttentionIndexGeometry,
    DeclarationSource,
    NativeCallDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    NativeAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
)
from mindie_agent.sim.ir.provenance import OpaqueProvenance
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend.context_parallel_geometry import (
    PACKED_KERNEL,
)
from mindie_agent.sim.prediction.fusion_regions import (
    node_primary_dtype,
    strip_legacy_port_shapes,
)
from mindie_agent.sim.prediction.ssa_builder import (
    LogicalGraphBuilder,
    SsaBridgePhase,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.tensors import TensorLayout

if TYPE_CHECKING:
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView

_CALLER_ATTENTION_SFA_V1_PY = SourceRef('', '', 'vllm_ascend/attention/sfa_v1.py', '')


METADATA_WORD_BYTES = 4
_METADATA_BUFFER_WORDS = 1024


IMPLEMENTATION = 'ascend_sparse_mla_metadata'


NATIVE = 'SparseFlashMlaMetadata'


SOURCE = DeclarationSource(
    name=IMPLEMENTATION, revision='8c30e4f491f73cba737a1dacc522894e437cdf3d',
    path=_CALLER_ATTENTION_SFA_V1_PY.relative_path,
    sha256='f5fbfc63cf488f9839f85a3814a65a080bf484ac67c25aced0ee4a42162577b6',
)


def _sparse_mla_ssa_phase(phase: str) -> tuple[LogicalRole, SsaBridgePhase]:
    if phase == "draft_prefill":
        return "draft", "draft_prefill"
    if phase == "denoise_step":
        return "denoise", "denoise_step"
    match phase:
        case "prefill" | "decode" | "mixed" | "denoise" | "text_encode" | "vae_decode" | "vision_encode" | "draft" | "verify":
            return phase, phase
        case _:
            raise ModelingError(f"unsupported_ssa_logical_role:{phase}")


def _lower_metadata_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], phase: str,
    model: ModelSpec, views: Sequence[RequestView], plan: LayerPlan, parallel: ParallelSpec,
    quant: QuantSpec, deps: Sequence[str | None], padded_tokens: int, stage_of: Callable[[int], int],
    layer_groups: Sequence[Sequence[int]], schedule: str = 'pre_forward',
) -> tuple[tuple[LogicalOpNode, ...], str] | None:
    """Emit sparse MLA metadata build & publish pure SSA ``LogicalOpNode`` pair."""
    if schedule not in {'pre_forward', 'layer_ordered'}:
        raise ModelingError('sparse_mla_metadata_schedule_requires_explicit_caller_boundary')
    members = [int(layer_id) for group in layer_groups for layer_id in group]
    if len(members) != len(set(members)) or any(not group for group in layer_groups):
        raise ModelingError('sparse_mla_metadata_groups_must_be_disjoint_nonempty')
    group = next((tuple(sorted(g)) for g in layer_groups if plan.index in g), None)
    if group is None:
        return None

    def geometry(layer_plan: LayerPlan) -> tuple[str, str, str, int, int, int, int]:
        return (layer_plan.attention, layer_plan.mla_variant, layer_plan.cache_kind, layer_plan.qk_rope_head_dim,
                layer_plan.kv_lora_rank, layer_plan.num_heads, layer_plan.index_topk)

    by_index = {p.index: p for p in model.layer_plans}
    if any(stage_of(i) != stage or i not in by_index
           or geometry(by_index[i]) != geometry(plan)
           for i in group):
        raise ModelingError('sparse_mla_metadata_group_requires_same_stage_and_geometry')
    key = prefix.rsplit('.l', 1)[0] + f'.sparse_metadata_group{group[0]}'
    if plan.index != group[0]:
        return (), key + '.publish'
    if (plan.mla_variant != 'latent_mla' or plan.cache_kind != 'dense'
            or plan.qk_rope_head_dim or not plan.index_topk
            or quant.kv_dtype != 'bf16' or parallel.cp != 1
            or not views or any(v.phase != 'decode' for v in views)):
        raise ModelingError('sparse_mla_metadata_requires_nope_bf16_paged_decode')
    batch, rows = len(views), padded_tokens
    writes = _METADATA_BUFFER_WORDS * METADATA_WORD_BYTES
    buffer_shape = (_METADATA_BUFFER_WORDS,)
    output = TensorGeometry(
        PortName("metadata"), Slot.of(DTypeCode.INT32), Slot.of(buffer_shape),
        storage_bytes=Slot.of(writes),
    )
    call = NativeCallDeclaration(
        abi_id=Slot.of(NATIVE), implementation=Slot.of(IMPLEMENTATION),
        source=Slot.of(SOURCE), batch=Slot.of(batch), query_rows=Slot.of(rows),
        kv_rows=Slot.of(max(v.kv_len for v in views)),
        inputs=(
            TensorGeometry(PortName("cu_seqlens_q"), Slot.of(DTypeCode.INT32), Slot.of((batch + 1,))),
            TensorGeometry(PortName("seqused_ori_kv"), Slot.of(DTypeCode.INT32), Slot.of((batch,))),
            TensorGeometry(PortName("ori_topk_length"), Slot.of(DTypeCode.INT32), Slot.of((rows,))),
        ),
        outputs=(output,),
    )
    build_id, publish_id = key + '.build', key + '.publish'
    role, _ = _sparse_mla_ssa_phase(phase)
    sched = op_enums.parse_metadata_schedule(schedule)
    meta_builder = LogicalGraphBuilder(
        layer_idx=layer, role=role, stage=stage, requests=requests,
    )
    (meta_val,) = meta_builder.attention_metadata(
        (), metadata_call=call, heads=plan.num_heads // parallel.tp, head_dim=plan.kv_lora_rank,
        sel_topk=plan.index_topk, sequences=tuple(SequenceLengthPair(v.q_len, v.context) for v in views),
        schedule=Slot.of(sched), batch_query_grid=True,
        extra_deps=tuple(NodeId(dep) for dep in deps if dep is not None),
        name=build_id,
    )
    meta_builder.native_vector(
        ((PortName("metadata"), meta_val),), family=OpFamilyId("copy"),
        output_dtype=Slot.of(DTypeCode.INT32), output_layout=Slot.of(TensorLayout.contiguous(buffer_shape)),
        name=publish_id,
    )
    build_node, publish_node = meta_builder.emit_logical_nodes()
    build_node = replace(
        build_node,
        provenance=OpaqueProvenance.from_pairs((
            ("execution_domain", "AI_CPU"), ("layer_group", str(group)), ("source_lines", "72-104,175-228"),
        )),
    )
    publish_node = replace(
        publish_node,
        data_deps=(build_id,),
        execution=OpExecutionContract(
            memory=OpMemoryContract(metadata_buffer_publication=Slot.of(True)),
            lowering=OpLoweringContract(source=Slot.of(SOURCE), metadata_schedule=Slot.of(sched)),
        ),
        ports=OpPortContract(tensor_outputs=(output,)),
    )
    return (build_node, publish_node), publish_id


lower_metadata_logical = _lower_metadata_logical
lower_logical = _lower_metadata_logical


def bind_nope_c8_attention_logical(
    node: LogicalOpNode,
    *,
    model: ModelSpec,
    plan: LayerPlan,
    rows: int,
    heads: int,
    topk: int,
    sequences: tuple[SequenceLengthPair, ...],
    request_shapes: tuple[RequestShapeRecord, ...],
) -> LogicalOpNode:
    """Bind NoPE C8KV sparse attention to ``KvQuantSparseFlashAttentionVllm`` on a pure SSA node."""
    cp_deg = max(1, node.sharding.cp.value_or(1))
    query_tokens = sum(pair.query for pair in sequences) or rows
    index_geom = AttentionIndexGeometry(
        query_rows=Slot.of(query_tokens),
        logical_heads=Slot.of(heads),
        physical_heads=Slot.of(heads),
        head_dim=Slot.of(plan.kv_lora_rank),
        context_partitions=Slot.of(cp_deg),
        top_k=Slot.of(topk),
        kv_lengths=tuple(pair.context for pair in sequences),
    )
    act_code = parse_dtype_code(model.activation_dtype)
    native_contract = Slot.of(NativeAttentionContract(
        abi=SymbolName(PACKED_KERNEL),
        geometry=AttentionKernelSpec(
            variant="mla_decode",
            query_tokens=query_tokens,
            num_q_heads=heads,
            head_dim=plan.kv_lora_rank,
            v_head_dim=plan.kv_lora_rank,
            sequences=tuple((pair.query, pair.context) for pair in sequences),
            batch_size=max(1, len(sequences)),
            return_lse=True,
            kv_dtype=DTypeCode.INT8,
            query_dtype=act_code,
            output_dtype=act_code,
            fa_quant_mode="int8_c8",
            mla=Slot.of(MlaParams(
                plan.kv_lora_rank,
                q_lora_rank=plan.q_lora_rank,
                qk_nope_head_dim=plan.qk_nope_head_dim,
                qk_rope_head_dim=0,
                v_head_dim=plan.kv_lora_rank,
                head_padding_to=heads,
            )),
            paged=Slot.of(PagedAttentionParams(selected_tokens=Slot.of(topk))),
            cp=Slot.of(ContextParallelParams(
                pcp_degree=1,
                dcp_degree=cp_deg,
                cp_rank=0,
                cp_mode="dcp_gather" if cp_deg > 1 else "none",
            )),
        ),
    ))
    out_shape = (query_tokens, heads, plan.kv_lora_rank)
    out_tensor = TensorGeometry(
        PortName("output"),
        Slot.of(act_code),
        Slot.of(out_shape),
    )
    attention = node.execution.attention
    if attention.attention_tensor_view.present:
        attention = replace(
            attention,
            attention_tensor_view=Slot.of(replace(
                attention.attention_tensor_view.value,
                output=Slot.of(out_tensor),
            )),
        )
    attn_builder = LogicalGraphBuilder(
        layer_idx=node.layer_idx, role=node.role, stage=node.stage, requests=node.requests,
    )
    q_val = attn_builder.input("q", out_shape, act_code)
    attn_builder.attention(
        q_val, kind="mla", v_head_dim=plan.kv_lora_rank, output_dtype=Slot.of(act_code),
        attention_contract=native_contract, name=node.op_id,
        stream=node.stream, capture=node.capture,
    )
    (emitted,) = attn_builder.emit_logical_nodes()
    return replace(
        emitted,
        semantic_kind=node.semantic_kind,
        data_deps=node.data_deps,
        control_deps=node.control_deps,
        input_producers=node.input_producers,
        quant=node.quant,
        sharding=node.sharding,
        semantics=node.semantics,
        provenance=node.provenance,
        source_boundary="kernel",
        ports=replace(strip_legacy_port_shapes(node.ports), request_shapes=request_shapes, tensor_outputs=(out_tensor,)),
        execution=replace(
            node.execution,
            lowering=replace(
                node.execution.lowering,
                program_kind=Slot.of(op_enums.parse_program_kind("indexed_attention")),
                kernel=Slot.of(SymbolName(PACKED_KERNEL)),
                native_kind=Slot.of(SymbolName(cann_symbols.KvQuantSparseFlashAttentionVllm)),
            ),
            attention=replace(
                attention,
                paired_sfa=Slot.of(index_geom),
                indexed_attention_geometry=Slot.of(index_geom),
                attention_contract=native_contract,
            ),
        ),
    )


def bind_nope_a5_sparse_mla_logical(
    node: LogicalOpNode,
    *,
    plan: LayerPlan,
    rows: int,
    heads: int,
    topk: int,
    sequences: Sequence[SequenceLengthPair],
    request_shapes: tuple[RequestShapeRecord, ...],
) -> tuple[LogicalOpNode, LogicalOpNode]:
    """Return ``(metadata_node, sparse_flash_mla_node)`` for A5 NoPE BF16-KV sparse attention."""
    seq_tuple = tuple(sequences)
    batch_sz = max(1, len(seq_tuple))
    writes = _METADATA_BUFFER_WORDS * METADATA_WORD_BYTES
    meta_out = TensorGeometry(
        PortName("metadata"),
        Slot.of(DTypeCode.INT32),
        Slot.of((_METADATA_BUFFER_WORDS,)),
        storage_bytes=Slot.of(writes),
    )
    meta_call = NativeCallDeclaration(
        abi_id=Slot.of(NATIVE),
        implementation=Slot.of(IMPLEMENTATION),
        source=Slot.of(SOURCE),
        batch=Slot.of(batch_sz),
        query_rows=Slot.of(rows),
        kv_rows=Slot.of(max((pair.context for pair in seq_tuple), default=1)),
        inputs=(
            TensorGeometry(PortName("cu_seqlens_q"), Slot.of(DTypeCode.INT32), Slot.of((batch_sz + 1,))),
            TensorGeometry(PortName("seqused_ori_kv"), Slot.of(DTypeCode.INT32), Slot.of((batch_sz,))),
            TensorGeometry(PortName("ori_topk_length"), Slot.of(DTypeCode.INT32), Slot.of((rows,))),
        ),
        outputs=(meta_out,),
    )
    meta_id = node.op_id + ".ai_cpu_meta_SparseFlashMlaMetadata"
    meta_deps = tuple(dep for dep in node.data_deps if dep and ("index" in dep or "topk" in dep or "pool" in dep)) or node.data_deps[:1]
    meta_builder = LogicalGraphBuilder(
        layer_idx=node.layer_idx, role=node.role, stage=node.stage, requests=node.requests,
    )
    meta_builder.attention_metadata(
        (), metadata_call=meta_call, heads=heads, head_dim=plan.kv_lora_rank,
        sel_topk=topk, sequences=seq_tuple,
        schedule=Slot.of(op_enums.parse_metadata_schedule("in_forward")),
        batch_query_grid=True, extra_deps=tuple(NodeId(dep) for dep in meta_deps),
        name=meta_id,
    )
    (emitted_meta,) = meta_builder.emit_logical_nodes()
    meta_node = replace(
        emitted_meta,
        provenance=OpaqueProvenance.from_pairs((("execution_domain", "AI_CPU"),)),
    )
    has_view_output = (
        node.execution.attention.attention_tensor_view.present
        and node.execution.attention.attention_tensor_view.value.output.present
        and node.execution.attention.attention_tensor_view.value.output.value.shape.present
    )
    bound_outputs = (
        node.ports.tensor_outputs
        if node.ports.tensor_outputs or has_view_output
        else (TensorGeometry(
            PortName("output"),
            Slot.of(node_primary_dtype(node)),
            Slot.of((rows, heads, plan.kv_lora_rank)),
        ),)
    )
    bound_node = replace(
        node,
        data_deps=(*node.data_deps, meta_id),
        ports=replace(
            strip_legacy_port_shapes(node.ports),
            request_shapes=request_shapes,
            tensor_outputs=bound_outputs,
            input_bindings=Slot.of((
                *node.ports.input_bindings.value_or(()),
                PortBindingRecord(NodeId(meta_id), PortName("metadata")),
            )),
        ),
        execution=replace(
            node.execution,
            lowering=replace(
                node.execution.lowering,
                native_kind=Slot.of(SymbolName(cann_symbols.SparseFlashMla)),
                kernel=Slot.of(SymbolName(cann_symbols.SparseFlashMla)),
            ),
        ),
    )
    return meta_node, bound_node
