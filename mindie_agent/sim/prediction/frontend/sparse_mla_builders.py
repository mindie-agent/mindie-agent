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
from mindie_agent.sim.catalog.ops import vector_op
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    ContextParallelParams,
    MlaParams,
    PagedAttentionParams,
)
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
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
)
from mindie_agent.sim.ir.provenance import OpaqueProvenance
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.context_parallel_geometry import (
    PACKED_KERNEL,
    PAIRED_INT8_C8_SFA_IMPLEMENTATION,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.operators import OpSpec

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.lowering import Builder
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView

_CALLER_ATTENTION_SFA_V1_PY = SourceRef('', '', 'vllm_ascend/attention/sfa_v1.py', '')


METADATA_WORD_BYTES = 4


IMPLEMENTATION = 'ascend_sparse_mla_metadata'


NATIVE = 'SparseFlashMlaMetadata'


SOURCE = DeclarationSource(
    name=IMPLEMENTATION, revision='8c30e4f491f73cba737a1dacc522894e437cdf3d',
    path=_CALLER_ATTENTION_SFA_V1_PY.relative_path,
    sha256='f5fbfc63cf488f9839f85a3814a65a080bf484ac67c25aced0ee4a42162577b6',
)


def lower(
    b: Builder, *, views: Sequence[RequestView], plan: LayerPlan, parallel: ParallelSpec,
    quant: QuantSpec, deps: Sequence[str | None], padded_tokens: int, stage_of: Callable[[int], int],
    layer_groups: Sequence[Sequence[int]], schedule: str = 'pre_forward',
) -> str | None:
    if schedule not in {'pre_forward', 'layer_ordered'}:
        raise ModelingError('sparse_mla_metadata_schedule_requires_explicit_caller_boundary')
    # The source builder groups layers by attention/cache configuration and
    # keeps one state per draft index. Captured per-layer calls therefore need
    # explicit singleton groups; neither a layer count nor a name proves them.
    members = [int(layer) for group in layer_groups for layer in group]
    if len(members) != len(set(members)) or any(not group for group in layer_groups):
        raise ModelingError('sparse_mla_metadata_groups_must_be_disjoint_nonempty')
    group = next((tuple(sorted(g)) for g in layer_groups if plan.index in g), None)
    if group is None:
        return None
    def geometry(layer: LayerPlan) -> tuple[str, str, str, int, int, int, int]:
        return (layer.attention, layer.mla_variant, layer.cache_kind, layer.qk_rope_head_dim,
                layer.kv_lora_rank, layer.num_heads, layer.index_topk)

    by_index = {p.index: p for p in b.model.layer_plans}
    if any(stage_of(i) != b.common['stage'] or i not in by_index
           or geometry(by_index[i]) != geometry(plan)
           for i in group):
        raise ModelingError('sparse_mla_metadata_group_requires_same_stage_and_geometry')
    key = b.prefix.rsplit('.l', 1)[0] + f'.sparse_metadata_group{group[0]}'
    if plan.index != group[0]:
        return key + '.publish'
    if (plan.mla_variant != 'latent_mla' or plan.cache_kind != 'dense'
            or plan.qk_rope_head_dim or not plan.index_topk
            or quant.kv_dtype != 'bf16' or parallel.cp != 1
            or not views or any(v.phase != 'decode' for v in views)):
        raise ModelingError('sparse_mla_metadata_requires_nope_bf16_paged_decode')
    batch, rows = len(views), padded_tokens
    # cu_seqlens_q[B+1], seqused_ori_kv[B], ori_topk_length[M] are INT32.
    # The caller reserves and copies 1024 INT32 metadata words. No reload
    # amplification or undocumented internal controller operations are inferred.
    reads, writes = METADATA_WORD_BYTES * (2 * batch + 1 + rows), 1024 * METADATA_WORD_BYTES
    buffer_shape = (1024,)
    output = TensorGeometry(
        PortName("metadata"), Slot.of(DTypeCode("int32")), Slot.of(buffer_shape),
        storage_bytes=Slot.of(writes),
    )
    call = NativeCallDeclaration(
        abi_id=Slot.of(NATIVE), implementation=Slot.of(IMPLEMENTATION),
        source=Slot.of(SOURCE), batch=Slot.of(batch), query_rows=Slot.of(rows),
        kv_rows=Slot.of(max(v.kv_len for v in views)),
        inputs=(
            TensorGeometry(PortName("cu_seqlens_q"), Slot.of(DTypeCode("int32")), Slot.of((batch + 1,))),
            TensorGeometry(PortName("seqused_ori_kv"), Slot.of(DTypeCode("int32")), Slot.of((batch,))),
            TensorGeometry(PortName("ori_topk_length"), Slot.of(DTypeCode("int32")), Slot.of((rows,))),
        ),
        outputs=(output,),
    )
    build_id, publish_id = key + '.build', key + '.publish'
    shape = (batch, rows)
    b.add(OpSpec(
        precision_abi=EMPTY_SLOT,
        op_id=build_id, family="attention_metadata", **b.common,
        semantic_shape=shape, local_shape=shape, padded_shape=shape, launch_shape=shape,
        dtype="int32", recipe=IMPLEMENTATION, source_boundary="kernel",
        deps=tuple(dep for dep in deps if dep is not None),
        mte2_bytes=reads, mte3_bytes=writes, hbm_bytes=reads + writes,
        execution=OpExecutionContract(
            lowering=OpLoweringContract(
                kernel=Slot.of(SymbolName(NATIVE)), native_kind=Slot.of(SymbolName(NATIVE)),
                implementation=Slot.of(IMPLEMENTATION), invocation_class=Slot.of("aicpu"),
                metadata_schedule=Slot.of(op_enums.parse_metadata_schedule(schedule)), source=Slot.of(SOURCE), metadata_call=Slot.of(call),
            ),
            attention=OpAttentionContract(
                heads=Slot.of(plan.num_heads // parallel.tp), head_dim=Slot.of(plan.kv_lora_rank),
                sel_topk=Slot.of(plan.index_topk), physical_query_rows=Slot.of(rows),
                sequences=tuple(SequenceLengthPair(v.q_len, v.context) for v in views),
            ),
        ),
        ports=OpPortContract(tensor_outputs=(output,)),
        provenance=OpaqueProvenance.from_pairs((
            ("execution_domain", "AI_CPU"), ("layer_group", str(group)), ("source_lines", "72-104,175-228"),
        )),
    ))
    publish_op = vector_op(
        op_id=publish_id,
        deps=(build_id,),
        stage=b.common["stage"],
        layer=b.common["layer"],
        requests=b.common["requests"],
        phase=b.common["phase"],
        elements=buffer_shape[0],
        ops_per_element=0,
        dtype="int32",
        family="copy",
        recipe="sparse_mla_metadata_publish",
        shape=Slot.of(buffer_shape),
        execution=OpExecutionContract(
            memory=OpMemoryContract(metadata_buffer_publication=Slot.of(True)),
            lowering=OpLoweringContract(
                source=Slot.of(SOURCE),
                metadata_schedule=Slot.of(op_enums.parse_metadata_schedule(schedule)),
            ),
        ),
        ports=OpPortContract(tensor_outputs=(output,)),
    )
    return b.add(publish_op)


def bind_nope_c8_attention_op(
    op: OpSpec,
    *,
    model: ModelSpec,
    plan: LayerPlan,
    rows: int,
    heads: int,
    topk: int,
    sequences: tuple[SequenceLengthPair, ...],
    request_shapes: tuple[RequestShapeRecord, ...],
) -> OpSpec:
    """Bind NoPE C8KV sparse attention to ``KvQuantSparseFlashAttentionVllm``."""
    cp_deg = max(1, op.sharding.cp.value_or(1))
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
            query_dtype=parse_dtype_code(model.activation_dtype),
            output_dtype=parse_dtype_code(model.activation_dtype),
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
        Slot.of(parse_dtype_code(model.activation_dtype)),
        Slot.of(out_shape),
    )
    attention = op.execution.attention
    if attention.attention_tensor_view.present:
        attention = replace(
            attention,
            attention_tensor_view=Slot.of(replace(
                attention.attention_tensor_view.value,
                output=Slot.of(out_tensor),
            )),
        )
    return replace(
        op,
        recipe=PAIRED_INT8_C8_SFA_IMPLEMENTATION,
        source_boundary="kernel",
        semantic_shape=out_shape,
        local_shape=out_shape,
        padded_shape=out_shape,
        launch_shape=out_shape,
        ports=replace(op.ports, request_shapes=request_shapes, tensor_outputs=(out_tensor,)),
        execution=replace(
            op.execution,
            lowering=replace(
                op.execution.lowering,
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


def bind_nope_a5_sparse_mla_op(
    op: OpSpec,
    *,
    plan: LayerPlan,
    rows: int,
    heads: int,
    topk: int,
    sequences: Sequence[SequenceLengthPair],
    request_shapes: tuple[RequestShapeRecord, ...],
) -> tuple[OpSpec, OpSpec]:
    """Return ``(metadata_op, sparse_flash_mla_op)`` for A5 NoPE BF16-KV sparse attention."""
    seq_tuple = tuple(sequences)
    batch_sz = max(1, len(seq_tuple))
    reads = METADATA_WORD_BYTES * (2 * batch_sz + 1 + rows)
    writes = 1024 * METADATA_WORD_BYTES
    meta_out = TensorGeometry(
        PortName("metadata"),
        Slot.of(DTypeCode.INT32),
        Slot.of((1024,)),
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
    meta_id = op.op_id + ".ai_cpu_meta_SparseFlashMlaMetadata"
    meta_deps = tuple(dep for dep in op.deps if dep and ("index" in dep or "topk" in dep or "pool" in dep)) or op.deps[:1]
    meta_op = OpSpec(
        precision_abi=EMPTY_SLOT,
        op_id=meta_id,
        family="attention_metadata",
        stage=op.stage,
        layer=op.layer,
        requests=op.requests,
        phase=op.phase,
        semantic_shape=(batch_sz, rows),
        local_shape=(batch_sz, rows),
        padded_shape=(batch_sz, rows),
        launch_shape=(batch_sz, rows),
        dtype="int32",
        recipe=NATIVE,
        source_boundary="kernel",
        deps=meta_deps,
        mte2_bytes=reads,
        mte3_bytes=writes,
        hbm_bytes=reads + writes,
        execution=OpExecutionContract(
            lowering=OpLoweringContract(
                kernel=Slot.of(SymbolName(NATIVE)),
                native_kind=Slot.of(SymbolName(NATIVE)),
                implementation=Slot.of(IMPLEMENTATION),
                invocation_class=Slot.of("aicpu"),
                metadata_schedule=Slot.of(op_enums.parse_metadata_schedule("in_forward")),
                source=Slot.of(SOURCE),
                metadata_call=Slot.of(meta_call),
            ),
            attention=OpAttentionContract(
                heads=Slot.of(heads),
                head_dim=Slot.of(plan.kv_lora_rank),
                sel_topk=Slot.of(topk),
                physical_query_rows=Slot.of(rows),
                sequences=seq_tuple,
            ),
        ),
        ports=OpPortContract(tensor_outputs=(meta_out,)),
        provenance=OpaqueProvenance.from_pairs((("execution_domain", "AI_CPU"),)),
    )
    has_view_output = (
        op.execution.attention.attention_tensor_view.present
        and op.execution.attention.attention_tensor_view.value.output.present
        and op.execution.attention.attention_tensor_view.value.output.value.shape.present
    )
    bound_outputs = (
        op.ports.tensor_outputs
        if op.ports.tensor_outputs or has_view_output
        else (TensorGeometry(
            PortName("output"),
            Slot.of(parse_dtype_code(op.dtype)),
            Slot.of((rows, heads, plan.kv_lora_rank)),
        ),)
    )
    bound_op = replace(
        op,
        recipe="sparse_flash_mla",
        deps=(*op.deps, meta_id),
        ports=replace(
            op.ports,
            request_shapes=request_shapes,
            tensor_outputs=bound_outputs,
            input_bindings=Slot.of((
                *op.ports.input_bindings.value_or(()),
                PortBindingRecord(NodeId(meta_id), PortName("metadata")),
            )),
        ),
        execution=replace(
            op.execution,
            lowering=replace(
                op.execution.lowering,
                native_kind=Slot.of(SymbolName(cann_symbols.SparseFlashMla)),
                kernel=Slot.of(SymbolName(cann_symbols.SparseFlashMla)),
            ),
        ),
    )
    return meta_op, bound_op
