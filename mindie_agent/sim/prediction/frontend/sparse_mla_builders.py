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
from typing import TYPE_CHECKING

from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.op_contracts import OpPortContract, SequenceLengthPair
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    NativeCallDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
)
from mindie_agent.sim.ir.provenance import OpaqueProvenance
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.operators import OpSpec

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.lowering import Builder
    from mindie_agent.sim.schema.model import LayerPlan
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
    return b.add(OpSpec(
        precision_abi=EMPTY_SLOT,
        op_id=publish_id, family="copy", **b.common,
        semantic_shape=buffer_shape, local_shape=buffer_shape, padded_shape=buffer_shape, launch_shape=buffer_shape,
        dtype="int32", recipe="sparse_mla_metadata_publish", deps=(build_id,),
        mte2_bytes=writes, mte3_bytes=writes, hbm_bytes=2 * writes,
        execution=OpExecutionContract(
            memory=OpMemoryContract(metadata_buffer_publication=Slot.of(True)),
            lowering=OpLoweringContract(source=Slot.of(SOURCE), metadata_schedule=Slot.of(op_enums.parse_metadata_schedule(schedule))),
        ),
        ports=OpPortContract(tensor_outputs=(output,)),
    ))
