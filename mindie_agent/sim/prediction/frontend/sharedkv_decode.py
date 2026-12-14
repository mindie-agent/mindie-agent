# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""A3 PA_ND 调用边界，按同一前向、流水段和压缩几何共享调度元数据。"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.catalog.cache_format import cache_format
from mindie_agent.sim.catalog.implementation_evidence import ASCEND_CALLER_REPOSITORY
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, SharedKvParams
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import SequenceLengthPair
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    NativeCallDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import NativeAttentionContract
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.implementation_selection import is_caller_pinned_binding
from mindie_agent.sim.prediction.operators.sharedkv.leaf import (
    SCFA_IMPLEMENTATION,
    SHAREDKV_CFA_RATIO,
    SHAREDKV_HEADS,
    SHAREDKV_METADATA_WORDS,
    SHAREDKV_PAGE_ROWS,
    SHAREDKV_SCFA_RATIO,
    SHAREDKV_TOPK,
    SHAREDKV_WIDTH,
    SHAREDKV_WINDOW,
)
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.common import ModelingError

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView


# torch_binding.cpp:3446-3501 和 dsa_attn_kv_plan.py:229-268 的 PA_ND 分支。
_METADATA_IMPLEMENTATION = "sharedkv_metadata"
_METADATA_SOURCE = DeclarationSource(
    name=_METADATA_IMPLEMENTATION, repository=ASCEND_CALLER_REPOSITORY.reference,
    path="csrc/torch_binding.cpp", line=Slot.of(3475),
    revision="a28bbccfd85bd09d749ba6ce3a644a9f6b14a022",
    sha256="5d95d363eaa27c6dde5002cd53965045f26a76bd3123ecfaa425978280d260e0",
)
_ATTENTION_SOURCE = replace(_METADATA_SOURCE, name=SCFA_IMPLEMENTATION, line=Slot.of(3446))


def _ratio(plan: LayerPlan) -> int:
    return max(1, plan.compress_ratio)


def _key(prefix: str, plan: LayerPlan) -> str:
    return prefix.rsplit(".l", 1)[0] + f".pre_forward.sharedkv_metadata_{_ratio(plan)}"


def _tensor(name: str, dtype: DTypeCode, shape: tuple[int, ...], producer: str = "", port: str = "") -> TensorGeometry:
    return TensorGeometry(
        PortName(name), Slot.of(dtype), Slot.of(shape),
        producer=Slot.of(NodeId(producer)) if producer else EMPTY_SLOT,
        producer_port=Slot.of(PortName(port)) if port else EMPTY_SLOT,
    )


def _lengths(batch: int) -> tuple[TensorGeometry, ...]:
    return (
        _tensor("cu_seqlens_q", DTypeCode.INT32, (batch + 1,)),
        _tensor("seqused_kv", DTypeCode.INT32, (batch,)),
    )


def _layout(plan: LayerPlan) -> tuple[str, str, int, int, int, int, bool]:
    return (plan.mla_variant, plan.cache_kind, plan.head_dim, plan.window, plan.num_heads,
            _ratio(plan), plan.index_topk == SHAREDKV_TOPK if _ratio(plan) == SHAREDKV_SCFA_RATIO else False)


def declare_metadata(
    *, prefix: str, stage: int, requests: tuple[str, ...], runtime: Software,
    plan: LayerPlan, model: ModelSpec, views: Sequence[RequestView], heads: int, parallel: ParallelSpec,
    stage_of: Callable[[int], int], indexed: bool,
) -> tuple[tuple[LogicalOpNode, ...], str] | None:
    """仅为已验证的 BF16 单步 TND 查询和 PA_ND 页布局构造本地元数据。"""
    ratio = _ratio(plan)
    if (runtime.stack_version != StackReleasePin.ASCEND_NIGHTLY.value
            or runtime.stack_context.target_arch != "A3"
            or runtime.stack_context.stack_id != ASCEND_CALLER_REPOSITORY.reference
            or runtime.kv_block_size != SHAREDKV_PAGE_ROWS or parallel.cp != 1 or parallel.pcp != 1
            or (plan.mla_variant, plan.cache_kind) != ("latent_mqa", "window_compressed")
            or plan.noncausal_attention or plan.window != SHAREDKV_WINDOW or heads != SHAREDKV_HEADS
            or plan.num_kv_heads != 1 or plan.head_dim != SHAREDKV_WIDTH or model.activation_dtype != "bf16"
            or ratio not in (1, SHAREDKV_SCFA_RATIO, SHAREDKV_CFA_RATIO) or indexed != (ratio == SHAREDKV_SCFA_RATIO)
            or (indexed and plan.index_topk != SHAREDKV_TOPK)
            or not views or any(v.phase != "decode" or v.q_len != 1 or v.draft_proposal_tokens for v in views)
            or (ratio > 1 and max(v.kv_len for v in views) < ratio)
            or any(fmt.dtype != "bf16" or fmt.group_size or fmt.suffix_elements
                   for region in ("window", "compressed_kv") for fmt in (cache_format(model, region),))
            or is_caller_pinned_binding(runtime, "families", "attention")
            or any(is_caller_pinned_binding(runtime, "recipes", name) for name in ("latent_attention0", "latent_attention_batch"))):
        return None
    key = _key(prefix, plan)
    if any(other.index < plan.index and _layout(other) == _layout(plan) and stage_of(other.index) == stage
           for other in model.layer_plans):
        return (), key
    batch = len(views)
    call = NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.SparseAttnSharedkvMetadata), implementation=Slot.of(_METADATA_IMPLEMENTATION),
        source=Slot.of(_METADATA_SOURCE), batch=Slot.of(batch), query_rows=Slot.of(batch),
        kv_rows=Slot.of(max(view.kv_len for view in views)), inputs=_lengths(batch),
        outputs=(_tensor("metadata", DTypeCode.INT32, (SHAREDKV_METADATA_WORDS,)),),
    )
    builder = LogicalGraphBuilder(layer_idx=plan.index, role="decode", stage=stage, requests=requests)
    builder.attention_metadata(
        metadata_call=call, heads=heads, head_dim=plan.head_dim, sel_topk=SHAREDKV_TOPK if indexed else 0,
        sequences=tuple(SequenceLengthPair(v.q_len, v.kv_len) for v in views),
        schedule=Slot.of("pre_forward"), batch_query_grid=True, name=key,
    )
    (node,) = builder.emit_logical_nodes()
    lower = replace(node.execution.lowering, native_implementation=Slot.of(call))
    return (replace(node, execution=replace(node.execution, lowering=lower,
                                           attention=replace(node.execution.attention, compress_ratio=Slot.of(ratio)))),), key


def _bank(views: Sequence[RequestView], ratio: int, producer: str) -> tuple[TensorGeometry, TensorGeometry]:
    # 写入端口只描述本轮新行。历史页由同一缓存版本的块表寻址。
    pages = tuple((view.kv_len // ratio + SHAREDKV_PAGE_ROWS - 1) // SHAREDKV_PAGE_ROWS for view in views)
    region = "ori" if ratio == 1 else "cmp"
    return (
        _tensor(region + "_kv", DTypeCode.BF16, (sum(pages), SHAREDKV_PAGE_ROWS, 1, SHAREDKV_WIDTH), producer, "var"),
        _tensor(region + "_block_table", DTypeCode.INT32, (len(views), max(pages))),
    )


def lower_batch(
    node: LogicalOpNode, *, prefix: str, plan: LayerPlan, views: Sequence[RequestView],
) -> LogicalOpNode:
    """保持查询、缓存更新、索引与同一份元数据的 SSA 前驱。"""
    key = _key(prefix, plan)
    if key not in node.data_deps:
        return node
    ratio, batch = _ratio(plan), len(views)
    indexed = ratio == SHAREDKV_SCFA_RATIO
    sources = tuple(dep for dep in node.data_deps if dep != key)
    if len(sources) != 2 + int(ratio > 1) + int(indexed):
        raise ModelingError(f"sharedkv_input_contract_mismatch:{node.op_id}:{sources}")
    query, original, *extra = sources
    q_shape = (batch, SHAREDKV_HEADS, SHAREDKV_WIDTH)
    ori, ori_table = _bank(views, 1, original)
    inputs: tuple[TensorGeometry, ...] = (_tensor("q", DTypeCode.BF16, q_shape, query), ori)
    tables: tuple[TensorGeometry, ...] = (ori_table,)
    if ratio > 1:
        cmp, cmp_table = _bank(views, ratio, extra[0])
        inputs += (cmp,)
        tables += (cmp_table,)
    if indexed:
        inputs += (_tensor("cmp_sparse_indices", DTypeCode.INT32, (batch, 1, SHAREDKV_TOPK), extra[-1], "indices"),)
    inputs += (*tables, *_lengths(batch), _tensor("sinks", DTypeCode.FP32, (SHAREDKV_HEADS,)),
               _tensor("metadata", DTypeCode.INT32, (SHAREDKV_METADATA_WORDS,), key, "metadata"))
    outputs = (_tensor("out", DTypeCode.BF16, q_shape), _tensor("softmax_lse", DTypeCode.FP32, (0,)))
    longest = max(v.kv_len for v in views)
    call = NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.SparseAttnSharedkv), implementation=Slot.of(SCFA_IMPLEMENTATION),
        source=Slot.of(_ATTENTION_SOURCE), batch=Slot.of(batch), query_rows=Slot.of(batch),
        kv_rows=Slot.of(longest), block_size=Slot.of(SHAREDKV_PAGE_ROWS), inputs=inputs, outputs=outputs,
    )
    spec = AttentionKernelSpec(
        variant="sharedkv", phase="decode", batch_size=batch, query_tokens=batch,
        num_q_heads=SHAREDKV_HEADS, num_kv_heads=1, head_dim=SHAREDKV_WIDTH, v_head_dim=SHAREDKV_WIDTH,
        sequences=tuple((v.q_len, v.kv_len) for v in views), window_size=SHAREDKV_WINDOW, kv_layout="ND",
        sharedkv=Slot.of(SharedKvParams(
            prefix_tokens=SHAREDKV_WINDOW, suffix_tokens=SHAREDKV_TOPK if indexed else longest // ratio if ratio > 1 else 0,
            shared_batch_size=batch, prefix_reuse_applied=False, scratch_policy="resident", cmp_ratio=ratio,
        )),
    )
    symbol = SymbolName(cann_symbols.SparseAttnSharedkv)
    execution = node.execution
    return replace(
        node, source_boundary="kernel",
        ports=replace(node.ports, tensor_inputs=inputs, tensor_outputs=outputs, primary_output=Slot.of(PortName("out"))),
        logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(symbol)),
        execution=replace(
            execution, attention=replace(
                execution.attention, attention_contract=Slot.of(NativeAttentionContract(symbol, spec)),
                heads=Slot.of(SHAREDKV_HEADS), head_dim=Slot.of(SHAREDKV_WIDTH), query_rows=Slot.of(batch),
                kv_layout=Slot.of("PA_ND"), kv_block_size=Slot.of(SHAREDKV_PAGE_ROWS), compress_ratio=Slot.of(ratio),
                sel_topk=Slot.of(SHAREDKV_TOPK) if indexed else EMPTY_SLOT,
            ),
            lowering=replace(execution.lowering, native_kind=Slot.of(symbol), native_implementation=Slot.of(call),
                             implementation=call.implementation, native_source=call.source),
        ),
    )
