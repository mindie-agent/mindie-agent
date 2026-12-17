# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Ownership-separated L5 step-boundary builders (RFC v2.1 §4.2-4.3 & Astra §3.4).

[Role] Partition every step-boundary operation strictly by true semantic ownership:
  1. Real Data Producers (Embedding, RoPE positions/cos/sin index preparation,
     Engram lookback history reads, LM Head / Logits / Sampling index): grounded
     in ``contracts/abi_registry/triton_kv_mtp.py`` with true SSA data edges.
  2. State-Effect Operations (explicit ``Fill`` buffer init, paged KV
     ``slot_mapping`` prep, KV/SSM boundary state ``begin``/``commit``/``rollback``):
     explicit state transitions; NEVER self-certifies ``source_bindings``.
  3. Pure Synchronization / Cross-Stream Waits: zero-tensor control edges and
     paired ``CrossStreamEventSpec`` (``record_event`` / ``wait_event``).
[Invariants] Strictly L5; zero model-name branching (AG014); NEVER duplicates
  backend ABI companion expansions (e.g. A3 ``ConstantPadNd -> MemSet + PadV3``
  stays strictly in ``hub/lowering/``); never mutates ``LogicalOpNode.provenance``.
[Timeouts & Locks] Pure in-memory SSA construction; no I/O or locks.
[Side-Effect Policy] Appends detached causality records to ``ExplainAccumulator``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Final, Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_registry.triton_kv_mtp import (
    TEMPLATES as TRITON_KV_MTP_TEMPLATES,
)
from mindie_agent.contracts.abi_signatures import AbiSignatureTemplate
from mindie_agent.sim.catalog.weight_terms import vocab_parallel_rows
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import BufferName, DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId, SymbolName
from mindie_agent.sim.ir.logical_graph import (
    EventId,
    ExplicitPaddingPlan,
    LogicalOpNode,
    StateAliasKind,
    StateAliasSpec,
    StateHandleId,
    StateObligationPlane,
    StateTransactionAction,
    StateVersionRef,
    StreamId,
    TensorSpec,
    TransactionId,
)
from mindie_agent.sim.ir.op_contracts import (
    ControlEdgeRecord,
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
    PhysicalCaptureDeclaration,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    LogicalOpAttributes,
    NativeCallDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_enums import BarrierRole
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpPointwiseContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.op_extended_contracts import LogicalAbiDeclaration
from mindie_agent.sim.ir.op_semantics import SpeculationSamplingSemantics, VectorTermBinding
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.sharding.local_tp import resolve_vocab_parallel_plan
from mindie_agent.sim.prediction.ssa.infer import build_affine_realization
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder, SsaNodeContractSpec
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.runtime_contracts import Software
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue

from .common import (
    ExplainAccumulator,
    LayerBuildContext,
    ReplicaBuildContext,
    make_op_family,
    tensor_bytes,
)
from .modes import BarrierKind, BoundaryMode, CollapseMode, CommKind, OpKind, TransactionAction
from .norm_residual import emit_mhc_head, emit_scalar_norm, emit_tgr_head, make_norm_context

StepBoundaryOwnership = Literal["data_producer", "state_effect", "sync_control"]

TRITON_BOUNDARY_TEMPLATES: Final[Mapping[str, AbiSignatureTemplate]] = MappingProxyType({
    template.abi_id: template for template in TRITON_KV_MTP_TEMPLATES
})

# ABI companion expansions (e.g. A3 ConstantPadNd -> MemSet + PadV3) stay strictly in hub/lowering/.
FORBIDDEN_ABI_COMPANION_SYMBOLS: Final[frozenset[str]] = frozenset({"MemSet", "PadV3", "ConstantPadNd", "aclnnConstantPadNd"})

_DEFAULT_ENGRAM_LOOKBACK_DEPTH: Final[int] = 8
_CATEGORICAL_COARSE_BLOCK_SIZE: Final[int] = 8192
_CATEGORICAL_NUM_FINE_BLOCKS: Final[int] = 8
_SCOPED_EMBED_TP_KEYS: Final[frozenset[str]] = frozenset({
    "embedding", "embedding_tp", "embed_tp", "embed_tp_size",
    "embedding_tp_size", "embed_tensor_parallel_size", "embedding_tensor_parallel_size",
})
_SCOPED_LMHEAD_TP_KEYS: Final[frozenset[str]] = frozenset({
    "lmhead", "lm_head", "lmhead_tp", "lmhead_tp_size",
    "lm_head_tp_size", "lmhead_tensor_parallel_size", "lm_head_tensor_parallel_size",
})
_VOCAB_SOURCE: Final[SourceRef] = SourceRef(
    repository="vllm-project/vllm-ascend", revision="f76408ca5744871adfe43a15a31a458d973b45fd",
    relative_path="vllm_ascend/ops/vocab_parallel_embedding.py",
    source_sha256="b265351f5c8ddaaf6c036565f61bb6b8d2f66d3c91926ea19e68f9eccf1979d6",
)


@dataclass(frozen=True, slots=True)
class RopeBoundaryOutputs:
    """Real SSA data outputs produced by step-entry RoPE position/table preparation."""

    nodes: tuple[LogicalOpNode, ...]
    positions: TensorValue
    seq_lens: Slot[TensorValue] = EMPTY_SLOT
    cos: Slot[TensorValue] = EMPTY_SLOT
    sin: Slot[TensorValue] = EMPTY_SLOT
    abi_id: str = ""


@dataclass(frozen=True, slots=True)
class EngramLookbackOutputs:
    """Real SSA data outputs produced by Engram lookback history boundary preparation."""

    nodes: tuple[LogicalOpNode, ...]
    lookback: TensorValue
    req_ids: TensorValue
    depth: int
    abi_id: str


@dataclass(frozen=True, slots=True)
class LogitsBoundaryOutputs:
    """Step-exit ``final_norm`` -> ``lm_head`` -> optional sampling index SSA outputs."""

    nodes: tuple[LogicalOpNode, ...]
    logits: TensorValue
    sampled_tokens: Slot[TensorValue] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class BoundaryStateHandle:
    """Tracked step-boundary state handle and optional open transaction scope."""

    state_id: StateHandleId
    plane: StateObligationPlane
    initial_version: StateVersionRef
    transaction_id: Slot[TransactionId] = EMPTY_SLOT
    begin_node: Slot[LogicalOpNode] = EMPTY_SLOT
    begin_node_id: Slot[NodeId] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class CrossStreamHandoffNodes:
    """Paired zero-tensor cross-stream ``record_event`` / ``wait_event`` boundary nodes."""

    event_id: EventId
    record_node: LogicalOpNode
    wait_node: LogicalOpNode
    record_node_id: NodeId
    wait_node_id: NodeId


def lookup_triton_boundary_template(abi_id: str) -> AbiSignatureTemplate:
    """Return the canonical ``triton_kv_mtp.py`` ABI template or fail loudly."""
    if abi_id not in TRITON_BOUNDARY_TEMPLATES:
        raise ModelingError(f"step_boundary_unknown_triton_abi:{abi_id}")
    return TRITON_BOUNDARY_TEMPLATES[abi_id]


def _new_boundary_builder(ctx: ReplicaBuildContext, *, prefix: str = "") -> LogicalGraphBuilder:
    return LogicalGraphBuilder(
        prefix=prefix, layer_idx=-1, role=ctx.role, stage=ctx.stage,
        requests=ctx.request_ids, replica=ctx.replica, capture_intent=Slot.of(ctx.capture_intent),
    )


def _tensor_geom(port_name: str, shape: tuple[int, ...], dtype: DTypeCode) -> TensorGeometry:
    return TensorGeometry(port=PortName(port_name), dtype=Slot.of(dtype), shape=Slot.of(shape))


def _with_capture_abi(attrs: LogicalOpAttributes, capture: Slot[PhysicalCaptureDeclaration]) -> LogicalOpAttributes:
    if not capture.present:
        return attrs
    cap, base = capture.value, attrs.abi.value_or(LogicalAbiDeclaration())
    return replace(attrs, abi=Slot.of(replace(
        base,
        graph_captured=cap.graph_captured if cap.graph_captured.present else base.graph_captured,
        graph_active_query_rows=cap.graph_active_query_rows if cap.graph_active_query_rows.present else base.graph_active_query_rows,
        graph_physical_query_rows=cap.graph_physical_query_rows if cap.graph_physical_query_rows.present else base.graph_physical_query_rows,
    )))


def _resolve_model_rope_dim(ctx: ReplicaBuildContext, rope_dim: int) -> int:
    if rope_dim > 0:
        return rope_dim
    for plan in ctx.model.layer_plans:
        if plan.qk_rope_head_dim > 0:
            return plan.qk_rope_head_dim
    return ctx.model.head_dim


# ---------------------------------------------------------------------------
# 1. Real Data Producers (SSA data edges grounded in triton_kv_mtp.py)
# ---------------------------------------------------------------------------


def _vocab_token_work(vocab_size: int, shard_world_size: int) -> OpTokenWorkContract:
    if vocab_size <= 0:
        return OpTokenWorkContract(embedding_role=Slot.of("vocab"))
    world = max(1, shard_world_size)
    shard_rows = vocab_parallel_rows(vocab_size, world)
    return OpTokenWorkContract(
        embedding_role=Slot.of("vocab"), vocab_size=Slot.of(vocab_size),
        vocab_padded_size=Slot.of(world * shard_rows), vocab_cols_per_rank=Slot.of(shard_rows),
    )


def _emit_vocab_mask_node(ctx: ReplicaBuildContext, embedding: LogicalOpNode) -> LogicalOpNode:
    shape = embedding.logical_outputs[0].shape
    dtype = embedding.logical_outputs[0].dtype
    b = _new_boundary_builder(ctx)
    src = b.input("self", shape, dtype, producer=NodeId(embedding.op_id))
    mask = b.input("input_mask", (*shape[:-1], 1), DTypeCode.BOOL)
    caller = "AscendVocabParallelEmbedding." + (
        "_forward_with_token_exchange" if embedding.sharding.local_tp_width.present else "_forward_standard"
    )
    masked = b.vector_ssa(
        (
            VectorTermBinding("predicate", "broadcast", "expand", ("mask",), shape, DTypeCode.BOOL),
            VectorTermBinding("result", "select", "where", ("predicate", 0, "self"), shape, dtype),
        ),
        ((PortName("self"), src), (PortName("mask"), mask)),
        native_call=Slot.of(NativeCallDeclaration(
            abi_id=Slot.of(cann_symbols.InplaceMaskedFillScalar), caller=Slot.of(caller),
            source=Slot.of(_VOCAB_SOURCE.to_declaration(caller)), native_kinds=("MaskedFill",),
            inputs=(
                TensorGeometry(PortName("self"), Slot.of(dtype), Slot.of(shape), producer=Slot.of(NodeId(src.producer))),
                TensorGeometry(PortName("mask"), Slot.of(DTypeCode.BOOL), Slot.of((*shape[:-1], 1))),
            ),
            outputs=(TensorGeometry(PortName("output"), Slot.of(dtype), Slot.of(shape)),),
        )),
        name=f"{embedding.op_id}.mask",
    )
    fmt = Slot.of(op_enums.parse_numeric_format(dtype.value))
    b.configure_node(
        masked,
        SsaNodeContractSpec(
            quant_override=Slot.of(OpQuantContract(input_format=fmt, output_format=fmt)),
            capture=ctx.capture_decl,
            pointwise_override=Slot.of(OpPointwiseContract(vocab_mask=Slot.of(True))),
        ),
    )
    return b.emit_logical_nodes(stage=ctx.stage, requests=ctx.request_ids, layer_idx=-1)[0]


def _emit_vocab_tp_allreduce(ctx: ReplicaBuildContext, src_node: LogicalOpNode, *, tp: int, op_id: str) -> LogicalOpNode:
    shape, dtype = src_node.logical_outputs[0].shape, src_node.logical_outputs[0].dtype
    b = _new_boundary_builder(ctx)
    src = b.input("x", shape, dtype, producer=NodeId(src_node.op_id))
    coll = b.collective(src, kind="allreduce", axis="tp", group_size=tp, name=op_id, capture=ctx.capture_decl)
    steps = 2 * (tp - 1)
    b.configure_node(
        coll,
        SsaNodeContractSpec(
            sharding=Slot.of(OpShardingContract(
                group_axis=Slot.of(AxisName("tp")),
                comm_axis=Slot.of(AxisName("tp")),
                collective=Slot.of("allreduce"),
                comm_group_size=Slot.of(tp),
                steps=Slot.of(steps),
                wire_bytes=Slot.of(steps / tp * src.layout.elements * dtype_bytes(dtype.value)),
            )),
        ),
    )
    return b.emit_logical_nodes(stage=ctx.stage, requests=ctx.request_ids, layer_idx=-1)[0]


def _emit_local_tp_collective(
    ctx: ReplicaBuildContext, *, op_id: str, dep: str, dtype: DTypeCode,
    ranks: int, rows: int, width: int, family: Literal["allgather", "reduce_scatter", "alltoall"], stride: int,
    extra_contract: SsaNodeContractSpec | None = None,
) -> LogicalOpNode:
    shard, full = (rows, width), (rows * ranks, width)
    shard_bytes = float(rows * width * dtype_bytes(dtype.value))
    sharding = OpShardingContract(
        group_axis=Slot.of(AxisName("local_tp")), comm_axis=Slot.of(AxisName("tp")),
        collective=Slot.of(family), comm_group_size=Slot.of(ranks), steps=Slot.of(ranks - 1),
        wire_bytes=Slot.of(float(ranks - 1) * shard_bytes), local_tp_width=Slot.of(ranks),
        local_tp_stride=Slot.of(stride), local_tp_applied=Slot.of(True) if family == CommKind.ALLTOALL.value else EMPTY_SLOT,
    )
    b = _new_boundary_builder(ctx)
    x = b.input("x", shard if family == CommKind.ALLGATHER.value else full, dtype, producer=NodeId(dep) if dep else None)
    if family == CommKind.ALLTOALL.value:
        coll = b.collective(x, kind="alltoall", axis="local_tp", group_size=ranks, dim=0, received_extent=Slot.of(rows), name=op_id)
        out_shape = (rows, width * ranks)
        out_layout = TensorLayoutDeclaration(shape=Slot.of(out_shape), storage_shape=Slot.of(out_shape))
        out_geom = TensorGeometry(port=PortName("output"), dtype=Slot.of(dtype), shape=Slot.of(out_shape), layout=Slot.of(out_layout))
        ports = OpPortContract(
            output_layout=Slot.of(out_layout),
            tensor_inputs=(_tensor_geom("x", full, dtype),),
            tensor_outputs=(out_geom,),
        )
        b.configure_node(
            coll,
            SsaNodeContractSpec(
                data_deps_override=Slot.of((dep,) if dep else ()),
                outputs_override=(TensorSpec("output", out_shape, dtype, tensor_bytes(out_shape, dtype)),),
                sharding_override=Slot.of(sharding),
                ports_override=Slot.of(ports),
            ),
        )
    else:
        coll = b.collective(x, kind=family, axis="local_tp", group_size=ranks, dim=0, name=op_id)
        out_shape = full if family == CommKind.ALLGATHER.value else shard
        out_layout = TensorLayoutDeclaration(shape=Slot.of(out_shape), storage_shape=Slot.of(out_shape))
        out_geom = TensorGeometry(port=PortName("output"), dtype=Slot.of(dtype), shape=Slot.of(out_shape), layout=Slot.of(out_layout))
        b.configure_node(
            coll,
            SsaNodeContractSpec(
                data_deps_override=Slot.of((dep,) if dep else ()),
                sharding_override=Slot.of(sharding),
                clear_input_bindings=True,
                ports=Slot.of(OpPortContract(output_layout=Slot.of(out_layout), tensor_outputs=(out_geom,))),
            ),
        )
    if extra_contract is not None:
        b.configure_node(coll, extra_contract)
    return b.emit_logical_nodes(stage=ctx.stage, requests=ctx.request_ids, layer_idx=-1)[0]


def _runtime_with_scoped_vocab_tp(ctx: ReplicaBuildContext) -> Software:
    """Project canonical ``scoped_tp`` embedding/lmhead widths onto ``RuntimeShardingOverrides``."""
    rt = ctx.runtime
    scoped_pairs = ctx.step.scenario.parallel.scoped_tp
    if not scoped_pairs:
        return rt
    sh = rt.sharding_overrides
    embed_tp, lmhead_tp = sh.embed_tp_size, sh.lmhead_tp_size
    for raw_key, width in scoped_pairs:
        key = raw_key.strip().lower()
        if not embed_tp and key in _SCOPED_EMBED_TP_KEYS and width > 1:
            embed_tp = width
        elif not lmhead_tp and key in _SCOPED_LMHEAD_TP_KEYS and width > 1:
            lmhead_tp = width
    if embed_tp == sh.embed_tp_size and lmhead_tp == sh.lmhead_tp_size:
        return rt
    return replace(rt, sharding_overrides=replace(sh, embed_tp_size=embed_tp, lmhead_tp_size=lmhead_tp))


def emit_vocab_embedding(
    ctx: ReplicaBuildContext,
    explain: ExplainAccumulator,
    *,
    control_deps: Sequence[NodeId] = (),
    prefix: str = "",
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit vocabulary-parallel embedding lookup, row masking, and TP/local-TP reduction."""
    predecessors = tuple(dict.fromkeys((dep for dep in control_deps if dep.value), True))
    edges = Slot.of(tuple(ControlEdgeRecord(dep) for dep in predecessors)) if predecessors else EMPTY_SLOT
    hidden, vocab = ctx.model.hidden_size, ctx.model.vocab_size
    pfx = f"{prefix}." if prefix else ""
    rt = _runtime_with_scoped_vocab_tp(ctx)
    emb_plan = resolve_vocab_parallel_plan(
        rt, scope="embedding", module_prefix="model.embed_tokens", model=ctx.model, machine=ctx.machine,
    )
    is_full_cap = ctx.capture_decl.present and ctx.capture_decl.value.graph_captured.value_or(False)
    rows = ctx.padded_tokens if (is_full_cap and emb_plan.mode != BoundaryMode.FINE_GRAINED.value and ctx.padded_tokens > ctx.active_tokens) else ctx.active_tokens
    fmt = Slot.of(op_enums.parse_numeric_format(ctx.act_dtype.value))
    nodes: list[LogicalOpNode] = []

    if emb_plan.mode == BoundaryMode.FINE_GRAINED.value:
        fg, stride = emb_plan.fg_factor, emb_plan.stride
        padded_rows = max(rows, int(rt.max_num_batched_tokens or 0), 1)
        pad_in, pad_out = (rows, 1), (padded_rows, 1)
        pad_nf = Slot.of(op_enums.parse_numeric_format("int32"))
        pad_plan = (
            Slot.of(ExplicitPaddingPlan(
                axis=0, valid_extent=rows, padded_extent=padded_rows,
                pad_after=padded_rows - rows, alignment=padded_rows,
            ))
            if padded_rows > rows else EMPTY_SLOT
        )
        pad = LogicalOpNode(
            f"{pfx}embedding_pad", "tensor_materialization", -1, ctx.role,
            (TensorSpec("output", pad_in, DTypeCode.INT32, tensor_bytes(pad_in, DTypeCode.INT32)),),
            (TensorSpec("output", pad_out, DTypeCode.INT32, tensor_bytes(pad_out, DTypeCode.INT32)),),
            (), tuple(dep.value for dep in predecessors), "tensor_materialization",
            logical_attrs=LogicalOpAttributes(elements=Slot.of(padded_rows)),
            ports=OpPortContract(
                control_edges=edges,
                source_layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of(pad_in), storage_shape=Slot.of(pad_in))),
                output_layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of(pad_out), storage_shape=Slot.of(pad_out))),
                tensor_inputs=(_tensor_geom("output", pad_in, DTypeCode.INT32),),
                tensor_outputs=(_tensor_geom("output", pad_out, DTypeCode.INT32),),
            ),
            quant=OpQuantContract(input_format=pad_nf, output_format=pad_nf),
            execution=OpExecutionContract(lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("tensor_materialization")))),
            stage=ctx.stage, requests=ctx.request_ids, padding_plan=pad_plan, capture_intent=Slot.of(ctx.capture_intent),
        )
        gathered = _emit_local_tp_collective(
            ctx, op_id=f"{pfx}embedding_vocab_gather", dep=pad.op_id, dtype=DTypeCode.INT32,
            ranks=fg, rows=padded_rows, width=1, family="allgather", stride=stride,
        )
        lookup_rows = gathered.logical_outputs[0].shape[0]
        b = _new_boundary_builder(ctx, prefix=prefix)
        idx_val = b.input("indices", gathered.logical_outputs[0].shape, DTypeCode.INT32, producer=NodeId(gathered.op_id))
        ids = b.reshape(idx_val, (lookup_rows,))
        index_port = build_affine_realization(ids, PortName("indices"), required_dtype=Slot.of(DTypeCode.INT64))
        emb_val = b.native_vector(
            ((PortName("indices"), idx_val),), family=OpFamilyId("embedding"), output_dtype=Slot.of(ctx.act_dtype),
            native_call=Slot.of(NativeCallDeclaration(outputs=(_tensor_geom("output", (lookup_rows, hidden), ctx.act_dtype),))),
            name="embedding",
        )[0]
        b.configure_node(
            emb_val,
            SsaNodeContractSpec(
                clear_native_implementation=True,
                ports=Slot.of(OpPortContract(affine_realizations=(index_port,))),
                sharding_override=Slot.of(OpShardingContract(local_tp_width=Slot.of(fg), local_tp_stride=Slot.of(stride))),
                quant_override=Slot.of(OpQuantContract(input_format=fmt, output_format=fmt)),
                capture=ctx.capture_decl,
                logical_attrs=Slot.of(_with_capture_abi(LogicalOpAttributes(
                    linear_role=Slot.of(OpFamilyId("embedding")), vocab_size=Slot.of(vocab),
                    hidden_size=Slot.of(hidden), num_tokens=Slot.of(lookup_rows),
                ), ctx.capture_decl)),
                lowering=Slot.of(OpLoweringContract(
                    native_kind=Slot.of(SymbolName("GatherV2")),
                    semantic_family=Slot.of(OpFamilyId("embedding")),
                )),
                token_work=Slot.of(_vocab_token_work(vocab, fg * stride)),
            ),
        )
        (lookup,) = b.emit_logical_nodes(stage=ctx.stage, requests=ctx.request_ids, layer_idx=-1)
        masked = _emit_vocab_mask_node(ctx, lookup)
        scatter = _emit_local_tp_collective(
            ctx, op_id=f"{pfx}embedding_vocab_scatter", dep=masked.op_id, dtype=ctx.act_dtype,
            ranks=fg, rows=padded_rows, width=hidden, family="reduce_scatter", stride=stride,
        )
        lb = _new_boundary_builder(ctx, prefix=prefix)
        sv = lb.input("x", scatter.logical_outputs[0].shape, ctx.act_dtype, producer=NodeId(scatter.op_id))
        local_val = lb.materialize_view(lb.narrow(sv, axis=0, start=0, length=rows), name="embedding_local_rows")
        lb.configure_node(
            local_val,
            SsaNodeContractSpec(
                clear_materialized=True,
                clear_input_bindings=True,
                ports=Slot.of(OpPortContract(materialization=Slot.of("view"))),
            ),
        )
        (local,) = lb.emit_logical_nodes(stage=ctx.stage, requests=ctx.request_ids, layer_idx=-1)
        nodes.extend((pad, gathered, lookup, masked, scatter, local))
        if stride > 1 and rows > 0:
            nodes.append(_emit_vocab_tp_allreduce(ctx, local, tp=stride, op_id=f"{pfx}embedding_allreduce"))
    else:
        tp = emb_plan.tp_width
        b = _new_boundary_builder(ctx, prefix=prefix)
        indices = b.input("token_ids", (rows,), DTypeCode.INT64)
        emb_val = b.native_vector(
            ((PortName("indices"), indices),), family=OpFamilyId("embedding"), output_dtype=Slot.of(ctx.act_dtype),
            native_call=Slot.of(NativeCallDeclaration(outputs=(_tensor_geom("output", (rows, hidden), ctx.act_dtype),))),
            name="embedding",
        )[0]
        for predecessor in predecessors:
            b.add_control_dep(emb_val, predecessor)
        b.configure_node(
            emb_val,
            SsaNodeContractSpec(
                clear_native_implementation=True,
                ports=Slot.of(OpPortContract(control_edges=edges)),
                quant_override=Slot.of(OpQuantContract(input_format=fmt, output_format=fmt)),
                capture=ctx.capture_decl,
                logical_attrs=Slot.of(_with_capture_abi(LogicalOpAttributes(
                    linear_role=Slot.of(OpFamilyId("embedding")), vocab_size=Slot.of(vocab),
                    hidden_size=Slot.of(hidden), num_tokens=Slot.of(rows),
                ), ctx.capture_decl)),
                lowering=Slot.of(OpLoweringContract(semantic_family=Slot.of(OpFamilyId("embedding")))),
                token_work=Slot.of(_vocab_token_work(vocab, tp)),
            ),
        )
        (lookup,) = b.emit_logical_nodes(stage=ctx.stage, requests=ctx.request_ids, layer_idx=-1)
        nodes.append(lookup)
        if tp > 1 and rows > 0:
            masked = _emit_vocab_mask_node(ctx, lookup)
            nodes.extend((masked, _emit_vocab_tp_allreduce(ctx, masked, tp=tp, op_id=f"{pfx}embedding_allreduce")))

    last = nodes[-1]
    out_shape = (ctx.active_tokens, hidden) if last.logical_outputs[0].shape[0] != ctx.active_tokens and is_full_cap else last.logical_outputs[0].shape
    explain.add_node(f"op:{pfx}embedding", "logical_op", f"{pfx}embedding", (("ownership", "data_producer"), ("tokens", str(rows)), ("hidden_size", str(hidden))))
    explain.link("policy:model_structure", f"op:{pfx}embedding", "emits_entry")
    return tuple(nodes), TensorValue(producer=last.op_id, dtype=ctx.act_dtype, layout=TensorLayout.contiguous(out_shape), output=last.logical_outputs[0].name, layout_kind="ND")


def emit_step_embedding(
    ctx: ReplicaBuildContext,
    explain: ExplainAccumulator,
    *,
    control_deps: Sequence[NodeId] = (),
) -> tuple[LogicalOpNode, TensorValue]:
    """Emit the global token embedding producer node (``layer_idx=-1``)."""
    hidden, tokens = ctx.model.hidden_size, ctx.active_tokens
    out_shape = (tokens, hidden)
    in_spec = TensorSpec("input_ids", (tokens,), DTypeCode.INT64, tensor_bytes((tokens,), DTypeCode.INT64))
    out_spec = TensorSpec("out", out_shape, ctx.act_dtype, tensor_bytes(out_shape, ctx.act_dtype))
    attrs = _with_capture_abi(LogicalOpAttributes(
        linear_role=Slot.of(OpFamilyId("embedding")), vocab_size=Slot.of(ctx.model.vocab_size),
        hidden_size=Slot.of(hidden), num_tokens=Slot.of(tokens),
    ), ctx.capture_decl)
    node = LogicalOpNode(
        op_id="embedding", semantic_kind="embedding", layer_idx=-1, role=ctx.role,
        logical_inputs=(in_spec,), logical_outputs=(out_spec,),
        data_deps=(), control_deps=tuple(dep.value for dep in control_deps if dep.value),
        quant_role="embedding", stage=ctx.stage, requests=ctx.request_ids,
        logical_attrs=attrs, capture=ctx.capture_decl, capture_intent=Slot.of(ctx.capture_intent),
    )
    explain.add_node("op:embedding", "logical_op", "embedding", (("ownership", "data_producer"), ("tokens", str(tokens)), ("hidden_size", str(hidden))))
    explain.link("policy:model_structure", "op:embedding", "emits_entry")
    return node, TensorValue(producer="embedding", dtype=ctx.act_dtype, layout=TensorLayout.contiguous(out_shape), output="out", layout_kind="ND")


def emit_rope_position_prepare(
    ctx: ReplicaBuildContext, explain: ExplainAccumulator, *, multimodal: bool = False,
    emit_sincos_table: bool = False, rope_dim: int = 0, control_deps: Sequence[NodeId] = (),
) -> RopeBoundaryOutputs:
    """Emit real SSA RoPE position/seq_lens (and optional 4D cos/sin) producers."""
    abi_id = "_prepare_rope_positions_kernel" if multimodal else "_prepare_pos_seq_lens_kernel"
    template = lookup_triton_boundary_template(abi_id)
    tokens, batch = ctx.active_tokens, max(1, len(ctx.views))
    builder = _new_boundary_builder(ctx)
    idx_mapping = builder.input("idx_mapping_ptr", (batch,), DTypeCode.INT32)
    query_start_loc = builder.input("query_start_loc_ptr", (batch + 1,), DTypeCode.INT32)
    named_inputs: list[tuple[PortName, TensorValue]] = [
        (PortName("idx_mapping_ptr"), idx_mapping), (PortName("query_start_loc_ptr"), query_start_loc),
    ]
    extra_outputs: tuple[TensorGeometry, ...]
    if multimodal:
        named_inputs = [
            (PortName("prefill_positions_ptr"), builder.input("prefill_positions_ptr", (tokens,), DTypeCode.INT64)),
            (PortName("prefill_delta_ptr"), builder.input("prefill_delta_ptr", (batch,), DTypeCode.INT64)),
            *named_inputs,
        ]
        pos_port, extra_outputs = PortName("positions_ptr"), ()
    else:
        named_inputs.append((PortName("num_computed_tokens_ptr"), builder.input("num_computed_tokens_ptr", (batch,), DTypeCode.INT32)))
        pos_port = PortName("pos_ptr")
        extra_outputs = (_tensor_geom("seq_lens_ptr", (batch,), DTypeCode.INT32),)
    in_geoms = tuple(_tensor_geom(p.value, val.layout.shape, val.dtype) for p, val in named_inputs)
    native_call = NativeCallDeclaration(
        abi_id=Slot.of(template.abi_id), inputs=in_geoms,
        outputs=(_tensor_geom(pos_port.value, (tokens,), DTypeCode.INT64), *extra_outputs), native_kinds=(template.abi_id,),
    )
    outputs = builder.native_vector(
        named_inputs, family=make_op_family("elementwise"), output_dtype=Slot.of(DTypeCode.INT64),
        output_layout=Slot.of(TensorLayout.contiguous((tokens,))), native_call=Slot.of(native_call),
        extra_deps=control_deps, name="prepare_rope_positions",
    )
    positions_val = outputs[0]
    seq_lens_slot: Slot[TensorValue] = Slot.of(outputs[1]) if len(outputs) > 1 else EMPTY_SLOT
    cos_slot: Slot[TensorValue] = EMPTY_SLOT
    sin_slot: Slot[TensorValue] = EMPTY_SLOT
    if emit_sincos_table:
        cos_val, sin_val = builder.rotary(
            positions_val, mode="sincos_table", rope_dim=_resolve_model_rope_dim(ctx, rope_dim),
            cos_dtype=Slot.of(ctx.act_dtype), sin_dtype=Slot.of(ctx.act_dtype), name="rope_sincos_prepare",
        )
        cos_slot, sin_slot = Slot.of(cos_val), Slot.of(sin_val)
    emitted = builder.emit_logical_nodes(stage=ctx.stage, requests=ctx.request_ids, layer_idx=-1)
    explain.add_node("op:prepare_rope_positions", "logical_op", f"RoPE position prepare ({template.abi_id})",
                     (("ownership", "data_producer"), ("abi_id", template.abi_id), ("tokens", str(tokens))))
    explain.link("policy:model_structure", "op:prepare_rope_positions", "prepares_rope_indices")
    if emit_sincos_table:
        explain.add_node("op:rope_sincos_prepare", "logical_op", "RoPE 4D cos/sin table prepare",
                         (("ownership", "data_producer"), ("tokens", str(tokens))))
        explain.link("policy:model_structure", "op:rope_sincos_prepare", "prepares_rope_sincos")
    return RopeBoundaryOutputs(emitted, positions_val, seq_lens_slot, cos_slot, sin_slot, template.abi_id)


def emit_engram_lookback_prepare(
    ctx: ReplicaBuildContext, explain: ExplainAccumulator, *, depth: int = 0, control_deps: Sequence[NodeId] = (),
) -> EngramLookbackOutputs:
    """Emit Engram lookback historical state read via ``_gather_lookback_kernel`` SSA edges."""
    if not ctx.model.engram.present:
        raise ModelingError("engram_lookback_requires_model_engram_spec")
    lookback_tpl = lookup_triton_boundary_template("_gather_lookback_kernel")
    req_idx_tpl = lookup_triton_boundary_template("_engram_req_index_kernel")
    eff_depth = depth if depth > 0 else max(ctx.model.engram.value.max_ngram, _DEFAULT_ENGRAM_LOOKBACK_DEPTH)
    tokens, batch, max_len = ctx.active_tokens, max(1, len(ctx.views)), max(1, ctx.scenario.capacity.max_model_len)
    builder = _new_boundary_builder(ctx)
    query_start_loc = builder.input("query_start_loc", (batch + 1,), DTypeCode.INT32)
    req_idx_call = NativeCallDeclaration(
        abi_id=Slot.of(req_idx_tpl.abi_id), inputs=(_tensor_geom("query_start_loc", (batch + 1,), DTypeCode.INT32),),
        outputs=(_tensor_geom("req_ids", (tokens,), DTypeCode.INT32),), native_kinds=(req_idx_tpl.abi_id,),
    )
    req_ids_val = builder.native_vector(
        ((PortName("query_start_loc"), query_start_loc),), family=make_op_family("engram_ids"),
        output_dtype=Slot.of(DTypeCode.INT32), output_layout=Slot.of(TensorLayout.contiguous((tokens,))),
        native_call=Slot.of(req_idx_call), extra_deps=control_deps, name="engram_req_index",
    )[0]
    idx_mapping = builder.input("idx_mapping_ptr", (batch,), DTypeCode.INT32)
    num_computed = builder.input("num_computed_tokens_ptr", (batch,), DTypeCode.INT32)
    all_token_ids = builder.input("all_token_ids_ptr", (batch, max_len), DTypeCode.INT64)
    lookback_shape = (batch, eff_depth)
    lookback_call = NativeCallDeclaration(
        abi_id=Slot.of(lookback_tpl.abi_id),
        inputs=(
            _tensor_geom("idx_mapping_ptr", (batch,), DTypeCode.INT32),
            _tensor_geom("num_computed_tokens_ptr", (batch,), DTypeCode.INT32),
            _tensor_geom("all_token_ids_ptr", (batch, max_len), DTypeCode.INT64),
            _tensor_geom("req_ids", (tokens,), DTypeCode.INT32),
        ),
        outputs=(_tensor_geom("lookback_ptr", lookback_shape, DTypeCode.INT64),), native_kinds=(lookback_tpl.abi_id,),
    )
    lookback_val = builder.native_vector(
        ((PortName("idx_mapping_ptr"), idx_mapping), (PortName("num_computed_tokens_ptr"), num_computed),
         (PortName("all_token_ids_ptr"), all_token_ids), (PortName("req_ids"), req_ids_val)),
        family=make_op_family("engram_ids"), output_dtype=Slot.of(DTypeCode.INT64),
        output_layout=Slot.of(TensorLayout.contiguous(lookback_shape)), native_call=Slot.of(lookback_call), name="engram_lookback",
    )[0]
    emitted = builder.emit_logical_nodes(stage=ctx.stage, requests=ctx.request_ids, layer_idx=-1)
    explain.add_node("op:engram_lookback", "logical_op", f"Engram lookback read ({lookback_tpl.abi_id})",
                     (("ownership", "data_producer"), ("abi_id", lookback_tpl.abi_id), ("depth", str(eff_depth))))
    explain.link("policy:model_structure", "op:engram_lookback", "reads_engram_history")
    return EngramLookbackOutputs(emitted, lookback_val, req_ids_val, eff_depth, lookback_tpl.abi_id)


def _emit_categorical_sampling_nodes(
    ctx: ReplicaBuildContext, logits_val: TensorValue, rows: int, vocab: int, explain: ExplainAccumulator,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    prep_tpl = lookup_triton_boundary_template("_categorical_prepare_mass_kernel")
    samp_tpl = lookup_triton_boundary_template("_categorical_sample_kernel")
    coarse = max(1, (vocab + _CATEGORICAL_COARSE_BLOCK_SIZE - 1) // _CATEGORICAL_COARSE_BLOCK_SIZE)
    fine = coarse * _CATEGORICAL_NUM_FINE_BLOCKS
    samp_sem = SpeculationSamplingSemantics("rejection_resample", consumes_rng=True, bonus_token_policy="none", num_speculative_tokens=0)
    builder = _new_boundary_builder(ctx)
    prep_geoms = (
        _tensor_geom("block_argmax_ptr", (rows, coarse), DTypeCode.INT64),
        _tensor_geom("block_max_ptr", (rows, coarse), DTypeCode.FP32),
        _tensor_geom("block_mass_ptr", (rows, coarse), DTypeCode.FP32),
        _tensor_geom("fine_mass_ptr", (rows, fine), DTypeCode.FP32),
    )
    prep_call = NativeCallDeclaration(abi_id=Slot.of(prep_tpl.abi_id), inputs=(_tensor_geom("logits_ptr", (rows, vocab), ctx.act_dtype),), outputs=prep_geoms, native_kinds=(prep_tpl.abi_id,))
    prep_outs = builder.native_vector(
        ((PortName("logits_ptr"), logits_val),), family=make_op_family("sampling"), output_dtype=Slot.of(DTypeCode.INT64),
        output_layout=Slot.of(TensorLayout.contiguous((rows, coarse))), native_call=Slot.of(prep_call), semantics=Slot.of(samp_sem), name="sample_prepare_mass",
    )
    samp_call = NativeCallDeclaration(abi_id=Slot.of(samp_tpl.abi_id), inputs=prep_geoms, outputs=(_tensor_geom("sampled_ptr", (rows,), DTypeCode.INT64),), native_kinds=(samp_tpl.abi_id,))
    sampled_val = builder.native_vector(
        tuple((g.port, o) for g, o in zip(prep_geoms, prep_outs, strict=True)), family=make_op_family("sampling"),
        output_dtype=Slot.of(DTypeCode.INT64), output_layout=Slot.of(TensorLayout.contiguous((rows,))),
        native_call=Slot.of(samp_call), semantics=Slot.of(samp_sem), name="sample_tokens",
    )[0]
    builder.mark_component_exit(sampled_val, published_port=PortName("sampled_tokens"))
    nodes = builder.emit_logical_nodes(stage=ctx.stage, requests=ctx.request_ids, layer_idx=-1)
    explain.add_node("op:sample_prepare_mass", "logical_op", f"Categorical sampling mass ({prep_tpl.abi_id})", (("ownership", "data_producer"), ("abi_id", prep_tpl.abi_id)))
    explain.add_node("op:sample_tokens", "logical_op", f"Categorical token sampling ({samp_tpl.abi_id})", (("ownership", "data_producer"), ("abi_id", samp_tpl.abi_id)))
    explain.link("policy:model_structure", "op:sample_prepare_mass", "emits_sampling_prepare")
    explain.link("policy:model_structure", "op:sample_tokens", "emits_sampling_exit")
    return nodes, sampled_val


def _exit_logits_contract(
    ctx: ReplicaBuildContext, *, rows: int, vocab: int, storage_vocab: int,
    token_work: OpTokenWorkContract, sharding_override: Slot[OpShardingContract] = EMPTY_SLOT,
    lowering: OpLoweringContract | None = None, attrs: LogicalOpAttributes | None = None,
    reset_ports: bool = False,
) -> SsaNodeContractSpec:
    shape, storage = (rows, vocab), (rows, storage_vocab)
    layout = TensorLayoutDeclaration(shape=Slot.of(shape), storage_shape=Slot.of(storage), strides=(storage_vocab, 1), offset=0)
    view = TensorGeometry(PortName("logits"), Slot.of(ctx.act_dtype), Slot.of(shape), Slot.of(layout))
    out_spec = TensorSpec("logits", shape, ctx.act_dtype, tensor_bytes(shape, ctx.act_dtype))
    base_low = OpLoweringContract(linear_role=Slot.of(OpFamilyId("logits")))
    eff_low = (
        replace(lowering, linear_role=Slot.of(OpFamilyId("logits")))
        if lowering is not None
        else base_low
    )
    eff_attrs = replace(attrs, projection_role=Slot.of(OpFamilyId("logits")), source_views=(*attrs.source_views, view)) if attrs is not None else LogicalOpAttributes(projection_role=Slot.of(OpFamilyId("logits")), source_views=(view,))
    exit_ports = OpPortContract(
        primary_output=Slot.of(PortName("logits")),
        component_exit=Slot.of(True),
        output_layout=Slot.of(layout),
        tensor_outputs=(view,),
        source_views=(view,),
    )
    eff_tw = replace(token_work, selected_token_rows=Slot.of(float(rows)), vocab_size=Slot.of(vocab), vocab_padded_size=Slot.of(storage_vocab))
    return SsaNodeContractSpec(
        outputs_override=(out_spec,),
        is_component_exit=Slot.of(True),
        lowering=Slot.of(eff_low),
        token_work=Slot.of(eff_tw),
        sharding_override=sharding_override,
        ports_override=Slot.of(exit_ports) if reset_ports else EMPTY_SLOT,
        ports=EMPTY_SLOT if reset_ports else Slot.of(exit_ports),
        logical_attrs=Slot.of(eff_attrs),
    )


def _emit_exit_norm(
    builder: LogicalGraphBuilder, ctx: ReplicaBuildContext, hidden_in: TensorValue,
    explain: ExplainAccumulator, control_deps: Sequence[NodeId],
) -> TensorValue:
    """Normalize the final residual after any TGR or hyper-connection reduction."""
    hc_plans = [p for p in ctx.model.layer_plans if p.hyper_connections and p.hc_mult > 1]
    tgr = next((p for p in hc_plans if p.hc_lowrank > 0), None)
    if tgr is not None:
        normed = emit_tgr_head(
            builder, ctx, hidden_in,
            hc_mult=max(p.hc_mult for p in hc_plans if p.hc_lowrank > 0), lowrank=tgr.hc_lowrank,
        )
    else:
        cur = hidden_in
        if hc_plans and all((p.hc_final_collapse or CollapseMode.LEARNED).strip().lower() == CollapseMode.LEARNED for p in hc_plans):
            cur = emit_mhc_head(builder, ctx, hidden_in, hc_mult=max(p.hc_mult for p in hc_plans))
        layer = LayerBuildContext(ctx, -1, ctx.model.layer_plans[-1], ctx.stage, "")
        normed = emit_scalar_norm(
            make_norm_context(builder, layer, explain), cur, stem="final_norm", prefix="", residual=None, role="final",
        )
    builder.configure_node(
        normed,
        SsaNodeContractSpec(
            capture=ctx.capture_decl if tgr is None else EMPTY_SLOT,
            logical_attrs=Slot.of(_with_capture_abi(LogicalOpAttributes(), ctx.capture_decl)),
        ),
    )
    for dep in control_deps:
        builder.add_control_dep(normed, dep)
    return normed


def emit_logits_and_sampling_exit(
    ctx: ReplicaBuildContext, hidden_in: TensorValue, explain: ExplainAccumulator,
    *, emit_sampling_index: bool = False, control_deps: Sequence[NodeId] = (),
) -> LogitsBoundaryOutputs:
    """Consume the final hidden state, including any completed AttnRes or SP handoff."""
    builder = _new_boundary_builder(ctx)
    normed = _emit_exit_norm(builder, ctx, hidden_in, explain, control_deps)
    rows, hidden, vocab = ctx.logit_rows, ctx.model.hidden_size, ctx.model.vocab_size
    lm_plan = resolve_vocab_parallel_plan(_runtime_with_scoped_vocab_tp(ctx), scope="lmhead", module_prefix="lm_head", model=ctx.model, machine=ctx.machine)
    fg, tp, head_tp = lm_plan.fg_factor, lm_plan.tp_width, lm_plan.shard_world_size
    if normed.layout.shape[0] == rows:
        logits_in = normed
    elif fg > 1:
        logits_in = builder.materialize_view(builder.narrow(normed, axis=0, start=0, length=rows), name="select_hidden")
    else:
        logits_in = builder.narrow(normed, axis=0, start=0, length=rows)
    cols_per_rank = vocab_parallel_rows(vocab, head_tp) if head_tp > 1 else vocab
    eff_vocab = head_tp * cols_per_rank if head_tp > 1 else vocab
    gather_tp = tp > 1 and (fg > 1 or not emit_sampling_index)
    logits_shape, storage_vocab = (rows, vocab), (eff_vocab if (gather_tp or fg > 1) else vocab)
    token_work = OpTokenWorkContract(vocab_size=Slot.of(vocab), vocab_padded_size=Slot.of(eff_vocab), vocab_cols_per_rank=Slot.of(cols_per_rank), selected_token_rows=Slot.of(float(rows)))
    lm_attrs = _with_capture_abi(LogicalOpAttributes(
        linear_role=Slot.of(OpFamilyId("lm_head")), projection_role=Slot.of(OpFamilyId("logits")),
        vocab_size=Slot.of(vocab), hidden_size=Slot.of(hidden), num_tokens=Slot.of(rows),
    ), ctx.capture_decl)
    if fg > 1:
        emitted = list(builder.emit_logical_nodes(stage=ctx.stage, requests=ctx.request_ids, layer_idx=-1))
        h_gather = _emit_local_tp_collective(ctx, op_id="logits_hidden_gather", dep=logits_in.producer, dtype=ctx.act_dtype, ranks=fg, rows=rows, width=hidden, family="allgather", stride=tp)
        hb = _new_boundary_builder(ctx)
        lm_out = hb.matmul(hb.input("x", (rows * fg, hidden), ctx.act_dtype, producer=NodeId(h_gather.op_id)), weight_shape=(cols_per_rank, hidden), transpose_b=True, name="lm_head", capture=ctx.capture_decl)
        hb.configure_node(
            lm_out,
            SsaNodeContractSpec(
                sharding=Slot.of(OpShardingContract(local_tp_applied=Slot.of(True), local_tp_width=Slot.of(fg), local_tp_stride=Slot.of(tp))),
                lowering=Slot.of(OpLoweringContract(semantic_family=Slot.of(OpFamilyId("logits")))),
                token_work=Slot.of(token_work),
                logical_attrs=Slot.of(lm_attrs),
            ),
        )
        (lm_node,) = hb.emit_logical_nodes(stage=ctx.stage, requests=ctx.request_ids, layer_idx=-1)
        v_exit = None if gather_tp else _exit_logits_contract(ctx, rows=rows, vocab=vocab, storage_vocab=storage_vocab, token_work=token_work)
        v_gather = _emit_local_tp_collective(ctx, op_id="logits_vocab_gather", dep=lm_node.op_id, dtype=ctx.act_dtype, ranks=fg, rows=rows, width=cols_per_rank, family="alltoall", stride=tp, extra_contract=v_exit)
        emitted.extend((h_gather, lm_node, v_gather))
        exit_op_id = v_gather.op_id
        if gather_tp:
            gb = _new_boundary_builder(ctx)
            g_val = gb.collective(gb.input("x", (rows, fg * cols_per_rank), ctx.act_dtype, producer=NodeId(v_gather.op_id)), kind="allgather", axis="tp", group_size=tp, dim=1, name="logits_gather")
            shard_cols = fg * cols_per_rank
            shard_bytes = float(tensor_bytes((rows, shard_cols), ctx.act_dtype))
            g_low = OpLoweringContract(
                native_implementation=Slot.of(NativeCallDeclaration(
                    abi_id=Slot.of("hcom_allGather"),
                    inputs=(_tensor_geom("x", (rows, shard_cols), ctx.act_dtype),),
                    outputs=(_tensor_geom("y", (rows, storage_vocab), ctx.act_dtype),),
                )),
            ) if storage_vocab > vocab else None
            gb.configure_node(
                g_val,
                _exit_logits_contract(
                    ctx, rows=rows, vocab=vocab, storage_vocab=storage_vocab, token_work=token_work,
                    sharding_override=Slot.of(OpShardingContract(
                        group_axis=Slot.of(AxisName("tp")), comm_axis=Slot.of(AxisName("tp")),
                        collective=Slot.of("allgather"), comm_group_size=Slot.of(tp),
                        steps=Slot.of(tp - 1), wire_bytes=Slot.of(float(tp - 1) * shard_bytes),
                    )),
                    lowering=g_low,
                    reset_ports=True,
                ),
            )
            emitted.extend(gb.emit_logical_nodes(stage=ctx.stage, requests=ctx.request_ids, layer_idx=-1))
            exit_op_id = g_val.producer
    else:
        lm_out = builder.matmul(logits_in, weight_shape=(cols_per_rank, hidden), transpose_b=True, name="lm_head", capture=ctx.capture_decl)
        lm_low = OpLoweringContract(semantic_family=Slot.of(OpFamilyId("logits")))
        if gather_tp:
            builder.configure_node(
                lm_out,
                SsaNodeContractSpec(
                    lowering=Slot.of(lm_low),
                    token_work=Slot.of(token_work),
                    logical_attrs=Slot.of(lm_attrs),
                ),
            )
            g_val = builder.collective(lm_out, kind="allgather", axis="tp", group_size=tp, dim=1, name="logits_gather")
            shard_cols = fg * cols_per_rank
            shard_bytes = float(tensor_bytes((rows, shard_cols), ctx.act_dtype))
            g_low = OpLoweringContract(
                native_implementation=Slot.of(NativeCallDeclaration(
                    abi_id=Slot.of("hcom_allGather"),
                    inputs=(_tensor_geom("x", (rows, shard_cols), ctx.act_dtype),),
                    outputs=(_tensor_geom("y", (rows, storage_vocab), ctx.act_dtype),),
                )),
            ) if storage_vocab > vocab else None
            builder.configure_node(
                g_val,
                _exit_logits_contract(
                    ctx, rows=rows, vocab=vocab, storage_vocab=storage_vocab, token_work=token_work,
                    sharding_override=Slot.of(OpShardingContract(
                        group_axis=Slot.of(AxisName("tp")), comm_axis=Slot.of(AxisName("tp")),
                        collective=Slot.of("allgather"), comm_group_size=Slot.of(tp),
                        steps=Slot.of(tp - 1), wire_bytes=Slot.of(float(tp - 1) * shard_bytes),
                    )),
                    lowering=g_low,
                    reset_ports=True,
                ),
            )
            exit_op_id = g_val.producer
        else:
            builder.configure_node(
                lm_out,
                _exit_logits_contract(
                    ctx, rows=rows, vocab=vocab, storage_vocab=storage_vocab, token_work=token_work,
                    lowering=lm_low, attrs=lm_attrs,
                ),
            )
            exit_op_id = lm_out.producer
        emitted = list(builder.emit_logical_nodes(stage=ctx.stage, requests=ctx.request_ids, layer_idx=-1))
    logits_val = TensorValue(producer=exit_op_id, dtype=ctx.act_dtype, layout=TensorLayout.contiguous(logits_shape), output="logits", layout_kind="ND")
    sampled_slot: Slot[TensorValue] = EMPTY_SLOT
    if emit_sampling_index:
        samp_nodes, sampled_val = _emit_categorical_sampling_nodes(ctx, logits_val, rows, vocab, explain)
        emitted.extend(samp_nodes)
        sampled_slot = Slot.of(sampled_val)
    explain.add_node(f"op:{normed.producer}", "logical_op", normed.producer, (("ownership", "data_producer"),))
    explain.add_node("op:lm_head", "logical_op", "lm_head", (("ownership", "data_producer"), ("logit_rows", str(rows)), ("vocab_size", str(vocab))))
    explain.link("policy:model_structure", f"op:{normed.producer}", "emits_exit")
    explain.link("policy:model_structure", "op:lm_head", "emits_exit")
    return LogitsBoundaryOutputs(nodes=tuple(emitted), logits=logits_val, sampled_tokens=sampled_slot)


# ---------------------------------------------------------------------------
# 2. State-Effect Operations (explicit transitions, ZERO self-certification)
# ---------------------------------------------------------------------------


def emit_explicit_buffer_fill(
    ctx: ReplicaBuildContext, *, name: str, target_shape: Sequence[int], dtype: DTypeCode,
    state_id: StateHandleId | None = None, plane: StateObligationPlane | None = None, initial_version: int = 0,
    alias_kind: StateAliasKind = "inplace_update", backing_pool_id: Slot[BufferName] = EMPTY_SLOT,
    transaction_id: Slot[TransactionId] = EMPTY_SLOT, control_deps: Sequence[NodeId] = (),
    stream: str = "", explain: ExplainAccumulator | None = None,
) -> tuple[LogicalOpNode, NodeId]:
    """Emit an explicit buffer-initialization ``Fill`` state-effect node (never MemSet/PadV3)."""
    if name in FORBIDDEN_ABI_COMPANION_SYMBOLS:
        raise ModelingError(f"forbidden_frontend_abi_companion:{name}")
    builder = _new_boundary_builder(ctx)
    fill_id = builder.inplace_fill(target_shape, dtype, control_deps=control_deps, name=name, stream=stream)
    if state_id is not None:
        if plane is None:
            raise ModelingError(f"explicit_fill_state_plane_required:{state_id.value}")
        ver = StateVersionRef(state_id, plane, initial_version, replica=ctx.replica)
        builder.configure_node(
            fill_id,
            SsaNodeContractSpec(state_aliases=(StateAliasSpec(
                input_state=ver, output_state=ver.next_version(), alias_kind=alias_kind,
                backing_pool_id=backing_pool_id, transaction_id=transaction_id,
            ),)),
        )
    node = builder.emit_logical_nodes(stage=ctx.stage, requests=ctx.request_ids, layer_idx=-1)[0]
    if explain is not None:
        explain.add_node(f"op:{node.op_id}", "logical_op", f"Explicit buffer fill {node.op_id}",
                         (("ownership", "state_effect"), ("shape", str(tuple(target_shape))), ("dtype", dtype.value)))
        explain.link("policy:block_geometry", f"op:{node.op_id}", "initializes_buffer_state")
    return node, fill_id


def emit_kv_slot_mapping_prepare(
    ctx: ReplicaBuildContext, positions: TensorValue, explain: ExplainAccumulator, *, control_deps: Sequence[NodeId] = (),
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit paged KV ``slot_mapping`` index preparation via ``_compute_slot_mapping_kernel``."""
    template = lookup_triton_boundary_template("_compute_slot_mapping_kernel")
    tokens, batch = ctx.active_tokens, max(1, len(ctx.views))
    max_blocks = max(1, (ctx.scenario.capacity.max_model_len + ctx.block_size - 1) // ctx.block_size)
    builder = _new_boundary_builder(ctx)
    query_start_loc = builder.input("query_start_loc_ptr", (batch + 1,), DTypeCode.INT32)
    block_table = builder.input("block_table_ptr", (batch, max_blocks), DTypeCode.INT32)
    slot_call = NativeCallDeclaration(
        abi_id=Slot.of(template.abi_id),
        inputs=(_tensor_geom("query_start_loc_ptr", (batch + 1,), DTypeCode.INT32),
                _tensor_geom("positions_ptr", positions.layout.shape, positions.dtype),
                _tensor_geom("block_table_ptr", (batch, max_blocks), DTypeCode.INT32)),
        outputs=(_tensor_geom("slot_mapping_ptr", (tokens,), DTypeCode.INT64),), native_kinds=(template.abi_id,),
    )
    slot_val = builder.native_vector(
        ((PortName("query_start_loc_ptr"), query_start_loc), (PortName("positions_ptr"), positions), (PortName("block_table_ptr"), block_table)),
        family=make_op_family("elementwise"), output_dtype=Slot.of(DTypeCode.INT64),
        output_layout=Slot.of(TensorLayout.contiguous((tokens,))), native_call=Slot.of(slot_call),
        extra_deps=control_deps, name="compute_slot_mapping",
    )[0]
    emitted = builder.emit_logical_nodes(stage=ctx.stage, requests=ctx.request_ids, layer_idx=-1)
    explain.add_node("op:compute_slot_mapping", "logical_op", f"Paged KV slot_mapping ({template.abi_id})",
                     (("ownership", "data_producer"), ("abi_id", template.abi_id), ("tokens", str(tokens))))
    explain.link("policy:block_geometry", "op:compute_slot_mapping", "prepares_kv_slots")
    return emitted, slot_val


def emit_boundary_state_prepare(
    ctx: ReplicaBuildContext, *, state_id: StateHandleId, plane: StateObligationPlane,
    transaction_id: TransactionId | None = None, initial_version: int = 0, native_layer_id: Slot[int] = EMPTY_SLOT,
    control_deps: Sequence[NodeId] = (), stream: str = "", name: str = "", explain: ExplainAccumulator | None = None,
) -> BoundaryStateHandle:
    """Declare step-boundary KV/SSM state handle and optional transaction begin (zero self-cert)."""
    builder = _new_boundary_builder(ctx)
    ver_ref = builder.declare_state(state_id, plane, initial_version=initial_version, native_layer_id=native_layer_id)
    if transaction_id is None:
        return BoundaryStateHandle(state_id=state_id, plane=plane, initial_version=ver_ref)
    node_id = builder.begin_state_transaction(transaction_id, state_id, control_deps=control_deps, name=name or f"{state_id.value}.tx_begin", stream=stream)
    begin_node = builder.emit_logical_nodes(stage=ctx.stage, requests=ctx.request_ids, layer_idx=-1)[0]
    if explain is not None:
        explain.add_node(f"op:{begin_node.op_id}", "logical_op", f"State boundary begin ({plane})",
                         (("ownership", "state_effect"), ("state_id", state_id.value), ("transaction_id", transaction_id.value)))
        explain.link("policy:block_geometry", f"op:{begin_node.op_id}", "begins_state_boundary")
    return BoundaryStateHandle(state_id, plane, ver_ref, Slot.of(transaction_id), Slot.of(begin_node), Slot.of(node_id))


def emit_boundary_state_commit(
    ctx: ReplicaBuildContext, handle: BoundaryStateHandle, *, action: Literal["commit", "rollback"] = "commit",
    active_version: int | None = None, accepted_tokens: Slot[int] = EMPTY_SLOT,
    control_deps: Sequence[NodeId] = (), stream: str = "", name: str = "", explain: ExplainAccumulator | None = None,
) -> tuple[LogicalOpNode, NodeId]:
    """Close a step-boundary KV/SSM state transaction via explicit ``commit`` or ``rollback``."""
    if not handle.transaction_id.present:
        raise ModelingError(f"boundary_state_commit_requires_transaction:{handle.state_id.value}")
    tx_id, ckpt_ver = handle.transaction_id.value, handle.initial_version.version
    cur_ver = ckpt_ver if active_version is None else active_version
    if cur_ver < ckpt_ver:
        raise ModelingError(f"boundary_state_active_version_below_checkpoint:{cur_ver}<{ckpt_ver}")
    builder = _new_boundary_builder(ctx)
    builder.declare_state(handle.state_id, handle.plane, initial_version=ckpt_ver, native_layer_id=handle.initial_version.native_layer_id)
    builder.begin_state_transaction(tx_id, handle.state_id, name=f"{handle.state_id.value}.tx_sync", stream=stream)
    for _ in range(cur_ver - ckpt_ver):
        builder.advance_state_alias(handle.state_id, alias_kind="inplace_update", transaction_id=Slot.of(tx_id))
    tx_action: StateTransactionAction = action
    if tx_action == TransactionAction.COMMIT.value:
        node_id = builder.commit_state_transaction(tx_id, handle.state_id, accepted_tokens=accepted_tokens, control_deps=control_deps, name=name or f"{handle.state_id.value}.tx_commit", stream=stream)
    else:
        node_id = builder.rollback_state_transaction(tx_id, handle.state_id, accepted_tokens=accepted_tokens, control_deps=control_deps, name=name or f"{handle.state_id.value}.tx_rollback", stream=stream)
    close_node = builder.emit_logical_nodes(stage=ctx.stage, requests=ctx.request_ids, layer_idx=-1)[-1]
    if explain is not None:
        explain.add_node(f"op:{close_node.op_id}", "logical_op", f"State boundary {tx_action} ({handle.plane})",
                         (("ownership", "state_effect"), ("state_id", handle.state_id.value), ("transaction_id", tx_id.value)))
        explain.link("policy:block_geometry", f"op:{close_node.op_id}", f"{tx_action}s_state_boundary")
    return close_node, node_id


def emit_step_sync_barrier(
    ctx: ReplicaBuildContext, *, barrier_role: BarrierRole = "input_ready",
    control_deps: Sequence[NodeId] = (), stream: str = "", name: str = "", explain: ExplainAccumulator | None = None,
) -> tuple[LogicalOpNode, NodeId]:
    """Emit a pure zero-tensor step-boundary synchronization barrier."""
    builder = _new_boundary_builder(ctx)
    bar_id = builder.sync_barrier(barrier_role=barrier_role, control_deps=control_deps, name=name or f"barrier_{barrier_role}", stream=stream)
    if barrier_role == BarrierKind.REPLICA_COMPLETE.value:
        builder.configure_node(bar_id, SsaNodeContractSpec(
            is_component_exit=Slot.of(True), lowering=Slot.of(OpLoweringContract(launch_count=Slot.of(0))),
        ))
    bar_node = builder.emit_logical_nodes(stage=ctx.stage, requests=ctx.request_ids, layer_idx=-1)[0]
    if explain is not None:
        explain.add_node(f"op:{bar_node.op_id}", "logical_op", f"Step sync barrier ({barrier_role})", (("ownership", "sync_control"), ("barrier_role", barrier_role)))
        explain.link("policy:parallel", f"op:{bar_node.op_id}", "synchronizes_step_boundary")
    return bar_node, bar_id


def emit_cross_stream_handoff(
    ctx: ReplicaBuildContext, *, event_id: EventId, src_stream: StreamId, dst_stream: StreamId,
    src_control_deps: Sequence[NodeId] = (), dst_control_deps: Sequence[NodeId] = (),
    name_prefix: str = "", explain: ExplainAccumulator | None = None,
) -> CrossStreamHandoffNodes:
    """Emit a paired zero-tensor ``CrossStreamEventSpec`` (``record_event`` -> ``wait_event``)."""
    if src_stream == dst_stream:
        raise ModelingError(f"step_boundary_handoff_requires_distinct_streams:{src_stream.value}")
    builder = _new_boundary_builder(ctx, prefix=name_prefix)
    rec_id = builder.record_event(event_id, stream_id=src_stream, peer_stream_id=Slot.of(dst_stream), control_deps=src_control_deps, name=f"record_{event_id.value}")
    wait_id = builder.wait_event(event_id, stream_id=dst_stream, peer_stream_id=Slot.of(src_stream), control_deps=(rec_id, *dst_control_deps), name=f"wait_{event_id.value}")
    nodes = builder.emit_logical_nodes(stage=ctx.stage, requests=ctx.request_ids, layer_idx=-1)
    rec_node, wait_node = nodes[0], nodes[1]
    if explain is not None:
        explain.add_node(f"op:{rec_node.op_id}", "logical_op", f"Record cross-stream event {event_id.value}",
                         (("ownership", "sync_control"), ("stream", src_stream.value), ("peer", dst_stream.value)))
        explain.add_node(f"op:{wait_node.op_id}", "logical_op", f"Wait cross-stream event {event_id.value}",
                         (("ownership", "sync_control"), ("stream", dst_stream.value), ("peer", src_stream.value)))
        explain.link("policy:parallel", f"op:{rec_node.op_id}", "emits_cross_stream_sync")
        explain.link("policy:parallel", f"op:{wait_node.op_id}", "emits_cross_stream_sync")
    return CrossStreamHandoffNodes(event_id, rec_node, wait_node, rec_id, wait_id)


def verify_step_boundary_ownership(nodes: Sequence[LogicalOpNode]) -> None:
    """Enforce RFC v2.1 §4.2-4.3 ownership separation and forbid ABI companion duplication."""
    for node in nodes:
        if node.source_bindings:
            raise ModelingError(f"step_boundary_self_certified_obligations:{node.op_id}")
        if node.semantic_kind in {OpKind.EVENT, OpKind.BARRIER} and (node.logical_inputs or node.logical_outputs):
            raise ModelingError(f"step_boundary_sync_disguised_as_tensor:{node.op_id}")
        low = node.execution.lowering
        candidates: list[str] = [node.op_id, node.semantic_kind]
        if low.native_kind.present:
            candidates.append(low.native_kind.value.value)
        if low.aclnn_symbol.present:
            candidates.append(low.aclnn_symbol.value.value)
        if low.native_implementation.present:
            nat = low.native_implementation.value
            if nat.abi_id.present:
                candidates.append(nat.abi_id.value)
            candidates.extend(nat.native_kinds)
        for token in candidates:
            if token in FORBIDDEN_ABI_COMPANION_SYMBOLS:
                raise ModelingError(f"step_boundary_duplicated_abi_companion:{node.op_id}:{token}")


def build_denoise_replica_graph(
    rctx: ReplicaBuildContext, explain: ExplainAccumulator,
) -> tuple[LogicalOpNode, ...]:
    """Independent DiT/denoise SSA graph (zero AR KV cache loops) when ``diffusion.py`` is absent."""
    tokens, hidden = rctx.active_tokens, rctx.model.hidden_size
    local_inter = max(1, (rctx.model.intermediate_size or (hidden * 4)) // rctx.scenario.parallel.tp)
    builder = LogicalGraphBuilder(
        prefix="dit", layer_idx=-1, role="denoise", stage=0, requests=rctx.request_ids,
        replica=rctx.replica, capture_intent=Slot.of(rctx.capture_intent),
    )
    latent_in = builder.input("latent_tokens", (tokens, hidden), rctx.act_dtype)
    cur = builder.matmul(latent_in, weight_shape=(hidden, hidden), transpose_b=True, name="patch_embed")
    for layer_idx in range(max(1, len(rctx.model.layer_plans))):
        normed = builder.norm(cur, kind="layernorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, name=f"l{layer_idx}.adaln").normed
        proj = builder.matmul(normed, weight_shape=(hidden, hidden), transpose_b=True, name=f"l{layer_idx}.attn_proj")
        up = builder.matmul(proj, weight_shape=(local_inter, hidden), transpose_b=True, name=f"l{layer_idx}.ffn_up")
        cur = builder.matmul(up, weight_shape=(hidden, local_inter), transpose_b=True, name=f"l{layer_idx}.ffn_down")
    out_val = builder.matmul(cur, weight_shape=(hidden, hidden), transpose_b=True, name="unpatchify")
    builder.mark_component_exit(out_val, published_port=PortName("denoised_latents"))
    emitted = builder.emit_logical_nodes(stage=0, requests=rctx.request_ids, phase="denoise_step")
    explain.add_node("op:dit.patch_embed", "logical_op", "DiT patch_embed")
    explain.add_node("op:dit.unpatchify", "logical_op", "DiT unpatchify exit")
    explain.link("policy:model_structure", "op:dit.patch_embed", "emits_denoise_entry")
    explain.link("policy:model_structure", "op:dit.unpatchify", "emits_denoise_exit")
    return emitted


__all__ = [
    "BoundaryStateHandle", "CrossStreamHandoffNodes", "EngramLookbackOutputs", "FORBIDDEN_ABI_COMPANION_SYMBOLS",
    "LogitsBoundaryOutputs", "RopeBoundaryOutputs", "StepBoundaryOwnership", "TRITON_BOUNDARY_TEMPLATES",
    "emit_boundary_state_commit", "emit_boundary_state_prepare", "emit_cross_stream_handoff",
    "emit_engram_lookback_prepare", "emit_explicit_buffer_fill", "emit_kv_slot_mapping_prepare",
    "emit_logits_and_sampling_exit", "emit_rope_position_prepare", "emit_step_embedding",
    "emit_step_sync_barrier", "emit_vocab_embedding", "lookup_triton_boundary_template",
    "verify_step_boundary_ownership",
]
