# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Clean-sheet L5 Context Parallel (PCP & DCP) planning and SSA emission helpers.

[Role] Derive deterministic Prefill Context Parallel (PCP) and Decode Context
  Parallel (DCP) communication plans and emit pure SSA ``LogicalOpNode``
  obligations covering PCP KV/hidden AllGather (with ``ExplicitPaddingPlan``),
  DualChunkSwap restore, overlapped ``pcp_o_proj_weight_sharding`` weight
  AllGather, DCP Q exchange (``dcp_q_replicate`` bypass vs ``allgather`` /
  ``alltoall``), ``sfa_dcp_sharded_indexer`` tiled candidate AllGather + sort,
  and DCP output exchange + ``dcp_lse_merge`` (``DcpLseMergeParams``).
[Invariants] Strictly L5; zero model-name branching (AG014); zero manual
  ``MemSet``/``PadV3`` padding expansion; never writes prose into
  ``LogicalOpNode.provenance``; never self-certifies source obligations.
[Timeouts & Locks] Pure in-memory SSA graph emission; no I/O or locks.
[Side-Effect Policy] Appends detached explain nodes only to caller-supplied
  ``ExplainAccumulator``.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

from mindie_agent.sim.catalog.cache_traits import declared_dcp_indexer_sharded
from mindie_agent.sim.catalog.context_parallel import (
    DEFAULT_CP_INTERLEAVE,
    pcp_rank_chunk_ranges,
)
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import (
    CommunicatorId,
    DTypeCode,
    NodeId,
    PortName,
    parse_dtype_code,
)
from mindie_agent.sim.ir.comm_group_algebra import RankLatticeSpec, dcp_axis_factors
from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_specs import DcpLseMergeParams, vector_cast
from mindie_agent.sim.ir.logical_graph import (
    CaptureIntentSpec,
    ExplicitPaddingPlan,
    LogicalOpNode,
    LogicalRole,
)
from mindie_agent.sim.ir.op_contracts import (
    OpQuantContract,
    OpShardingContract,
    PhysicalCaptureDeclaration,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    NativeCallDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    CollectiveExecutionDeclaration,
    KernelExecutionDeclarations,
    TransportExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import CollectiveSemantics
from mindie_agent.sim.ir.tensor_geometry import derive_divisible_padding
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.resolve.step import ResolvedStep
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.model_types import LayerPlan
from mindie_agent.sim.schema.tensors import TensorValue
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.spec.overrides import is_set
from mindie_agent.sim.spec.types import HcclExpansionMode

from .common import ExplainAccumulator, ReplicaBuildContext

CP_DECODE_COMM_STREAM = "cp_decode_comm_stream"
CP_WEIGHT_STREAM = "cp_weight_stream"
FAST_LSE_WIRE_BYTES = 4
GENERIC_LSE_WIRE_BYTES = 8
FP32_BYTES = 4
SHARDED_INDEXER_MIN_TILE_ROWS = 256
SHARDED_INDEXER_TILE_BUDGET_BYTES = 256 * 1024 * 1024
SHARDED_INDEXER_CANDIDATE_ENTRY_BYTES = 8
SHARDED_FUSED_SORT_TOPK = 2048
_MIN_SHARDED_WORLD_FOR_FUSED_SORT = 2
_FUSED_SORT_BITONIC_HALF = 0.5
_MIN_FUSED_SORT_ROW_PERCENT = 75
_FUSED_SORT_PERCENT_BASE = 100

DcpOutputExchangeKind = Literal[
    "none", "alltoall", "pcp_allgather_only", "alltoall_then_pcp_allgather",
]
DcpIndexerMergeKind = Literal[
    "none", "replicated_remap", "sharded_fused_sort", "sharded_unfused_sort",
]
DcpQueryExchangeMode = Literal["allgather", "alltoall"]
IrHcclExpansionMode = Literal["AICPU", "AIV", "HOST"]


def map_hccl_expansion_mode(
    mode: HcclExpansionMode,
) -> tuple[Slot[IrHcclExpansionMode], Slot[op_enums.ExecutionCore]]:
    """Map L0 ``HcclExpansionMode`` onto IR collective expansion mode and execution core."""
    if mode in {"CCU_SCHED", "CCU_MS"}:
        return EMPTY_SLOT, Slot.of("CCU_SCHED")
    if mode == "AI_CPU":
        return Slot.of("AICPU"), EMPTY_SLOT
    if mode in {"HOST", "HOST_TS"}:
        return Slot.of("HOST"), EMPTY_SLOT
    return Slot.of("AIV"), EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class ContextParallelPlan:
    """Resolved PCP and DCP communication geometry for one simulation step."""

    pcp: int
    dcp: int
    pcp_factor: int
    dcp_tp_gather: int
    dcp_dp_width: int
    cp_interleave: int
    pcp_o_proj_weight_sharding: bool
    dcp_q_replicate: bool
    sfa_dcp_sharded_indexer: bool
    pcp_active: bool
    dcp_active: bool
    runs_query_allgather: bool
    runs_kv_allgather: bool
    output_exchange_kind: DcpOutputExchangeKind
    runs_lse_merge: bool
    fast_lse_exchange: bool
    pcp_groups: tuple[tuple[int, ...], ...]
    dcp_groups: tuple[tuple[int, ...], ...]
    pcp_uniform_peer_rows: int
    pcp_global_rows: int
    pcp_padding_plan: Slot[ExplicitPaddingPlan]
    sharded_indexer_tiles: int
    sharded_indexer_merge_kind: DcpIndexerMergeKind
    hccl_op_expansion_mode: HcclExpansionMode


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def pcp_uniform_peer_rows(
    views: Sequence[RequestView], pcp: int, *, local_rows: int = 0,
) -> tuple[int, int]:
    """Return uniform per-peer PCP rows and global rows across DualChunkSwap chunks."""
    degree = max(1, int(pcp))
    prefill = tuple(view for view in views if view.phase == "prefill")
    if degree <= 1 or not prefill:
        total = sum(view.q_len for view in views)
        return max(0, local_rows), max(total, local_rows)
    prefill_rows = tuple(view.global_q_len or view.q_len for view in prefill)
    decode_rows = sum(view.q_len for view in views if view.phase != "prefill")
    common = max(
        decode_rows
        + sum(hi - lo for rows in prefill_rows for lo, hi in pcp_rank_chunk_ranges(rows, degree, rank))
        for rank in range(degree)
    )
    return max(common, local_rows), sum(prefill_rows) + decode_rows


def sharded_indexer_tile_rows(world_size: int, k_loc: int) -> int:
    """Compute candidate AllGather tile height ``R_tile`` under the 256 MiB tile budget."""
    denom = SHARDED_INDEXER_CANDIDATE_ENTRY_BYTES * max(1, int(world_size)) * max(1, int(k_loc))
    return max(SHARDED_INDEXER_MIN_TILE_ROWS, SHARDED_INDEXER_TILE_BUDGET_BYTES // denom)


def sharded_candidate_allgather_tiles(num_rows: int, world_size: int, k_loc: int) -> int:
    """Compute tiled candidate ``hcom_allGather_`` rounds for sharded DSA indexer."""
    n_rows = max(0, int(num_rows))
    if n_rows <= 0 or int(world_size) <= 1:
        return 0
    r_tile = sharded_indexer_tile_rows(world_size, k_loc)
    return (n_rows + r_tile - 1) // r_tile


def sharded_fused_sort_eligible(
    *, world_size: int, topk: int, sort_candidates: bool = True, fuse_sort: bool = True,
    rows: int | None = None, vector_cores: int | None = None,
) -> bool:
    """Exact bitonic-vs-merge fused-sort eligibility predicate for sharded DCP indexer."""
    if (
        not sort_candidates or not fuse_sort or int(topk) != SHARDED_FUSED_SORT_TOPK
        or int(world_size) < _MIN_SHARDED_WORLD_FOR_FUSED_SORT
    ):
        return False
    if (
        rows is not None and vector_cores is not None and int(vector_cores) > 0
        and int(rows) * _FUSED_SORT_PERCENT_BASE < int(vector_cores) * _MIN_FUSED_SORT_ROW_PERCENT
    ):
        return False
    log_k = math.log2(float(topk))
    return float(world_size - 1) * log_k >= _FUSED_SORT_BITONIC_HALF * log_k * (log_k + 1.0)


def is_fast_sfa_dcp_exchange(
    *, pcp_factor: int, dp_width: int, tp_gather: int, local_heads: int,
    v_dim: int, act_dtype: str, defer_combine: bool = False,
) -> bool:
    """Exact INT32-packed 4-byte LSE fast-exchange predicate."""
    return (
        pcp_factor == 1 and dp_width == 1 and not defer_combine
        and act_dtype.strip().lower() in {"bf16", "bfloat16"}
        and tp_gather > 1 and _is_power_of_two(tp_gather)
        and _is_power_of_two(local_heads) and v_dim > 0
        and v_dim % 2 == 0 and _is_power_of_two(v_dim // 2)
    )


def plan_context_parallel(step: ResolvedStep, lattice: RankLatticeSpec) -> ContextParallelPlan:
    """Derive deterministic PCP & DCP communication geometry from ``ResolvedStep``."""
    scen = step.scenario
    par, mc, traits, model = scen.parallel, scen.moe_comm, scen.model_traits, scen.model_spec
    pcp, dcp = par.pcp, par.dcp
    pcp_factor, tp_gather, dp_width = dcp_axis_factors(dcp, pcp=pcp, tp=par.tp)
    sharded_idx_opt = (
        mc.sfa_dcp_sharded_indexer
        if is_set(scen.spec.opt.sfa_dcp_sharded_indexer)
        else declared_dcp_indexer_sharded(model)
    )
    sharded_idx = sharded_idx_opt and dcp > 1 and traits.has_dsa_indexer
    pcp_active = pcp > 1 and step.phase == "prefill"
    dcp_active = dcp > 1 and (step.phase in {"decode", "verify"} or sharded_idx)
    a2a_degree = tp_gather * dp_width
    runs_q_ag = dcp_active and (not par.dcp_q_replicate) and (a2a_degree > 1)
    pcp_decode_kv_ag = pcp > 1 and dcp <= 1 and step.phase in {"decode", "verify"}
    runs_kv_ag = pcp_active or pcp_decode_kv_ag or (dcp_active and step.phase == "prefill" and not sharded_idx)

    if not dcp_active:
        out_kind: DcpOutputExchangeKind = "none"
    elif a2a_degree > 1 and pcp_factor > 1:
        out_kind = "alltoall_then_pcp_allgather"
    elif a2a_degree > 1:
        out_kind = "alltoall"
    else:
        out_kind = "pcp_allgather_only"

    first_plan = model.layer_plans[0] if model.layer_plans else None
    v_dim = (
        first_plan.kv_lora_rank
        if first_plan is not None and first_plan.attention == "mla" and first_plan.kv_lora_rank > 0
        else (first_plan.v_head_dim if first_plan is not None and first_plan.v_head_dim > 0 else model.head_dim)
    )
    fast_lse = dcp_active and is_fast_sfa_dcp_exchange(
        pcp_factor=pcp_factor, dp_width=dp_width, tp_gather=tp_gather,
        local_heads=par.local_query_heads, v_dim=v_dim,
        act_dtype=scen.quant.activation_dtype, defer_combine=False,
    )
    peer_rows, global_rows = pcp_uniform_peer_rows(step.request_views, pcp, local_rows=step.active_tokens)
    pcp_pad: Slot[ExplicitPaddingPlan] = (
        Slot.of(derive_divisible_padding(global_rows, pcp, axis=0))
        if pcp > 1 and global_rows > 0 else EMPTY_SLOT
    )
    idx_tiles, merge_kind = 0, "none"
    eff_merge: DcpIndexerMergeKind = "none"
    if dcp_active and traits.has_dsa_indexer and traits.index_topk > 0:
        if sharded_idx:
            idx_tiles = sharded_candidate_allgather_tiles(step.active_tokens, dcp, traits.index_topk)
            eff_merge = (
                "sharded_fused_sort"
                if sharded_fused_sort_eligible(world_size=dcp, topk=traits.index_topk)
                else "sharded_unfused_sort"
            )
        else:
            eff_merge = "replicated_remap"
    del merge_kind

    return ContextParallelPlan(
        pcp=pcp, dcp=dcp, pcp_factor=pcp_factor, dcp_tp_gather=tp_gather, dcp_dp_width=dp_width,
        cp_interleave=DEFAULT_CP_INTERLEAVE,
        pcp_o_proj_weight_sharding=par.pcp_o_proj_weight_sharding and pcp > 1,
        dcp_q_replicate=par.dcp_q_replicate and dcp > 1,
        sfa_dcp_sharded_indexer=sharded_idx,
        pcp_active=pcp_active, dcp_active=dcp_active,
        runs_query_allgather=runs_q_ag, runs_kv_allgather=runs_kv_ag,
        output_exchange_kind=out_kind, runs_lse_merge=dcp_active, fast_lse_exchange=fast_lse,
        pcp_groups=lattice.pcp_groups(), dcp_groups=lattice.dcp_groups(),
        pcp_uniform_peer_rows=peer_rows, pcp_global_rows=global_rows, pcp_padding_plan=pcp_pad,
        sharded_indexer_tiles=idx_tiles, sharded_indexer_merge_kind=eff_merge,
        hccl_op_expansion_mode=mc.hccl_op_expansion_mode,
    )


CollectiveOpKind = Literal[
    "allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv", "send", "recv",
]


def attach_collective_contract(
    node: LogicalOpNode, *, sharding: OpShardingContract, expansion_mode: HcclExpansionMode,
    collective_op: CollectiveOpKind, source_tag: str = "", row_bytes: Slot[float] = EMPTY_SLOT,
    ordered_ranks: tuple[int, ...] = (),
    physical_in_shape: Slot[tuple[int, ...]] = EMPTY_SLOT,
    physical_out_shape: Slot[tuple[int, ...]] = EMPTY_SLOT,
    call_id: Slot[str] = EMPTY_SLOT, communicator_id: Slot[CommunicatorId] = EMPTY_SLOT,
) -> LogicalOpNode:
    exp_slot, core_slot = map_hccl_expansion_mode(expansion_mode)
    transport = node.execution.transport.value_or(TransportExecutionDeclaration())
    coll_decl = transport.collective.value_or(CollectiveExecutionDeclaration())
    updated_coll = replace(
        coll_decl,
        collective_op=Slot.of(collective_op),
        hccl_expansion_mode=exp_slot if exp_slot.present else coll_decl.hccl_expansion_mode,
        explicit_group_ranks=Slot.of(ordered_ranks) if ordered_ranks else coll_decl.explicit_group_ranks,
        collective_call_id=call_id if call_id.present else coll_decl.collective_call_id,
        collective_communicator=communicator_id if communicator_id.present else coll_decl.collective_communicator,
    )
    lowering = node.execution.lowering
    if source_tag:
        lowering = replace(lowering, source=Slot.of(DeclarationSource(source_tag)))
    if core_slot.present:
        lowering = replace(lowering, execution_core=core_slot)
    memory = replace(node.execution.memory, row_bytes=row_bytes) if row_bytes.present else node.execution.memory
    ports = node.ports
    if physical_in_shape.present:
        in_layout = Slot.of(TensorLayoutDeclaration(shape=physical_in_shape, storage_shape=physical_in_shape))
        t_ins = (
            (replace(ports.tensor_inputs[0], shape=physical_in_shape, layout=in_layout), *ports.tensor_inputs[1:])
            if ports.tensor_inputs else ports.tensor_inputs
        )
        ports = replace(ports, source_layout=in_layout, tensor_inputs=t_ins)
    if physical_out_shape.present:
        out_layout = Slot.of(TensorLayoutDeclaration(shape=physical_out_shape, storage_shape=physical_out_shape))
        t_outs = (
            (replace(ports.tensor_outputs[0], shape=physical_out_shape, layout=out_layout), *ports.tensor_outputs[1:])
            if ports.tensor_outputs else ports.tensor_outputs
        )
        ports = replace(ports, output_layout=out_layout, tensor_outputs=t_outs)
    return replace(
        node, ports=ports, sharding=sharding,
        execution=replace(
            node.execution, lowering=lowering, memory=memory,
            transport=Slot.of(replace(transport, collective=Slot.of(updated_coll))),
        ),
    )


_attach_collective_metadata = attach_collective_contract


def _with_kernel_symbol(node: LogicalOpNode, symbol: str) -> LogicalOpNode:
    sym = SymbolName(symbol)
    return replace(
        node,
        execution=replace(
            node.execution,
            lowering=replace(
                node.execution.lowering,
                kernel=Slot.of(sym),
                native_kind=Slot.of(sym),
                native_kinds=(sym,),
            ),
        ),
    )


def emit_pcp_kv_allgather(
    x: TensorValue, *, cp_plan: ContextParallelPlan, layer_idx: int, prefix: str, stage: int,
    role: LogicalRole, requests: tuple[str, ...], replica: int, capture_intent: CaptureIntentSpec,
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT, name: str = "pcp_kv_allgather",
    stream: str = "", explain: ExplainAccumulator | None = None,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit PCP KV AllGather across ``pcp`` ranks with explicit padding plan."""
    if cp_plan.pcp <= 1:
        return (), x
    local_rows = x.layout.shape[0]
    global_rows = local_rows * cp_plan.pcp
    valid_rows = min(cp_plan.pcp_global_rows, global_rows) if cp_plan.pcp_global_rows > 0 else global_rows
    pad_plan = ExplicitPaddingPlan(
        axis=0, valid_extent=valid_rows, padded_extent=global_rows,
        pad_after=global_rows - valid_rows, alignment=cp_plan.pcp,
        local_padded_extent=Slot.of(local_rows),
    )
    builder = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer_idx, role=role, stage=stage,
        requests=requests, replica=replica, capture_intent=Slot.of(capture_intent),
    )
    gathered = builder.collective(
        x, kind="allgather", axis="pcp", group_size=cp_plan.pcp, dim=0,
        padding_plan=Slot.of(pad_plan), name=name, stream=stream, capture=capture,
    )
    (node,) = builder.emit_logical_nodes(stage=stage, requests=requests, layer_idx=layer_idx)
    pcp_axis = Slot.of(AxisName("pcp"))
    sharding = OpShardingContract(
        group_axis=pcp_axis, comm_axis=pcp_axis, collective=Slot.of("allgather"),
        comm_group_size=Slot.of(cp_plan.pcp), pcp=Slot.of(cp_plan.pcp), pcp_peer_rows=Slot.of(local_rows),
    )
    node = _attach_collective_metadata(
        node, sharding=sharding, expansion_mode=cp_plan.hccl_op_expansion_mode,
        collective_op="allgather", source_tag="attention_cp.gather_kv",
    )
    node = replace(
        node, semantics=Slot.of(CollectiveSemantics(collective_kind="allgather", comm_domain="pcp", ordered_group_ranks=())),
    )
    out_val = builder.narrow(gathered, axis=0, start=0, length=valid_rows) if pad_plan.has_padding else gathered
    if explain is not None:
        explain.add_node(
            f"op:{node.op_id}", "logical_op", f"L{layer_idx} PCP KV allgather (pcp={cp_plan.pcp})",
            (("pcp", str(cp_plan.pcp)), ("peer_rows", str(local_rows))),
        )
        explain.link("policy:parallel", f"op:{node.op_id}", "emits_pcp_kv_gather")
    return (node,), out_val


def emit_pcp_o_proj_weight_allgather(
    *, weight_elements_local: int, weight_dtype: DTypeCode, cp_plan: ContextParallelPlan,
    layer_idx: int, prefix: str, stage: int, role: LogicalRole, requests: tuple[str, ...],
    replica: int, capture_intent: CaptureIntentSpec, capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
    control_deps: Sequence[NodeId] = (), explain: ExplainAccumulator | None = None,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit overlapped PCP ``o_proj`` weight AllGather on ``cp_weight_stream``."""
    if not cp_plan.pcp_o_proj_weight_sharding or cp_plan.pcp <= 1:
        raise ModelingError("pcp_o_proj_weight_allgather_requires_pcp_gt_1_and_flag")
    local_elems = max(1, int(weight_elements_local))
    builder = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer_idx, role=role, stage=stage,
        requests=requests, replica=replica, capture_intent=Slot.of(capture_intent),
    )
    shard_in = builder.input("o_proj_weight_shard", (local_elems,), weight_dtype)
    gathered = builder.collective(
        shard_in, kind="allgather", axis="pcp", group_size=cp_plan.pcp, dim=0,
        control_deps=control_deps, name="pcp_o_proj_weight_allgather",
        stream=CP_WEIGHT_STREAM, capture=capture,
    )
    (node,) = builder.emit_logical_nodes(stage=stage, requests=requests, layer_idx=layer_idx)
    pcp_axis = Slot.of(AxisName("pcp"))
    sharding = OpShardingContract(
        group_axis=pcp_axis, comm_axis=pcp_axis, collective=Slot.of("allgather"),
        comm_group_size=Slot.of(cp_plan.pcp), pcp=Slot.of(cp_plan.pcp),
        enable_pcp_o_proj_weight_sharding=Slot.of(True),
    )
    node = _attach_collective_metadata(
        node, sharding=sharding, expansion_mode=cp_plan.hccl_op_expansion_mode,
        collective_op="allgather", source_tag="weight_switch/o_proj.py",
    )
    if explain is not None:
        explain.add_node(
            f"op:{node.op_id}", "logical_op", f"L{layer_idx} PCP o_proj weight allgather",
            (("pcp", str(cp_plan.pcp)), ("stream", CP_WEIGHT_STREAM)),
        )
        explain.link("policy:parallel", f"op:{node.op_id}", "emits_pcp_weight_gather")
    return (node,), gathered


def emit_pcp_hidden_gather_restore(
    x: TensorValue, *, cp_plan: ContextParallelPlan, layer_idx: int, prefix: str, stage: int,
    role: LogicalRole, requests: tuple[str, ...], replica: int, capture_intent: CaptureIntentSpec,
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT, restore: bool = True,
    explain: ExplainAccumulator | None = None,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit PCP hidden-state AllGather followed by DualChunkSwap restore unpermute."""
    if cp_plan.pcp <= 1:
        return (), x
    ag_nodes, gathered = emit_pcp_kv_allgather(
        x, cp_plan=cp_plan, layer_idx=layer_idx, prefix=prefix, stage=stage, role=role,
        requests=requests, replica=replica, capture_intent=capture_intent, capture=capture,
        name="pcp_hidden_allgather", explain=explain,
    )
    if not restore:
        return ag_nodes, gathered
    builder = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer_idx, role=role, stage=stage,
        requests=requests, replica=replica, capture_intent=Slot.of(capture_intent),
    )
    out_shape = gathered.layout.shape
    (restored,) = builder.native_vector(
        ((PortName("x"), gathered),), family=OpFamilyId("elementwise"),
        output_dtype=Slot.of(gathered.dtype),
        native_call=Slot.of(NativeCallDeclaration(outputs=(
            TensorGeometry(PortName("output"), Slot.of(gathered.dtype), Slot.of(out_shape)),
        ))),
        name="pcp_restore_unpermute", capture=capture,
    )
    (rest_node,) = builder.emit_logical_nodes(stage=stage, requests=requests, layer_idx=layer_idx)
    rest_node = replace(rest_node, sharding=OpShardingContract(pcp=Slot.of(cp_plan.pcp), pcp_restore=Slot.of(True)))
    return (*ag_nodes, rest_node), restored


def emit_dcp_query_exchange(
    q: TensorValue, *, cp_plan: ContextParallelPlan, layer_idx: int, prefix: str, stage: int,
    role: LogicalRole, requests: tuple[str, ...], replica: int, capture_intent: CaptureIntentSpec,
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
    exchange_mode: DcpQueryExchangeMode = "allgather", stream: str = "",
    explain: ExplainAccumulator | None = None,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit DCP Q exchange across ``dcp_tp``/``dcp_dp`` (or bypass when ``dcp_q_replicate``)."""
    if not cp_plan.dcp_active or cp_plan.dcp <= 1:
        return (), q
    if cp_plan.dcp_q_replicate:
        if explain is not None:
            nid = f"policy:dcp_q_replicate:l{layer_idx}"
            explain.add_node(nid, "policy_decision", f"L{layer_idx} DCP Q replicated (0 Q-gather)", (("dcp", str(cp_plan.dcp)),))
            explain.link("policy:parallel", nid, "bypasses_q_gather")
        return (), q

    a2a_degree = cp_plan.dcp_tp_gather * cp_plan.dcp_dp_width
    if a2a_degree <= 1:
        return (), q

    emitted: list[LogicalOpNode] = []
    cur = q
    builder = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer_idx, role=role, stage=stage,
        requests=requests, replica=replica, capture_intent=Slot.of(capture_intent),
    )
    if exchange_mode == "alltoall":
        cur = builder.collective(
            cur, kind="alltoall", axis="dcp", group_size=a2a_degree, dim=0,
            received_extent=Slot.of(cur.layout.shape[0]), name="dcp_query_alltoall",
            stream=stream, capture=capture,
        )
        (a2a_node,) = builder.emit_logical_nodes(stage=stage, requests=requests, layer_idx=layer_idx)
        sharding = OpShardingContract(
            group_axis=Slot.of(AxisName("dcp_a2a")), comm_axis=Slot.of(AxisName("dcp")),
            collective=Slot.of("alltoall"), comm_group_size=Slot.of(a2a_degree),
            dcp_degree=Slot.of(cp_plan.dcp), tp=Slot.of(cp_plan.dcp_tp_gather),
            dp=Slot.of(cp_plan.dcp_dp_width), dcp_q_replicate=Slot.of(False),
        )
        emitted.append(_attach_collective_metadata(
            a2a_node, sharding=sharding, expansion_mode=cp_plan.hccl_op_expansion_mode,
            collective_op="alltoall", source_tag="dcp_query_alltoall",
        ))
    else:
        if cp_plan.dcp_tp_gather > 1:
            cur = builder.collective(
                cur, kind="allgather", axis="dcp", group_size=cp_plan.dcp_tp_gather,
                dim=1 if len(cur.layout.shape) >= 2 else 0,
                name="dcp_query_allgather", stream=stream, capture=capture,
            )
        if cp_plan.dcp_dp_width > 1:
            cur = builder.collective(
                cur, kind="allgather", axis="dp", group_size=cp_plan.dcp_dp_width, dim=0,
                name="dcp_dp_query_allgather", stream=stream, capture=capture,
            )
        for raw in builder.emit_logical_nodes(stage=stage, requests=requests, layer_idx=layer_idx):
            is_tp = raw.op_id.rsplit(".", 1)[-1] == "dcp_query_allgather"
            sharding = OpShardingContract(
                group_axis=Slot.of(AxisName("dcp_tp" if is_tp else "dcp_dp")),
                comm_axis=Slot.of(AxisName("dcp")), collective=Slot.of("allgather"),
                comm_group_size=Slot.of(cp_plan.dcp_tp_gather if is_tp else cp_plan.dcp_dp_width),
                tp=Slot.of(cp_plan.dcp_tp_gather) if is_tp else EMPTY_SLOT,
                dp=Slot.of(cp_plan.dcp_dp_width) if not is_tp else EMPTY_SLOT,
                dcp_degree=Slot.of(cp_plan.dcp), dcp_q_replicate=Slot.of(False),
            )
            emitted.append(_attach_collective_metadata(
                raw, sharding=sharding, expansion_mode=cp_plan.hccl_op_expansion_mode,
                collective_op="allgather", source_tag="dcp_query_gather",
            ))

    if explain is not None:
        for node in emitted:
            explain.add_node(
                f"op:{node.op_id}", "logical_op", f"L{layer_idx} DCP query exchange ({node.semantic_kind})",
                (("dcp", str(cp_plan.dcp)), ("mode", exchange_mode)),
            )
            explain.link("policy:parallel", f"op:{node.op_id}", "emits_dcp_query_exchange")
    return tuple(emitted), cur


def emit_dcp_sharded_indexer_comm(
    candidates: TensorValue, *, cp_plan: ContextParallelPlan, topk: int, layer_idx: int,
    prefix: str, stage: int, role: LogicalRole, requests: tuple[str, ...], replica: int,
    capture_intent: CaptureIntentSpec, capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
    explain: ExplainAccumulator | None = None,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit ``sfa_dcp_sharded_indexer`` tiled candidate AllGather + merge or local remap."""
    if not cp_plan.dcp_active or cp_plan.dcp <= 1 or topk <= 0:
        return (), candidates
    rows = candidates.layout.shape[0]
    builder = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer_idx, role=role, stage=stage,
        requests=requests, replica=replica, capture_intent=Slot.of(capture_intent),
    )
    if not cp_plan.sfa_dcp_sharded_indexer:
        (remapped,) = builder.native_vector(
            ((PortName("x"), candidates),), family=OpFamilyId("elementwise"),
            output_dtype=Slot.of(DTypeCode.INT32),
            native_call=Slot.of(NativeCallDeclaration(outputs=(
                TensorGeometry(PortName("output"), Slot.of(DTypeCode.INT32), Slot.of((rows, topk))),
            ))),
            name="sparse_index_remap", capture=capture,
        )
        (remap_node,) = builder.emit_logical_nodes(stage=stage, requests=requests, layer_idx=layer_idx)
        remap_node = _with_kernel_symbol(
            replace(remap_node, sharding=OpShardingContract(
                dcp_degree=Slot.of(cp_plan.dcp), cp_interleave=Slot.of(cp_plan.cp_interleave),
            )),
            "_remap_sort",
        )
        return (remap_node,), remapped

    tiles = max(1, sharded_candidate_allgather_tiles(rows, cp_plan.dcp, topk))
    fused = sharded_fused_sort_eligible(world_size=cp_plan.dcp, topk=topk)
    (packed,) = builder.native_vector(
        ((PortName("x"), candidates),), family=OpFamilyId("elementwise"),
        output_dtype=Slot.of(DTypeCode.INT32),
        native_call=Slot.of(NativeCallDeclaration(outputs=(
            TensorGeometry(PortName("output"), Slot.of(DTypeCode.INT32), Slot.of((rows, topk))),
        ))),
        name="dcp_indexer_pack_candidates", capture=capture,
    )
    tile_outputs: list[TensorValue] = []
    tile_rows = (rows + tiles - 1) // tiles
    for tile_idx in range(tiles):
        start = tile_idx * tile_rows
        length = min(tile_rows, max(0, rows - start))
        if length <= 0:
            break
        tile_slice = packed if tiles == 1 else builder.narrow(packed, axis=0, start=start, length=length)
        tile_outputs.append(builder.collective(
            tile_slice, kind="allgather", axis="dcp", group_size=cp_plan.dcp, dim=1,
            name=f"dcp_sharded_indexer_allgather_t{tile_idx}", capture=capture,
        ))
    merge_sym = "_merge_candidates" if fused else "_merge_owner_prefix"
    (merged,) = builder.native_vector(
        ((PortName("x"), tile_outputs[-1]),), family=OpFamilyId("elementwise"),
        output_dtype=Slot.of(DTypeCode.INT32),
        extra_deps=tuple(NodeId(t.producer) for t in tile_outputs[:-1] if t.producer),
        native_call=Slot.of(NativeCallDeclaration(outputs=(
            TensorGeometry(PortName("output"), Slot.of(DTypeCode.INT32), Slot.of((rows, topk))),
        ))),
        name="dcp_sharded_indexer_merge", capture=capture,
    )
    out_nodes: list[LogicalOpNode] = []
    for raw in builder.emit_logical_nodes(stage=stage, requests=requests, layer_idx=layer_idx):
        suffix = raw.op_id.rsplit(".", 1)[-1]
        if raw.semantic_kind == "allgather":
            sharding = OpShardingContract(
                group_axis=Slot.of(AxisName("dcp")), comm_axis=Slot.of(AxisName("dcp")),
                collective=Slot.of("allgather"), comm_group_size=Slot.of(cp_plan.dcp),
                dcp_degree=Slot.of(cp_plan.dcp), cp_interleave=Slot.of(cp_plan.cp_interleave),
            )
            out_nodes.append(_attach_collective_metadata(
                raw, sharding=sharding, expansion_mode=cp_plan.hccl_op_expansion_mode,
                collective_op="allgather", source_tag="sharded_indexer.allgather_candidates",
            ))
        elif suffix == "dcp_indexer_pack_candidates":
            out_nodes.append(_with_kernel_symbol(raw, "_pack_candidates"))
        elif suffix == "dcp_sharded_indexer_merge":
            out_nodes.append(_with_kernel_symbol(
                replace(raw, sharding=OpShardingContract(dcp_degree=Slot.of(cp_plan.dcp))), merge_sym,
            ))
        else:
            out_nodes.append(raw)

    if explain is not None:
        merge_op_id = out_nodes[-1].op_id
        explain.add_node(
            f"op:{merge_op_id}", "logical_op",
            f"L{layer_idx} sharded DCP indexer ({merge_sym}, tiles={len(tile_outputs)})",
            (("dcp", str(cp_plan.dcp)), ("tiles", str(len(tile_outputs))), ("fused_sort", str(fused))),
        )
        explain.link("policy:parallel", f"op:{merge_op_id}", "emits_sfa_dcp_sharded_indexer")
    return tuple(out_nodes), merged


def emit_dcp_output_exchange_and_lse_merge(
    attn_out: TensorValue, *, cp_plan: ContextParallelPlan, local_heads: int, layer_idx: int,
    prefix: str, stage: int, role: LogicalRole, requests: tuple[str, ...], replica: int,
    capture_intent: CaptureIntentSpec, capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
    current_rows: int = 0, stream: str = "", explain: ExplainAccumulator | None = None,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit DCP pack -> AllToAll / PCP AllGather -> fused ``dcp_lse_merge`` (+ cast)."""
    if not cp_plan.dcp_active or cp_plan.dcp <= 1:
        return (), attn_out
    shape = attn_out.layout.shape
    rows = shape[0] if shape else 0
    if rows <= 0:
        return (), attn_out
    act_code, act_str = attn_out.dtype, attn_out.dtype.value
    elem_bytes = dtype_bytes(act_str)
    if len(shape) >= 3:
        eff_heads, v_dim = shape[1], shape[2]
    else:
        eff_heads = max(1, local_heads)
        v_dim = max(1, shape[-1] // eff_heads) if len(shape) == 2 else 1
    fast = is_fast_sfa_dcp_exchange(
        pcp_factor=cp_plan.pcp_factor, dp_width=cp_plan.dcp_dp_width, tp_gather=cp_plan.dcp_tp_gather,
        local_heads=eff_heads, v_dim=v_dim, act_dtype=act_str, defer_combine=current_rows > 0,
    )
    lse_wire = FAST_LSE_WIRE_BYTES if (fast or int(elem_bytes) == FP32_BYTES) else GENERIC_LSE_WIRE_BYTES
    row_packed_bytes = float(v_dim) * elem_bytes + float(lse_wire)
    pack_kernel = (
        "_pack_t1_peer" if (fast and rows == 1)
        else "_pack_token_peer" if fast else "_pack_dcp_output_lse_kernel"
    )
    a2a_degree = cp_plan.dcp_tp_gather * cp_plan.dcp_dp_width
    merge_out_dtype = DTypeCode.FP32 if fast else act_code
    merge_kernel = "_fused_merge_kernel" if fast else "_fused_dcp_lse_combine_kernel"
    need_cast = fast and act_code != DTypeCode.FP32

    builder = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer_idx, role=role, stage=stage,
        requests=requests, replica=replica, capture_intent=Slot.of(capture_intent),
    )
    (packed,) = builder.native_vector(
        ((PortName("x"), attn_out),), family=OpFamilyId("elementwise"),
        output_dtype=Slot.of(act_code), name="dcp_output_pack", stream=stream, capture=capture,
    )
    cur = packed
    if a2a_degree > 1:
        cur = builder.collective(
            cur, kind="alltoall", axis="dcp", group_size=a2a_degree, dim=0,
            received_extent=Slot.of(rows), name="dcp_output_alltoall", stream=stream, capture=capture,
        )
    if cp_plan.pcp_factor > 1:
        cur = builder.collective(
            cur, kind="allgather", axis="pcp", group_size=cp_plan.pcp_factor, dim=0,
            name="dcp_pcp_allgather", stream=stream, capture=capture,
        )
    merge_out_shape = (rows, eff_heads, v_dim) if len(shape) >= 3 else shape
    (merged,) = builder.native_vector(
        ((PortName("x"), cur),), family=OpFamilyId("attention_merge"),
        output_dtype=Slot.of(merge_out_dtype),
        native_call=Slot.of(NativeCallDeclaration(outputs=(
            TensorGeometry(PortName("output"), Slot.of(merge_out_dtype), Slot.of(merge_out_shape)),
        ))),
        name="dcp_lse_merge", stream=stream, capture=capture,
    )
    final_val = (
        builder.vector_ssa(
            (vector_cast("y", "x", merge_out_shape, DTypeCode.FP32, parse_dtype_code(act_str)),),
            {PortName("x"): merged}, name="dcp_lse_merge_cast", family=OpFamilyId("cast"),
            stream=stream, capture=capture,
        )
        if need_cast else merged
    )
    merge_params = DcpLseMergeParams(cp_plan.dcp, eff_heads, current_rows, fast)
    merge_sharding = OpShardingContract(
        cp=Slot.of(cp_plan.dcp), dcp_degree=Slot.of(cp_plan.dcp), cp_interleave=Slot.of(cp_plan.cp_interleave),
    )
    out_nodes: list[LogicalOpNode] = []
    for raw in builder.emit_logical_nodes(stage=stage, requests=requests, layer_idx=layer_idx):
        suffix = raw.op_id.rsplit(".", 1)[-1]
        if suffix == "dcp_output_pack":
            out_nodes.append(_with_kernel_symbol(raw, pack_kernel))
        elif suffix == "dcp_output_alltoall":
            sharding = OpShardingContract(
                group_axis=Slot.of(AxisName("dcp_a2a")), comm_axis=Slot.of(AxisName("dcp")),
                collective=Slot.of("alltoall"), comm_group_size=Slot.of(a2a_degree),
                dcp_degree=Slot.of(cp_plan.dcp), tp=Slot.of(cp_plan.dcp_tp_gather),
                dp=Slot.of(cp_plan.dcp_dp_width), pcp=Slot.of(cp_plan.pcp_factor),
            )
            out_nodes.append(_attach_collective_metadata(
                raw, sharding=sharding, expansion_mode=cp_plan.hccl_op_expansion_mode,
                collective_op="alltoall", source_tag="sfa_dcp_exchange" if fast else "dcp_a2a_fused",
                row_bytes=Slot.of(row_packed_bytes),
            ))
        elif suffix == "dcp_pcp_allgather":
            sharding = OpShardingContract(
                group_axis=Slot.of(AxisName("dcp_pcp")), comm_axis=Slot.of(AxisName("dcp")),
                collective=Slot.of("allgather"), comm_group_size=Slot.of(cp_plan.pcp_factor),
                pcp=Slot.of(cp_plan.pcp_factor), dcp_degree=Slot.of(cp_plan.dcp),
            )
            out_nodes.append(_attach_collective_metadata(
                raw, sharding=sharding, expansion_mode=cp_plan.hccl_op_expansion_mode,
                collective_op="allgather", source_tag="dcp_pcp_exchange",
            ))
        elif suffix == "dcp_lse_merge":
            out_nodes.append(_with_kernel_symbol(
                replace(
                    raw, sharding=merge_sharding,
                    quant=OpQuantContract(output_format=Slot.of(op_enums.parse_numeric_format(merge_out_dtype.value))),
                    execution=OpExecutionContract(
                        kernels=Slot.of(KernelExecutionDeclarations(dcp_lse_merge=Slot.of(merge_params)))
                    ),
                ),
                merge_kernel,
            ))
        elif suffix == "dcp_lse_merge_cast":
            out_nodes.append(replace(
                raw, sharding=merge_sharding,
                quant=OpQuantContract(
                    input_format=Slot.of(DTypeCode.FP32),
                    output_format=Slot.of(op_enums.parse_numeric_format(act_str)),
                ),
                execution=OpExecutionContract(lowering=OpLoweringContract(native_kinds=(SymbolName("Cast"),))),
            ))
        else:
            out_nodes.append(raw)

    if explain is not None:
        merge_node_id = next(
            (n.op_id for n in out_nodes if n.op_id.rsplit(".", 1)[-1] == "dcp_lse_merge"),
            out_nodes[-1].op_id,
        )
        explain.add_node(
            f"op:{merge_node_id}", "logical_op",
            f"L{layer_idx} DCP LSE merge ({merge_kernel}, dcp={cp_plan.dcp})",
            (("dcp", str(cp_plan.dcp)), ("exchange", cp_plan.output_exchange_kind), ("fast_lse", str(fast))),
        )
        explain.link("policy:parallel", f"op:{merge_node_id}", "emits_dcp_lse_merge")
    return tuple(out_nodes), final_val


def emit_cp_pre_attn(
    rctx: ReplicaBuildContext, x: TensorValue, *, cp_plan: ContextParallelPlan,
    layer_plan: LayerPlan | None, tp: int, layer_idx: int, prefix: str, stage: int,
    capture: Slot[PhysicalCaptureDeclaration], explain: ExplainAccumulator | None,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit PCP weight-sharding and DCP Q-exchange / sharded-indexer pre-attention ops."""
    nodes: list[LogicalOpNode] = []
    cur = x
    if cp_plan.pcp_active and cp_plan.pcp_o_proj_weight_sharding:
        local_q_cols = max(1, (rctx.model.num_heads // max(1, tp)) * rctx.model.head_dim)
        wt_nodes, _ = emit_pcp_o_proj_weight_allgather(
            weight_elements_local=max(1, (rctx.model.hidden_size * local_q_cols) // cp_plan.pcp),
            weight_dtype=rctx.act_dtype, cp_plan=cp_plan, layer_idx=layer_idx, prefix=prefix,
            stage=stage, role=rctx.role, requests=rctx.request_ids, replica=rctx.replica,
            capture_intent=rctx.capture_intent, capture=capture,
            control_deps=(NodeId(cur.producer),) if cur.producer else (), explain=explain,
        )
        nodes.extend(wt_nodes)
    is_kv_attn = layer_plan is None or layer_plan.attention in {"mla", "gqa"}
    if cp_plan.dcp_active and is_kv_attn and len(cur.layout.shape) >= 3:
        q_nodes, cur = emit_dcp_query_exchange(
            cur, cp_plan=cp_plan, layer_idx=layer_idx, prefix=prefix, stage=stage, role=rctx.role,
            requests=rctx.request_ids, replica=rctx.replica, capture_intent=rctx.capture_intent,
            capture=capture, explain=explain,
        )
        nodes.extend(q_nodes)
    return tuple(nodes), cur


__all__ = [
    "CP_DECODE_COMM_STREAM",
    "CP_WEIGHT_STREAM",
    "CollectiveOpKind",
    "ContextParallelPlan",
    "DcpIndexerMergeKind",
    "DcpOutputExchangeKind",
    "DcpQueryExchangeMode",
    "IrHcclExpansionMode",
    "attach_collective_contract",
    "emit_cp_pre_attn",
    "emit_dcp_output_exchange_and_lse_merge",
    "emit_dcp_query_exchange",
    "emit_dcp_sharded_indexer_comm",
    "emit_pcp_hidden_gather_restore",
    "emit_pcp_kv_allgather",
    "emit_pcp_o_proj_weight_allgather",
    "is_fast_sfa_dcp_exchange",
    "map_hccl_expansion_mode",
    "pcp_uniform_peer_rows",
    "plan_context_parallel",
    "sharded_candidate_allgather_tiles",
    "sharded_fused_sort_eligible",
    "sharded_indexer_tile_rows",
]
