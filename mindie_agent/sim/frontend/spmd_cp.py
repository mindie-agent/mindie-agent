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
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    CollectiveExecutionDeclaration,
    KernelExecutionDeclarations,
    TransportExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import CollectiveSemantics
from mindie_agent.sim.ir.tensor_geometry import derive_divisible_padding
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.ssa_builder import (
    LogicalGraphBuilder,
    SsaNodeContractSpec,
    SsaOpSpec,
)
from mindie_agent.sim.resolve.step import ResolvedStep
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.model_types import LayerAttention, LayerPlan
from mindie_agent.sim.schema.tensors import TensorValue
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.spec.overrides import is_set
from mindie_agent.sim.spec.types import HcclExpansionMode

from .common import ExplainAccumulator, LayerBuildContext, ReplicaBuildContext
from .modes import AttentionStatistic, CommKind, CommLaunch, OpKind, StepKind
from .quantization import is_bf16

CP_DECODE_COMM_STREAM = "cp_decode_comm_stream"
CP_WEIGHT_STREAM = "cp_weight_stream"
_FULL_PACK_VECTOR_ELEMENTS = 16384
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
    if mode in {CommLaunch.CCU_SCHED, CommLaunch.CCU_MS}:
        return EMPTY_SLOT, Slot.of("CCU_SCHED")
    if mode == CommLaunch.AI_CPU:
        return Slot.of("AICPU"), EMPTY_SLOT
    if mode in {CommLaunch.HOST, CommLaunch.HOST_TS}:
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
    prefill = tuple(view for view in views if view.phase == StepKind.PREFILL.value)
    if degree <= 1 or not prefill:
        total = sum(view.q_len for view in views)
        return max(0, local_rows), max(total, local_rows)
    prefill_rows = tuple(view.global_q_len or view.q_len for view in prefill)
    decode_rows = sum(view.q_len for view in views if view.phase != StepKind.PREFILL.value)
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
        and is_bf16(act_dtype)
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
    pcp_active = pcp > 1 and step.phase == StepKind.PREFILL.value
    dcp_active = dcp > 1 and (step.phase in {StepKind.DECODE, StepKind.VERIFY} or sharded_idx)
    a2a_degree = tp_gather * dp_width
    runs_q_ag = dcp_active and (not par.dcp_q_replicate) and (a2a_degree > 1)
    pcp_decode_kv_ag = pcp > 1 and dcp <= 1 and step.phase in {StepKind.DECODE, StepKind.VERIFY}
    runs_kv_ag = pcp_active or pcp_decode_kv_ag or (dcp_active and step.phase == StepKind.PREFILL.value and not sharded_idx)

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
        if first_plan is not None and first_plan.uses_mla and first_plan.kv_lora_rank > 0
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


def collective_execution_components(
    *, expansion_mode: HcclExpansionMode, collective_op: CollectiveOpKind,
    source_tag: str = "", row_bytes: Slot[float] = EMPTY_SLOT,
    ordered_ranks: tuple[int, ...] = (), call_id: Slot[str] = EMPTY_SLOT,
    communicator_id: Slot[CommunicatorId] = EMPTY_SLOT,
) -> tuple[OpExecutionContract, OpLoweringContract]:
    exp_slot, core_slot = map_hccl_expansion_mode(expansion_mode)
    coll_decl = CollectiveExecutionDeclaration(
        collective_op=Slot.of(collective_op),
        hccl_expansion_mode=exp_slot,
        explicit_group_ranks=Slot.of(ordered_ranks) if ordered_ranks else EMPTY_SLOT,
        collective_call_id=call_id,
        collective_communicator=communicator_id,
    )
    lowering = OpLoweringContract(
        source=Slot.of(DeclarationSource(source_tag)) if source_tag else EMPTY_SLOT,
        execution_core=core_slot,
    )
    memory = OpMemoryContract(row_bytes=row_bytes) if row_bytes.present else OpMemoryContract()
    transport = TransportExecutionDeclaration(collective=Slot.of(coll_decl))
    return OpExecutionContract(lowering=lowering, memory=memory, transport=Slot.of(transport)), lowering


def collective_contract_spec(
    *, sharding: OpShardingContract, expansion_mode: HcclExpansionMode,
    collective_op: CollectiveOpKind, source_tag: str = "", row_bytes: Slot[float] = EMPTY_SLOT,
    ordered_ranks: tuple[int, ...] = (),
    physical_in_shape: Slot[tuple[int, ...]] = EMPTY_SLOT,
    physical_out_shape: Slot[tuple[int, ...]] = EMPTY_SLOT,
    call_id: Slot[str] = EMPTY_SLOT, communicator_id: Slot[CommunicatorId] = EMPTY_SLOT,
    semantics: Slot[CollectiveSemantics] = EMPTY_SLOT,
) -> SsaNodeContractSpec:
    ex, low = collective_execution_components(
        expansion_mode=expansion_mode, collective_op=collective_op, source_tag=source_tag,
        row_bytes=row_bytes, ordered_ranks=ordered_ranks, call_id=call_id, communicator_id=communicator_id,
    )
    return SsaNodeContractSpec(
        sharding_override=Slot.of(sharding),
        lowering=Slot.of(low),
        memory=Slot.of(ex.memory) if row_bytes.present else EMPTY_SLOT,
        transport=ex.transport,
        physical_in_shape=physical_in_shape,
        physical_out_shape=physical_out_shape,
        semantics=semantics,
    )


def _kernel_symbol_lowering(symbol: str) -> OpLoweringContract:
    sym = SymbolName(symbol)
    return OpLoweringContract(kernel=Slot.of(sym), native_kind=Slot.of(sym), native_kinds=(sym,))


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
    pcp_axis = Slot.of(AxisName("pcp"))
    sharding = OpShardingContract(
        group_axis=pcp_axis, comm_axis=pcp_axis, collective=Slot.of("allgather"),
        comm_group_size=Slot.of(cp_plan.pcp), pcp=Slot.of(cp_plan.pcp), pcp_peer_rows=Slot.of(local_rows),
    )
    builder.configure_node(
        gathered,
        collective_contract_spec(
            sharding=sharding, expansion_mode=cp_plan.hccl_op_expansion_mode,
            collective_op="allgather", source_tag="attention_cp.gather_kv",
            semantics=Slot.of(CollectiveSemantics(collective_kind="allgather", comm_domain="pcp", ordered_group_ranks=())),
        ),
    )
    (node,) = builder.emit_logical_nodes(stage=stage, requests=requests, layer_idx=layer_idx)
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
    pcp_axis = Slot.of(AxisName("pcp"))
    sharding = OpShardingContract(
        group_axis=pcp_axis, comm_axis=pcp_axis, collective=Slot.of("allgather"),
        comm_group_size=Slot.of(cp_plan.pcp), pcp=Slot.of(cp_plan.pcp),
        enable_pcp_o_proj_weight_sharding=Slot.of(True),
    )
    builder.configure_node(
        gathered,
        collective_contract_spec(
            sharding=sharding, expansion_mode=cp_plan.hccl_op_expansion_mode,
            collective_op="allgather", source_tag="weight_switch/o_proj.py",
        ),
    )
    (node,) = builder.emit_logical_nodes(stage=stage, requests=requests, layer_idx=layer_idx)
    if explain is not None:
        explain.add_node(
            f"op:{node.op_id}", "logical_op", f"L{layer_idx} PCP o_proj weight allgather",
            (("pcp", str(cp_plan.pcp)), ("stream", CP_WEIGHT_STREAM)),
        )
        explain.link("policy:parallel", f"op:{node.op_id}", "emits_pcp_weight_gather")
    return (node,), gathered


def prepare_pcp_output_weight(
    ctx: LayerBuildContext, hidden: TensorValue, *, weight_shape: tuple[int, int],
    weight_dtype: DTypeCode, capture: Slot[PhysicalCaptureDeclaration], explain: ExplainAccumulator,
) -> tuple[tuple[LogicalOpNode, ...], Slot[TensorValue]]:
    """Launch on the weight stream at layer entry, then bind the actual O projection."""
    rctx = ctx.replica_ctx
    par = rctx.scenario.parallel
    if not (par.pcp_o_proj_weight_sharding and par.pcp > 1 and rctx.step.phase == StepKind.PREFILL.value):
        return (), EMPTY_SLOT
    cp = plan_context_parallel(
        rctx.step, RankLatticeSpec(par.tp, par.dp, par.pp, par.pcp, par.dcp, par.ep, par.etp),
    )
    n, k = weight_shape
    if k % cp.pcp:
        raise ModelingError(f"pcp_o_projection_input_shard_not_divisible:{k}:{cp.pcp}")
    nodes, gathered = emit_pcp_o_proj_weight_allgather(
        weight_elements_local=n * (k // cp.pcp), weight_dtype=weight_dtype, cp_plan=cp,
        layer_idx=ctx.layer_idx, prefix=ctx.prefix, stage=ctx.stage, role=rctx.role,
        requests=rctx.request_ids, replica=rctx.replica, capture_intent=rctx.capture_intent,
        capture=capture, control_deps=(NodeId(hidden.producer),) if hidden.producer else (), explain=explain,
    )
    return nodes, Slot.of(gathered)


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
    builder.configure_node(
        restored,
        SsaNodeContractSpec(sharding_override=Slot.of(OpShardingContract(pcp=Slot.of(cp_plan.pcp), pcp_restore=Slot.of(True)))),
    )
    (rest_node,) = builder.emit_logical_nodes(stage=stage, requests=requests, layer_idx=layer_idx)
    return (*ag_nodes, rest_node), restored


def _bind_dcp_alltoall(node: SsaOpSpec) -> SsaOpSpec:
    """Bind one HCCL buffer and its off-rank fraction from the actual SSA input."""
    if node.semantic_kind != OpKind.ALLTOALL.value:
        return node
    source, = node.logical_inputs
    received, = node.logical_outputs
    ranks = node.sharding.comm_group_size.value
    if (ranks < 2 or source.logical_bytes % ranks or source.dtype != received.dtype
            or source.shape != received.shape or source.logical_bytes != received.logical_bytes):
        raise ModelingError(f"dcp_alltoall_invalid_buffer:{source.shape}:{received.shape}:{ranks}")
    peer = source.logical_bytes // ranks
    # The self copy belongs to the allocation but never traverses the link.
    memory = replace(
        node.execution.memory, row_bytes=Slot.of(float(peer)),
        api_bytes_per_rank=Slot.of(float(source.logical_bytes)),
    )
    return replace(
        node, sharding=replace(node.sharding, wire_bytes=Slot.of(float(peer * (ranks - 1)))),
        execution=replace(node.execution, memory=memory),
    )


def dcp_query_gather_contract(cp_plan: ContextParallelPlan) -> SsaNodeContractSpec:
    """The query gather spans just the TP factor, independent of the PCP fan-in."""
    return collective_contract_spec(
        sharding=OpShardingContract(
            group_axis=Slot.of(AxisName("dcp_tp")),
            comm_axis=Slot.of(AxisName("dcp")), collective=Slot.of("allgather"),
            comm_group_size=Slot.of(cp_plan.dcp_tp_gather), tp=Slot.of(cp_plan.dcp_tp_gather),
            dcp_degree=Slot.of(cp_plan.dcp), dcp_q_replicate=Slot.of(False),
        ),
        expansion_mode=cp_plan.hccl_op_expansion_mode,
        collective_op="allgather", source_tag="dcp_query_gather",
    )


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

    cur = q
    builder = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer_idx, role=role, stage=stage,
        requests=requests, replica=replica, capture_intent=Slot.of(capture_intent),
    )
    if exchange_mode == CommKind.ALLTOALL.value:
        cur = builder.collective(
            cur, kind="alltoall", axis="dcp", group_size=a2a_degree, dim=0,
            received_extent=Slot.of(cur.layout.shape[0]), name="dcp_query_alltoall",
            stream=stream, capture=capture,
        )
        sharding = OpShardingContract(
            group_axis=Slot.of(AxisName("dcp_a2a")), comm_axis=Slot.of(AxisName("dcp")),
            collective=Slot.of("alltoall"), comm_group_size=Slot.of(a2a_degree),
            dcp_degree=Slot.of(cp_plan.dcp), tp=Slot.of(cp_plan.dcp_tp_gather),
            dp=Slot.of(cp_plan.dcp_dp_width), dcp_q_replicate=Slot.of(False),
        )
        builder.configure_node(
            cur,
            collective_contract_spec(
                sharding=sharding, expansion_mode=cp_plan.hccl_op_expansion_mode,
                collective_op="alltoall", source_tag="dcp_query_alltoall",
            ),
        )
    else:
        if cp_plan.dcp_tp_gather > 1:
            cur = builder.collective(
                cur, kind="allgather", axis="dcp", group_size=cp_plan.dcp_tp_gather,
                dim=1 if len(cur.layout.shape) >= 2 else 0,
                name="dcp_query_allgather", stream=stream, capture=capture,
            )
            builder.configure_node(cur, dcp_query_gather_contract(cp_plan))
        if cp_plan.dcp_dp_width > 1:
            cur = builder.collective(
                cur, kind="allgather", axis="dp", group_size=cp_plan.dcp_dp_width, dim=0,
                name="dcp_dp_query_allgather", stream=stream, capture=capture,
            )
            builder.configure_node(
                cur,
                collective_contract_spec(
                    sharding=OpShardingContract(
                        group_axis=Slot.of(AxisName("dcp_dp")),
                        comm_axis=Slot.of(AxisName("dcp")), collective=Slot.of("allgather"),
                        comm_group_size=Slot.of(cp_plan.dcp_dp_width),
                        dp=Slot.of(cp_plan.dcp_dp_width),
                        dcp_degree=Slot.of(cp_plan.dcp), dcp_q_replicate=Slot.of(False),
                    ),
                    expansion_mode=cp_plan.hccl_op_expansion_mode,
                    collective_op="allgather", source_tag="dcp_query_gather",
                ),
            )

    emitted = builder.emit_logical_nodes(
        stage=stage, requests=requests, layer_idx=layer_idx, configure=_bind_dcp_alltoall,
    )
    if explain is not None:
        for node in emitted:
            explain.add_node(
                f"op:{node.op_id}", "logical_op", f"L{layer_idx} DCP query exchange ({node.semantic_kind})",
                (("dcp", str(cp_plan.dcp)), ("mode", exchange_mode)),
            )
            explain.link("policy:parallel", f"op:{node.op_id}", "emits_dcp_query_exchange")
    return emitted, cur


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
        builder.configure_node(
            remapped,
            SsaNodeContractSpec(
                sharding_override=Slot.of(OpShardingContract(
                    dcp_degree=Slot.of(cp_plan.dcp), cp_interleave=Slot.of(cp_plan.cp_interleave),
                )),
                lowering=Slot.of(_kernel_symbol_lowering("_remap_sort")),
            ),
        )
        return builder.emit_logical_nodes(stage=stage, requests=requests, layer_idx=layer_idx), remapped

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
    builder.configure_node(packed, SsaNodeContractSpec(lowering=Slot.of(_kernel_symbol_lowering("_pack_candidates"))))
    tile_outputs: list[TensorValue] = []
    tile_rows = (rows + tiles - 1) // tiles
    tile_sharding = OpShardingContract(
        group_axis=Slot.of(AxisName("dcp")), comm_axis=Slot.of(AxisName("dcp")),
        collective=Slot.of("allgather"), comm_group_size=Slot.of(cp_plan.dcp),
        dcp_degree=Slot.of(cp_plan.dcp), cp_interleave=Slot.of(cp_plan.cp_interleave),
    )
    tile_contract = collective_contract_spec(
        sharding=tile_sharding, expansion_mode=cp_plan.hccl_op_expansion_mode,
        collective_op="allgather", source_tag="sharded_indexer.allgather_candidates",
    )
    for tile_idx in range(tiles):
        start = tile_idx * tile_rows
        length = min(tile_rows, max(0, rows - start))
        if length <= 0:
            break
        tile_slice = packed if tiles == 1 else builder.narrow(packed, axis=0, start=start, length=length)
        ag_val = builder.collective(
            tile_slice, kind="allgather", axis="dcp", group_size=cp_plan.dcp, dim=1,
            name=f"dcp_sharded_indexer_allgather_t{tile_idx}", capture=capture,
        )
        builder.configure_node(ag_val, tile_contract)
        tile_outputs.append(ag_val)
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
    builder.configure_node(
        merged,
        SsaNodeContractSpec(
            sharding_override=Slot.of(OpShardingContract(dcp_degree=Slot.of(cp_plan.dcp))),
            lowering=Slot.of(_kernel_symbol_lowering(merge_sym)),
        ),
    )
    out_nodes = builder.emit_logical_nodes(stage=stage, requests=requests, layer_idx=layer_idx)
    if explain is not None:
        merge_op_id = merged.producer
        explain.add_node(
            f"op:{merge_op_id}", "logical_op",
            f"L{layer_idx} sharded DCP indexer ({merge_sym}, tiles={len(tile_outputs)})",
            (("dcp", str(cp_plan.dcp)), ("tiles", str(len(tile_outputs))), ("fused_sort", str(fused))),
        )
        explain.link("policy:parallel", f"op:{merge_op_id}", "emits_sfa_dcp_sharded_indexer")
    return out_nodes, merged


def _dcp_pack_inputs(
    attn_out: TensorValue, lse: TensorValue, softmax_sum: Slot[TensorValue],
) -> tuple[tuple[PortName, TensorValue], ...]:
    """Pair each head with statistics from the same attention invocation."""
    shape = attn_out.layout.shape
    if lse.dtype != DTypeCode.FP32 or lse.layout.shape != shape[:2]:
        raise ModelingError(f"dcp_lse_geometry_mismatch:{shape}:{lse.layout.shape}:{lse.dtype}")
    statistic = AttentionStatistic.MAX if softmax_sum.present else AttentionStatistic.LSE
    if lse.producer != attn_out.producer or lse.output != statistic:
        raise ModelingError(f"dcp_statistic_binding:{statistic}:{lse.producer}:{lse.output}")
    pack_inputs: tuple[tuple[PortName, TensorValue], ...] = (
        (PortName("x"), attn_out),
        (PortName(statistic.value), lse),
    )
    if softmax_sum.present:
        total = softmax_sum.value
        if total.dtype != DTypeCode.FP32 or total.layout.shape != lse.layout.shape:
            raise ModelingError(f"dcp_softmax_sum_geometry_mismatch:{total.layout.shape}:{total.dtype}")
        if total.producer != attn_out.producer or total.output != AttentionStatistic.SUM:
            raise ModelingError(f"dcp_statistic_binding:softmax_sum:{total.producer}:{total.output}")
        pack_inputs += ((PortName(AttentionStatistic.SUM.value), total),)
    return pack_inputs


def _dcp_pack_kernel(fast: bool, rows: int, heads: int, width: int) -> str:
    """Bound the payload and statistics vectors independently."""
    if not fast:
        return "_pack_dcp_output_lse_kernel"
    if max(heads * (width // 2), rows * heads) > _FULL_PACK_VECTOR_ELEMENTS:
        return "_pack_token_peer_tiled"
    return "_pack_t1_peer" if rows == 1 else "_pack_token_peer"


def emit_dcp_output_exchange_and_lse_merge(
    attn_out: TensorValue, *, cp_plan: ContextParallelPlan, local_heads: int, layer_idx: int,
    lse: TensorValue, softmax_sum: Slot[TensorValue] = EMPTY_SLOT,
    prefix: str, stage: int, role: LogicalRole, requests: tuple[str, ...], replica: int,
    capture_intent: CaptureIntentSpec, capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
    current_rows: int = 0, stream: str = "", explain: ExplainAccumulator | None = None,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit DCP pack -> AllToAll / PCP AllGather -> fused ``dcp_lse_merge`` (+ cast)."""
    if not cp_plan.dcp_active or cp_plan.dcp <= 1:
        return (), attn_out
    shape = attn_out.layout.shape
    if len(shape) != 3 or attn_out.dtype not in {DTypeCode.BF16, DTypeCode.FP16, DTypeCode.FP32}:
        raise ModelingError(f"dcp_output_geometry_mismatch:{shape}:{attn_out.dtype}")
    tokens, heads, v_dim = shape
    if tokens == 0:
        return (), attn_out
    # TP gathers heads, DP gathers tokens. PCP contributes KV partitions
    # through a subsequent AllGather and never enlarges the AllToAll buffer.
    a2a_degree = cp_plan.dcp_tp_gather * cp_plan.dcp_dp_width
    if min(cp_plan.dcp_tp_gather, cp_plan.dcp_dp_width) < 1 or a2a_degree * cp_plan.pcp_factor != cp_plan.dcp:
        raise ModelingError(f"dcp_output_partition_mismatch:{cp_plan.dcp}:{a2a_degree}:{cp_plan.pcp_factor}")
    eff_heads, head_tail = divmod(heads, cp_plan.dcp_tp_gather)
    rows, token_tail = divmod(tokens, cp_plan.dcp_dp_width)
    if head_tail or eff_heads != local_heads or eff_heads < 1 or v_dim < 1:
        raise ModelingError(f"dcp_output_head_partition:{shape}:{local_heads}:{cp_plan.dcp_tp_gather}")
    if token_tail or rows < 1:
        raise ModelingError(f"dcp_output_token_partition:{tokens}:{cp_plan.dcp_dp_width}")
    act_code, act_str = attn_out.dtype, attn_out.dtype.value
    elem_bytes = int(dtype_bytes(act_str))
    fast = is_fast_sfa_dcp_exchange(
        pcp_factor=cp_plan.pcp_factor, dp_width=cp_plan.dcp_dp_width, tp_gather=cp_plan.dcp_tp_gather,
        local_heads=eff_heads, v_dim=v_dim, act_dtype=act_str, defer_combine=current_rows > 0,
    )
    lse_wire = FAST_LSE_WIRE_BYTES if (fast or elem_bytes == FP32_BYTES) else GENERIC_LSE_WIRE_BYTES
    pack_kernel = _dcp_pack_kernel(fast, rows, eff_heads, v_dim)
    merge_out_dtype = DTypeCode.FP32 if fast else act_code
    merge_kernel = "_fused_merge_kernel" if fast else "_fused_dcp_lse_combine_kernel"
    need_cast = fast and act_code != DTypeCode.FP32

    builder = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer_idx, role=role, stage=stage,
        requests=requests, replica=replica, capture_intent=Slot.of(capture_intent),
    )
    pack_inputs = _dcp_pack_inputs(attn_out, lse, softmax_sum)
    packed_dtype = DTypeCode.INT32 if fast else act_code
    packed_shape = (
        (a2a_degree, rows * eff_heads * (v_dim // 2 + 1)) if fast
        else (a2a_degree, eff_heads, rows, v_dim + lse_wire // elem_bytes)
    )
    (packed,) = builder.native_vector(
        pack_inputs, family=OpFamilyId("elementwise"),
        output_dtype=Slot.of(packed_dtype), name="dcp_output_pack", stream=stream, capture=capture,
        native_call=Slot.of(NativeCallDeclaration(outputs=(
            TensorGeometry(PortName("output"), Slot.of(packed_dtype), Slot.of(packed_shape)),
        ))),
    )
    builder.configure_node(packed, SsaNodeContractSpec(lowering=Slot.of(_kernel_symbol_lowering(pack_kernel))))
    cur = packed
    if a2a_degree > 1:
        cur = builder.collective(
            cur, kind="alltoall", axis="dcp", group_size=a2a_degree, dim=0,
            received_extent=Slot.of(a2a_degree), name="dcp_output_alltoall", stream=stream, capture=capture,
        )
        builder.configure_node(
            cur,
            collective_contract_spec(
                sharding=OpShardingContract(
                    group_axis=Slot.of(AxisName("dcp_a2a")), comm_axis=Slot.of(AxisName("dcp")),
                    collective=Slot.of("alltoall"), comm_group_size=Slot.of(a2a_degree),
                    dcp_degree=Slot.of(cp_plan.dcp), tp=Slot.of(cp_plan.dcp_tp_gather),
                    dp=Slot.of(cp_plan.dcp_dp_width), pcp=Slot.of(cp_plan.pcp_factor),
                ),
                expansion_mode=cp_plan.hccl_op_expansion_mode,
                collective_op="alltoall", source_tag="sfa_dcp_exchange" if fast else "dcp_a2a_fused",
            ),
        )
    if cp_plan.pcp_factor > 1:
        cur = builder.collective(
            cur, kind="allgather", axis="pcp", group_size=cp_plan.pcp_factor, dim=0,
            name="dcp_pcp_allgather", stream=stream, capture=capture,
        )
        builder.configure_node(
            cur,
            collective_contract_spec(
                sharding=OpShardingContract(
                    group_axis=Slot.of(AxisName("dcp_pcp")), comm_axis=Slot.of(AxisName("dcp")),
                    collective=Slot.of("allgather"), comm_group_size=Slot.of(cp_plan.pcp_factor),
                    pcp=Slot.of(cp_plan.pcp_factor), dcp_degree=Slot.of(cp_plan.dcp),
                ),
                expansion_mode=cp_plan.hccl_op_expansion_mode,
                collective_op="allgather", source_tag="dcp_pcp_exchange",
            ),
        )
    merge_out_shape = (rows, eff_heads, v_dim)
    (merged,) = builder.native_vector(
        ((PortName("x"), cur),), family=OpFamilyId("attention_merge"),
        output_dtype=Slot.of(merge_out_dtype),
        native_call=Slot.of(NativeCallDeclaration(outputs=(
            TensorGeometry(PortName("output"), Slot.of(merge_out_dtype), Slot.of(merge_out_shape)),
        ))),
        name="dcp_lse_merge", stream=stream, capture=capture,
    )
    merge_params = DcpLseMergeParams(cp_plan.dcp, eff_heads, current_rows, fast)
    merge_sharding = OpShardingContract(
        cp=Slot.of(cp_plan.dcp), dcp_degree=Slot.of(cp_plan.dcp), cp_interleave=Slot.of(cp_plan.cp_interleave),
    )
    builder.configure_node(
        merged,
        SsaNodeContractSpec(
            sharding_override=Slot.of(merge_sharding),
            quant_override=Slot.of(OpQuantContract(output_format=Slot.of(op_enums.parse_numeric_format(merge_out_dtype.value)))),
            clear_native_implementation=True,
            lowering=Slot.of(_kernel_symbol_lowering(merge_kernel)),
            kernels_override=Slot.of(KernelExecutionDeclarations(dcp_lse_merge=Slot.of(merge_params))),
        ),
    )
    if need_cast:
        final_val = builder.vector_ssa(
            (vector_cast("y", "x", merge_out_shape, DTypeCode.FP32, parse_dtype_code(act_str)),),
            {PortName("x"): merged}, name="dcp_lse_merge_cast", family=OpFamilyId("cast"),
            stream=stream, capture=capture,
        )
        builder.configure_node(
            final_val,
            SsaNodeContractSpec(
                sharding_override=Slot.of(merge_sharding),
                quant_override=Slot.of(OpQuantContract(
                    input_format=Slot.of(DTypeCode.FP32),
                    output_format=Slot.of(op_enums.parse_numeric_format(act_str)),
                )),
                clear_native_implementation=True,
                lowering=Slot.of(OpLoweringContract(native_kinds=(SymbolName("Cast"),))),
            ),
        )
    else:
        final_val = merged
    out_nodes = builder.emit_logical_nodes(
        stage=stage, requests=requests, layer_idx=layer_idx, configure=_bind_dcp_alltoall,
    )
    if explain is not None:
        merge_node_id = merged.producer
        explain.add_node(
            f"op:{merge_node_id}", "logical_op",
            f"L{layer_idx} DCP LSE merge ({merge_kernel}, dcp={cp_plan.dcp})",
            (("dcp", str(cp_plan.dcp)), ("exchange", cp_plan.output_exchange_kind), ("fast_lse", str(fast))),
        )
        explain.link("policy:parallel", f"op:{merge_node_id}", "emits_dcp_lse_merge")
    return out_nodes, final_val


def emit_cp_pre_attn(
    rctx: ReplicaBuildContext, x: TensorValue, *, cp_plan: ContextParallelPlan,
    layer_plan: LayerPlan | None, layer_idx: int, prefix: str, stage: int,
    capture: Slot[PhysicalCaptureDeclaration], explain: ExplainAccumulator | None,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Exchange a materialized DCP query before the local attention operation."""
    nodes: list[LogicalOpNode] = []
    cur = x
    is_kv_attn = layer_plan is None or layer_plan.attention in {LayerAttention.MLA, LayerAttention.GQA}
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
    "collective_contract_spec",
    "collective_execution_components",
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
    "prepare_pcp_output_weight",
    "sharded_candidate_allgather_tiles",
    "sharded_fused_sort_eligible",
    "sharded_indexer_tile_rows",
]
