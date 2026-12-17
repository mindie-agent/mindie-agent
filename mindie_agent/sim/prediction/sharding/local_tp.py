# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Local-TP rank group resolution and pure SSA projection sharding rewrites.

[Role] Validate Local-TP groups and rewrite projection collectives across
  local tensor-parallel domains on pure SSA ``LogicalOpNode`` graphs via
  ``TensorShardingSpec`` forward derivation and ``ir/graph_rewriter.py``.
[Invariants] Conserves rank-group membership, SSA port contracts, and exact
  communication volumes.
[Timeouts & Locks] Pure graph rewrite; no I/O or locks.
[Side-Effect Policy] Pure transformation.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, NamedTuple, Protocol, runtime_checkable

from mindie_agent.sim.catalog.ops import W4A16_DEQUANT_OPS_PER_WEIGHT, W4A16_WEIGHT_FORMATS
from mindie_agent.sim.catalog.projection_placement import (
    ROLE_ATTENTION_INPUT,
    ROLE_DENSE_MLP_DOWN,
    ROLE_DENSE_MLP_UP,
    ROLE_DRAFT_LOGITS,
    ROLE_LINEAR_INPUT,
    ROLE_LOGITS,
    ROLE_SHARED_EXPERT_DOWN,
    ROLE_SHARED_EXPERT_UP,
    role_from_category,
    role_width,
)
from mindie_agent.sim.catalog.projection_roles import linear_parameter_metadata, parameter_node
from mindie_agent.sim.catalog.weight_terms import padded_shard_width, vocab_parallel_rows
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    NodeId,
    OpFamilyId,
    PortName,
    SymbolName,
    domain_id_text,
    parse_dtype_code,
)
from mindie_agent.sim.ir.comm_group_algebra import RankLatticeSpec, validate_fine_grained_tp_groups
from mindie_agent.sim.ir.domain_types import AxisName
from mindie_agent.sim.ir.feature_plan import EngineFeatureEssenceIR
from mindie_agent.sim.ir.graph_rewriter import (
    PortRef,
    SubgraphRewriteSession,
    build_def_use_index,
    replace_subgraph_nodes,
)
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_specs import group_quant_work
from mindie_agent.sim.ir.linear_sharding import PerLinearShardingPolicy, WidthExpr
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
    PackedProjectionSlice,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    FusionBoundaryDeclaration,
    FusionOriginScope,
    IntSpan,
    LogicalMatrixGeometry,
    LogicalOpAttributes,
    StructureMembership,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixExecutionDeclaration,
    Mc2MatrixDeclaration,
    OperandExecutionDeclaration,
    TransportExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import (
    CastConversionSpec,
    CollectiveSemantics,
    ReductionOrderKind,
    ReductionTreeSpec,
    RoundingMode,
    SaturationMode,
    VectorSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.hardware import Device, Hardware
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.parallel import (
    AxisPartition,
    ParallelSpec,
    ReshardAction,
    TensorShardingSpec,
    derive_reshard,
    expert_tp_groups,
    local_tp_groups,
)
from mindie_agent.sim.schema.runtime_contracts import Case, Software
from mindie_agent.sim.schema.workload import RequestView

from .sequence_parallel import logical_role, tensor_spec

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.topology import Topology

    _ScaleGatherKey = tuple[PortBindingRecord, str, tuple[int, ...], tuple[int, ...], tuple[int, ...], int]
    _GatherKey = tuple[int, str, tuple[str, ...], int, int, tuple[int, ...], int, int, str, str,
                       tuple[PortBindingRecord, ...], _ScaleGatherKey | None]

    class _RetargetAdapter(Protocol):
        def __call__(
            self, node: LogicalOpNode, /, *, width: int, role: str, group: tuple[int, ...], partition: str,
        ) -> LogicalOpNode: ...

LOCAL_TP_AXIS: Final = "local_tp"
ALIGN_ELEMENT: Final = 16
_VECTOR_ELEMENT_ALIGNMENT: Final = 256
ROLE_COLUMN: Final = "column"
ROLE_ROW: Final = "row"
ROLE_GROUP_A: Final = "group_pair_a"
ROLE_GROUP_B: Final = "group_pair_b"
_Partition = Literal["column", "row", "group_pair_a", "group_pair_b"]
_RETARGET_ADAPTERS: ContextVar[Mapping[str, _RetargetAdapter]] = ContextVar(
    "local_tp_retarget_adapters", default=MappingProxyType({}),
)
_COHORT_AXES: Final[frozenset[str]] = frozenset({
    "cp", "dcp", "dcp_tp", "dcp_pcp", "dcp_dp", "dcp_a2a",
    "etp", "pcp", "ep", "tp", "dp", LOCAL_TP_AXIS,
})
_MX_BLOCK_GROUP: Final = 32
_COMPOSITE_MX_PAYLOAD_DTYPE: Final[Mapping[str, str]] = MappingProxyType({
    "mxfp8": "fp8_e4m3", "mx_fp8": "fp8_e4m3", "mxfp8_e4m3": "fp8_e4m3",
    "mxfp4": "fp4", "mx_fp4": "fp4", "mxfp4_e2m1": "fp4",
})
_AGMM_CONSUMER_FAMILIES: Final[frozenset[str]] = frozenset({
    "gemm", "qkv_projection", "gate_up_projection", "projection",
})
_MMRS_PRODUCER_FAMILIES: Final[frozenset[str]] = frozenset({
    "gemm", "output_projection", "o_projection", "down_projection", "projection",
})
_FLOAT_DTYPES: Final[frozenset[str]] = frozenset({"bf16", "fp16"})
_FLOAT_DTYPE_ALIASES: Final[Mapping[str, str]] = MappingProxyType({"bfloat16": "bf16", "float16": "fp16"})
_MC2_OVERLAP_GROUP_AXES: Final[frozenset[str]] = frozenset({"tp", "local_tp"})
_GEMM_SHAPE_RANK: Final = 3
_SINGLE_CHUNK: Final = 1
_MIN_TP_WORLD: Final = 2
_LOCAL_TP_MATRIX_FAMILIES: Final[frozenset[str]] = (
    _AGMM_CONSUMER_FAMILIES | _MMRS_PRODUCER_FAMILIES | frozenset({"logits", "draft_logits", "grouped_gemm", "linear"})
)


def register_retarget_adapter(implementation: str, adapter: _RetargetAdapter) -> None:
    if not implementation or not callable(adapter):
        raise ModelingError("local_tp_retarget_adapter_invalid")
    _RETARGET_ADAPTERS.set(MappingProxyType({**_RETARGET_ADAPTERS.get(), implementation: adapter}))


def local_projection_policy(runtime: Software) -> PerLinearShardingPolicy | None:
    feature = runtime.engine_feature_essence
    essence = feature.value if feature.present else None
    if isinstance(essence, EngineFeatureEssenceIR) and any(
        part.mesh_axis == LOCAL_TP_AXIS for rule in essence.sharding.rules for part in rule.weight_partitions
    ):
        return essence.sharding
    return None


def _local_partition_width(partition: AxisPartition) -> int:
    width = partition.shard_width
    if isinstance(width, WidthExpr):
        if width.kind != "explicit":
            raise ModelingError("local_tp_requires_explicit_width")
        return width.explicit
    return width


def _rank_order(machine: Hardware) -> tuple[int, ...]:
    return tuple(sorted(int(device.rank) for device in machine.dies))


def _device_map(machine: Hardware) -> dict[int, Device]:
    return {int(device.rank): device for device in machine.dies}


def _union_components(keys: Iterable[int], edges: Iterable[tuple[int, int]]) -> tuple[tuple[int, ...], ...]:
    parent = {int(k): int(k) for k in keys}

    def find(node: int) -> int:
        root = node
        while parent[root] != root:
            root = parent[root]
        while parent[node] != root:
            parent[node], node = root, parent[node]
        return root

    for left, right in edges:
        if left in parent and right in parent:
            a, b = find(left), find(right)
            if a != b:
                parent[max(a, b)] = min(a, b)
    buckets: dict[int, list[int]] = {}
    for node in sorted(parent):
        buckets.setdefault(find(node), []).append(node)
    return tuple(tuple(sorted(items)) for _, items in sorted(buckets.items()))


def _iter_stage_groups(
    machine: Hardware, parallel: ParallelSpec, topology: Topology, stage: int, replicas: int,
    *, policy: PerLinearShardingPolicy | None = None,
) -> Iterable[tuple[int, ...]]:
    cp_spans, tp = bool(parallel.cp_spans_dp), max(1, int(parallel.tp))
    for replica in range(replicas):
        yield from topology.groups("ep", replica, stage)
        if cp_spans:
            yield from topology.groups("cp", replica, stage)
    for width in parallel.linear_sharding.widths(include_logits=False):
        yield from local_tp_groups(machine, parallel, stage=stage, width=width)
        if tp > 1 and width > tp and width % tp == 0:
            yield from local_tp_groups(machine, parallel, stage=stage, width=width // tp, stride=tp)
    if (lm_w := parallel.linear_sharding.width("logits")) > 1:
        yield from local_tp_groups(machine, parallel, stage=stage, width=lm_w, stride=tp)
    if policy is not None:
        placements = {
            (_local_partition_width(part), max(part.subgroup_stride, rule.rank_subgroup_stride))
            for rule in policy.rules for part in rule.weight_partitions if part.mesh_axis == LOCAL_TP_AXIS
        }
        for width, stride in sorted(placements):
            yield from local_tp_groups(machine, parallel, stage=stage, width=width, stride=stride)


def local_tp_cohorts(machine: Hardware, parallel: ParallelSpec) -> tuple[tuple[int, ...], ...]:
    """Connected components of the union of EP and enabled local TP groups."""
    from mindie_agent.sim.prediction.topology import Topology

    topology = Topology(machine, parallel)
    replicas = max(1, max(1, int(parallel.external_dp or 1)) * int(parallel.dp))
    edges = [
        (group[0], rank) for stage in range(max(1, int(parallel.pp)))
        for group in _iter_stage_groups(machine, parallel, topology, stage, replicas) for rank in group[1:]
    ]
    return _union_components(_rank_order(machine), edges)


def local_tp_replica_cohorts(
    machine: Hardware, parallel: ParallelSpec, *, policy: PerLinearShardingPolicy | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Projection of physical EP + DCP-DP + local-TP connected components onto DP replicas."""
    from mindie_agent.sim.prediction.topology import Topology

    topology = Topology(machine, parallel)
    dp = max(1, int(parallel.dp))
    edges: list[tuple[int, int]] = []
    for stage in range(max(1, int(parallel.pp))):
        owner = {int(rank): r for r in range(dp) for rank in topology.ranks(r, stage)}
        for group in _iter_stage_groups(machine, parallel, topology, stage, dp, policy=policy):
            reps = [owner[int(rk)] for rk in group if int(rk) in owner]
            if reps:
                edges.extend((reps[0], rep) for rep in reps[1:])
    return _union_components(range(dp), edges)


def _validate_stage_groups(
    hardware: Hardware, parallel: ParallelSpec, devices: Mapping[int, Device], expected: set[int],
    *, width: int, stride: int = 1,
) -> None:
    seen: set[int] = set()
    for stage in range(max(1, int(parallel.pp))):
        groups = local_tp_groups(hardware, parallel, stage=stage, width=width, stride=stride)
        stage_ranks = [rank for group in groups for rank in group]
        if len(stage_ranks) != len(set(stage_ranks)):
            raise ModelingError("local_tp_rank_in_multiple_groups")
        for group in groups:
            if len({devices[rank].resource_signature for rank in group}) > 1:
                raise ModelingError("local_tp_group_spans_heterogeneous_devices")
            if len({int(devices[rank].node) for rank in group}) > 1:
                raise ModelingError("local_tp_group_spans_nodes")
        seen.update(stage_ranks)
    if not expected <= seen:
        raise ModelingError("local_tp_group_coverage_incomplete")


def validate_local_projection_tp(case: Case) -> None:
    """Validate the declared local widths against physical rank ownership."""
    _validate_local_projection_placement(case.machine, case.runtime.parallel)


def _validate_local_projection_placement(hardware: Hardware, parallel: ParallelSpec) -> None:
    widths = parallel.linear_sharding.widths()
    if not widths:
        return
    for width in widths:
        validate_fine_grained_tp_groups(parallel.rank_lattice, width)
    dp, tp = max(1, int(parallel.dp)), max(1, int(parallel.tp))
    lane_plane, ranks_per_node = dp * tp, max(1, hardware.ranks_per_node)
    hardware.validate_placement(parallel)
    devices = _device_map(hardware)
    declared = {int(device.rank) for device in hardware.dies}
    from mindie_agent.sim.prediction.topology import Topology

    topology = Topology(hardware, parallel)
    ext_dp = max(1, parallel.external_dp)
    expected = {
        rank for replica in range(max(1, ext_dp * dp))
        for stage in range(max(1, int(parallel.pp)))
        for rank in topology.ranks(replica, stage)
    }
    if not expected <= declared:
        raise ModelingError("local_tp_physical_rank_missing")
    for width in widths:
        if width > ranks_per_node:
            raise ModelingError(f"local_tp_width_exceeds_ranks_per_node:{width}>{ranks_per_node}")
        if width > lane_plane:
            raise ModelingError(f"local_tp_width_exceeds_lane_plane:{width}>{lane_plane}")
        if dp % width != 0:
            raise ModelingError(f"local_tp_width_not_divisor_of_dp:{width}!|{dp}")
    for width in parallel.linear_sharding.widths(include_logits=False):
        if tp > 1 and width > tp and width % tp != 0:
            raise ModelingError(f"local_tp_width_not_multiple_of_tp:{width}%{tp}")
        _validate_stage_groups(hardware, parallel, devices, expected, width=width)
    lm_w = parallel.linear_sharding.width("logits")
    if lm_w > 1:
        _validate_stage_groups(hardware, parallel, devices, expected, width=lm_w, stride=tp)


def local_tp_spans_dp(parallel: ParallelSpec) -> bool:
    """True when an enabled local width or DP-cohort DCP crosses a DP boundary."""
    tp = max(1, int(parallel.tp or 1))
    if int(parallel.dp) <= 1:
        return False
    if bool(parallel.cp_spans_dp) or parallel.linear_sharding.width("logits") > 1:
        return True
    return any(width > tp for width in parallel.linear_sharding.widths(include_logits=False))


def rank_zero_graph_reuse(parallel: ParallelSpec, replicas: int, has_device_group: bool) -> bool:
    """Rank-zero graph reuse remains valid only without cross-DP groups."""
    ep_tp_w = max(1, int(parallel.tp) // max(1, int(parallel.etp or 1)))
    ep_spans_pcp = int(parallel.pcp) > 1 and int(parallel.ep) > int(parallel.dp) * ep_tp_w
    ep_intra_w = ep_tp_w * int(parallel.pcp) if ep_spans_pcp else ep_tp_w
    ep_spans_dp = bool(parallel.ep_spans_dp) or (int(parallel.ep) > ep_intra_w)
    return (
        int(replicas) > 1 and not has_device_group and not ep_spans_dp
        and not bool(parallel.cp_spans_dp) and not local_tp_spans_dp(parallel)
    )


def collective_requires_cohort_logical(node: LogicalOpNode, topology: Topology) -> bool:
    """True when the SSA collective node's actual group spans more than one DP replica."""
    sharding, parallel = node.sharding, topology.parallel
    stage = sharding.source_stage.value_or(node.stage)
    replicas = max(1, max(1, int(parallel.external_dp or 1)) * int(parallel.dp))
    owner = {rank: replica for replica in range(replicas) for rank in topology.ranks(replica, stage)}
    axis = sharding.group_axis.value.value if sharding.group_axis.present else "tp"
    if axis not in _COHORT_AXES:
        return False
    occurrence = node.execution.lowering.occurrence
    replica = occurrence.value.replica.value_or(0) if occurrence.present else 0
    if sharding.group_ranks:
        groups: tuple[tuple[int, ...], ...] = (sharding.group_ranks,)
    elif axis == "etp":
        groups = expert_tp_groups(topology, replica=replica, stage=stage)
    else:
        groups = topology.groups(axis, replica, stage, sharding=sharding)
    for group in groups:
        owners = {owner[rank] for rank in group if rank in owner}
        if len(owners) > 1:
            return True
    return False


def _width(runtime: Software, role: str) -> int:
    return role_width(role, runtime.parallel)


def _validate_vocab_group_placement(
    hardware: Hardware, parallel: ParallelSpec, *, width: int, stride: int,
) -> None:
    """Validate node-local group membership and placement for a vocab fine-grained axis."""
    validate_fine_grained_tp_groups(parallel.rank_lattice, width)
    dp, tp = max(1, int(parallel.dp)), max(1, int(parallel.tp))
    lane_plane, ranks_per_node = dp * tp, max(1, hardware.ranks_per_node)
    if width > ranks_per_node:
        raise ModelingError(f"local_tp_width_exceeds_ranks_per_node:{width}>{ranks_per_node}")
    if width > lane_plane:
        raise ModelingError(f"local_tp_width_exceeds_lane_plane:{width}>{lane_plane}")
    if dp % width != 0:
        raise ModelingError(f"vocab_tp_width_must_divide_dp:{width}:{dp}")
    hardware.validate_placement(parallel)
    devices = _device_map(hardware)
    declared = {int(device.rank) for device in hardware.dies}
    from mindie_agent.sim.prediction.topology import Topology

    topology = Topology(hardware, parallel)
    ext_dp = max(1, parallel.external_dp)
    expected = {
        rank for replica in range(max(1, ext_dp * dp))
        for stage in range(max(1, int(parallel.pp)))
        for rank in topology.ranks(replica, stage)
    }
    if not expected <= declared:
        raise ModelingError("local_tp_physical_rank_missing")
    _validate_stage_groups(hardware, parallel, devices, expected, width=width, stride=stride)


VocabParallelMode = Literal["replicated", "standard", "fine_grained"]


@dataclass(frozen=True, slots=True)
class VocabParallelPlan:
    """Independent vocabulary shard layout and collective plan for ``embedding`` or ``lm_head``."""

    mode: VocabParallelMode
    scope: Literal["embedding", "lmhead"]
    module_prefix: str
    fg_factor: int
    tp_width: int
    shard_world_size: int
    stride: int
    token_exchange_group_size: int = 1
    output_reduce_tp_size: int = 1
    output_gather_tp_size: int = 1


def resolve_lm_head_fg_factor(
    p_head: int, p_tp: int, *, dp: int, lattice: RankLatticeSpec | None = None,
) -> int:
    """Validate and compute the fine-grained subdivision factor ``fg = P_head / P_tp``."""
    if type(p_head) is not int or p_head < 1:
        raise ModelingError(f"lmhead_tp_width_invalid:{p_head}")
    if type(p_tp) is not int or p_tp < 1:
        raise ModelingError(f"tp_width_invalid:{p_tp}")
    if p_head < p_tp or p_head % p_tp != 0:
        raise ModelingError(f"lmhead_tp_not_divisible_by_tp:{p_head}%{p_tp}")
    fg = p_head // p_tp
    if fg > 1:
        if type(dp) is not int or dp < fg or dp % fg != 0:
            raise ModelingError(f"vocab_tp_width_must_divide_dp:{fg}:{dp}")
        if lattice is not None:
            validate_fine_grained_tp_groups(lattice, fg)
    return fg


def _raw_scoped_vocab_width(runtime: Software, scope: Literal["embedding", "lmhead"]) -> int:
    p = runtime.parallel
    sharding = runtime.sharding_overrides
    width = sharding.embed_tp_size if scope == "embedding" else sharding.lmhead_tp_size
    if not width and sharding.scoped_tp_config.present:
        scoped = sharding.scoped_tp_config.value
        width = scoped.embed_tp_size if scope == "embedding" else scoped.lmhead_tp_size
    if not width and runtime.spine_contract.present:
        req = runtime.spine_contract.value.requested_options
        if req.stack_extra_config.present and req.stack_extra_config.value.scoped_tp_config.present:
            scoped = req.stack_extra_config.value.scoped_tp_config.value
            width = scoped.embed_tp_size if scope == "embedding" else scoped.lmhead_tp_size
    if not width:
        if scope == "lmhead" and p.tp == 1 and runtime.stack_context.target_arch == "A2":
            width = _width(runtime, ROLE_LOGITS)
        else:
            width = 1
    if type(width) is not int or width < 1:
        raise ModelingError(f"vocab_tp_width_invalid:{scope}:{width}")
    return width


def vocab_tp_width(
    runtime: Software, *, scope: Literal["embedding", "lmhead"] = "lmhead", embedding: bool = False,
) -> int:
    """Resolve the independent vocabulary group across DP ranks."""
    if embedding:
        scope = "embedding"
    p = runtime.parallel
    width = _raw_scoped_vocab_width(runtime, scope)
    if width == 1:
        return 1
    if p.dp % width:
        raise ModelingError(f"vocab_tp_width_must_divide_dp:{width}:{p.dp}")
    validate_fine_grained_tp_groups(p.rank_lattice, width)
    return width


def resolve_vocab_parallel_plan(
    runtime: Software,
    *,
    scope: Literal["embedding", "lmhead"],
    module_prefix: str | None = None,
    disable_tp: bool = False,
    model: ModelSpec | None = None,
    machine: Hardware | None = None,
    total_head_tp: int | None = None,
    model_scope: Literal["target", "draft"] = "target",
) -> VocabParallelPlan:
    """Resolve ``embedding`` or ``lm_head`` sharding strictly by prefix, scope, and parallel groups."""
    p = runtime.parallel
    tp = max(1, int(p.tp))
    prefix = ("model.embed_tokens" if scope == "embedding" else "lm_head") if module_prefix is None else module_prefix
    if disable_tp:
        return VocabParallelPlan(
            mode="replicated", scope=scope, module_prefix=prefix,
            fg_factor=1, tp_width=1, shard_world_size=1, stride=1,
        )
    is_token_embedding = scope == "embedding" and "embed_tokens" in prefix
    is_lm_head = scope == "lmhead" and "head" in prefix
    fg = 1
    if is_token_embedding:
        fg = vocab_tp_width(runtime, scope="embedding")
    elif is_lm_head:
        if total_head_tp is not None:
            fg = resolve_lm_head_fg_factor(total_head_tp, tp, dp=int(p.dp), lattice=p.rank_lattice)
        else:
            fg = vocab_tp_width(runtime, scope="lmhead")
    if (
        model is not None
        and model.tie_word_embeddings
        and p.pp == 1
        and not model.is_standalone_draft
        and model_scope != "draft"
        and (is_token_embedding or is_lm_head)
    ):
        other_scope: Literal["embedding", "lmhead"] = "lmhead" if scope == "embedding" else "embedding"
        other_fg = vocab_tp_width(runtime, scope=other_scope)
        if fg != other_fg:
            embed_fg = fg if scope == "embedding" else other_fg
            lmhead_fg = other_fg if scope == "embedding" else fg
            raise ModelingError(f"tied_word_embeddings_vocab_tp_mismatch:embed={embed_fg}:lmhead={lmhead_fg}")
    if fg > 1 and machine is not None and machine.dies:
        _validate_vocab_group_placement(machine, p, width=fg, stride=tp)
    if fg > 1:
        shard_world = fg * tp
        if is_token_embedding:
            return VocabParallelPlan(
                mode="fine_grained", scope=scope, module_prefix=prefix,
                fg_factor=fg, tp_width=tp, shard_world_size=shard_world, stride=tp,
                token_exchange_group_size=fg,
                output_reduce_tp_size=tp if tp > 1 else 1,
                output_gather_tp_size=1,
            )
        return VocabParallelPlan(
            mode="fine_grained", scope=scope, module_prefix=prefix,
            fg_factor=fg, tp_width=tp, shard_world_size=shard_world, stride=tp,
            token_exchange_group_size=1,
            output_reduce_tp_size=1,
            output_gather_tp_size=tp if tp > 1 else 1,
        )
    return VocabParallelPlan(
        mode="standard", scope=scope, module_prefix=prefix,
        fg_factor=1, tp_width=tp, shard_world_size=tp, stride=1,
        token_exchange_group_size=1,
        output_reduce_tp_size=tp if (scope == "embedding" and tp > 1) else 1,
        output_gather_tp_size=tp if (scope == "lmhead" and tp > 1) else 1,
    )


def _storage_tensor_spec(
    name: str, shape: tuple[int, ...], dtype: DTypeCode, *, storage_shape: tuple[int, ...],
) -> TensorSpec:
    eb = dtype_bytes(dtype.value)
    nbytes = max(int(round(math.prod(shape) * eb)) if shape else 0, int(round(math.prod(storage_shape) * eb)) if storage_shape else 0)
    return TensorSpec(name, shape, dtype, nbytes)


def _node_deps(node: LogicalOpNode) -> tuple[str, ...]:
    return tuple(dict.fromkeys((*node.data_deps, *node.control_deps), False))


def _layer_scope_logical(node: LogicalOpNode) -> op_enums.CaptureProducerScope:
    if node.role == "draft":
        return "draft"
    return node.capture.value.producer_scope if node.capture.present else ""


def _category_logical(node: LogicalOpNode) -> str:
    matrix = node.execution.matrix.value_or(MatrixExecutionDeclaration())
    return domain_id_text(matrix.quant_category)


def _node_matrix_dims(node: LogicalOpNode) -> tuple[int, int, int] | None:
    if node.logical_attrs.matrix_geometry.present:
        geo = node.logical_attrs.matrix_geometry.value
        return int(geo.m), int(geo.n), int(geo.k)
    if node.execution.matrix.present and node.execution.matrix.value.matrix_shape.present:
        shp = node.execution.matrix.value.matrix_shape.value
        if len(shp) == _GEMM_SHAPE_RANK:
            return int(shp[0]), int(shp[1]), int(shp[2])
    return None


def _require_matrix_dims(node: LogicalOpNode) -> tuple[int, int, int]:
    dims = _node_matrix_dims(node)
    if dims is None:
        raise ModelingError(f"local_tp_matrix_geometry_missing:{node.op_id}")
    return dims


def _apply_rewrite(
    seq: tuple[LogicalOpNode, ...], matched: Sequence[NodeId], replacements: Sequence[LogicalOpNode],
    redirects: Mapping[PortRef, PortRef],
) -> tuple[LogicalOpNode, ...]:
    return replace_subgraph_nodes(seq, matched, replacements, redirects, preserve_shape=False, preserve_dtype=False)[0]


def _node_output_shape(node: LogicalOpNode) -> tuple[int, ...]:
    if node.ports.output_layout.present and node.ports.output_layout.value.storage_shape.present:
        return node.ports.output_layout.value.storage_shape.value
    return node.logical_outputs[0].shape if node.logical_outputs else node.ports.output_shape.value_or(())


def _node_primary_dtype(node: LogicalOpNode) -> str:
    if node.logical_outputs:
        return node.logical_outputs[0].dtype.value
    if node.logical_inputs:
        return node.logical_inputs[0].dtype.value
    if node.logical_attrs.comm_dtype.present:
        return node.logical_attrs.comm_dtype.value.value
    if node.quant.output_format.present:
        return node.quant.output_format.text_or("")
    raise ModelingError(f"local_tp_node_dtype_missing:{node.op_id}")


def _node_activation_dtype(node: LogicalOpNode) -> str:
    if node.quant.activation_format.present:
        return node.quant.activation_format.value.value
    return node.logical_inputs[0].dtype.value if node.logical_inputs else _node_primary_dtype(node)


def _node_output_dtype(node: LogicalOpNode) -> str:
    if (out_fmt := node.quant.output_format.text_or("")):
        return out_fmt
    return node.quant.output_dtype.value.value if node.quant.output_dtype.present else _node_primary_dtype(node)


def _draft_proposal_head(node: LogicalOpNode) -> bool:
    """Recognize the direct draft vocabulary projection by its published port."""
    return (
        node.semantic_kind == "gemm" and node.role == "draft" and node.speculative_role == Slot.of("draft_step")
        and node.is_component_exit and node.ports.primary_output == Slot.of(PortName("proposals"))
    )


def _is_vocab_logits_exit(node: LogicalOpNode) -> bool:
    return _draft_proposal_head(node) or (node.semantic_kind == "logits" and node.execution.token_work.vocab_size.present)


_FFN_ROLE_MAP: Final[Mapping[tuple[str, str], str]] = MappingProxyType({
    ("gate_up", "dense_mlp"): ROLE_DENSE_MLP_UP, ("down", "dense_mlp"): ROLE_DENSE_MLP_DOWN,
    ("gate_up", "shared_expert"): ROLE_SHARED_EXPERT_UP, ("down", "shared_expert"): ROLE_SHARED_EXPERT_DOWN,
})


def _role_logical(node: LogicalOpNode) -> str:
    if _draft_proposal_head(node):
        return ROLE_DRAFT_LOGITS
    if (mapped := _FFN_ROLE_MAP.get((node.execution.moe.ffn_role.text_or(""), node.execution.moe.ffn_category.text_or("")))) is not None:
        return mapped
    lr = domain_id_text(node.execution.lowering.linear_role)
    role = role_from_category(_category_logical(node) or lr) or lr
    return "" if role in {ROLE_LOGITS, ROLE_DRAFT_LOGITS} and _node_matrix_dims(node) is None else role


def _partition_kind_logical(role: str, node: LogicalOpNode) -> _Partition:
    cat = _category_logical(node).lower()
    if cat == "mla.o_a":
        return ROLE_GROUP_A
    if cat == "mla.o_b":
        return ROLE_GROUP_B
    return ROLE_ROW if role in {"attention_output", "linear_output", ROLE_DENSE_MLP_DOWN, ROLE_SHARED_EXPERT_DOWN} else ROLE_COLUMN


def _is_draft_scope_logical(node: LogicalOpNode) -> bool:
    rewrite = node.execution.rewrite
    return bool(
        node.role == "draft"
        or node.speculative_role in (Slot.of("draft_step"), Slot.of("cache_commit"))
        or (node.capture.present and node.capture.value.producer_scope == "draft")
        or (rewrite.present and rewrite.value.model_scope.text_or("") == "draft")
    )


def _is_vision_scope_logical(node: LogicalOpNode, category: str) -> bool:
    semantic_family = domain_id_text(node.execution.lowering.semantic_family)
    return bool(
        category in {"vision", "projector"}
        or category.startswith("vision.")
        or node.role == "vision_encode"
        or node.execution.lowering.structure_block == Slot.of("vision")
        or node.semantic_kind in {"vision_patch_embed", "vision_merge", "vision_projector"}
        or semantic_family.startswith("vision_")
        or node.ports.vision_slice_shape.present
    )


def _is_globally_replicated_logical(
    node: LogicalOpNode, role: str, runtime: Software | None, model: ModelSpec | None,
) -> bool:
    cat = (
        _category_logical(node)
        or domain_id_text(node.execution.lowering.linear_role)
        or domain_id_text(node.logical_attrs.linear_role)
    ).lower()
    if role == ROLE_ATTENTION_INPUT:
        if cat in {"mla.q_a", "mla.kv_a", "mla.wkv"}:
            return True
        if node.execution.lowering.structure_role.text_or("") in {"q_a", "kv_a", "wkv"}:
            return True
        dims = _node_matrix_dims(node)
        if (
            not cat and model is not None and dims is not None and model.hidden_size > 0
            and dims[2] == model.hidden_size and 0 <= node.layer_idx < len(model.layer_plans)
        ):
            plan = model.layer_plans[node.layer_idx]
            if plan.q_lora_rank > 0 and dims[1] == plan.q_lora_rank:
                return True
            if plan.kv_lora_rank > 0 and dims[1] == plan.kv_lora_rank + plan.qk_rope_head_dim:
                return True
        return False
    if role in {ROLE_SHARED_EXPERT_UP, ROLE_SHARED_EXPERT_DOWN}:
        return runtime is not None and runtime.sharding_overrides.enable_shared_expert_dp
    if role in {"logits", "draft_logits"} and model is not None:
        vocab = int(model.vocab_size or 0)
        dims = _node_matrix_dims(node)
        return vocab > 0 and dims is not None and dims[1] >= vocab
    return False


def _tag_parameter_logical(node: LogicalOpNode, *, scope: str, category: str) -> tuple[str, str]:
    lowering, token_work = node.execution.lowering, node.execution.token_work
    if lowering.linear_role.present and token_work.parameter_id.present:
        return domain_id_text(lowering.linear_role), domain_id_text(token_work.parameter_id)
    if (not category and not node.quant.packed_weight_bytes.value_or(0)
            and node.semantic_kind not in {"embedding", "logits", "lm_head", "engram_gather"}):
        return domain_id_text(lowering.linear_role), domain_id_text(token_work.parameter_id)
    cat = (
        category
        or _category_logical(node)
        or domain_id_text(lowering.linear_role)
        or domain_id_text(node.logical_attrs.linear_role)
    )
    resolved_scope = scope
    if _is_draft_scope_logical(node):
        resolved_scope = "draft"
    elif _is_vision_scope_logical(node, cat):
        resolved_scope = "vision"
    elif node.role == "denoise" or cat == "dit" or cat.startswith("dit."):
        resolved_scope = "diffusion"
    (_, role), (_, param) = linear_parameter_metadata(
        node.op_id, cat, layer=node.layer_idx, scope=resolved_scope, family=node.semantic_kind,
    )
    return (
        domain_id_text(lowering.linear_role) if lowering.linear_role.present else role,
        domain_id_text(token_work.parameter_id) if token_work.parameter_id.present else param,
    )


def _effective_factor_logical(
    node: LogicalOpNode, role: str, runtime: Software, model: ModelSpec | None,
    policy: PerLinearShardingPolicy | None,
) -> tuple[int, int]:
    """Return ``(factor, stride)`` for one matrix node under global TP + Local-TP."""
    tp = max(1, int(runtime.parallel.tp))
    if policy is not None:
        cat = _category_logical(node)
        linear_role, parameter_id = _tag_parameter_logical(node, scope=_layer_scope_logical(node) or "body", category=cat)
        linear_role = linear_role or role
        if role == "attention_output" and cat == "attn.o":
            (_, linear_role), (_, parameter_id) = linear_parameter_metadata(
                "o_proj", "attn.o", layer=node.layer_idx, scope=_layer_scope_logical(node) or "body",
            )
        scope, _, coordinate = parameter_id.partition(":")
        instance, _, _ = coordinate.partition(":")
        selector = parameter_node(
            "", "", role=linear_role, scope=scope or "body",
            block=node.execution.lowering.structure_block.text_or("*"), instance=instance or "*",
        )
        match = policy.resolve_rule(replace(selector, parameter_id=parameter_id))
        if match.found:
            rule = match.value
            partitions = tuple(part for part in rule.weight_partitions if part.mesh_axis == LOCAL_TP_AXIS)
            if not partitions:
                return 1, 1
            if len(partitions) != 1:
                raise ModelingError(f"local_tp_requires_single_partition:{node.op_id}")
            partition, = partitions
            expected_dim = int(_partition_kind_logical(role, node) in {ROLE_ROW, ROLE_GROUP_B})
            if partition.dimension.present and partition.dimension.value != expected_dim:
                raise ModelingError(f"local_tp_partition_dimension_mismatch:{node.op_id}:{partition.dimension.value}")
            width = _local_partition_width(partition)
            stride = max(partition.subgroup_stride, rule.rank_subgroup_stride)
            if width > runtime.parallel.dp * tp // stride:
                raise ModelingError(f"local_tp_width_exceeds_lane_plane:{node.op_id}:{width}")
            return width, stride
        if policy.strict_total_coverage:
            raise ModelingError(f"local_tp_unmatched_parameter:{parameter_id or node.op_id}")
    if _draft_proposal_head(node):
        head = resolve_vocab_parallel_plan(runtime, scope="lmhead", model=model, model_scope="draft")
        if head.fg_factor > 1:
            return head.fg_factor, head.stride
    width = _width(runtime, role)
    if width <= 1:
        return 1, 1
    if role in {ROLE_LOGITS, ROLE_DRAFT_LOGITS}:
        return width, tp
    if tp <= 1 or _is_globally_replicated_logical(node, role, runtime, model):
        return width, 1
    if width == tp:
        return 1, 1
    if width < tp or width % tp != 0:
        raise ModelingError(f"local_tp_width_not_multiple_of_tp:{width}%{tp}")
    return width // tp, tp


@runtime_checkable
class _DraftQuantOverride(Protocol):
    @property
    def quant(self) -> QuantSpec | None: ...


def _quant_for_node(model: ModelSpec | None, node: LogicalOpNode) -> QuantSpec | None:
    if model is None:
        return None
    if _layer_scope_logical(node) == "draft" and model.auxiliary.present:
        aux = model.auxiliary.value
        draft = aux.mtp if aux.mtp.present else aux.dspark
        if draft.present and isinstance(draft.value, _DraftQuantOverride):
            return draft.value.quant or (model.quant.value if model.quant.present else None)
    return model.quant.value if model.quant.present else None


def _local_dimension(size: int, width: int, quant: QuantSpec | None = None) -> int:
    if width <= 1:
        return int(size)
    return max(1, padded_shard_width(size, width, Slot.of(quant) if quant is not None else EMPTY_SLOT))


def _local_output_width(size: int, width: int) -> int:
    if width <= 1:
        return int(size)
    return max(1, (int(size) + int(width) - 1) // int(width))


class _PackedSlice(NamedTuple):
    geometry: PackedProjectionSlice
    replicated: bool = False
    units: int = 0
    unit_width: int = 0

    @property
    def size(self) -> int:
        return self.geometry.columns.stop - self.geometry.columns.start

    def local_width(self, width: int) -> int:
        if self.replicated:
            return self.size
        if self.units > 0 and self.unit_width > 0:
            return _local_output_width(self.units, width) * self.unit_width
        return _local_output_width(self.size, width)


def _packed_slices(ports: OpPortContract) -> tuple[_PackedSlice, ...]:
    return tuple(_PackedSlice(item) for item in ports.packed_projection_slices)


def _remote_exchange_width(
    slices: Sequence[_PackedSlice], width: int, local_n: int, full_n: int, *, is_logits: bool = False,
) -> int:
    if is_logits:
        return max(0, (width - 1) * local_n)
    if slices:
        return sum(max(0, item.size - item.local_width(width)) for item in slices)
    return max(0, full_n - local_n)


def _packed_local_width(
    slices: Sequence[_PackedSlice], width: int, total: int, quant: QuantSpec | None, *, role: str,
) -> int:
    if slices:
        return max(1, sum(item.local_width(width) for item in slices))
    if role in {ROLE_LOGITS, ROLE_DRAFT_LOGITS}:
        return vocab_parallel_rows(total, max(1, width))
    if role in {ROLE_ATTENTION_INPUT, ROLE_LINEAR_INPUT, ROLE_DENSE_MLP_UP, ROLE_SHARED_EXPERT_UP}:
        return _local_output_width(total, width)
    return _local_dimension(total, width, quant)


def _localize_packed_slices(
    slices: Sequence[_PackedSlice], width: int, rows: int,
) -> tuple[PackedProjectionSlice, ...]:
    offset, localized = 0, []
    for item in slices:
        stop = offset + item.local_width(width)
        localized.append(PackedProjectionSlice(item.geometry.port, IntSpan(0, rows), IntSpan(offset, stop)))
        offset = stop
    return tuple(localized)


def _groups_for(
    machine: Hardware, runtime: Software, replica: int, stage: int, width: int, *, stride: int = 1,
) -> tuple[int, ...]:
    from mindie_agent.sim.prediction.topology import Topology

    ranks = Topology(machine, runtime.parallel).ranks(replica, stage)
    if not ranks:
        raise ModelingError(f"local_tp_stage_has_no_ranks:{stage}")
    anchor = int(ranks[0])
    for group in local_tp_groups(machine, runtime.parallel, stage=stage, width=width, stride=stride):
        if anchor in group:
            return group
    raise ModelingError(f"local_tp_group_missing:{anchor}")


def _row_counts(
    cohort_views: Mapping[int, Sequence[RequestView] | None], group: Sequence[int],
    default_rows: int, peer_rows: Mapping[int, int] | None = None,
) -> list[int]:
    counts: list[int] = []
    for rk in (int(rank) for rank in group):
        if peer_rows is not None and rk in peer_rows:
            counts.append(max(0, int(peer_rows[rk])))
        else:
            views = cohort_views.get(rk)
            counts.append(sum(view.logical_q_len for view in views) if views is not None else default_rows)
    return counts


def _balanced_peer_slices(total_cols: int, *, rows: int, peers: int) -> tuple[int, ...]:
    if total_cols <= 0 or rows <= 0 or peers <= 0:
        return ()
    base, rem = divmod(int(total_cols), int(peers))
    return tuple(int(rows) * (base + (1 if idx < rem else 0)) for idx in range(int(peers)) if (base + (1 if idx < rem else 0)) > 0)


def _local_tp_reshard_action(
    family: str, *, local_rows: int, cols: int, width: int, dtype: str,
    remote_slice_shape: tuple[int, ...] | None = None, peer_slices: Sequence[int] | None = None, op_id: str = "",
) -> ReshardAction:
    """Derive exact Local-TP ``ReshardAction`` via L0 ``derive_reshard``."""
    if width <= 1 or local_rows <= 0 or cols <= 0:
        return ReshardAction("none", "replicated", 1, 0, False, "local_tp_noop", op_id=op_id)
    eb, global_rows = dtype_bytes(dtype), int(width) * int(local_rows)
    if family == "allgather":
        shape = (global_rows, int(cols))
        src = TensorShardingSpec("local_tp_act", shape, (AxisPartition("tokens", LOCAL_TP_AXIS, width, dim=Slot.of(0)),))
        dst = TensorShardingSpec("local_tp_act", shape, (AxisPartition("tokens", "replicated", 1, dim=Slot.of(0)),))
    elif family == "reduce_scatter":
        shape = (global_rows, int(cols))
        src = TensorShardingSpec("local_tp_out", shape, (AxisPartition("hidden", LOCAL_TP_AXIS, width, is_partial_sum=True),))
        dst = TensorShardingSpec("local_tp_out", shape, (AxisPartition("tokens", LOCAL_TP_AXIS, width, dim=Slot.of(0)),))
    elif family == "allreduce":
        shape = (global_rows, int(cols))
        src = TensorShardingSpec("local_tp_out", shape, (AxisPartition("hidden", LOCAL_TP_AXIS, width, is_partial_sum=True),))
        dst = TensorShardingSpec("local_tp_out", shape, (AxisPartition("hidden", "replicated", 1),))
    elif family == "alltoall":
        shape = (global_rows, int(width) * int(cols)) if (remote_slice_shape is None and peer_slices is None) else (global_rows, int(cols))
        src = TensorShardingSpec("local_tp_act", shape, (AxisPartition("tokens", LOCAL_TP_AXIS, width, dim=Slot.of(0)),))
        dst = TensorShardingSpec("local_tp_act", shape, (AxisPartition("hidden", LOCAL_TP_AXIS, width, dim=Slot.of(1)),))
    else:
        raise ModelingError(f"local_tp_unknown_collective:{family!r}")
    return derive_reshard(
        src, dst, elem_bytes=Slot.of(eb) if eb is not None else Slot(),
        remote_slice_shape=Slot.of(remote_slice_shape) if remote_slice_shape is not None else Slot(),
        peer_slices=Slot.of(peer_slices) if peer_slices is not None else Slot(), op_id=op_id,
    )


def _local_tp_reshard_actions(
    family: str, *, local_rows: int, cols: int, width: int, dtype: str,
    remote_slice_shape: tuple[int, ...] | None = None, peer_slices: Sequence[int] | None = None,
) -> tuple[ReshardAction, ...]:
    if width <= 1 or local_rows <= 0 or cols <= 0:
        return ()
    mx_payload_dt = _COMPOSITE_MX_PAYLOAD_DTYPE.get(str(dtype).strip().lower())
    action = _local_tp_reshard_action(
        family, local_rows=local_rows, cols=cols, width=width, dtype=mx_payload_dt or dtype,
        remote_slice_shape=remote_slice_shape, peer_slices=peer_slices,
    )
    if mx_payload_dt is not None:
        scale_cols = math.ceil(cols / _MX_BLOCK_GROUP)
        scale_remote = (*remote_slice_shape[:-1], math.ceil(remote_slice_shape[-1] / _MX_BLOCK_GROUP)) if remote_slice_shape else None
        scale_peers = tuple(math.ceil(k / _MX_BLOCK_GROUP) for k in peer_slices) if peer_slices is not None else None
        return action, _local_tp_reshard_action(
            family, local_rows=local_rows, cols=scale_cols, width=width, dtype="fp8_e8m0",
            remote_slice_shape=scale_remote, peer_slices=scale_peers,
        )
    return (action,)


def _local_tp_reshard_bytes(
    family: str, *, local_rows: int, cols: int, width: int, dtype: str,
    remote_slice_shape: tuple[int, ...] | None = None, peer_slices: Sequence[int] | None = None,
) -> float:
    return float(sum(
        a.directional_bytes_per_rank for a in _local_tp_reshard_actions(
            family, local_rows=local_rows, cols=cols, width=width, dtype=dtype,
            remote_slice_shape=remote_slice_shape, peer_slices=peer_slices,
        )
    ))


def _column_restore_reshard_action(
    slices: Sequence[_PackedSlice], *, pad_tok: int, width: int, local_n: int, full_n: int,
    dtype: str, is_logits: bool, op_id: str = "",
) -> ReshardAction:
    if width <= 1 or pad_tok <= 0:
        return ReshardAction("none", "replicated", 1, 0, False, "local_tp_column_restore_noop", op_id=op_id)
    if is_logits:
        return _local_tp_reshard_action("alltoall", local_rows=pad_tok, cols=local_n, width=width, dtype=dtype, op_id=op_id)
    remote_n = _remote_exchange_width(slices, width, local_n, full_n, is_logits=False)
    if remote_n <= 0:
        return ReshardAction("none", "replicated", 1, 0, False, "local_tp_column_restore_local_only", op_id=op_id)
    if remote_n % (width - 1) == 0:
        return _local_tp_reshard_action("alltoall", local_rows=pad_tok, cols=remote_n // (width - 1), width=width, dtype=dtype, op_id=op_id)
    peer_slices = _balanced_peer_slices(remote_n, rows=pad_tok, peers=width - 1)
    return _local_tp_reshard_action("alltoall", local_rows=pad_tok, cols=max(1, int(full_n)), width=width, dtype=dtype, peer_slices=peer_slices, op_id=op_id)


def _column_restore_reshard_bytes(
    slices: Sequence[_PackedSlice], *, pad_tok: int, width: int, local_n: int, full_n: int,
    dtype: str, is_logits: bool,
) -> float:
    if width <= 1 or pad_tok <= 0:
        return 0.0
    mx_payload_dt = _COMPOSITE_MX_PAYLOAD_DTYPE.get(str(dtype).strip().lower())
    if mx_payload_dt is not None:
        payload_bytes = _column_restore_reshard_action(
            slices, pad_tok=pad_tok, width=width, local_n=local_n, full_n=full_n, dtype=mx_payload_dt, is_logits=is_logits,
        ).directional_bytes_per_rank
        remote_n = _remote_exchange_width(slices, width, local_n, full_n, is_logits=is_logits)
        scale_peers = _balanced_peer_slices(math.ceil(remote_n / _MX_BLOCK_GROUP) if remote_n > 0 else 0, rows=pad_tok, peers=width - 1)
        scale_bytes = (
            _local_tp_reshard_action(
                "alltoall", local_rows=pad_tok, cols=max(1, math.ceil(full_n / _MX_BLOCK_GROUP)),
                width=width, dtype="fp8_e8m0", peer_slices=scale_peers,
            ).directional_bytes_per_rank if scale_peers else 0
        )
        return float(payload_bytes + scale_bytes)
    return float(_column_restore_reshard_action(
        slices, pad_tok=pad_tok, width=width, local_n=local_n, full_n=full_n, dtype=dtype, is_logits=is_logits,
    ).directional_bytes_per_rank)


def publish_logits_logical(
    node: LogicalOpNode, *, rows: int, vocab: int, storage_rows: int, storage_vocab: int,
    proposal: LogicalOpNode | None = None,
) -> LogicalOpNode:
    """Expose valid local logits in the producer's padded row-major buffer on pure SSA ``LogicalOpNode``."""
    port = PortName("logits") if proposal is None else proposal.ports.primary_output.value
    shape, storage = (rows, vocab), (storage_rows, storage_vocab)
    if proposal is not None:
        node = replace(
            node, speculative_role=proposal.speculative_role, published_call_output_port=proposal.published_call_output_port,
            ports=replace(node.ports, published_call_output=proposal.ports.published_call_output),
            execution=replace(node.execution, speculation=proposal.execution.speculation),
        )
    dt = parse_dtype_code(_node_output_dtype(node))
    layout = TensorLayoutDeclaration(shape=Slot.of(shape), storage_shape=Slot.of(storage), strides=(storage_vocab, 1), offset=0)
    view = TensorGeometry(port, Slot.of(dt), Slot.of(shape), Slot.of(layout))
    lowering = node.execution.lowering
    if node.semantic_kind != "logits":
        role = ROLE_DRAFT_LOGITS if _layer_scope_logical(node) == "draft" else ROLE_LOGITS
        lowering = replace(lowering, linear_role=Slot.of(OpFamilyId(role)))
    return replace(
        node,
        logical_outputs=(_storage_tensor_spec(port.value, shape, dt, storage_shape=storage),),
        is_component_exit=True,
        ports=replace(
            node.ports, primary_output=Slot.of(port), component_exit=Slot.of(True), output_layout=Slot.of(layout),
            tensor_outputs=(view,), source_views=(*(s for s in node.ports.source_views if s.port != port), view),
        ),
        execution=replace(
            node.execution, lowering=lowering,
            token_work=replace(node.execution.token_work, selected_token_rows=Slot.of(float(rows)),
                               vocab_size=Slot.of(vocab), vocab_padded_size=Slot.of(storage_vocab)),
        ),
    )


def vocab_pad_rows_logical(
    *, op_id: str, deps: tuple[str, ...], stage: int, requests: tuple[str, ...],
    phase: str, dtype: str, rows: int, padded_rows: int, width: int,
) -> LogicalOpNode:
    """Emit pure SSA right-pad node for vocab-parallel Local-TP row alignment."""
    dt, nf = parse_dtype_code(str(dtype)), op_enums.parse_numeric_format(str(dtype))
    in_shape, out_shape = (rows, width), (padded_rows, width)
    return LogicalOpNode(
        op_id, "tensor_materialization", -1, logical_role(phase),
        (tensor_spec("output", in_shape, dt),), (tensor_spec("output", out_shape, dt),),
        deps, (), "tensor_materialization",
        input_producers=((0, deps[0], "output"),) if deps else (),
        logical_attrs=LogicalOpAttributes(elements=Slot.of(padded_rows * width)),
        ports=OpPortContract(input_shape=Slot.of(in_shape), output_shape=Slot.of(out_shape)),
        quant=OpQuantContract(input_format=Slot.of(nf), output_format=Slot.of(nf)),
        execution=OpExecutionContract(lowering=OpLoweringContract(
            semantic_family=Slot.of(OpFamilyId("tensor_materialization")), native_kind=Slot.of(SymbolName("PadV3")),
        )),
        stage=stage, requests=requests,
    )


def _collective_logical(
    anchor: LogicalOpNode, *, suffix: str, family: Literal["allgather", "reduce_scatter", "alltoall"],
    shape: tuple[int, ...], role: str, group: Sequence[int], width: int, deps: tuple[str, ...],
    scope: op_enums.CaptureProducerScope, dtype: str,
    input_shape: tuple[int, ...],
    payload: float | None = None, local_rows: int | None = None,
    public_id: str | None = None, stride: int = 1,
    ports: OpPortContract = EMPTY_OP_PORT_CONTRACT,
    output_port_name: str = "output",
) -> LogicalOpNode:
    api_bytes: Slot[float] = EMPTY_SLOT
    if local_rows is not None:
        actions = _local_tp_reshard_actions(family, local_rows=local_rows, cols=shape[-1], width=len(group), dtype=dtype)
        api_bytes = Slot.of(float(sum(a.packed_bytes.value_or(0) for a in actions)))
        payload = float(sum(a.directional_bytes_per_rank for a in actions))
    if payload is None:
        raise ModelingError(f"local_tp_collective_payload_missing:{anchor.op_id}:{suffix}")
    dt = parse_dtype_code(str(dtype))
    sharding = OpShardingContract(
        collective=Slot.of(family), group_axis=Slot.of(AxisName(LOCAL_TP_AXIS)),
        comm_axis=Slot.of(AxisName("tp")), comm_group_size=Slot.of(len(group) or width),
        group_ranks=tuple(group), local_tp_width=Slot.of(width), local_tp_stride=Slot.of(stride),
        local_tp_applied=Slot.of(True), wire_bytes=Slot.of(payload),
    )
    execution = OpExecutionContract(
        memory=OpMemoryContract(api_bytes_per_rank=api_bytes),
        lowering=OpLoweringContract(
            linear_role=Slot.of(OpFamilyId(role)),
            structure_block=anchor.execution.lowering.structure_block,
            structure_role=anchor.execution.lowering.structure_role,
        ),
        fusion=replace(OpExecutionContract().fusion, fusion_boundary=anchor.execution.fusion.fusion_boundary),
    )
    capture = anchor.capture
    if capture.present and not capture.value.producer_scope:
        capture = Slot.of(replace(capture.value, producer_scope=scope))
    bindings = ports.input_bindings.value_or(())
    in_s = input_shape or shape
    producers = (
        tuple((idx, rec.producer.value, rec.port.value) for idx, rec in enumerate(bindings))
        if bindings else (((0, deps[0], "output"),) if deps else ())
    )
    return LogicalOpNode(
        public_id or f"{anchor.op_id}:local_tp:{suffix}", family, anchor.layer_idx, anchor.role,
        (tensor_spec("output", in_s, dt),), (tensor_spec(output_port_name, shape, dt),),
        deps, (), "collective",
        semantics=Slot.of(CollectiveSemantics(collective_kind=family, comm_domain=LOCAL_TP_AXIS, ordered_group_ranks=tuple(group))),
        input_producers=producers,
        logical_attrs=LogicalOpAttributes(
            group_axis=Slot.of(AxisName(LOCAL_TP_AXIS)), world_size=Slot.of(len(group) or width), comm_dtype=Slot.of(dt),
        ),
        ports=ports, quant=OpQuantContract(payload_dtype=anchor.quant.payload_dtype),
        sharding=sharding, execution=execution, capture=capture,
        stage=anchor.stage, requests=anchor.requests, stream=anchor.stream,
    )


def _local_scale_geometry_logical(node: LogicalOpNode, rows: int, local_k: int) -> tuple[tuple[int, ...], float]:
    quant = node.quant
    shape = quant.activation_scale_shape.value_or(())
    total = quant.activation_scale_bytes.value_or(0.0)
    group = quant.activation_group_size.value_or(0)
    if not shape or total <= 0.0 or group <= 0:
        return (), 0.0
    per_row = total / float(max(1, shape[0]))
    old_tail = shape[1:]
    if not old_tail:
        return (int(rows),), per_row * float(rows)
    old_elements = math.prod(old_tail)
    if len(old_tail) == 2:
        pack = max(1, old_tail[1])
        groups = (int(local_k) + group - 1) // group
        new_tail: tuple[int, ...] = ((groups + pack - 1) // pack, pack)
    else:
        new_tail = ((int(local_k) + group - 1) // group,)
    per_scale = per_row / float(max(1, old_elements))
    return (int(rows), *new_tail), per_scale * float(math.prod(new_tail)) * float(rows)


def _rewrite_matrix_logical(
    node: LogicalOpNode, *, gemm_id: str, rows: int, cols: int, reduced: int,
    partition: _Partition, width: int, dep_ids: tuple[str, ...],
    weight_ratio: float, quant: QuantSpec | None, groups: int = 1, scale_ratio: float | None = None,
) -> LogicalOpNode:
    source_quant = node.quant
    operands = node.execution.operands.value_or(OperandExecutionDeclaration())
    original_weight = (
        float(source_quant.packed_weight_bytes.value)
        if source_quant.packed_weight_bytes.present else operands.weight_bytes.value_or(0.0)
    )
    cat = _category_logical(node)
    if quant is not None and cat and rows > 0:
        local_weight = float(quant.matrix_bytes(cols if groups <= 1 else groups * cols, reduced, cat))
    else:
        local_weight = original_weight * weight_ratio if rows > 0 else 0.0
    dims = _node_matrix_dims(node)
    if dims is None:
        raise ModelingError(f"local_tp_matrix_geometry_missing:{node.op_id}")
    m, n, k = rows, cols, reduced
    orig_m, orig_n, orig_k = max(1, dims[0]), max(1, dims[1]), max(1, dims[2])
    orig_groups, new_groups = max(1, node.execution.lowering.matrix_groups.value_or(1)), max(1, groups)
    weight_elem_ratio = float(new_groups * n * k) / float(orig_groups * orig_n * orig_k)
    ratio = float(m) / orig_m if scale_ratio is None else scale_ratio
    scale_shape, geometry_bytes = _local_scale_geometry_logical(node, m, k)
    scale_b = geometry_bytes if scale_shape else source_quant.activation_scale_bytes.value_or(0.0) * ratio
    w_fmt = source_quant.weight_format.text_or("").strip().lower()
    comp_fmt = source_quant.compute_format.text_or(_node_primary_dtype(node)).strip().lower()
    dequant, dequant_ops, dequant_elems = source_quant.dequant, source_quant.dequant_ops_per_weight, source_quant.dequant_weight_elements
    is_w4a16 = dequant.text_or("") == "groupwise_fused" or (w_fmt in W4A16_WEIGHT_FORMATS and comp_fmt not in {"int8", "int4"})
    epilogue = source_quant.matrix_epilogue
    if epilogue.present:
        ep = epilogue.value
        epilogue = Slot.of(replace(
            ep, row_scale_bytes=scale_b if m > 0 else 0.0,
            column_scale_bytes=ep.column_scale_bytes * float(new_groups * n) / float(orig_groups * orig_n) if m > 0 else 0.0,
        ))
    elif is_w4a16 and m > 0:
        ops_per_weight = dequant_ops.value_or(float(W4A16_DEQUANT_OPS_PER_WEIGHT))
        local_elems = dequant_elems.value * weight_elem_ratio if dequant_elems.present and dequant_elems.value > 0.0 else float(new_groups * n * k)
        dequant, dequant_ops, dequant_elems = Slot.of("groupwise_fused"), Slot.of(ops_per_weight), Slot.of(local_elems)
    act_dt, out_dt = parse_dtype_code(_node_activation_dtype(node)), parse_dtype_code(_node_output_dtype(node))
    bindings = node.ports.input_bindings.value_or(())
    if bindings and any(rec.producer.value not in dep_ids for rec in bindings):
        # Resharding replaces the activation producer. Keep the payload
        # and any scale edges on the same received quantizer.
        if len(dep_ids) != 1 or len({rec.producer for rec in bindings}) != 1:
            raise ModelingError(f"local_tp_ambiguous_matrix_binding:{node.op_id}")
        bindings = tuple(replace(rec, producer=NodeId(dep_ids[0])) for rec in bindings)
    producers = (
        tuple((idx, rec.producer.value, rec.port.value) for idx, rec in enumerate(bindings))
        if bindings else (((0, dep_ids[0], "output"),) if dep_ids else ())
    )
    resized_outs = (
        _resize_tensor_ports(node.ports.tensor_outputs, (m, n))
        if node.ports.tensor_outputs and (not node.ports.tensor_outputs[0].shape.present or len(node.ports.tensor_outputs[0].shape.value) == 2)
        else node.ports.tensor_outputs
    )
    if resized_outs and resized_outs[0].producer.present:
        resized_outs = (replace(resized_outs[0], producer=Slot.of(NodeId(gemm_id))), *resized_outs[1:])
    out_specs = (
        tuple(tensor_spec(g.port.value, g.shape.value if g.shape.present else (m, n), g.dtype.value if g.dtype.present else out_dt)
              for g in resized_outs)
        if resized_outs else (tensor_spec("output", (m, n), out_dt),)
    )
    return replace(
        node, op_id=gemm_id,
        logical_inputs=(tensor_spec("x", (m, k), act_dt),),
        logical_outputs=out_specs,
        data_deps=dep_ids, control_deps=(), input_producers=producers,
        ports=replace(
            node.ports, tensor_outputs=resized_outs,
            input_bindings=Slot.of(bindings) if bindings else node.ports.input_bindings,
        ),
        logical_attrs=replace(node.logical_attrs, matrix_geometry=Slot.of(LogicalMatrixGeometry(m, n, k))),
        sharding=replace(node.sharding, local_tp_width=Slot.of(width), local_tp_applied=Slot.of(True),
                         local_tp_partition=Slot.of(partition)),
        execution=replace(
            node.execution, lowering=replace(node.execution.lowering, matrix_groups=Slot.of(new_groups)),
            matrix=Slot.of(replace(node.execution.matrix.value, matrix_shape=Slot.of((m, n, k))))
            if node.execution.matrix.present else node.execution.matrix,
            operands=Slot.of(replace(operands, weight_bytes=Slot.of(local_weight))),
        ),
        quant=replace(
            source_quant, matrix_epilogue=epilogue,
            packed_weight_bytes=Slot.of(int(local_weight)) if local_weight.is_integer() else EMPTY_SLOT,
            activation_scale_bytes=Slot.of(scale_b),
            activation_scale_shape=Slot.of(scale_shape) if scale_shape else source_quant.activation_scale_shape,
            dequant=dequant, dequant_ops_per_weight=dequant_ops, dequant_weight_elements=dequant_elems,
        ),
    )


def _empty_passthrough_logical(node: LogicalOpNode, width: int) -> LogicalOpNode:
    quant = node.quant
    typed_epilogue = (
        Slot.of(replace(quant.matrix_epilogue.value, row_scale_bytes=0.0, column_scale_bytes=0.0))
        if quant.matrix_epilogue.present else EMPTY_SLOT
    )
    return replace(
        node,
        sharding=replace(node.sharding, local_tp_width=Slot.of(width), local_tp_applied=Slot.of(True)),
        quant=replace(quant, packed_weight_bytes=Slot.of(0), activation_scale_bytes=Slot.of(0.0),
                      matrix_epilogue=typed_epilogue),
        execution=replace(node.execution, operands=Slot.of(replace(
            node.execution.operands.value_or(OperandExecutionDeclaration()), weight_bytes=Slot.of(0.0),
        ))),
    )


def _dynamic_quant_semantics(
    rows: int, cols: int, group_size: int, *, in_dt: DTypeCode, out_dt: DTypeCode,
    scale_dt: DTypeCode, scale_shape: tuple[int, ...], scale_bytes: int,
) -> VectorSemantics:
    in_b, out_b = int(round(rows * cols * dtype_bytes(in_dt.value))), int(round(rows * cols * dtype_bytes(out_dt.value)))
    groups = rows * math.ceil(cols / (group_size or cols)) if cols else 0
    red = ReductionTreeSpec((-1,), ReductionOrderKind.PAIRWISE_TREE, group_size or max(1, cols), DTypeCode.FP32, RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW)
    conv = CastConversionSpec(in_dt, out_dt, RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW)
    in_p = TensorPortContract("x", "ND", in_dt, (rows, cols), (rows, cols), in_b, in_b)
    pay_p = TensorPortContract("payload", "ND", out_dt, (rows, cols), (rows, cols), out_b, out_b)
    sc_p = TensorPortContract("activation_scales", "ND", scale_dt, scale_shape, scale_shape, scale_bytes, scale_bytes)
    terms = (
        VectorTermBinding("abs_x", "unary", "abs", ("x",), (rows, cols), in_dt),
        VectorTermBinding("amax", "reduce", "max", ("abs_x",), (rows * cols,), in_dt, result_shape=Slot.of((groups,)), reduction=Slot.of(red)),
        VectorTermBinding("scale_div", "binary", "div", ("amax", 1), (groups,), in_dt),
        VectorTermBinding("scale_abs", "unary", "abs", ("scale_div",), (groups,), in_dt),
        VectorTermBinding("scale_inv", "binary", "div", (1, "scale_abs"), (groups,), in_dt),
        VectorTermBinding("scaled", "binary", "mul", ("x", "scale_inv"), (rows, cols), in_dt),
        VectorTermBinding("payload", "cast", "convert", ("scaled",), (rows, cols), in_dt, result_dtype=Slot.of(out_dt), conversion=Slot.of(conv)),
    )
    return VectorSemantics(((PortName("x"), in_p),), terms, ((PortName("payload"), pay_p), (PortName("scale_abs"), sc_p)), independent_rows=rows)


def _received_quantizer_logical(
    node: LogicalOpNode, *, rows: int, local_k: int, full_k: int, exchange_id: str, width: int,
    attach_quant_semantics: bool = True,
) -> LogicalOpNode:
    """Move one pre-exchange activation quantizer onto the received local rows."""
    in_dt = parse_dtype_code(node.quant.input_format.text_or(_node_activation_dtype(node)))
    out_dt = parse_dtype_code(node.quant.output_format.text_or(_node_primary_dtype(node)))
    cur_shape = _node_output_shape(node)
    old_rows = max(1, node.sharding.local_tp_template_rows.value_or(cur_shape[0] if cur_shape else 1))
    old_k = max(1, int(cur_shape[1]) if len(cur_shape) > 1 else full_k)
    scale_shape, scale_bytes = _local_scale_geometry_logical(node, rows, local_k)
    new_shape = (int(rows), int(local_k))
    outputs: list[TensorSpec] = [tensor_spec("payload", new_shape, out_dt)]
    semantics = node.semantics
    if node.quant.activation_scale_format.present:
        sc_dt = parse_dtype_code(node.quant.activation_scale_format.text_or("fp32"))
        sc_shape = scale_shape or (int(rows), 1)
        sc_b = int(round(scale_bytes)) if scale_bytes > 0 else int(round(math.prod(sc_shape) * dtype_bytes(sc_dt.value)))
        outputs.append(TensorSpec("activation_scales", sc_shape, sc_dt, sc_b))
        if attach_quant_semantics and node.semantic_kind == "quantize" and node.quant.activation_group_size.present:
            semantics = Slot.of(_dynamic_quant_semantics(int(rows), int(local_k), node.quant.activation_group_size.value, in_dt=in_dt, out_dt=out_dt, scale_dt=sc_dt, scale_shape=sc_shape, scale_bytes=sc_b))
    return replace(
        node,
        logical_inputs=(tensor_spec("output", new_shape, in_dt),),
        logical_outputs=tuple(outputs),
        data_deps=(exchange_id,), control_deps=(),
        input_producers=((0, exchange_id, "output"),),
        semantics=semantics,
        ports=replace(node.ports, input_bindings=EMPTY_SLOT),
        logical_attrs=replace(node.logical_attrs, root_elements=Slot.of(old_rows * old_k)),
        sharding=replace(node.sharding, local_tp_applied=Slot.of(True), local_tp_width=Slot.of(width)),
        execution=replace(node.execution, token_work=replace(node.execution.token_work, source_rows=Slot.of(float(rows)))),
        quant=replace(node.quant, activation_scale_shape=Slot.of(scale_shape),
                      activation_scale_bytes=Slot.of(scale_bytes)) if scale_shape else node.quant,
    )


def _split_column_norm_logical(node: LogicalOpNode) -> tuple[LogicalOpNode, LogicalOpNode]:
    """Separate local normalization from the quantization after the gather on pure SSA."""
    rows, width = _node_output_shape(node)
    in_dt_str = node.quant.input_format.text_or(_node_activation_dtype(node))
    in_dt = parse_dtype_code(in_dt_str)
    out_dt = parse_dtype_code(node.quant.output_format.text_or(_node_primary_dtype(node)))
    quant_work = sum(group_quant_work(rows, width, node.quant.activation_group_size.value_or(0)))
    family: op_enums.KernelFamily = "add_rmsnorm" if node.semantic_kind == "add_rmsnorm_quant" else "rmsnorm"
    fusion = node.execution.fusion
    origins = tuple(origin for origin in fusion.fused_origin_scopes if origin.op_id != node.op_id)
    origin_ids = tuple(origin.op_id for origin in origins)
    norm_id = next(origin.op_id for origin in origins if origin.family == Slot.of(OpFamilyId("rmsnorm")))
    boundary = fusion.fusion_boundary
    extra_ports = tuple(p for p in node.ports.tensor_outputs if p.port.value not in {"payload", "activation_scales", "norm"})
    norm_geo = TensorGeometry(PortName("norm"), Slot.of(in_dt), Slot.of((rows, width)))
    norm_outputs = (
        tensor_spec("norm", (rows, width), in_dt),
        *(spec for spec in node.logical_outputs if spec.name not in {"payload", "activation_scales", "norm", "output"}),
    )
    norm = replace(
        node, op_id=norm_id, semantic_kind=family, quant_role=family,
        logical_outputs=norm_outputs,
        ports=replace(node.ports, primary_output=Slot.of(PortName("norm")), tensor_outputs=(norm_geo, *extra_ports)),
        quant=OpQuantContract(norm_parameter_dtype=node.quant.norm_parameter_dtype,
                              norm_weight_dtype=node.quant.norm_weight_dtype),
        execution=replace(
            node.execution,
            lowering=replace(
                node.execution.lowering, semantic_family=Slot.of(OpFamilyId(family)),
                native_kind=EMPTY_SLOT, native_implementation=EMPTY_SLOT, native_source=EMPTY_SLOT,
            ),
            fusion=replace(
                fusion, fused_origin_scopes=origins, fusion_semantic_ids=origin_ids, fused_members=origin_ids,
                member_recipes=tuple(domain_id_text(origin.family) for origin in origins),
                fusion_boundary=Slot.of(replace(boundary.value, replaced_occurrences=origin_ids)) if boundary.present else EMPTY_SLOT,
            ),
        ),
    )
    quant_outputs: list[TensorSpec] = [tensor_spec("payload", (rows, width), out_dt)]
    quant_sem: Slot[VectorSemantics] = EMPTY_SLOT
    if node.quant.activation_scale_format.present:
        sc_dt = parse_dtype_code(node.quant.activation_scale_format.text_or("fp32"))
        sc_shape = node.quant.activation_scale_shape.value_or((rows, 1))
        sc_b = int(round(node.quant.activation_scale_bytes.value_or(float(math.prod(sc_shape) * dtype_bytes(sc_dt.value)))))
        quant_outputs.append(TensorSpec("activation_scales", sc_shape, sc_dt, sc_b))
        if node.quant.activation_group_size.present:
            quant_sem = Slot.of(_dynamic_quant_semantics(rows, width, node.quant.activation_group_size.value, in_dt=in_dt, out_dt=out_dt, scale_dt=sc_dt, scale_shape=sc_shape, scale_bytes=sc_b))
    quant_contract = replace(
        node.quant, norm_parameter_dtype=EMPTY_SLOT, norm_weight_dtype=EMPTY_SLOT,
        input_format=Slot.of(op_enums.parse_numeric_format(node.quant.input_format.text_or(in_dt_str))),
        output_format=Slot.of(op_enums.parse_numeric_format(node.quant.output_format.text_or(in_dt_str))),
    )
    quantizer = LogicalOpNode(
        node.op_id, "quantize", node.layer_idx, node.role,
        (tensor_spec("norm", (rows, width), in_dt),), tuple(quant_outputs),
        (norm_id,), (), "quantize",
        semantics=quant_sem, input_producers=((0, norm_id, "norm"),),
        logical_attrs=LogicalOpAttributes(elements=Slot.of(quant_work)),
        ports=OpPortContract(input_bindings=Slot.of((PortBindingRecord(NodeId(norm_id), PortName("norm")),))),
        quant=quant_contract,
        execution=OpExecutionContract(lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("quantize")))),
        capture=node.capture, stage=node.stage, requests=node.requests, stream=node.stream,
    )
    return norm, quantizer


def _column_pre_quantizers_logical(
    nodes: Sequence[LogicalOpNode], by_id: Mapping[str, LogicalOpNode],
    users: Mapping[NodeId, tuple[NodeId, ...]], runtime: Software, model: ModelSpec,
    policy: PerLinearShardingPolicy | None,
) -> tuple[dict[str, LogicalOpNode], dict[str, LogicalOpNode | None]]:
    quantizers: dict[str, LogicalOpNode] = {}
    producer_changes: dict[str, LogicalOpNode | None] = {}
    for pre in nodes:
        if (pre.semantic_kind not in {"quantize", "rmsnorm_quant", "add_rmsnorm_quant"}
                or pre.source_boundary or not pre.quant.activation_scale_format.present
                or len(_node_output_shape(pre)) != 2):
            continue
        pre_users = users.get(NodeId(pre.op_id)) or ()
        payload_users = [
            by_id[uid.value] for uid in pre_users
            if not any(b.producer.value == pre.op_id and b.port.value in {"norm", "residual", "rstd"}
                       for b in by_id[uid.value].ports.input_bindings.value_or(()))
        ]
        consumers = [
            c for c in payload_users
            if _node_deps(c) == (pre.op_id,) and not c.sharding.local_tp_applied.value_or(False)
            and (role := _role_logical(c)) and _partition_kind_logical(role, c) == ROLE_COLUMN
            and _effective_factor_logical(c, role, runtime, model, policy)[0] > 1
        ]
        if not consumers:
            continue
        if pre.semantic_kind == "quantize":
            if len(_node_deps(pre)) != 1:
                continue
            source, quantizer = (None if len(consumers) == len(pre_users) else pre), pre
        elif len(consumers) == len(payload_users) and any(
            origin.family == Slot.of(OpFamilyId("rmsnorm")) for origin in pre.execution.fusion.fused_origin_scopes
        ):
            source, quantizer = _split_column_norm_logical(pre)
        else:
            continue
        producer_changes[pre.op_id] = source
        quantizers.update((c.op_id, quantizer) for c in consumers)
    return quantizers, producer_changes


def _column_gemm_input_logical(
    node: LogicalOpNode, pre: LogicalOpNode | None, gather_id: str, rows: int, factor: int,
    emitted: list[LogicalOpNode], scale: PortBindingRecord | None = None,
) -> LogicalOpNode:
    operands = node.execution.operands.value_or(OperandExecutionDeclaration())
    if pre is None:
        producer = Slot.of(NodeId(gather_id))
        bindings: tuple[PortBindingRecord, ...] = (PortBindingRecord(producer.value, PortName("output")),)
        dependencies: tuple[str, ...] = (gather_id,)
        scale_producer: Slot[NodeId] = EMPTY_SLOT
        if scale is not None:
            bindings += (scale,)
            dependencies += (scale.producer.value,)
            if scale.port.value == "activation_scales":
                scale_producer = Slot.of(scale.producer)
        return replace(
            node, data_deps=dependencies, control_deps=(),
            ports=replace(node.ports, input_bindings=Slot.of(bindings), payload_producer=producer,
                          activation_producer=producer, source_output=EMPTY_SLOT),
            execution=replace(node.execution, operands=Slot.of(replace(operands, activation_scale_producer=scale_producer))),
        )
    dims = _node_matrix_dims(node)
    if dims is None:
        raise ModelingError(f"local_tp_matrix_geometry_missing:{node.op_id}")
    width = dims[2]
    received = _received_quantizer_logical(
        replace(pre, op_id=f"{node.op_id}:local_tp:quantize", requests=node.requests),
        rows=rows, local_k=width, full_k=width, exchange_id=gather_id, width=factor,
    )
    emitted.append(received)
    producer = Slot.of(NodeId(received.op_id))
    return replace(
        node, data_deps=(received.op_id,), control_deps=(),
        ports=replace(
            node.ports,
            input_bindings=Slot.of(tuple(PortBindingRecord(producer.value, PortName(p)) for p in ("payload", "activation_scales"))),
            activation_producer=producer, payload_producer=producer, source_output=EMPTY_SLOT,
        ),
        execution=replace(node.execution, operands=Slot.of(replace(operands, activation_scale_producer=producer))),
    )


def _row_pre_quantizer_logical(
    node: LogicalOpNode, by_id: Mapping[str, LogicalOpNode], users: Mapping[NodeId, tuple[NodeId, ...]],
) -> LogicalOpNode | None:
    deps = _node_deps(node)
    if len(deps) != 1:
        return None
    producer = by_id.get(deps[0])
    if producer is None or producer.source_boundary:
        return None
    if producer.semantic_kind not in {"quantize", "rmsnorm_quant"} or len(_node_deps(producer)) != 1:
        return None
    if users.get(NodeId(producer.op_id)) != (NodeId(node.op_id),):
        return None
    if producer.quant.quantization_scope.text_or("") == "moe_dispatch_expert_input":
        return None
    return producer


class _PairedFfnLogical(NamedTuple):
    producers: tuple[LogicalOpNode, ...]
    branch_casts: tuple[LogicalOpNode | None, ...]
    act_node: LogicalOpNode
    pre_quant: LogicalOpNode | None
    down_node: LogicalOpNode

    def matched_ids(self) -> tuple[NodeId, ...]:
        ids = [NodeId(p.op_id) for p in self.producers]
        ids.extend(NodeId(c.op_id) for c in self.branch_casts if c is not None)
        ids.append(NodeId(self.act_node.op_id))
        if self.pre_quant is not None:
            ids.append(NodeId(self.pre_quant.op_id))
        ids.append(NodeId(self.down_node.op_id))
        return tuple(ids)


def _resolve_split_branch_logical(
    dep_id: str, *, cat: str, by_id: Mapping[str, LogicalOpNode], users: Mapping[NodeId, tuple[NodeId, ...]],
) -> tuple[LogicalOpNode, LogicalOpNode | None] | None:
    dep_node = by_id.get(dep_id)
    if dep_node is None:
        return None
    bcast: LogicalOpNode | None = None
    prod: LogicalOpNode | None = dep_node
    if dep_node.semantic_kind == "cast" and len(_node_deps(dep_node)) == 1 and len(users.get(NodeId(dep_node.op_id)) or ()) == 1:
        bcast = dep_node
        prod = by_id.get(_node_deps(dep_node)[0])
    if prod is None or len(users.get(NodeId(prod.op_id)) or ()) != 1:
        return None
    if prod.execution.moe.ffn_role.text_or("") != "gate_up" or prod.execution.moe.ffn_category.text_or("") != cat:
        return None
    return prod, bcast


def _match_paired_ffn_logical(
    node: LogicalOpNode, role: str, by_id: Mapping[str, LogicalOpNode], users: Mapping[NodeId, tuple[NodeId, ...]],
) -> _PairedFfnLogical | None:
    if role not in {ROLE_DENSE_MLP_UP, ROLE_SHARED_EXPERT_UP} or node.execution.moe.ffn_role.text_or("") != "gate_up":
        return None
    cat = node.execution.moe.ffn_category.text_or("")
    act_users = users.get(NodeId(node.op_id)) or ()
    if len(act_users) != 1:
        return None
    first_user = by_id.get(act_users[0].value)
    if first_user is None:
        return None
    first_cast: LogicalOpNode | None = None
    if first_user.semantic_kind == "cast":
        cast_users = users.get(NodeId(first_user.op_id)) or ()
        if len(cast_users) != 1:
            return None
        first_cast, act_node = first_user, by_id.get(cast_users[0].value)
    else:
        act_node = first_user
    if act_node is None or act_node.execution.moe.ffn_role.text_or("") != "activation":
        return None
    act_deps = _node_deps(act_node)
    producers: tuple[LogicalOpNode, ...]
    branch_casts: tuple[LogicalOpNode | None, ...]
    if len(act_deps) == 1:
        producers, branch_casts = (node,), (first_cast,)
    elif len(act_deps) == 2:
        b0 = _resolve_split_branch_logical(act_deps[0], cat=cat, by_id=by_id, users=users)
        b1 = _resolve_split_branch_logical(act_deps[1], cat=cat, by_id=by_id, users=users)
        if b0 is None or b1 is None:
            return None
        p0, c0 = b0
        p1, c1 = b1
        if p0.op_id == p1.op_id or _node_deps(p0) != _node_deps(p1) or p0.stage != p1.stage or node.op_id != p0.op_id:
            return None
        producers, branch_casts = (p0, p1), (c0, c1)
    else:
        return None
    next_users = users.get(NodeId(act_node.op_id)) or ()
    if len(next_users) != 1:
        return None
    nxt = by_id.get(next_users[0].value)
    if nxt is None:
        return None
    pre_quant: LogicalOpNode | None = None
    down = nxt
    if nxt.execution.moe.ffn_role.text_or("") != "down":
        if nxt.semantic_kind not in {"quantize", "rmsnorm_quant"}:
            return None
        down_users = users.get(NodeId(nxt.op_id)) or ()
        if len(down_users) != 1:
            return None
        pre_quant = nxt
        consumer_down = by_id.get(down_users[0].value)
        if consumer_down is None or consumer_down.execution.moe.ffn_role.text_or("") != "down":
            return None
        down = consumer_down
    if down.execution.moe.ffn_category.text_or("") != cat:
        return None
    return _PairedFfnLogical(producers, branch_casts, act_node, pre_quant, down)


def _scale_activation_logical(
    node: LogicalOpNode, *, rows: int, local_w: int, old_rows: int, old_w: int,
    dep_ids: tuple[str, ...], width: int,
) -> LogicalOpNode:
    dt = parse_dtype_code(_node_primary_dtype(node))
    new_shape = (int(rows), int(local_w))
    in_dt = node.logical_inputs[0].dtype if node.logical_inputs else dt
    return replace(
        node,
        logical_inputs=tuple(tensor_spec("output", new_shape, in_dt) for _ in dep_ids) or (tensor_spec("output", new_shape, in_dt),),
        logical_outputs=(tensor_spec("output", new_shape, dt),),
        data_deps=dep_ids, control_deps=(),
        input_producers=tuple((idx, dep, "output") for idx, dep in enumerate(dep_ids)),
        logical_attrs=replace(node.logical_attrs, root_elements=Slot.of(max(1, old_rows * old_w))),
        sharding=replace(node.sharding, local_tp_applied=Slot.of(True), local_tp_width=Slot.of(width)),
    )


def _rewrite_paired_ffn_logical(
    paired: _PairedFfnLogical, *, role: str, down_role: str, factor: int, stride: int,
    group: Sequence[int], pad_tok: int, quant: QuantSpec | None,
    op_scope: op_enums.CaptureProducerScope, column_pre: LogicalOpNode | None,
) -> tuple[LogicalOpNode, ...]:
    """Emit pure SSA Megatron FFN: AllGather -> (gate_up | gate+up) -> act -> [quant] -> down -> RS."""
    gate_up, act_node, pre_quant, down = paired.producers[0], paired.act_node, paired.pre_quant, paired.down_node
    m, _, hidden = _require_matrix_dims(gate_up)
    inter_w = _require_matrix_dims(down)[2]
    local_w, gathered_tok = _local_output_width(inter_w, factor), factor * pad_tok
    act_dt = column_pre.quant.input_format.text_or(_node_activation_dtype(gate_up)) if column_pre is not None else _node_activation_dtype(gate_up)
    gather = _collective_logical(
        gate_up, suffix="gather", family="allgather", local_rows=pad_tok, shape=(gathered_tok, hidden),
        role=role, group=group, width=factor, deps=_node_deps(column_pre) if column_pre is not None else _node_deps(gate_up),
        scope=op_scope, dtype=act_dt, stride=stride, input_shape=(pad_tok, hidden),
        ports=OpPortContract(input_bindings=column_pre.ports.input_bindings) if column_pre is not None else EMPTY_OP_PORT_CONTRACT,
    )
    emitted: list[LogicalOpNode] = [gather]
    column_input = _column_gemm_input_logical(gate_up, column_pre, gather.op_id, gathered_tok, factor, emitted)
    is_split, w_ratio = len(paired.producers) > 1, float(local_w) / float(max(1, inter_w))
    act_dep_ids: list[str] = []
    for prod, bcast in zip(paired.producers, paired.branch_casts, strict=True):
        prod = replace(
            prod,
            ports=replace(
                prod.ports,
                input_bindings=column_input.ports.input_bindings,
                activation_producer=column_input.ports.activation_producer,
                payload_producer=column_input.ports.payload_producer,
                source_output=column_input.ports.source_output,
            ),
        )
        p_gemm = _rewrite_matrix_logical(prod, gemm_id=f"{prod.op_id}:local_tp:gemm", rows=gathered_tok, cols=local_w if is_split else 2 * local_w, reduced=hidden, partition=ROLE_COLUMN, width=factor, dep_ids=column_input.data_deps, weight_ratio=w_ratio, quant=quant)
        emitted.append(p_gemm)
        if bcast is not None:
            scaled_bc = _scale_activation_logical(bcast, rows=gathered_tok, local_w=local_w, old_rows=max(1, bcast.sharding.local_tp_template_rows.value_or(m)), old_w=inter_w, dep_ids=(p_gemm.op_id,), width=factor)
            emitted.append(scaled_bc)
            act_dep_ids.append(scaled_bc.op_id)
        else:
            act_dep_ids.append(p_gemm.op_id)
    scaled_act = _scale_activation_logical(act_node, rows=gathered_tok, local_w=local_w, old_rows=max(1, act_node.sharding.local_tp_template_rows.value_or(m)), old_w=inter_w, dep_ids=tuple(act_dep_ids), width=factor)
    emitted.append(scaled_act)
    down_dep, scale_ratio = scaled_act.op_id, None
    if pre_quant is not None:
        is_situ_upstream = (
            scaled_act.semantics.present and isinstance(scaled_act.semantics.value, VectorSemantics)
            and scaled_act.semantics.value.situ.present
        )
        requant = _received_quantizer_logical(
            pre_quant, rows=gathered_tok, local_k=local_w, full_k=inter_w,
            exchange_id=scaled_act.op_id, width=factor, attach_quant_semantics=not is_situ_upstream,
        )
        emitted.append(requant)
        down_dep = requant.op_id
        scale_ratio = float(gathered_tok) / float(max(1, pre_quant.sharding.local_tp_template_rows.value_or(m))) * w_ratio
    down_gemm = _rewrite_matrix_logical(down, gemm_id=f"{down.op_id}:local_tp:gemm", rows=gathered_tok, cols=hidden, reduced=local_w, partition=ROLE_ROW, width=factor, dep_ids=(down_dep,), weight_ratio=w_ratio, quant=quant, scale_ratio=scale_ratio)
    restore = _collective_logical(down, suffix="reduce_scatter", family="reduce_scatter", local_rows=pad_tok, shape=(pad_tok, hidden), role=down_role, group=group, width=factor, deps=(down_gemm.op_id,), scope=op_scope, dtype=_node_output_dtype(down), public_id=down.op_id, stride=stride, input_shape=(gathered_tok, hidden))
    return (*emitted, down_gemm, restore)


def _logits_tp_gather_logical(
    node: LogicalOpNode, by_id: Mapping[str, LogicalOpNode], users: Mapping[NodeId, tuple[NodeId, ...]],
) -> LogicalOpNode | None:
    for uid in users.get(NodeId(node.op_id)) or ():
        cand = by_id.get(uid.value)
        if (cand is not None and cand.semantic_kind == "allgather"
                and _node_deps(cand) == (node.op_id,)
                and cand.sharding.group_axis == Slot.of(AxisName("tp"))
                and cand.layer_idx == node.layer_idx):
            return cand
    return None


def _localize_logits_shard_ports_logical(
    node: LogicalOpNode, ports: OpPortContract, *, col_rows: int, local_n: int,
) -> OpPortContract:
    shard_output = TensorGeometry(
        PortName("output"), Slot.of(parse_dtype_code(_node_output_dtype(node))), Slot.of((col_rows, local_n)),
    )
    return replace(
        ports, primary_output=EMPTY_SLOT, component_exit=EMPTY_SLOT, output_layout=EMPTY_SLOT, published_call_output=EMPTY_SLOT,
        tensor_outputs=(shard_output,), source_views=(),
    )


def _contiguous_strides(shape: Sequence[int]) -> tuple[int, ...]:
    stride, out = 1, []
    for size in reversed(shape):
        out.append(stride)
        stride *= max(1, size)
    return tuple(reversed(out))


def _resolve_scale_identity_logical(
    node: LogicalOpNode, by_id: Mapping[str, LogicalOpNode],
) -> tuple[PortBindingRecord | None, _ScaleGatherKey | None, Slot[tuple[PortBindingRecord, ...]], tuple[str, ...]]:
    operands = node.execution.operands.value_or(OperandExecutionDeclaration())
    explicit = node.ports.input_bindings.value_or(())
    scale_producer = domain_id_text(operands.activation_scale_producer)
    scale_binding = next((b for b in explicit if b.port.value in {"activation_scales", "scale"}), None)
    if scale_binding is None and scale_producer:
        scale_binding = PortBindingRecord(NodeId(scale_producer), PortName("activation_scales"))
    scale_identity: _ScaleGatherKey | None = None
    for dep in ((scale_binding.producer.value,) if scale_binding is not None else _node_deps(node)):
        prod = by_id.get(dep)
        if prod is None:
            continue
        name = scale_binding.port.value if scale_binding is not None else "activation_scales"
        geom = next((g for g in prod.ports.tensor_outputs if g.port.value == name), None)
        if geom is not None:
            sc_dt = geom.dtype.value.value if geom.dtype.present else _node_primary_dtype(prod)
            sc_shape = geom.shape.value if geom.shape.present else _node_output_shape(prod)
            if geom.layout.present:
                lay = geom.layout.value
                sc_storage = lay.storage_shape.value if lay.storage_shape.present else sc_shape
                sc_strides = lay.strides or _contiguous_strides(sc_storage)
                sc_offset = lay.offset
            else:
                sc_storage, sc_strides, sc_offset = sc_shape, (), 0
            scale_binding = PortBindingRecord(NodeId(dep), PortName(name))
            scale_identity = (scale_binding, sc_dt, sc_shape, sc_storage, sc_strides, sc_offset)
            break
        spec = next((s for s in prod.logical_outputs if s.name == name), None)
        if spec is not None:
            scale_binding = PortBindingRecord(NodeId(dep), PortName(name))
            scale_identity = (scale_binding, spec.dtype.value, spec.shape, spec.shape, (), 0)
            break
        if name == "activation_scales" and prod.quant.activation_scale_format.present:
            sc_dt = prod.quant.activation_scale_format.text_or("")
            prod_shape = _node_output_shape(prod)
            sc_shape = prod.quant.activation_scale_shape.value_or((prod_shape[0], 1) if prod_shape else ())
            if sc_dt and sc_shape:
                scale_binding = PortBindingRecord(NodeId(dep), PortName(name))
                scale_identity = (scale_binding, sc_dt, sc_shape, sc_shape, (), 0)
                break
    gather_deps = _node_deps(node)
    gather_bindings = Slot.of(tuple(b for b in explicit if b.port.value not in {"activation_scales", "scale"}))
    if scale_binding is not None and scale_binding.producer.value in gather_deps and len(gather_deps) > 1:
        payload_source = domain_id_text(node.ports.payload_producer) or domain_id_text(node.ports.activation_producer)
        if scale_binding.producer.value != payload_source and not any(
            b.producer == scale_binding.producer for b in gather_bindings.value
        ):
            gather_deps = tuple(dep for dep in gather_deps if dep != scale_binding.producer.value)
    return scale_binding, scale_identity, gather_bindings, gather_deps


def _tp_logits_gather_logical(
    anchor: LogicalOpNode, *, op_id: str, dep_id: str, rows: int, shard_vocab: int,
    full_vocab: int, tp: int, dtype: str,
) -> LogicalOpNode:
    """Emit outer TP AllGather completing a composed fine-grained LM-head exchange."""
    dt = parse_dtype_code(str(dtype))
    in_shape, out_shape = (rows, shard_vocab), (rows, full_vocab)
    shard_bytes = int(round(rows * shard_vocab * dtype_bytes(dt.value)))
    sharding = OpShardingContract(
        group_axis=Slot.of(AxisName("tp")), comm_axis=Slot.of(AxisName("tp")),
        collective=Slot.of("allgather"), comm_group_size=Slot.of(tp),
        steps=Slot.of(tp - 1), wire_bytes=Slot.of(float((tp - 1) * shard_bytes)),
    )
    return LogicalOpNode(
        op_id, "allgather", anchor.layer_idx, anchor.role,
        (tensor_spec("x", in_shape, dt),), (tensor_spec("output", out_shape, dt),),
        (dep_id,), (), "collective",
        semantics=Slot.of(CollectiveSemantics(
            collective_kind="allgather", comm_domain="tp", ordered_group_ranks=tuple(range(tp)),
        )),
        input_producers=((0, dep_id, "output"),),
        logical_attrs=LogicalOpAttributes(
            group_axis=Slot.of(AxisName("tp")), world_size=Slot.of(tp), comm_dtype=Slot.of(dt), dim=Slot.of(1),
        ),
        ports=EMPTY_OP_PORT_CONTRACT, quant=OpQuantContract(payload_dtype=anchor.quant.payload_dtype),
        sharding=sharding, execution=OpExecutionContract(), capture=anchor.capture,
        stage=anchor.stage, requests=anchor.requests, stream=anchor.stream,
    )


def _rewrite_column_projection_logical(
    node: LogicalOpNode, *, role: str, factor: int, stride: int, group: Sequence[int],
    total_tok: int, pad_tok: int, quant: QuantSpec | None, op_scope: op_enums.CaptureProducerScope,
    by_id: Mapping[str, LogicalOpNode], users: Mapping[NodeId, tuple[NodeId, ...]],
    model: ModelSpec | None = None, shared_gathers: dict[_GatherKey, str] | None = None,
    column_pre: LogicalOpNode | None = None,
) -> tuple[LogicalOpNode, ...]:
    m, n, k = _require_matrix_dims(node)
    act, out = _node_activation_dtype(node), _node_output_dtype(node)
    if column_pre is not None:
        act, gather_deps, gather_bindings = column_pre.quant.input_format.text_or(act), _node_deps(column_pre), column_pre.ports.input_bindings
        scale_binding, scale_identity = None, None
    else:
        scale_binding, scale_identity, gather_bindings, gather_deps = _resolve_scale_identity_logical(node, by_id)
    gemm_id, full_n, vocab = f"{node.op_id}:local_tp:gemm", n, n
    is_logits, is_logits_exit, token_work = role in {ROLE_LOGITS, ROLE_DRAFT_LOGITS}, _is_vocab_logits_exit(node), node.execution.token_work
    proposal = node if _draft_proposal_head(node) else None
    tp_gather: LogicalOpNode | None = None
    if is_logits:
        tp_gather = _logits_tp_gather_logical(node, by_id, users)
        if tp_gather is not None:
            full_n = _node_output_shape(tp_gather)[-1]
        elif proposal is None and stride > 1 and not _is_globally_replicated_logical(node, role, None, model):
            full_n = n * stride
        full_n = token_work.vocab_padded_size.value_or(full_n)
        vocab = token_work.vocab_size.value_or(model.vocab_size if _layer_scope_logical(node) != "draft" and model is not None else full_n)
        full_n = max(full_n, vocab)
    slices = _packed_slices(node.ports)
    composed_logits_tp = is_logits and stride > 1
    total_vocab_shards = factor * stride if composed_logits_tp else factor
    local_n = _packed_local_width(slices, total_vocab_shards, full_n, quant, role=role)
    if composed_logits_tp and full_n >= total_vocab_shards * local_n and full_n % total_vocab_shards == 0:
        local_n = full_n // total_vocab_shards
    restore_payload = _column_restore_reshard_bytes(slices, pad_tok=pad_tok, width=factor, local_n=local_n, full_n=full_n, dtype=out, is_logits=is_logits)
    col_rows = factor * pad_tok if is_logits else total_tok
    restore_n = factor * local_n if is_logits else full_n
    full_eff_vocab = total_vocab_shards * local_n if composed_logits_tp else restore_n
    ports = replace(node.ports, packed_projection_slices=_localize_packed_slices(slices, factor, col_rows))
    clear_exit = False
    if is_logits:
        token_work = replace(token_work, vocab_size=Slot.of(vocab), vocab_padded_size=Slot.of(full_eff_vocab), vocab_cols_per_rank=Slot.of(local_n))
        if node.is_component_exit or ports.component_exit.value_or(False):
            ports = _localize_logits_shard_ports_logical(node, ports, col_rows=col_rows, local_n=local_n)
            clear_exit = True
    localized = replace(
        node, is_component_exit=False if clear_exit else node.is_component_exit,
        published_call_output_port=EMPTY_SLOT if clear_exit else node.published_call_output_port,
        ports=ports, execution=replace(node.execution, token_work=token_work),
    )
    gather_key = None if is_logits else (
        int(node.stage), op_scope, gather_deps, int(factor), int(stride), tuple(int(rank) for rank in group),
        int(col_rows), int(k), str(act), str(node.stream or ""), gather_bindings.value_or(()), scale_identity,
    )
    scale_shape = scale_identity[2] if scale_identity is not None else ()
    gather_scales = bool(scale_shape) and scale_shape[0] == m and col_rows != m
    emitted: list[LogicalOpNode] = []
    shared_gather_id = shared_gathers.get(gather_key) if (gather_key is not None and shared_gathers is not None) else None
    if shared_gather_id is not None:
        if gather_scales:
            scale_binding = PortBindingRecord(NodeId(f"{shared_gather_id}_scales"), PortName("activation_scales"))
        gather_id = shared_gather_id
    else:
        if is_logits_exit and pad_tok > m:
            pad = vocab_pad_rows_logical(op_id=f"{node.op_id}:local_tp:pad", deps=gather_deps, stage=node.stage, requests=node.requests, phase=node.role, dtype=act, rows=m, padded_rows=pad_tok, width=k)
            pad_producers = tuple((idx, r.producer.value, r.port.value) for idx, r in enumerate(gather_bindings.value)) if gather_bindings.present and gather_bindings.value else pad.input_producers
            emitted.append(replace(pad, capture=node.capture, stream=node.stream, input_producers=pad_producers, ports=replace(pad.ports, input_bindings=gather_bindings)))
            gather_deps, gather_bindings = (pad.op_id,), EMPTY_SLOT
        gather_ports = OpPortContract(input_bindings=gather_bindings, input_shape=Slot.of((pad_tok, k)) if is_logits_exit else EMPTY_SLOT, output_shape=Slot.of((col_rows, k)) if is_logits_exit else EMPTY_SLOT)
        gather = _collective_logical(node, suffix="gather", family="allgather", local_rows=pad_tok, shape=(col_rows, k), role=role, group=group, width=factor, deps=gather_deps, scope=op_scope, dtype=act, stride=stride, input_shape=(pad_tok, k), ports=gather_ports)
        if gather_key is not None and shared_gathers is not None:
            shared_gathers[gather_key] = gather.op_id
        emitted.append(gather)
        gather_id = gather.op_id
        if gather_scales and scale_binding is not None and scale_identity is not None:
            sc_dt, columns, gathered_shape = scale_identity[1], math.prod(scale_shape[1:]), (col_rows, *scale_shape[1:])
            sc_ports = OpPortContract(input_bindings=Slot.of((scale_binding,)), tensor_outputs=(TensorGeometry(PortName("activation_scales"), Slot.of(parse_dtype_code(sc_dt)), Slot.of(gathered_shape)),))
            scale_gather = _collective_logical(node, suffix="gather_scales", family="allgather", local_rows=pad_tok, shape=(col_rows, columns), role=role, group=group, width=factor, deps=(scale_binding.producer.value,), scope=op_scope, dtype=sc_dt, stride=stride, input_shape=(pad_tok, columns), ports=sc_ports, output_port_name="activation_scales")
            emitted.append(replace(scale_gather, logical_outputs=(tensor_spec("activation_scales", gathered_shape, parse_dtype_code(sc_dt)),)))
            scale_binding = PortBindingRecord(NodeId(scale_gather.op_id), PortName("activation_scales"))
    localized = _column_gemm_input_logical(localized, column_pre, gather_id, col_rows, factor, emitted, scale_binding)
    gemm = _rewrite_matrix_logical(localized, gemm_id=gemm_id, rows=col_rows, cols=local_n, reduced=k, partition=ROLE_COLUMN, width=factor, dep_ids=localized.data_deps, weight_ratio=float(local_n) / float(max(1, n)), quant=quant)
    restore_ports = OpPortContract(packed_projection_slices=node.ports.packed_projection_slices, input_shape=Slot.of((col_rows, local_n)) if is_logits_exit else EMPTY_SLOT, output_shape=Slot.of((pad_tok, restore_n)) if is_logits_exit else EMPTY_SLOT)
    restore = _collective_logical(node, suffix="exchange", family="alltoall", payload=restore_payload, shape=(pad_tok if is_logits_exit else m, restore_n), role=role, group=group, width=factor, deps=(gemm.op_id,), scope=op_scope, dtype=out, public_id=node.op_id, stride=stride, input_shape=(col_rows, local_n), ports=restore_ports)
    if composed_logits_tp:
        outer_id = tp_gather.op_id if tp_gather is not None else f"{node.op_id}_gather"
        if proposal is not None and tp_gather is None:
            restore = replace(restore, op_id=f"{node.op_id}:local_tp:exchange")
            outer_id = node.op_id
        outer_ag = _tp_logits_gather_logical(
            node, op_id=outer_id, dep_id=restore.op_id, rows=pad_tok if is_logits_exit else m,
            shard_vocab=restore_n, full_vocab=full_eff_vocab, tp=stride, dtype=out,
        )
        if is_logits_exit:
            outer_ag = publish_logits_logical(
                outer_ag, rows=int(token_work.selected_token_rows.value_or(float(m))),
                vocab=vocab, storage_rows=pad_tok, storage_vocab=full_eff_vocab, proposal=proposal,
            )
        return (*emitted, gemm, restore, outer_ag)
    if is_logits_exit:
        restore = publish_logits_logical(restore, rows=int(token_work.selected_token_rows.value_or(float(m))), vocab=vocab, storage_rows=pad_tok, storage_vocab=restore_n, proposal=proposal)
    return (*emitted, gemm, restore)


def _rewrite_single_projection_logical(
    node: LogicalOpNode, *, role: str, partition: _Partition, factor: int, stride: int,
    group: Sequence[int], total_tok: int, pad_tok: int, quant: QuantSpec | None,
    op_scope: op_enums.CaptureProducerScope, by_id: Mapping[str, LogicalOpNode],
    users: Mapping[NodeId, tuple[NodeId, ...]], model: ModelSpec | None = None,
    shared_gathers: dict[_GatherKey, str] | None = None, column_pre: LogicalOpNode | None = None,
    row_pre: LogicalOpNode | None = None,
) -> tuple[LogicalOpNode, ...]:
    if partition == ROLE_COLUMN:
        return _rewrite_column_projection_logical(node, role=role, factor=factor, stride=stride, group=group, total_tok=total_tok, pad_tok=pad_tok, quant=quant, op_scope=op_scope, by_id=by_id, users=users, model=model, shared_gathers=shared_gathers, column_pre=column_pre)
    m, n, k = _require_matrix_dims(node)
    act, out, gemm_id = _node_activation_dtype(node), _node_output_dtype(node), f"{node.op_id}:local_tp:gemm"
    if partition == ROLE_GROUP_A:
        lg = max(1, node.execution.lowering.matrix_groups.value_or(1)) // factor
        ex = _collective_logical(node, suffix="exchange", family="alltoall", payload=_local_tp_reshard_bytes("alltoall", local_rows=pad_tok, cols=lg * k, width=factor, dtype=act), shape=(total_tok * lg, k), role=role, group=group, width=factor, deps=_node_deps(node), scope=op_scope, dtype=act, stride=stride, input_shape=(m, k))
        gemm = _rewrite_matrix_logical(node, gemm_id=node.op_id, rows=total_tok * lg, cols=n, reduced=k, partition=partition, width=factor, dep_ids=(ex.op_id,), weight_ratio=1 / float(factor), quant=quant, groups=lg)
        return (ex, gemm)
    if partition == ROLE_GROUP_B:
        gemm = _rewrite_matrix_logical(node, gemm_id=gemm_id, rows=total_tok, cols=n, reduced=k // factor, partition=partition, width=factor, dep_ids=_node_deps(node), weight_ratio=1 / float(factor), quant=quant, groups=1)
        restore = _collective_logical(node, suffix="reduce_scatter", family="reduce_scatter", local_rows=pad_tok, shape=(m, n), role=role, group=group, width=factor, deps=(gemm.op_id,), scope=op_scope, dtype=out, public_id=node.op_id, stride=stride, input_shape=(total_tok, n))
        return (gemm, restore)
    local_k = _local_dimension(k, factor, quant)
    source = _node_deps(row_pre) if row_pre is not None else _node_deps(node)
    exchange_dtype = row_pre.quant.input_format.text_or(act) if row_pre is not None else act
    out_nodes: list[LogicalOpNode] = []
    # All-to-all already declares its input and received shapes. A
    # control-only barrier here would sever the producer's data edge.
    ex = _collective_logical(node, suffix="exchange", family="alltoall", payload=_local_tp_reshard_bytes("alltoall", local_rows=pad_tok, cols=local_k, width=factor, dtype=exchange_dtype), shape=(total_tok, local_k), role=role, group=group, width=factor, deps=source, scope=op_scope, dtype=exchange_dtype, stride=stride, input_shape=(m, k))
    out_nodes.append(ex)
    gemm_dep, scale_ratio = ex.op_id, None
    if row_pre is not None:
        requantized = _received_quantizer_logical(row_pre, rows=total_tok, local_k=local_k, full_k=k, exchange_id=ex.op_id, width=factor)
        out_nodes.append(requantized)
        gemm_dep, scale_ratio = requantized.op_id, float(total_tok) / float(max(1, m)) * float(local_k) / float(max(1, k))
    gemm = _rewrite_matrix_logical(node, gemm_id=gemm_id, rows=total_tok, cols=n, reduced=local_k, partition=partition, width=factor, dep_ids=(gemm_dep,), weight_ratio=float(local_k) / float(max(1, k)), quant=quant, scale_ratio=scale_ratio)
    restore = _collective_logical(node, suffix="reduce_scatter", family="reduce_scatter", local_rows=pad_tok, shape=(m, n), role=role, group=group, width=factor, deps=(gemm.op_id,), scope=op_scope, dtype=out, public_id=node.op_id, stride=stride, input_shape=(total_tok, n))
    return (*out_nodes, gemm, restore)


def _node_redirects(old: LogicalOpNode, new: LogicalOpNode) -> dict[PortRef, PortRef]:
    new_names = {spec.name for spec in new.logical_outputs}
    default_port = new.logical_outputs[0].name if new.logical_outputs else "output"
    if not old.logical_outputs:
        return {PortRef(NodeId(old.op_id), PortName("output")): PortRef(NodeId(new.op_id), PortName(default_port))}
    return {
        PortRef(NodeId(old.op_id), PortName(spec.name)): PortRef(
            NodeId(new.op_id), PortName(spec.name if spec.name in new_names else default_port),
        )
        for spec in old.logical_outputs
    }


def lower_local_projection_tp_logical(
    nodes: Sequence[LogicalOpNode], *, model: ModelSpec, runtime: Software, machine: Hardware,
    replica: int, cohort_views: Mapping[int, Sequence[RequestView] | None], scope: op_enums.CaptureProducerScope,
    peer_rows: Mapping[tuple[int, str], Mapping[int, int]] | None = None,
    policy: PerLinearShardingPolicy | None = None,
) -> tuple[LogicalOpNode, ...]:
    """Pure SSA Local-TP projection rewrite via ``build_def_use_index`` + ``replace_subgraph_nodes``."""
    seq = tuple(nodes)
    if policy is None and not runtime.parallel.linear_sharding.placements and vocab_tp_width(runtime) == 1:
        return seq
    _validate_local_projection_placement(machine, runtime.parallel)
    by_id, users = {n.op_id: n for n in seq}, build_def_use_index(seq)
    paired_blocks: dict[str, _PairedFfnLogical] = {}
    paired_members: set[str] = set()
    logits_gathers: dict[str, LogicalOpNode] = {}
    row_pre_by_op: dict[str, LogicalOpNode] = {}
    for cand in seq:
        c_role = _role_logical(cand)
        if not c_role or cand.sharding.local_tp_applied.value_or(False) or _effective_factor_logical(cand, c_role, runtime, model, policy)[0] <= 1:
            continue
        if c_role in {ROLE_LOGITS, ROLE_DRAFT_LOGITS} and (tp_g := _logits_tp_gather_logical(cand, by_id, users)) is not None:
            logits_gathers[cand.op_id] = tp_g
        if (matched := _match_paired_ffn_logical(cand, c_role, by_id, users)) is not None:
            paired_blocks[cand.op_id] = matched
            paired_members.update(nid.value for nid in matched.matched_ids()[1:])
            continue
        if cand.op_id not in paired_members and _partition_kind_logical(c_role, cand) == ROLE_ROW and (pre := _row_pre_quantizer_logical(cand, by_id, users)) is not None:
            row_pre_by_op[cand.op_id] = pre
    column_quantizers, producer_changes = _column_pre_quantizers_logical(seq, by_id, users, runtime, model, policy)
    session = SubgraphRewriteSession(seq)
    retired_quants: list[str] = []
    for old_id, rep in producer_changes.items():
        if rep is None:
            retired_quants.append(old_id)
        elif rep.op_id != old_id:
            session.replace_subgraph((NodeId(old_id),), (rep,), _node_redirects(by_id[old_id], rep), preserve_shape=False, preserve_dtype=False)
    shared_gathers: dict[_GatherKey, str] = {}
    for op_id in tuple(n.op_id for n in session.nodes if n.op_id not in paired_members):
        cur_by_id = session.by_id
        node = cur_by_id.get(op_id)
        if node is None or not (role := _role_logical(node)) or node.sharding.local_tp_applied.value_or(False):
            continue
        factor, stride = _effective_factor_logical(node, role, runtime, model, policy)
        if factor <= 1:
            continue
        partition, group = _partition_kind_logical(role, node), _groups_for(machine, runtime, replica, node.stage, factor, stride=stride)
        lowering = node.execution.lowering
        if node.source_boundary or lowering.implementation.present:
            impl = lowering.implementation.value_or("") or (lowering.kernel.value.value if lowering.kernel.present else "source")
            if (adapter := _RETARGET_ADAPTERS.get().get(impl)) is None:
                raise ModelingError(f"local_tp_source_placement_unsupported:{impl}")
            node = adapter(node, width=factor, role=role, group=group, partition=partition)
        m, _, k = _require_matrix_dims(node)
        quant, op_scope = _quant_for_node(model, node), _layer_scope_logical(node) or scope or "target"
        op_peers = peer_rows.get((int(node.stage), node.op_id)) if peer_rows is not None else None
        groups = max(1, node.execution.lowering.matrix_groups.value_or(1)) if partition == ROLE_GROUP_A else 1
        if (partition == ROLE_GROUP_A and groups % factor != 0) or (partition == ROLE_GROUP_B and k % factor != 0):
            raise ModelingError("local_tp_group_geometry_indivisible")
        logits = _is_vocab_logits_exit(node)
        counts = _row_counts({} if logits else cohort_views, group, m // groups, op_peers)
        total_tok, pad_tok = sum(counts), max(counts, default=0)
        if total_tok <= 0 and not logits:
            if op_id in paired_blocks:
                mp = paired_blocks[op_id]
                rep_empty = (*(_empty_passthrough_logical(cur_by_id[p.op_id], factor) for p in mp.producers), _empty_passthrough_logical(cur_by_id[mp.down_node.op_id], factor))
                session.replace_subgraph(mp.matched_ids(), rep_empty, _node_redirects(cur_by_id[mp.down_node.op_id], rep_empty[-1]), preserve_shape=False, preserve_dtype=False)
            else:
                empty_node = _empty_passthrough_logical(node, factor)
                session.replace_subgraph((NodeId(op_id),), (empty_node,), _node_redirects(node, empty_node), preserve_shape=False, preserve_dtype=False)
            continue
        if op_id in paired_blocks:
            mp = paired_blocks[op_id]
            cur_paired = _PairedFfnLogical(
                tuple(cur_by_id[p.op_id] for p in mp.producers),
                tuple(cur_by_id[c.op_id] if c is not None else None for c in mp.branch_casts),
                cur_by_id[mp.act_node.op_id], cur_by_id[mp.pre_quant.op_id] if mp.pre_quant is not None else None,
                cur_by_id[mp.down_node.op_id],
            )
            down_role = ROLE_DENSE_MLP_DOWN if role == ROLE_DENSE_MLP_UP else ROLE_SHARED_EXPERT_DOWN
            rep_nodes = _rewrite_paired_ffn_logical(cur_paired, role=role, down_role=down_role, factor=factor, stride=stride, group=group, pad_tok=pad_tok, quant=quant, op_scope=op_scope, column_pre=column_quantizers.get(op_id))
            session.replace_subgraph(cur_paired.matched_ids(), rep_nodes, _node_redirects(cur_paired.down_node, rep_nodes[-1]), preserve_shape=False, preserve_dtype=False)
            continue
        row_pre = cur_by_id.get(row_pre_by_op[op_id].op_id) if op_id in row_pre_by_op else None
        cur_users = {NodeId(op_id): tuple(NodeId(u) for u in session.users_of(op_id))}
        rep_nodes = _rewrite_single_projection_logical(node, role=role, partition=partition, factor=factor, stride=stride, group=group, total_tok=total_tok, pad_tok=pad_tok, quant=quant, op_scope=op_scope, by_id=cur_by_id, users=cur_users, model=model, shared_gathers=shared_gathers, column_pre=column_quantizers.get(op_id), row_pre=row_pre)
        matched_ids = [*([] if row_pre is None else [NodeId(row_pre.op_id)]), NodeId(op_id)]
        redirects = _node_redirects(node, rep_nodes[-1])
        if op_id in logits_gathers and logits_gathers[op_id].op_id in cur_by_id:
            lg = cur_by_id[logits_gathers[op_id].op_id]
            matched_ids.append(NodeId(lg.op_id))
            redirects.update(_node_redirects(lg, rep_nodes[-1]))
        session.replace_subgraph(tuple(matched_ids), rep_nodes, redirects, preserve_shape=False, preserve_dtype=False)
    for quant_id in retired_quants:
        if quant_id in session.by_id:
            session.replace_subgraph((NodeId(quant_id),), (), {}, preserve_shape=False, preserve_dtype=False)
    return session.result()


def _synth_idle_block_logical(
    tmpl: LogicalOpNode, paired: _PairedFfnLogical | None, dep_ids: tuple[str, ...],
) -> list[LogicalOpNode]:
    """Build pure SSA zero-row template nodes for an idle peer, preserving paired FFN structure."""
    def _zero_matrix(node: LogicalOpNode, deps: tuple[str, ...], *, is_logits: bool = False) -> LogicalOpNode:
        _, n, k = _require_matrix_dims(node)
        in_dt = node.logical_inputs[0].dtype if node.logical_inputs else parse_dtype_code(_node_activation_dtype(node))
        out_dt = node.logical_outputs[0].dtype if node.logical_outputs else parse_dtype_code(_node_output_dtype(node))
        work = replace(node.execution.token_work, selected_token_rows=Slot.of(0.0)) if is_logits else node.execution.token_work
        return replace(
            node, requests=(), data_deps=deps, control_deps=(),
            input_producers=((0, deps[0], "output"),) if deps else (),
            logical_inputs=(tensor_spec("x", (0, k), in_dt),),
            logical_outputs=(tensor_spec("output", (0, n), out_dt),),
            logical_attrs=replace(node.logical_attrs, matrix_geometry=Slot.of(LogicalMatrixGeometry(0, n, k))),
            execution=replace(
                node.execution, token_work=work,
                matrix=Slot.of(replace(node.execution.matrix.value, matrix_shape=Slot.of((0, n, k))))
                if node.execution.matrix.present else node.execution.matrix,
            ),
        )

    def _zero_vec(node: LogicalOpNode, deps: tuple[str, ...]) -> LogicalOpNode:
        old_shape = _node_output_shape(node)
        old_rows, z_shape = (max(1, int(old_shape[0])) if old_shape else 1), (0, *tuple(int(d) for d in old_shape[1:]))
        in_dt = node.logical_inputs[0].dtype if node.logical_inputs else parse_dtype_code(_node_primary_dtype(node))
        out_dt = node.logical_outputs[0].dtype if node.logical_outputs else in_dt
        return replace(
            node, requests=(), data_deps=deps, control_deps=(),
            input_producers=tuple((idx, d, "output") for idx, d in enumerate(deps)),
            logical_inputs=(tensor_spec("output", z_shape, in_dt),),
            logical_outputs=(tensor_spec("output", z_shape, out_dt),),
            sharding=replace(node.sharding, local_tp_template_rows=Slot.of(old_rows)),
        )

    if paired is None:
        return [_zero_matrix(tmpl, dep_ids, is_logits=_role_logical(tmpl) in {ROLE_LOGITS, ROLE_DRAFT_LOGITS})]
    chain, act_dep_ids = [], []
    for prod, bcast in zip(paired.producers, paired.branch_casts, strict=True):
        z_prod = _zero_matrix(prod, dep_ids)
        chain.append(z_prod)
        if bcast is not None:
            z_bc = _zero_vec(bcast, (z_prod.op_id,))
            chain.append(z_bc)
            act_dep_ids.append(z_bc.op_id)
        else:
            act_dep_ids.append(z_prod.op_id)
    synth_act = _zero_vec(paired.act_node, tuple(act_dep_ids))
    chain.append(synth_act)
    down_dep = synth_act.op_id
    if paired.pre_quant is not None:
        synth_pq = _zero_vec(paired.pre_quant, (synth_act.op_id,))
        chain.append(synth_pq)
        down_dep = synth_pq.op_id
    chain.append(_zero_matrix(paired.down_node, (down_dep,)))
    return chain


def _resize_tensor_ports(ports: tuple[TensorGeometry, ...], shape: tuple[int, int]) -> tuple[TensorGeometry, ...]:
    if not ports:
        return ()
    first, layout = ports[0], ports[0].layout
    if layout.present:
        lay = layout.value
        layout = Slot.of(replace(lay, shape=Slot.of(shape), strides=(shape[1], 1), storage_shape=Slot.of(shape) if lay.storage_shape.present else EMPTY_SLOT, storage_elements=Slot.of(shape[0] * shape[1]) if lay.storage_elements.present else EMPTY_SLOT))
    return (replace(first, shape=Slot.of(shape), layout=layout), *ports[1:])


def _resize_vocab_collective_logical(
    node: LogicalOpNode, input_shape: tuple[int, int], output_shape: tuple[int, int], wire_bytes: float,
) -> LogicalOpNode:
    dt = parse_dtype_code(_node_primary_dtype(node))
    return replace(
        node, logical_inputs=(tensor_spec("output", input_shape, dt),), logical_outputs=(tensor_spec("output", output_shape, dt),),
        sharding=replace(node.sharding, wire_bytes=Slot.of(wire_bytes)),
        ports=replace(node.ports, input_shape=Slot.of(input_shape), output_shape=Slot.of(output_shape), tensor_inputs=_resize_tensor_ports(node.ports.tensor_inputs, input_shape), tensor_outputs=_resize_tensor_ports(node.ports.tensor_outputs, output_shape)),
    )


def _is_scoped_vocab_head_exit(node: LogicalOpNode, by_id: Mapping[str, LogicalOpNode]) -> bool:
    if not (node.is_component_exit or node.ports.component_exit.value_or(False)):
        return False
    if not node.execution.token_work.vocab_size.present or not node.sharding.group_axis.present:
        return False
    axis = node.sharding.group_axis.value
    if node.semantic_kind == "alltoall" and axis == AxisName("local_tp"):
        return True
    if node.semantic_kind == "allgather" and axis == AxisName("tp"):
        deps = _node_deps(node)
        if len(deps) == 1 and (prev := by_id.get(deps[0])) is not None:
            return prev.semantic_kind == "alltoall" and prev.sharding.group_axis.present and prev.sharding.group_axis.value == AxisName("local_tp")
    return False


def _align_scoped_vocab_heads_logical(
    graphs: Mapping[int, Sequence[LogicalOpNode]], runtime: Software, model: ModelSpec,
) -> dict[int, tuple[LogicalOpNode, ...]]:
    """Align scoped LM-head wire row counts across DP groups via ``replace_subgraph_nodes``."""
    width = vocab_tp_width(runtime, scope="lmhead")
    if width <= 1 or len(graphs) <= 1:
        return {replica: tuple(seq) for replica, seq in graphs.items()}
    tp = max(1, int(runtime.parallel.tp))
    head_rows: dict[tuple[int, int, str], int] = {}
    for replica, seq in graphs.items():
        seq_by_id = {n.op_id: n for n in seq}
        for node in seq:
            if _is_scoped_vocab_head_exit(node, seq_by_id):
                key, rows = (replica // width, node.stage, node.op_id), _node_output_shape(node)[0]
                head_rows[key] = max(head_rows.setdefault(key, rows), rows)
    result: dict[int, tuple[LogicalOpNode, ...]] = {}
    for replica, raw_seq in graphs.items():
        seq = tuple(raw_seq)
        for restored_id in [n.op_id for n in seq if (p := head_rows.get((replica // width, n.stage, n.op_id))) is not None and p != _node_output_shape(n)[0]]:
            by_id = {n.op_id: n for n in seq}
            restored = by_id[restored_id]
            padded = head_rows[(replica // width, restored.stage, restored.op_id)]
            composed = restored.semantic_kind == "allgather" and restored.sharding.group_axis.present and restored.sharding.group_axis.value == AxisName("tp")
            a2a_node = by_id[_node_deps(restored)[0]] if composed else restored
            head = by_id[_node_deps(a2a_node)[0]]
            gather, pad_id = by_id[_node_deps(head)[0]], f"{head.op_id}_hidden_pad"
            prior_pad, (gathered_rows, cols, hidden) = by_id.get(pad_id), _require_matrix_dims(head)
            rows, gather_dt = int(restored.execution.token_work.selected_token_rows.value), _node_primary_dtype(gather)
            a2a_dt, restored_dt = _node_output_dtype(a2a_node), _node_output_dtype(restored)
            pad = replace(vocab_pad_rows_logical(op_id=pad_id, deps=_node_deps(prior_pad) if prior_pad is not None else _node_deps(gather), stage=head.stage, requests=head.requests, phase=head.role, dtype=gather_dt, rows=rows, padded_rows=padded, width=hidden), capture=gather.capture, stream=gather.stream)
            updated_gather = replace(_resize_vocab_collective_logical(gather, (padded, hidden), (padded * width, hidden), _local_tp_reshard_bytes("allgather", local_rows=padded, cols=hidden, width=width, dtype=gather_dt)), data_deps=(pad_id,), control_deps=(), input_producers=((0, pad_id, "output"),))
            resized_head = _rewrite_matrix_logical(head, gemm_id=head.op_id, rows=padded * width, cols=cols, reduced=hidden, partition=ROLE_COLUMN, width=width, dep_ids=_node_deps(head), weight_ratio=1.0, quant=None if gathered_rows else _quant_for_node(model, head))
            if resized_head.ports.tensor_outputs:
                resized_head = replace(resized_head, ports=replace(resized_head.ports, tensor_outputs=_resize_tensor_ports(resized_head.ports.tensor_outputs, (padded * width, cols))))
            storage_vocab = _node_output_shape(restored)[-1]
            matched: tuple[NodeId, ...]
            if composed:
                tp_shard_vocab = cols * width
                updated_a2a = _resize_vocab_collective_logical(
                    a2a_node, (padded * width, cols), (padded, tp_shard_vocab),
                    _local_tp_reshard_bytes("alltoall", local_rows=padded, cols=cols, width=width, dtype=a2a_dt),
                )
                tp_wire = float((tp - 1) * padded * tp_shard_vocab * dtype_bytes(restored_dt))
                updated_ag = publish_logits_logical(
                    _resize_vocab_collective_logical(restored, (padded, tp_shard_vocab), (padded, storage_vocab), tp_wire),
                    rows=rows, vocab=restored.execution.token_work.vocab_size.value,
                    storage_rows=padded, storage_vocab=storage_vocab,
                )
                matched = (
                    (NodeId(pad_id), NodeId(gather.op_id), NodeId(head.op_id), NodeId(a2a_node.op_id), NodeId(restored.op_id))
                    if prior_pad is not None
                    else (NodeId(gather.op_id), NodeId(head.op_id), NodeId(a2a_node.op_id), NodeId(restored.op_id))
                )
                seq = _apply_rewrite(seq, matched, (pad, updated_gather, resized_head, updated_a2a, updated_ag), _node_redirects(restored, updated_ag))
            else:
                exchange = publish_logits_logical(_resize_vocab_collective_logical(restored, (padded * width, cols), (padded, storage_vocab), _local_tp_reshard_bytes("alltoall", local_rows=padded, cols=cols, width=width, dtype=restored_dt)), rows=rows, vocab=restored.execution.token_work.vocab_size.value, storage_rows=padded, storage_vocab=storage_vocab)
                matched = (NodeId(pad_id), NodeId(gather.op_id), NodeId(head.op_id), NodeId(restored.op_id)) if prior_pad is not None else (NodeId(gather.op_id), NodeId(head.op_id), NodeId(restored.op_id))
                seq = _apply_rewrite(seq, matched, (pad, updated_gather, resized_head, exchange), _node_redirects(restored, exchange))
        result[replica] = seq
    return result


def lower_local_projection_tp_cohort_logical(
    graphs: Mapping[int, Sequence[LogicalOpNode]], *, model: ModelSpec, runtime: Software,
    machine: Hardware, policy: PerLinearShardingPolicy | None = None,
) -> dict[int, tuple[LogicalOpNode, ...]]:
    """Cohort-level pure SSA Local-TP rewrite using actual per-rank rows and idle synthesis."""
    aligned = _align_scoped_vocab_heads_logical(graphs, runtime, model)
    if not aligned or (policy is None and not runtime.parallel.linear_sharding.placements and vocab_tp_width(runtime) == 1):
        return {int(r): tuple(seq) for r, seq in aligned.items()}
    from mindie_agent.sim.prediction.topology import Topology

    _validate_local_projection_placement(machine, runtime.parallel)
    topo = Topology(machine, runtime.parallel)
    identifiers = [tuple(n.op_id for n in seq) for seq in aligned.values()]
    homogeneous = all(ids == identifiers[0] for ids in identifiers)
    ordered_occ: list[tuple[int, str]] = []
    template_by_occ: dict[tuple[int, str], tuple[LogicalOpNode, frozenset[str], int, int, _PairedFfnLogical | None]] = {}
    paired_down_keys: set[tuple[int, str]] = set()
    peer_rows: dict[tuple[int, str], dict[int, int]] = {}
    op_maps = {int(r): {n.op_id: n for n in seq} for r, seq in aligned.items()}
    for r, seq in sorted(aligned.items()):
        r_by_id, r_users = op_maps[int(r)], build_def_use_index(seq)
        for idx, node in enumerate(seq):
            if not (role := _role_logical(node)) or node.sharding.local_tp_applied.value_or(False):
                continue
            factor, stride = _effective_factor_logical(node, role, runtime, model, policy)
            if factor <= 1:
                continue
            key = (int(node.stage), node.op_id)
            if key not in template_by_occ:
                paired = _match_paired_ffn_logical(node, role, r_by_id, r_users)
                if paired is not None:
                    paired_down_keys.update((int(node.stage), mid.value) for mid in paired.matched_ids()[1:])
                ordered_occ.append(key)
                template_by_occ[key] = (node, frozenset() if homogeneous else frozenset(x.op_id for x in seq[idx + 1:]), factor, stride, paired)
            grp_div = max(1, node.execution.lowering.matrix_groups.value_or(1)) if _partition_kind_logical(role, node) == ROLE_GROUP_A else 1
            tok_m = _require_matrix_dims(node)[0] // grp_div
            for rk in topo.ranks(int(r), int(node.stage)):
                peer_rows.setdefault(key, {})[int(rk)] = tok_m
    ext_roots = tuple({d: None for r0, seq in sorted(aligned.items()) for item in seq for d in _node_deps(item) if d not in op_maps[int(r0)]})
    augmented: dict[int, list[LogicalOpNode]] = {int(r): list(seq) for r, seq in aligned.items()}
    prev_synth: dict[tuple[int, int], str] = {}
    for stage, op_id in ordered_occ:
        if (stage, op_id) in paired_down_keys:
            continue
        tmpl, after_ids, factor, stride, paired = template_by_occ[(stage, op_id)]
        for r in sorted(augmented):
            if op_id in op_maps[r]:
                prev_synth[(r, stage)] = paired.down_node.op_id if paired is not None else op_id
                continue
            group = _groups_for(machine, runtime, r, stage, factor, stride=stride)
            for rk in topo.ranks(r, stage):
                peer_rows.setdefault((stage, op_id), {}).setdefault(int(rk), 0)
                if paired is not None:
                    for mid in paired.matched_ids()[1:]:
                        peer_rows.setdefault((stage, mid.value), {}).setdefault(int(rk), 0)
            if sum(peer_rows[(stage, op_id)].get(int(rk)) or 0 for rk in group) <= 0:
                continue
            existing_ids = {item.op_id for item in augmented[r]}
            dep_ids = tuple(d for d in _node_deps(tmpl) if d in existing_ids) or ((prev_synth[(r, stage)],) if (r, stage) in prev_synth else ("iteration_input",) if "iteration_input" in existing_ids else ext_roots[:1])
            chain = _synth_idle_block_logical(tmpl, paired, dep_ids)
            min_idx = max((i + 1 for i, x in enumerate(augmented[r]) if x.op_id in dep_ids), default=0)
            insert_at = next((i for i in range(min_idx, len(augmented[r])) if augmented[r][i].op_id in after_ids), len(augmented[r]))
            for offset, synth in enumerate(chain):
                augmented[r].insert(insert_at + offset, synth)
                op_maps[r][synth.op_id] = synth
            prev_synth[(r, stage)] = chain[-1].op_id
    return {r: lower_local_projection_tp_logical(seq, model=model, runtime=runtime, machine=machine, replica=r, cohort_views={}, scope="target", peer_rows=peer_rows, policy=policy) for r, seq in augmented.items()}


def _canonical_mc2_dtype(raw: str | None) -> str:
    norm = str(raw or "").strip().lower()
    return _FLOAT_DTYPE_ALIASES.get(norm) or norm


def _native_float_gemm_dtypes_logical(gemm: LogicalOpNode, *, comm_dtype: str = "") -> tuple[str, str] | None:
    if gemm.execution.lowering.matrix_groups.value_or(1) != 1:
        return None
    base_dt = _node_primary_dtype(gemm)
    comp_dt = _canonical_mc2_dtype(gemm.quant.compute_format.text_or("") or base_dt)
    out_dt = _canonical_mc2_dtype(gemm.quant.output_format.text_or("") or comp_dt)
    act_dt = _canonical_mc2_dtype(_node_activation_dtype(gemm) or comp_dt)
    weight_dt = _canonical_mc2_dtype(gemm.quant.weight_format.text_or("") or comp_dt)
    if comp_dt not in _FLOAT_DTYPES or out_dt != comp_dt or act_dt != comp_dt or weight_dt != comp_dt:
        return None
    if comm_dtype and _canonical_mc2_dtype(comm_dtype) != comp_dt:
        return None
    return comp_dt, out_dt


def _tp_world_size_logical(comm: LogicalOpNode, m_dim: int) -> int:
    sharding = comm.sharding
    steps = sharding.steps.value_or(0)
    if steps > 0 and m_dim % (steps + 1) == 0:
        return steps + 1
    width = sharding.local_tp_width.value_or(sharding.comm_group_size.value_or(len(sharding.group_ranks)))
    return width if width >= _MIN_TP_WORLD and m_dim % width == 0 else 0


def _node_contraction_sources(node: LogicalOpNode) -> tuple[str, ...]:
    fusion = node.execution.fusion
    typed = fusion.fusion_boundary if fusion.fusion_boundary.present else fusion.transform_boundary
    if typed.present and typed.value.replaced_occurrences:
        return tuple(dict.fromkeys(typed.value.replaced_occurrences, False))
    if fusion.fusion_semantic_ids:
        return tuple(dict.fromkeys(fusion.fusion_semantic_ids, False))
    return (node.op_id,)


def _fold_fusion_execution_logical(
    anchor: LogicalOpNode, operands: Sequence[LogicalOpNode], *, implementation: str = "",
) -> OpExecutionContract:
    """Pure SSA fusion-region ownership fold preserving all origin, boundary, and subgraph contracts."""
    if not operands:
        return anchor.execution
    origins: dict[str, FusionOriginScope] = {}
    sources: list[str] = []
    groups: dict[str, StructureMembership] = {}
    memberships: dict[str, StructureMembership] = {}
    entries: dict[str, StructureMembership] = {}
    for node in operands:
        execution = node.execution
        lowering = execution.lowering
        for origin in execution.fusion.fused_origin_scopes:
            origins.setdefault(origin.op_id, origin)
        origins[node.op_id] = FusionOriginScope(
            node.op_id, lowering.structure_block,
            Slot.of(OpFamilyId(node.semantic_kind)), Slot.of(node.semantic_kind),
        )
        sources.extend(_node_contraction_sources(node))
        for group in lowering.structure_subgraphs:
            previous = groups.setdefault(group.key, group)
            if previous != group:
                raise ModelingError(f"fusion_region_conflicting_subgraph_declaration:{group.key}")
        for group in lowering.structure_subgraph_memberships:
            memberships.setdefault(group.key, group)
        for group in lowering.structure_subgraph_entries:
            entries.setdefault(group.key, group)
    execution = anchor.execution
    if len(operands) > 1:
        boundary = FusionBoundaryDeclaration(
            implementation=Slot.of(implementation or anchor.semantic_kind),
            replaced_occurrences=tuple(dict.fromkeys(sources, False)),
            external_outputs=execution.fusion.fusion_external_outputs,
        )
        fusion = replace(
            execution.fusion, fusion_boundary=Slot.of(boundary),
            fused_origin_scopes=tuple(origins.values()), fused_members=tuple(n.op_id for n in operands),
            fusion_semantic_ids=boundary.replaced_occurrences, member_recipes=tuple(n.semantic_kind for n in operands),
        )
    else:
        fusion = replace(execution.fusion, fused_origin_scopes=tuple(origins.values()))
    return replace(
        execution, fusion=fusion,
        lowering=replace(
            execution.lowering, structure_subgraphs=tuple(groups.values()),
            structure_subgraph_memberships=tuple(memberships.values()),
            structure_subgraph_entries=tuple(entries.values()),
        ),
    )


def _build_mc2_fused_logical(
    *, comm: LogicalOpNode, gemm: LogicalOpNode,
    abi: Literal["all_gather_matmul", "matmul_reduce_scatter"],
    implementation: str, deps: tuple[str, ...], members: tuple[LogicalOpNode, LogicalOpNode],
) -> LogicalOpNode | None:
    dims = _node_matrix_dims(gemm)
    if dims is None or dims[0] <= 0 or dims[1] <= 0 or dims[2] <= 0:
        return None
    m_dim, n_dim, k_dim = dims
    world = _tp_world_size_logical(comm, m_dim)
    if world < _MIN_TP_WORLD or m_dim % world != 0:
        return None
    comm_dt = comm.logical_attrs.comm_dtype.value.value if comm.logical_attrs.comm_dtype.present else _node_primary_dtype(comm)
    dtypes = _native_float_gemm_dtypes_logical(gemm, comm_dtype=comm_dt)
    if dtypes is None:
        return None
    comp_dt, out_dt = dtypes
    execution = _fold_fusion_execution_logical(gemm, members, implementation=implementation)
    transport = replace(
        execution.transport.value_or(TransportExecutionDeclaration()),
        mc2_contract=Slot.of(Mc2MatrixDeclaration(
            tokens_local=Slot.of(m_dim // world), internal_chunks=Slot.of(_SINGLE_CHUNK), independent_buffers=Slot.of(True),
        )),
    )
    in_s = (m_dim // world, k_dim) if abi == "all_gather_matmul" else (m_dim, k_dim)
    out_s = (m_dim, n_dim) if abi == "all_gather_matmul" else (m_dim // world, n_dim)
    port_in_s = (m_dim, k_dim if abi == "all_gather_matmul" else n_dim)
    dt_in, dt_out = parse_dtype_code(comp_dt), parse_dtype_code(out_dt)
    producers = comm.input_producers if abi == "all_gather_matmul" else gemm.input_producers
    return replace(
        gemm, semantic_kind=abi,
        logical_inputs=(tensor_spec("x", in_s, dt_in),),
        logical_outputs=(tensor_spec("output", out_s, dt_out),),
        data_deps=deps, control_deps=(), input_producers=producers,
        ports=replace(gemm.ports, input_shape=Slot.of(port_in_s), output_shape=Slot.of(out_s)),
        quant=replace(gemm.quant, compute_format=Slot.of(op_enums.parse_numeric_format(comp_dt)),
                      output_format=Slot.of(op_enums.parse_numeric_format(out_dt))),
        sharding=replace(
            gemm.sharding, group_axis=comm.sharding.group_axis, comm_group_size=Slot.of(world),
            group_ranks=comm.sharding.group_ranks, wire_bytes=comm.sharding.wire_bytes,
        ),
        execution=replace(execution, transport=Slot.of(transport)),
    )


def tp_mc2_overlap_fusion_logical(nodes: Sequence[LogicalOpNode], source_dtype: str = "") -> tuple[LogicalOpNode, ...]:
    """Pure SSA MC2 overlap fusion for TP / Local-TP ``allgather->gemm`` and ``gemm->reduce_scatter``."""
    del source_dtype
    seq = tuple(nodes)
    ag_ids = tuple(n.op_id for n in seq if n.semantic_kind == "allgather")
    rs_ids = tuple(n.op_id for n in seq if n.semantic_kind == "reduce_scatter")
    if not ag_ids and not rs_ids:
        return seq
    session, fused_gemms = SubgraphRewriteSession(seq), set[str]()
    for ag_id in ag_ids:
        ag = session.by_id.get(ag_id)
        if ag is None or ag.source_boundary or (ag.sharding.group_axis.value.value if ag.sharding.group_axis.present else "") not in _MC2_OVERLAP_GROUP_AXES:
            continue
        ag_users = session.users_of(ag.op_id)
        if len(ag_users) != 1:
            continue
        gemm = session.by_id.get(ag_users[0])
        if (gemm is None or gemm.source_boundary or gemm.op_id in fused_gemms or gemm.semantic_kind not in _AGMM_CONSUMER_FAMILIES
                or gemm.stage != ag.stage or (gemm.stream or "") != (ag.stream or "")):
            continue
        new_deps = tuple(dict.fromkeys((dep for d in _node_deps(gemm) for dep in (_node_deps(ag) if d == ag.op_id else (d,))), False))
        if (fused := _build_mc2_fused_logical(comm=ag, gemm=gemm, abi="all_gather_matmul", implementation="mc2_all_gather_matmul", deps=new_deps, members=(ag, gemm))) is not None:
            fused_gemms.add(gemm.op_id)
            session.replace_subgraph((NodeId(ag.op_id), NodeId(gemm.op_id)), (fused,), {**_node_redirects(ag, fused), **_node_redirects(gemm, fused)}, preserve_shape=False, preserve_dtype=False)
    for rs_id in rs_ids:
        rs = session.by_id.get(rs_id)
        rs_deps = _node_deps(rs) if rs is not None else ()
        if rs is None or rs.source_boundary or (rs.sharding.group_axis.value.value if rs.sharding.group_axis.present else "") not in _MC2_OVERLAP_GROUP_AXES or len(rs_deps) != 1:
            continue
        gemm = session.by_id.get(rs_deps[0])
        if (gemm is None or gemm.source_boundary or gemm.op_id in fused_gemms or gemm.semantic_kind not in _MMRS_PRODUCER_FAMILIES
                or gemm.stage != rs.stage or (gemm.stream or "") != (rs.stream or "") or session.users_of(gemm.op_id) != (rs.op_id,)):
            continue
        if (fused := _build_mc2_fused_logical(comm=rs, gemm=gemm, abi="matmul_reduce_scatter", implementation="mc2_matmul_reduce_scatter", deps=_node_deps(gemm), members=(gemm, rs))) is not None:
            fused_gemms.add(gemm.op_id)
            session.replace_subgraph((NodeId(gemm.op_id), NodeId(rs.op_id)), (fused,), {**_node_redirects(gemm, fused), **_node_redirects(rs, fused)}, preserve_shape=False, preserve_dtype=False)
    return session.result()
