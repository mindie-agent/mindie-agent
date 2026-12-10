# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Local-TP rank group resolution and projection sharding rewrites.

[Role] Validate Local-TP groups and rewrite projection collectives across
  local tensor-parallel domains inside the unified sharding subsystem.
[Invariants] Conserves rank-group membership and exact communication volumes.
[Timeouts & Locks] Pure graph rewrite; no I/O or locks.
[Side-Effect Policy] Pure transformation."""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, NamedTuple, Protocol, runtime_checkable

from mindie_agent.sim.catalog.ops import (
    W4A16_DEQUANT_OPS_PER_WEIGHT,
    W4A16_WEIGHT_FORMATS,
    barrier_op,
    comm_op,
    vector_op,
)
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
from mindie_agent.sim.catalog.projection_roles import (
    linear_parameter_metadata,
    parameter_node,
    tag_parameter_op,
)
from mindie_agent.sim.catalog.weight_terms import padded_shard_width, vocab_parallel_rows
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    NodeId,
    OpFamilyId,
    PortName,
    SymbolName,
    domain_id_text,
)
from mindie_agent.sim.ir.comm_group_algebra import validate_fine_grained_tp_groups
from mindie_agent.sim.ir.domain_types import AxisName, DTypeFlops
from mindie_agent.sim.ir.feature_plan import EngineFeatureEssenceIR
from mindie_agent.sim.ir.leaf_specs import group_quant_work
from mindie_agent.sim.ir.linear_sharding import (
    PerLinearShardingPolicy,
    WidthExpr,
)
from mindie_agent.sim.ir.op_contracts import (
    CollectiveKind,
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
    PackedProjectionSlice,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_domain_contracts import IntSpan, TensorGeometry, TensorLayoutDeclaration
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixExecutionDeclaration,
    Mc2MatrixDeclaration,
    OperandExecutionDeclaration,
    TransportExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.values.typed import produced_values
from mindie_agent.sim.schema.case import Case, Software
from mindie_agent.sim.schema.common import ModelingError, align_up, dtype_bytes
from mindie_agent.sim.schema.hardware import Device, Hardware
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.parallel import (
    AxisPartition,
    ParallelSpec,
    ReshardAction,
    TensorShardingSpec,
    derive_reshard,
    expert_tp_groups,
    local_tp_groups,
)
from mindie_agent.sim.schema.workload import RequestView

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.topology import Topology

    _ScaleGatherKey = tuple[PortBindingRecord, str, tuple[int, ...], tuple[int, ...], tuple[int, ...], int]
    _GatherKey = tuple[int, str, tuple[str, ...], int, int, tuple[int, ...], int, int, str, str,
                       tuple[PortBindingRecord, ...], _ScaleGatherKey | None]

    class _RetargetAdapter(Protocol):
        def __call__(
            self, op: OpSpec, /, *, width: int, role: str, group: tuple[int, ...], partition: str,
        ) -> OpSpec: ...

LOCAL_TP_AXIS: Final = "local_tp"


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
            nxt = parent[node]
            parent[node] = root
            node = nxt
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


def local_tp_cohorts(
    machine: Hardware, parallel: ParallelSpec,
) -> tuple[tuple[int, ...], ...]:
    """Connected components of the union of EP and enabled local TP groups."""
    from mindie_agent.sim.prediction.topology import Topology

    topology = Topology(machine, parallel)
    edges: list[tuple[int, int]] = []
    ext_dp = max(1, int(parallel.external_dp or 1))
    replicas = max(1, ext_dp * int(parallel.dp))
    cp_spans = bool(parallel.cp_spans_dp)
    tp = max(1, int(parallel.tp))
    for stage in range(max(1, int(parallel.pp))):
        for replica in range(replicas):
            for group in topology.groups("ep", replica, stage):
                edges.extend((group[0], rank) for rank in group[1:])
            if cp_spans:
                for group in topology.groups("cp", replica, stage):
                    edges.extend((group[0], rank) for rank in group[1:])
        for width in parallel.linear_sharding.widths(include_logits=False):
            for group in local_tp_groups(machine, parallel, stage=stage, width=width):
                edges.extend((group[0], rank) for rank in group[1:])
            if tp > 1 and width > tp and width % tp == 0:
                for group in local_tp_groups(
                        machine, parallel, stage=stage, width=width // tp, stride=tp):
                    edges.extend((group[0], rank) for rank in group[1:])
        lm_w = parallel.linear_sharding.width("logits")
        if lm_w > 1:
            for group in local_tp_groups(
                    machine, parallel, stage=stage, width=lm_w, stride=tp):
                edges.extend((group[0], rank) for rank in group[1:])
    return _union_components(_rank_order(machine), edges)


def local_tp_replica_cohorts(
    machine: Hardware, parallel: ParallelSpec, *, policy: PerLinearShardingPolicy | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Projection of physical EP + DCP-DP + local-TP connected components onto DP replicas."""
    from mindie_agent.sim.prediction.topology import Topology

    topology = Topology(machine, parallel)
    dp = max(1, int(parallel.dp))
    cp_spans = bool(parallel.cp_spans_dp)
    tp = max(1, int(parallel.tp))
    edges: list[tuple[int, int]] = []
    for stage in range(max(1, int(parallel.pp))):
        owner = {int(rank): r for r in range(dp)
                 for rank in topology.ranks(r, stage)}
        for r in range(dp):
            for group in topology.groups("ep", r, stage):
                reps = [owner[int(rk)] for rk in group if int(rk) in owner]
                edges.extend((reps[0], rep) for rep in reps[1:])
            if cp_spans:
                for group in topology.groups("cp", r, stage):
                    reps = [owner[int(rk)] for rk in group if int(rk) in owner]
                    edges.extend((reps[0], rep) for rep in reps[1:])
        for width in parallel.linear_sharding.widths(include_logits=False):
            for group in local_tp_groups(machine, parallel, stage=stage, width=width):
                reps = [owner[int(rk)] for rk in group if int(rk) in owner]
                edges.extend((reps[0], rep) for rep in reps[1:])
            if tp > 1 and width > tp and width % tp == 0:
                for group in local_tp_groups(
                        machine, parallel, stage=stage, width=width // tp, stride=tp):
                    reps = [owner[int(rk)] for rk in group if int(rk) in owner]
                    edges.extend((reps[0], rep) for rep in reps[1:])
        lm_w = parallel.linear_sharding.width("logits")
        if lm_w > 1:
            for group in local_tp_groups(
                    machine, parallel, stage=stage, width=lm_w, stride=tp):
                reps = [owner[int(rk)] for rk in group if int(rk) in owner]
                edges.extend((reps[0], rep) for rep in reps[1:])
        if policy is not None:
            placements = {
                (_local_partition_width(part), max(part.subgroup_stride, rule.rank_subgroup_stride))
                for rule in policy.rules for part in rule.weight_partitions
                if part.mesh_axis == LOCAL_TP_AXIS
            }
            for width, stride in sorted(placements):
                for group in local_tp_groups(machine, parallel, stage=stage, width=width, stride=stride):
                    replicas = [owner[rank] for rank in group if rank in owner]
                    if replicas:
                        edges.extend((replicas[0], replica) for replica in replicas[1:])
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
            signatures = {devices[rank].resource_signature for rank in group}
            if len(signatures) > 1:
                raise ModelingError("local_tp_group_spans_heterogeneous_devices")
            nodes = {int(devices[rank].node) for rank in group}
            if len(nodes) > 1:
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
    lattice = parallel.rank_lattice
    for width in widths:
        validate_fine_grained_tp_groups(lattice, width)
    dp = max(1, int(parallel.dp))
    tp = max(1, int(parallel.tp))
    lane_plane = dp * tp
    ranks_per_node = max(1, hardware.ranks_per_node)
    hardware.validate_placement(parallel)
    devices = _device_map(hardware)
    declared = {int(device.rank) for device in hardware.dies}
    from mindie_agent.sim.prediction.topology import Topology

    topology = Topology(hardware, parallel)
    ext_dp = max(1, parallel.external_dp)
    expected = {
        rank
        for replica in range(max(1, ext_dp * dp))
        for stage in range(max(1, int(parallel.pp)))
        for rank in topology.ranks(replica, stage)
    }
    if not expected <= declared:
        raise ModelingError("local_tp_physical_rank_missing")
    for width in widths:
        if width > ranks_per_node:
            raise ModelingError(
                f"local_tp_width_exceeds_ranks_per_node:{width}>{ranks_per_node}")
        if width > lane_plane:
            raise ModelingError(
                f"local_tp_width_exceeds_lane_plane:{width}>{lane_plane}")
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
    if bool(parallel.cp_spans_dp):
        return True
    if parallel.linear_sharding.width("logits") > 1:
        return True
    return any(width > tp for width in parallel.linear_sharding.widths(include_logits=False))


def rank_zero_graph_reuse(parallel: ParallelSpec, replicas: int, has_device_group: bool) -> bool:
    """Legacy rank-zero graph reuse remains valid only without cross-DP groups."""
    ep_tp_w = max(1, int(parallel.tp) // max(1, int(parallel.etp or 1)))
    ep_spans_pcp = int(parallel.pcp) > 1 and int(parallel.ep) > int(parallel.dp) * ep_tp_w
    ep_intra_w = ep_tp_w * int(parallel.pcp) if ep_spans_pcp else ep_tp_w
    ep_spans_dp = bool(parallel.ep_spans_dp) or (int(parallel.ep) > ep_intra_w)
    return (int(replicas) > 1 and not has_device_group
            and not ep_spans_dp
            and not bool(parallel.cp_spans_dp)
            and not local_tp_spans_dp(parallel))


def collective_requires_cohort(op: OpSpec, topology: Topology) -> bool:
    """True when the op's actual group spans more than one DP replica."""
    sharding = op.sharding
    parallel = topology.parallel
    stage = sharding.source_stage.value_or(op.stage)
    ext_dp = max(1, int(parallel.external_dp or 1))
    replicas = max(1, ext_dp * int(parallel.dp))
    owner = {rank: replica for replica in range(replicas) for rank in topology.ranks(replica, stage)}
    axis = sharding.group_axis.value.value if sharding.group_axis.present else "tp"
    if axis not in {
        "cp", "dcp", "dcp_tp", "dcp_pcp", "dcp_dp", "dcp_a2a",
        "etp", "pcp", "ep", "tp", "dp", LOCAL_TP_AXIS,
    }:
        return False
    occurrence = op.execution.lowering.occurrence
    replica = occurrence.value.replica.value_or(0) if occurrence.present else 0
    groups: tuple[tuple[int, ...], ...]
    if sharding.group_ranks:
        groups = (sharding.group_ranks,)
    elif axis == "etp":
        groups = expert_tp_groups(topology, replica=replica, stage=stage)
    else:
        groups = topology.groups(axis, replica, stage, sharding=sharding)
    for group in groups:
        owners = {owner.get(rank) for rank in group}
        owners.discard(None)
        if len(owners) > 1:
            return True
    return False


ALIGN_ELEMENT = 16
FALLBACK_ACTIVATION = "bf16"
FALLBACK_OUTPUT = "bf16"
_RETARGET_ADAPTERS: ContextVar[Mapping[str, _RetargetAdapter]] = ContextVar(
    "local_tp_retarget_adapters", default=MappingProxyType({}),
)
ROLE_COLUMN: Final = "column"
ROLE_ROW: Final = "row"
ROLE_GROUP_A: Final = "group_pair_a"
ROLE_GROUP_B: Final = "group_pair_b"
_Partition = Literal["column", "row", "group_pair_a", "group_pair_b"]
def register_retarget_adapter(implementation: str, adapter: _RetargetAdapter) -> None:
    if not implementation or not callable(adapter):
        raise ModelingError("local_tp_retarget_adapter_invalid")
    _RETARGET_ADAPTERS.set(MappingProxyType({**_RETARGET_ADAPTERS.get(), implementation: adapter}))


def _width(runtime: Software, role: str) -> int:
    return role_width(role, runtime.parallel)


def vocab_tp_width(
    runtime: Software, *, scope: Literal["embedding", "lmhead"] = "lmhead", embedding: bool = False,
) -> int:
    """Resolve the independent vocabulary group across DP ranks."""
    p = runtime.parallel
    if p.dp <= 1:
        return 1
    if embedding:  # Legacy keyword used by iteration lowering.
        scope = "embedding"
    keys = (
        ("embedding_tensor_parallel_size", "embedding_tp", "vocab_tp")
        if scope == "embedding" else ("lmhead_tensor_parallel_size", "lmhead_tp", "vocab_tp")
    )
    width = next((slot.value for key in keys
                  if (slot := declared_field(runtime.metadata, key)).present and slot.value), 0)
    if not width:
        options = declared_field(runtime.metadata, "stack_extra_config").value_or(False)
        scoped = declared_field(runtime.metadata, "scoped_tp_config").value_or(False)
        nested_scope = options.get("scoped_tp_config") if isinstance(options, Mapping) else False
        width = next((value for source in (scoped, nested_scope) if isinstance(source, Mapping)
                      for key in keys if (value := source.get(key))), 0)
    if not width:
        # Saved declarations can carry the same field in a nested config record.
        width = next((
            value for _, source in reversed(runtime.metadata) if isinstance(source, Mapping)
            for record in (source, *source.values()) if isinstance(record, Mapping)
            if (value := record.get(keys[0]))
        ), 0)
    if not width:
        if (scope == "lmhead" and p.tp == 1
                and (declared_field(runtime.metadata, "arch_family").value_or("") == "A2"
                     or declared_field(runtime.metadata, "soc_arch").value_or("") == "A2")):
            width = _width(runtime, ROLE_LOGITS)
        else:
            width = 1
    if type(width) is not int or width < 1 or p.dp % width:
        raise ModelingError(f"vocab_tp_width_must_divide_dp:{width}:{p.dp}")
    return width


def _layer_scope(op: OpSpec) -> op_enums.CaptureProducerScope:
    if op.phase in {"draft", "draft_prefill"}:
        return "draft"
    return op.capture_replay.producer_scope


def publish_logits(
    op: OpSpec, *, rows: int, vocab: int, storage_rows: int, storage_vocab: int,
) -> OpSpec:
    """Expose the valid local logits in the producer's padded row-major buffer."""
    port = PortName("logits")
    shape = (rows, vocab)
    storage = (storage_rows, storage_vocab)
    dtype = op.quant.output_format.text_or(op.dtype)
    layout = TensorLayoutDeclaration(
        shape=Slot.of(shape), storage_shape=Slot.of(storage), strides=(storage_vocab, 1), offset=0,
    )
    view = TensorGeometry(port, Slot.of(DTypeCode(dtype)), Slot.of(shape), Slot.of(layout))
    execution = op.execution
    role = ROLE_DRAFT_LOGITS if _layer_scope(op) == "draft" else ROLE_LOGITS
    lowering = execution.lowering
    if op.family != "logits":
        lowering = replace(lowering, linear_role=Slot.of(OpFamilyId(role)))
    return replace(
        op,
        ports=replace(
            op.ports, primary_output=Slot.of(port), component_exit=Slot.of(True), output_layout=Slot.of(layout),
            tensor_outputs=(view,), source_views=(*(
                source for source in op.ports.source_views if source.port != port
            ), view),
        ),
        execution=replace(
            execution,
            lowering=lowering,
            token_work=replace(execution.token_work, selected_token_rows=Slot.of(float(rows)),
                               vocab_size=Slot.of(vocab), vocab_padded_size=Slot.of(storage_vocab)),
        ),
    )


def vocab_pad_rows(
    *, op_id: str, deps: tuple[str, ...], stage: int, requests: tuple[str, ...],
    phase: str, dtype: str, rows: int, padded_rows: int, width: int,
) -> OpSpec:
    return vector_op(
        op_id=op_id, deps=deps, stage=stage, layer=-1, requests=requests,
        phase=phase, dtype=dtype, family="tensor_materialization",
        recipe="tensor_pad", elements=padded_rows * width, ops_per_element=0,
        shape=Slot.of((padded_rows, width)), read_bytes_override=Slot.of(rows * width * dtype_bytes(dtype)),
        execution=OpExecutionContract(lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("PadV3")))),
        ports=OpPortContract(input_shape=Slot.of((rows, width)), output_shape=Slot.of((padded_rows, width))),
    )


def _category(op: OpSpec) -> str:
    matrix = op.execution.matrix.value_or(MatrixExecutionDeclaration())
    return domain_id_text(matrix.quant_category)


def _role(op: OpSpec) -> str:
    ffn_role = op.execution.moe.ffn_role.text_or("")
    ffn_cat = op.execution.moe.ffn_category.text_or("")
    if ffn_role == "gate_up" and ffn_cat == "dense_mlp":
        return ROLE_DENSE_MLP_UP
    if ffn_role == "down" and ffn_cat == "dense_mlp":
        return ROLE_DENSE_MLP_DOWN
    if ffn_role == "gate_up" and ffn_cat == "shared_expert":
        return ROLE_SHARED_EXPERT_UP
    if ffn_role == "down" and ffn_cat == "shared_expert":
        return ROLE_SHARED_EXPERT_DOWN
    role = role_from_category(_category(op)) or domain_id_text(op.execution.lowering.linear_role)
    if role in {ROLE_LOGITS, ROLE_DRAFT_LOGITS} and len(op.local_shape) != _GEMM_SHAPE_RANK:
        return ""
    return role


def _is_globally_replicated(
    op: OpSpec,
    role: str,
    runtime: Software | None,
    model: ModelSpec | None,
) -> bool:
    cat = _category(op).lower()
    if role == ROLE_ATTENTION_INPUT:
        return cat in {"mla.q_a", "mla.kv_a"} or op.op_id.endswith((".q_a", ".kv_a", ".wkv"))
    if role in {ROLE_SHARED_EXPERT_UP, ROLE_SHARED_EXPERT_DOWN}:
        return runtime is not None and bool(
            declared_field(runtime.metadata, "enable_shared_expert_dp").value_or(False)
        )
    if role in {"logits", "draft_logits"} and model is not None:
        vocab = int(model.vocab_size or 0)
        return vocab > 0 and len(op.local_shape) > 1 and int(op.local_shape[1]) >= vocab
    return False


def _effective_factor(
    op: OpSpec,
    role: str,
    runtime: Software,
    model: ModelSpec | None,
    policy: PerLinearShardingPolicy | None,
) -> tuple[int, int]:
    """Return ``(factor, stride)`` for one matrix op under global TP + Local-TP."""
    tp = max(1, int(runtime.parallel.tp))
    if policy is not None:
        tagged = tag_parameter_op(op, scope=_layer_scope(op) or "body", category=_category(op))
        linear_role = domain_id_text(tagged.execution.lowering.linear_role, role)
        parameter_id = domain_id_text(tagged.execution.token_work.parameter_id)
        if role == "attention_output" and _category(op) == "attn.o":
            (_, linear_role), (_, parameter_id) = linear_parameter_metadata(
                "o_proj", "attn.o", layer=op.layer, scope=_layer_scope(op) or "body",
            )
        scope, _, coordinate = parameter_id.partition(":")
        instance, _, _ = coordinate.partition(":")
        node = parameter_node(
            "", "", role=linear_role, scope=scope or "body",
            block=op.execution.lowering.structure_block.text_or("*"), instance=instance or "*",
        )
        match = policy.resolve_rule(replace(node, parameter_id=parameter_id))
        if match.found:
            rule = match.value
            partitions = tuple(part for part in rule.weight_partitions if part.mesh_axis == LOCAL_TP_AXIS)
            if not partitions:
                return 1, 1
            if len(partitions) != 1:
                raise ModelingError(f"local_tp_requires_single_partition:{op.op_id}")
            partition, = partitions
            expected_dim = int(_partition_kind(role, op) in {ROLE_ROW, ROLE_GROUP_B})
            if partition.dimension.present and partition.dimension.value != expected_dim:
                raise ModelingError(f"local_tp_partition_dimension_mismatch:{op.op_id}:{partition.dimension.value}")
            width = _local_partition_width(partition)
            stride = max(partition.subgroup_stride, rule.rank_subgroup_stride)
            if width > runtime.parallel.dp * tp // stride:
                raise ModelingError(f"local_tp_width_exceeds_lane_plane:{op.op_id}:{width}")
            return width, stride
        if policy.strict_total_coverage:
            raise ModelingError(f"local_tp_unmatched_parameter:{parameter_id or op.op_id}")
    width = _width(runtime, role)
    if width <= 1:
        return 1, 1
    if role in {ROLE_LOGITS, ROLE_DRAFT_LOGITS}:
        return width, tp
    if tp <= 1 or _is_globally_replicated(op, role, runtime, model):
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


def _quant_for_op(
    model: ModelSpec | None, op: OpSpec
) -> QuantSpec | None:
    if model is None:
        return None
    if _layer_scope(op) == "draft" and model.auxiliary.present:
        aux = model.auxiliary.value
        draft = aux.mtp if aux.mtp.present else aux.dspark
        if draft.present and isinstance(draft.value, _DraftQuantOverride):
            return draft.value.quant or (model.quant.value if model.quant.present else None)
    return model.quant.value if model.quant.present else None


def _local_dimension(size: int, width: int, quant: QuantSpec | None = None) -> int:
    if width <= 1:
        return int(size)
    # A row-parallel split cuts the input axis, so the local hint is padded to
    # the weight-scale granule (512/TP8 with a 128-column block becomes 128).
    return max(1, padded_shard_width(size, width, Slot.of(quant) if quant is not None else EMPTY_SLOT))


def _local_output_width(size: int, width: int) -> int:
    """Exact per-rank output features of one packed column split."""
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


def _packed_slices(op: OpSpec) -> tuple[_PackedSlice, ...]:
    return tuple(_PackedSlice(item) for item in op.ports.packed_projection_slices)


def _remote_exchange_width(
    slices: Sequence[_PackedSlice], width: int, local_n: int, full_n: int,
    *, is_logits: bool = False,
) -> int:
    """Distinct remote output columns each rank needs to restore its full row."""
    if is_logits:
        return max(0, (width - 1) * local_n)
    if slices:
        return sum(max(0, item.size - item.local_width(width)) for item in slices)
    return max(0, full_n - local_n)


def _packed_local_width(
    slices: Sequence[_PackedSlice], width: int, total: int, quant: QuantSpec | None,
    *, role: str,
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
    # Contiguous spans retain each slice's offset into the packed row.
    offset, localized = 0, []
    for item in slices:
        stop = offset + item.local_width(width)
        localized.append(PackedProjectionSlice(item.geometry.port, IntSpan(0, rows), IntSpan(offset, stop)))
        offset = stop
    return tuple(localized)


def _activation_format(op: OpSpec, fallback: str = FALLBACK_ACTIVATION) -> str:
    return op.quant.activation_format.value.value if op.quant.activation_format.present else fallback


def _groups_for(
    machine: Hardware, runtime: Software, replica: int, stage: int, width: int,
    *, stride: int = 1,
) -> tuple[int, ...]:
    from mindie_agent.sim.prediction.topology import Topology
    ranks = Topology(machine, runtime.parallel).ranks(replica, stage)
    if not ranks:
        raise ModelingError(f"local_tp_stage_has_no_ranks:{stage}")
    anchor = int(ranks[0])
    for group in local_tp_groups(
            machine, runtime.parallel, stage=stage, width=width, stride=stride):
        if anchor in group:
            return group
    raise ModelingError(f"local_tp_group_missing:{anchor}")


def _row_counts(cohort_views: Mapping[int, Sequence[RequestView] | None], group: Sequence[int],
                fallback: int, peer_rows: Mapping[int, int] | None = None) -> list[int]:
    counts: list[int] = []
    for rk in (int(rank) for rank in group):
        if peer_rows is not None and rk in peer_rows:
            counts.append(max(0, int(peer_rows[rk])))
        else:
            views = cohort_views.get(rk)
            counts.append(sum(view.logical_q_len for view in views) if views is not None else fallback)
    return counts


_MX_BLOCK_GROUP = 32
_COMPOSITE_MX_PAYLOAD_DTYPE: Mapping[str, str] = MappingProxyType({
    "mxfp8": "fp8_e4m3",
    "mx_fp8": "fp8_e4m3",
    "mxfp8_e4m3": "fp8_e4m3",
    "mxfp4": "fp4",
    "mx_fp4": "fp4",
    "mxfp4_e2m1": "fp4",
})


def _balanced_peer_slices(total_cols: int, *, rows: int, peers: int) -> tuple[int, ...]:
    """Partition ``total_cols`` across ``peers`` distinct remote peer packets."""
    if total_cols <= 0 or rows <= 0 or peers <= 0:
        return ()
    base, rem = divmod(int(total_cols), int(peers))
    return tuple(
        int(rows) * (base + (1 if idx < rem else 0))
        for idx in range(int(peers))
        if (base + (1 if idx < rem else 0)) > 0
    )


def _local_tp_reshard_action(
    family: str,
    *,
    local_rows: int,
    cols: int,
    width: int,
    dtype: str,
    remote_slice_shape: tuple[int, ...] | None = None,
    peer_slices: Sequence[int] | None = None,
    op_id: str = "",
) -> ReshardAction:
    """Derive exact Local-TP ``ReshardAction`` via L0 ``derive_reshard``."""
    if width <= 1 or local_rows <= 0 or cols <= 0:
        return ReshardAction("none", "replicated", 1, 0, False, "local_tp_noop", op_id=op_id)
    eb = dtype_bytes(dtype)
    global_rows = int(width) * int(local_rows)
    if family == "allgather":
        shape = (global_rows, int(cols))
        src = TensorShardingSpec(
            "local_tp_act", shape, (AxisPartition("tokens", LOCAL_TP_AXIS, width, dim=Slot.of(0)),),
        )
        dst = TensorShardingSpec(
            "local_tp_act", shape, (AxisPartition("tokens", "replicated", 1, dim=Slot.of(0)),),
        )
    elif family == "reduce_scatter":
        shape = (global_rows, int(cols))
        src = TensorShardingSpec(
            "local_tp_out", shape,
            (AxisPartition("hidden", LOCAL_TP_AXIS, width, is_partial_sum=True),),
        )
        dst = TensorShardingSpec(
            "local_tp_out", shape, (AxisPartition("tokens", LOCAL_TP_AXIS, width, dim=Slot.of(0)),),
        )
    elif family == "allreduce":
        shape = (global_rows, int(cols))
        src = TensorShardingSpec(
            "local_tp_out", shape,
            (AxisPartition("hidden", LOCAL_TP_AXIS, width, is_partial_sum=True),),
        )
        dst = TensorShardingSpec(
            "local_tp_out", shape, (AxisPartition("hidden", "replicated", 1),),
        )
    elif family == "alltoall":
        shape = (
            (global_rows, int(width) * int(cols))
            if (remote_slice_shape is None and peer_slices is None)
            else (global_rows, int(cols))
        )
        src = TensorShardingSpec(
            "local_tp_act", shape, (AxisPartition("tokens", LOCAL_TP_AXIS, width, dim=Slot.of(0)),),
        )
        dst = TensorShardingSpec(
            "local_tp_act", shape, (AxisPartition("hidden", LOCAL_TP_AXIS, width, dim=Slot.of(1)),),
        )
    else:
        raise ModelingError(f"local_tp_unknown_collective:{family!r}")
    return derive_reshard(
        src,
        dst,
        elem_bytes=Slot.of(eb) if eb is not None else Slot(),
        remote_slice_shape=Slot.of(remote_slice_shape) if remote_slice_shape is not None else Slot(),
        peer_slices=Slot.of(peer_slices) if peer_slices is not None else Slot(),
        op_id=op_id,
    )


def _local_tp_reshard_actions(
    family: str,
    *,
    local_rows: int,
    cols: int,
    width: int,
    dtype: str,
    remote_slice_shape: tuple[int, ...] | None = None,
    peer_slices: Sequence[int] | None = None,
) -> tuple[ReshardAction, ...]:
    """Resolve payload and any separate MX scale packets on the same Local-TP layout."""
    if width <= 1 or local_rows <= 0 or cols <= 0:
        return ()
    mx_payload_dt = _COMPOSITE_MX_PAYLOAD_DTYPE.get(str(dtype).strip().lower())
    action = _local_tp_reshard_action(
        family, local_rows=local_rows, cols=cols, width=width, dtype=mx_payload_dt or dtype,
        remote_slice_shape=remote_slice_shape, peer_slices=peer_slices,
    )
    if mx_payload_dt is not None:
        scale_cols = math.ceil(cols / _MX_BLOCK_GROUP)
        scale_remote = (
            (*remote_slice_shape[:-1], math.ceil(remote_slice_shape[-1] / _MX_BLOCK_GROUP))
            if (remote_slice_shape is not None and remote_slice_shape)
            else None
        )
        scale_peers = (
            tuple(math.ceil(k / _MX_BLOCK_GROUP) for k in peer_slices)
            if peer_slices is not None
            else None
        )
        scale_action = _local_tp_reshard_action(
            family, local_rows=local_rows, cols=scale_cols, width=width, dtype="fp8_e8m0",
            remote_slice_shape=scale_remote, peer_slices=scale_peers,
        )
        return action, scale_action
    return (action,)


def _local_tp_reshard_bytes(
    family: str, *, local_rows: int, cols: int, width: int, dtype: str,
    remote_slice_shape: tuple[int, ...] | None = None,
    peer_slices: Sequence[int] | None = None,
) -> float:
    """Directional bytes per rank for the transport planner."""
    actions = _local_tp_reshard_actions(
        family, local_rows=local_rows, cols=cols, width=width, dtype=dtype,
        remote_slice_shape=remote_slice_shape, peer_slices=peer_slices,
    )
    return float(sum(action.directional_bytes_per_rank for action in actions))


def _column_restore_reshard_action(
    slices: Sequence[_PackedSlice],
    *,
    pad_tok: int,
    width: int,
    local_n: int,
    full_n: int,
    dtype: str,
    is_logits: bool,
    op_id: str = "",
) -> ReshardAction:
    """Derive column-parallel restore AllToAll ``ReshardAction`` via L0 ``derive_reshard``."""
    if width <= 1 or pad_tok <= 0:
        return ReshardAction("none", "replicated", 1, 0, False, "local_tp_column_restore_noop", op_id=op_id)
    if is_logits:
        return _local_tp_reshard_action(
            "alltoall", local_rows=pad_tok, cols=local_n, width=width, dtype=dtype, op_id=op_id,
        )
    remote_n = _remote_exchange_width(
        slices, width, local_n, full_n, is_logits=False,
    )
    if remote_n <= 0:
        return ReshardAction("none", "replicated", 1, 0, False, "local_tp_column_restore_local_only", op_id=op_id)
    if remote_n % (width - 1) == 0:
        return _local_tp_reshard_action(
            "alltoall", local_rows=pad_tok, cols=remote_n // (width - 1),
            width=width, dtype=dtype, op_id=op_id,
        )
    peer_slices = _balanced_peer_slices(remote_n, rows=pad_tok, peers=width - 1)
    return _local_tp_reshard_action(
        "alltoall", local_rows=pad_tok, cols=max(1, int(full_n)), width=width,
        dtype=dtype, peer_slices=peer_slices, op_id=op_id,
    )


def _column_restore_reshard_bytes(
    slices: Sequence[_PackedSlice],
    *,
    pad_tok: int,
    width: int,
    local_n: int,
    full_n: int,
    dtype: str,
    is_logits: bool,
) -> float:
    """Derive column-parallel restore AllToAll bytes per rank strictly via ``derive_reshard``."""
    if width <= 1 or pad_tok <= 0:
        return 0.0
    mx_payload_dt = _COMPOSITE_MX_PAYLOAD_DTYPE.get(str(dtype).strip().lower())
    if mx_payload_dt is not None:
        payload_bytes = _column_restore_reshard_action(
            slices, pad_tok=pad_tok, width=width, local_n=local_n,
            full_n=full_n, dtype=mx_payload_dt, is_logits=is_logits,
        ).directional_bytes_per_rank
        remote_n = _remote_exchange_width(
            slices, width, local_n, full_n, is_logits=is_logits,
        )
        scale_peers = _balanced_peer_slices(
            math.ceil(remote_n / _MX_BLOCK_GROUP) if remote_n > 0 else 0,
            rows=pad_tok,
            peers=width - 1,
        )
        scale_bytes = (
            _local_tp_reshard_action(
                "alltoall", local_rows=pad_tok, cols=max(1, math.ceil(full_n / _MX_BLOCK_GROUP)),
                width=width, dtype="fp8_e8m0", peer_slices=scale_peers,
            ).directional_bytes_per_rank
            if scale_peers else 0
        )
        return float(payload_bytes + scale_bytes)
    return float(_column_restore_reshard_action(
        slices, pad_tok=pad_tok, width=width, local_n=local_n,
        full_n=full_n, dtype=dtype, is_logits=is_logits,
    ).directional_bytes_per_rank)


def _collective(op: OpSpec, *, suffix: str, family: CollectiveKind, recipe: str,
                shape: tuple[int, ...], role: str, group: Sequence[int], width: int,
                deps: tuple[str, ...], scope: op_enums.CaptureProducerScope, dtype: str,
                payload: float | None = None, local_rows: int | None = None,
                public_id: str | None = None, stride: int = 1) -> OpSpec:
    api_bytes: Slot[float] = EMPTY_SLOT
    if local_rows is not None:
        actions = _local_tp_reshard_actions(
            family, local_rows=local_rows, cols=shape[-1], width=len(group), dtype=dtype,
        )
        # The send shard and ReduceScatter receive shard both use padded peer rows.
        api_bytes = Slot.of(float(sum(action.packed_bytes.value_or(0) for action in actions)))
        payload = float(sum(action.directional_bytes_per_rank for action in actions))
    assert payload is not None
    sharding = OpShardingContract(
        collective=Slot.of(family),
        group_axis=Slot.of(AxisName(LOCAL_TP_AXIS)), comm_axis=Slot.of(AxisName("tp")),
        comm_group_size=Slot.of(len(group) or width), group_ranks=tuple(group),
        local_tp_width=Slot.of(width), local_tp_stride=Slot.of(stride),
        local_tp_applied=Slot.of(True), wire_bytes=Slot.of(payload),
    )
    execution = OpExecutionContract(
        memory=replace(OpExecutionContract().memory, api_bytes_per_rank=api_bytes),
        lowering=OpLoweringContract(
            linear_role=Slot.of(OpFamilyId(role)),
            structure_block=op.execution.lowering.structure_block,
            structure_role=op.execution.lowering.structure_role,
        ),
        fusion=replace(OpExecutionContract().fusion, fusion_boundary=op.execution.fusion.fusion_boundary),
    )
    capture = op.capture
    if capture.present and not capture.value.producer_scope:
        capture = Slot.of(replace(capture.value, producer_scope=scope))
    return comm_op(
        op_id=public_id or f"{op.op_id}:local_tp:{suffix}", deps=deps, stage=op.stage,
        layer=op.layer, requests=op.requests, family=family, phase=op.phase,
        recipe=recipe, link_bytes=payload, shape=shape, dtype=dtype,
        sharding=sharding, execution=execution, capture=capture,
        quant_contract=OpQuantContract(payload_dtype=op.quant.payload_dtype),
        notes=(f"local_tp_{role}", f"local_tp_{suffix}"),
    )


def _scaled_typed_matrix_flops(op: OpSpec, new_flops: float) -> tuple[DTypeFlops, ...]:
    if new_flops == 0:
        return ()
    if not op.matrix_flops_typed:
        return (DTypeFlops(DTypeCode(op.quant.compute_format.text_or(op.dtype)), new_flops),)
    ratio = new_flops / op.flops
    return tuple(DTypeFlops(entry.dtype, entry.flops * ratio) for entry in op.matrix_flops_typed)


def _rewrite_matrix(
    op: OpSpec, *, gemm_id: str, rows: int, cols: int, reduced: int,
    partition: _Partition, width: int, dep_ids: tuple[str, ...],
    weight_ratio: float, quant: QuantSpec | None, groups: int = 1,
    scale_ratio: float | None = None,
) -> OpSpec:
    source_quant = op.quant
    operands = op.execution.operands.value_or(OperandExecutionDeclaration())
    original_weight = (
        float(source_quant.packed_weight_bytes.value)
        if source_quant.packed_weight_bytes.present else operands.weight_bytes.value_or(0.0)
    )
    cat = _category(op)
    if quant is not None and cat and rows > 0:
        local_weight = float(quant.matrix_bytes(cols if groups <= 1 else groups * cols, reduced, cat))
    else:
        local_weight = original_weight * weight_ratio if rows > 0 else 0.0
    act = _activation_format(op, op.dtype or FALLBACK_ACTIVATION)
    out = source_quant.output_format.text_or(FALLBACK_OUTPUT)
    m, n, k = rows, cols, reduced
    in_b, out_b = float(m * k) * dtype_bytes(act), float(m * n) * dtype_bytes(out)
    orig_m, orig_n, orig_k = (max(1, extent) for extent in op.local_shape)
    orig_groups = max(1, op.execution.lowering.matrix_groups.value_or(1))
    new_groups = max(1, groups)
    weight_elem_ratio = float(new_groups * n * k) / float(orig_groups * orig_n * orig_k)
    ratio = float(m) / orig_m if scale_ratio is None else scale_ratio
    scale_shape, geometry_bytes = _local_scale_geometry(op, m, k)
    scale_b = geometry_bytes if scale_shape else source_quant.activation_scale_bytes.value_or(0.0) * ratio
    w_fmt = source_quant.weight_format.text_or("").strip().lower()
    comp_fmt = source_quant.compute_format.text_or(op.dtype).strip().lower()
    dequant = source_quant.dequant
    dequant_ops = source_quant.dequant_ops_per_weight
    dequant_elems = source_quant.dequant_weight_elements
    is_w4a16 = dequant.text_or("") == "groupwise_fused" or (w_fmt in W4A16_WEIGHT_FORMATS and comp_fmt != "int8")
    epilogue = source_quant.matrix_epilogue
    if epilogue.present:
        ep = epilogue.value
        epilogue = Slot.of(replace(
            ep, row_scale_bytes=scale_b if m > 0 else 0.0,
            column_scale_bytes=ep.column_scale_bytes * float(new_groups * n) / float(orig_groups * orig_n)
            if m > 0 else 0.0,
        ))
        new_vector_ops = ep.operations_per_output * float(m * n)
    elif is_w4a16 and m > 0:
        ops_per_weight = dequant_ops.value_or(float(W4A16_DEQUANT_OPS_PER_WEIGHT))
        local_elems = (dequant_elems.value * weight_elem_ratio if dequant_elems.present and dequant_elems.value > 0.0
                       else float(new_groups * n * k))
        new_vector_ops = op.vector_ops * weight_elem_ratio if op.vector_ops > 0.0 else ops_per_weight * local_elems
        dequant, dequant_ops, dequant_elems = Slot.of("groupwise_fused"), Slot.of(ops_per_weight), Slot.of(local_elems)
    else:
        new_vector_ops = op.vector_ops * float(m * n) / float(orig_m * orig_n) if m > 0 else 0.0
    new_flops = float(2 * m * n * k)
    pad_m = align_up(m, ALIGN_ELEMENT) if m > 0 else 0
    return replace(
        op, op_id=gemm_id, local_shape=(m, n, k),
        padded_shape=(pad_m, align_up(n, ALIGN_ELEMENT), align_up(k, ALIGN_ELEMENT)),
        launch_shape=(m, n, k), flops=new_flops,

        matrix_flops_typed=_scaled_typed_matrix_flops(op, new_flops),
        vector_ops=new_vector_ops,
        hbm_bytes=in_b + local_weight + out_b + scale_b,
        mte2_bytes=in_b + local_weight + scale_b, mte3_bytes=out_b,
        deps=dep_ids,
        sharding=replace(op.sharding, local_tp_width=Slot.of(width), local_tp_applied=Slot.of(True),
                         local_tp_partition=Slot.of(partition)),
        execution=replace(
            op.execution, lowering=replace(op.execution.lowering, matrix_groups=Slot.of(new_groups)),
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


def _partition_kind(role: str, op: OpSpec) -> _Partition:
    cat = _category(op).lower()
    if cat == "mla.o_a":
        return ROLE_GROUP_A
    if cat == "mla.o_b":
        return ROLE_GROUP_B
    if role in {"attention_output", "linear_output", ROLE_DENSE_MLP_DOWN, ROLE_SHARED_EXPERT_DOWN}:
        return ROLE_ROW
    return ROLE_COLUMN


def _empty_passthrough(op: OpSpec, width: int) -> OpSpec:
    quant = op.quant
    typed_epilogue = quant.matrix_epilogue
    if typed_epilogue.present:
        typed_epilogue = Slot.of(replace(typed_epilogue.value, row_scale_bytes=0.0, column_scale_bytes=0.0))
    return replace(op, flops=0.0, matrix_flops_typed=(), vector_ops=0.0,
                   hbm_bytes=0.0, mte2_bytes=0.0, mte3_bytes=0.0,
                   sharding=replace(op.sharding, local_tp_width=Slot.of(width), local_tp_applied=Slot.of(True)),
                   quant=replace(quant, packed_weight_bytes=Slot.of(0), activation_scale_bytes=Slot.of(0.0),
                                 matrix_epilogue=typed_epilogue),
                   execution=replace(op.execution, operands=Slot.of(replace(
                       op.execution.operands.value_or(OperandExecutionDeclaration()), weight_bytes=Slot.of(0.0),
                   ))))


def _local_scale_geometry(op: OpSpec, rows: int, local_k: int) -> tuple[tuple[int, ...], float]:
    """Received-row scale shape and bytes after the input axis is sharded."""
    quant = op.quant
    shape = quant.activation_scale_shape.value_or(())
    total = quant.activation_scale_bytes.value_or(0.0)
    group = quant.activation_group_size.value_or(0)
    if not shape or total <= 0.0 or group <= 0:
        return (), 0.0
    per_row = total / float(max(1, shape[0]))
    old_tail = shape[1:]
    if not old_tail:
        # One per-row scale: the received row count is the only change.
        return (int(rows),), per_row * float(rows)
    old_elements = 1
    for extent in old_tail:
        old_elements *= extent
    new_tail: tuple[int, ...]
    if len(old_tail) == 2:
        pack = max(1, old_tail[1])
        groups = (int(local_k) + group - 1) // group
        new_tail = ((groups + pack - 1) // pack, pack)
    else:
        new_tail = ((int(local_k) + group - 1) // group,)
    elements = 1
    for extent in new_tail:
        elements *= extent
    per_scale = per_row / float(max(1, old_elements))
    return (int(rows), *new_tail), per_scale * float(elements) * float(rows)


def _received_quantizer(op: OpSpec, *, rows: int, local_k: int, full_k: int,
                        exchange_id: str, width: int) -> OpSpec:
    """Move one pre-exchange activation quantizer onto the received local rows."""
    in_dtype = op.quant.input_format.text_or(FALLBACK_ACTIVATION)
    out_dtype = op.quant.output_format.text_or(op.dtype or in_dtype)
    old_rows = max(1, op.sharding.local_tp_template_rows.value_or(op.local_shape[0]))
    old_k = max(1, int(op.local_shape[1]) if len(op.local_shape) > 1 else full_k)
    ratio = float(rows) * float(local_k) / (float(old_rows) * float(old_k))
    scale_shape, scale_bytes = _local_scale_geometry(op, rows, local_k)
    read = float(rows * local_k) * dtype_bytes(in_dtype)
    write = float(rows * local_k) * dtype_bytes(out_dtype) + scale_bytes
    pad_rows = align_up(rows, ALIGN_ELEMENT)
    return replace(
        op, deps=(exchange_id,),
        local_shape=(int(rows), int(local_k)), launch_shape=(int(rows), int(local_k)),
        padded_shape=(pad_rows, align_up(int(local_k), ALIGN_ELEMENT)),
        semantic_shape=(int(rows), int(local_k)),
        ports=replace(op.ports, input_bindings=EMPTY_SLOT),
        vector_ops=float(op.vector_ops) * ratio,
        mte2_bytes=read, mte3_bytes=write, hbm_bytes=read + write, flops=0.0,
        sharding=replace(op.sharding, local_tp_applied=Slot.of(True), local_tp_width=Slot.of(width)),
        execution=replace(op.execution, token_work=replace(op.execution.token_work, source_rows=Slot.of(float(rows)))),
        quant=replace(op.quant, activation_scale_shape=Slot.of(scale_shape),
                      activation_scale_bytes=Slot.of(scale_bytes)) if scale_shape else op.quant,
    )


def _split_column_norm(op: OpSpec) -> tuple[OpSpec, OpSpec]:
    """Separate local normalization from the quantization after the gather."""
    rows, width = op.local_shape
    dtype = op.quant.input_format.text_or(op.dtype)
    quant_work = sum(group_quant_work(rows, width, op.quant.activation_group_size.value_or(0)))
    payload_bytes = rows * width * dtype_bytes(op.quant.output_format.text_or(op.dtype))
    scale_bytes = op.quant.activation_scale_bytes.value_or(0.0)
    norm_write = op.mte3_bytes - payload_bytes - scale_bytes
    if "norm" not in op.returns:
        norm_write += rows * width * dtype_bytes(dtype)
    family = "add_rmsnorm" if op.family == "add_rmsnorm_quant" else "rmsnorm"
    fusion = op.execution.fusion
    origins = tuple(origin for origin in fusion.fused_origin_scopes if origin.op_id != op.op_id)
    origin_ids = tuple(origin.op_id for origin in origins)
    norm_id = next(origin.op_id for origin in origins
                   if origin.family == Slot.of(OpFamilyId("rmsnorm")))
    boundary = fusion.fusion_boundary
    norm = replace(
        op, op_id=norm_id, family=family, recipe=family, dtype=dtype, vector_ops=op.vector_ops - quant_work,
        mte3_bytes=norm_write, hbm_bytes=op.hbm_bytes - op.mte3_bytes + norm_write,
        returns=tuple(port for port in op.returns if port not in {"norm", "activation_scales"}),
        ports=replace(op.ports, primary_output=Slot.of(PortName("norm")), tensor_outputs=(
            TensorGeometry(PortName("norm"), Slot.of(DTypeCode(dtype)), Slot.of(op.local_shape)),
            *(port for port in op.ports.tensor_outputs if port.port.value not in {"payload", "activation_scales", "norm"}),
        )),
        quant=OpQuantContract(norm_parameter_dtype=op.quant.norm_parameter_dtype,
                             norm_weight_dtype=op.quant.norm_weight_dtype),
        execution=replace(op.execution, lowering=replace(
            op.execution.lowering, semantic_family=Slot.of(OpFamilyId(family)),
            native_kind=EMPTY_SLOT, native_implementation=EMPTY_SLOT, native_source=EMPTY_SLOT,
        ), fusion=replace(
            fusion, fused_origin_scopes=origins, fusion_semantic_ids=origin_ids, fused_members=origin_ids,
            member_recipes=tuple(origin.recipe.value_or("") for origin in origins),
            fusion_boundary=Slot.of(replace(boundary.value, replaced_occurrences=origin_ids))
            if boundary.present else EMPTY_SLOT,
        )),
    )
    quantizer = vector_op(
        op_id=op.op_id, deps=(norm_id,), stage=op.stage, layer=op.layer, requests=op.requests,
        phase=op.phase, dtype=dtype, family="quantize", recipe="dynamic_quantize",
        elements=rows * width, ops_per_element=0, vector_ops_override=Slot.of(float(quant_work)),
        shape=Slot.of(op.local_shape), returns=("activation_scales",),
        quant_contract=replace(op.quant, norm_parameter_dtype=EMPTY_SLOT, norm_weight_dtype=EMPTY_SLOT),
        ports=OpPortContract(input_bindings=Slot.of((PortBindingRecord(NodeId(norm_id), PortName("norm")),))),
        capture=op.capture,
    )
    return norm, replace(quantizer, stream=op.stream)


def _column_pre_quantizers(
    ops: Sequence[OpSpec], by_id: Mapping[str, OpSpec], users: Mapping[str, list[str]],
    runtime: Software, model: ModelSpec, policy: PerLinearShardingPolicy | None,
) -> tuple[dict[str, OpSpec], dict[str, OpSpec | None]]:
    quantizers: dict[str, OpSpec] = {}
    producer_changes: dict[str, OpSpec | None] = {}
    for pre in ops:
        if (pre.family not in {"quantize", "rmsnorm_quant", "add_rmsnorm_quant"}
                or pre.plan_required or not pre.quant.activation_scale_format.present
                or len(pre.local_shape) != 2):
            continue
        payload_users = [
            by_id[user] for user in (users.get(pre.op_id) or ())
            if not any(binding.producer.value == pre.op_id and binding.port.value in {"norm", "residual", "rstd"}
                       for binding in by_id[user].ports.input_bindings.value_or(()))
        ]
        consumers = [
            consumer for consumer in payload_users
            if consumer.deps == (pre.op_id,) and not consumer.sharding.local_tp_applied.value_or(False)
            and (role := _role(consumer)) and _partition_kind(role, consumer) == ROLE_COLUMN
            and _effective_factor(consumer, role, runtime, model, policy)[0] > 1
        ]
        if not consumers:
            continue
        if pre.family == "quantize":
            if len(pre.deps) != 1:
                continue
            source, quantizer = (None if len(consumers) == len(users[pre.op_id]) else pre), pre
        elif len(consumers) == len(payload_users) and any(
            origin.family == Slot.of(OpFamilyId("rmsnorm")) for origin in pre.execution.fusion.fused_origin_scopes
        ):
            source, quantizer = _split_column_norm(pre)
        else:
            continue
        producer_changes[pre.op_id] = source
        quantizers.update((consumer.op_id, quantizer) for consumer in consumers)
    return quantizers, producer_changes


def _column_gemm_input(op: OpSpec, pre: OpSpec | None, gather: str, rows: int, factor: int,
                       emitted: list[OpSpec], scale: PortBindingRecord | None = None) -> OpSpec:
    operands = op.execution.operands.value_or(OperandExecutionDeclaration())
    if pre is None:
        producer = Slot.of(NodeId(gather))
        bindings: tuple[PortBindingRecord, ...] = (PortBindingRecord(producer.value, PortName("output")),)
        dependencies: tuple[str, ...] = (gather,)
        scale_producer: Slot[NodeId] = EMPTY_SLOT
        if scale is not None:
            bindings += (scale,)
            dependencies += (scale.producer.value,)
            if scale.port.value == "activation_scales":
                scale_producer = Slot.of(scale.producer)
        return replace(
            op, deps=dependencies, ports=replace(
                op.ports, input_bindings=Slot.of(bindings), payload_producer=producer,
                activation_producer=producer, source_output=EMPTY_SLOT,
            ), execution=replace(op.execution, operands=Slot.of(replace(operands, activation_scale_producer=scale_producer))),
        )
    width = op.local_shape[-1]
    received = _received_quantizer(
        replace(pre, op_id=f"{op.op_id}:local_tp:quantize", requests=op.requests),
        rows=rows, local_k=width, full_k=width, exchange_id=gather, width=factor,
    )
    emitted.append(received)
    producer = Slot.of(NodeId(received.op_id))
    return replace(
        op, deps=(received.op_id,), ports=replace(
            op.ports, input_bindings=Slot.of(tuple(
                PortBindingRecord(producer.value, PortName(port)) for port in ("payload", "activation_scales")
            )), activation_producer=producer, payload_producer=producer, source_output=EMPTY_SLOT,
        ), execution=replace(op.execution, operands=Slot.of(replace(operands, activation_scale_producer=producer))),
    )


def _row_pre_quantizer(op: OpSpec, by_id: Mapping[str, OpSpec],
                       users: Mapping[str, list[str]]) -> OpSpec | None:
    """The single pre-GEMM activation quantizer this row matrix consumes."""
    if len(op.deps) != 1:
        return None
    producer = by_id.get(op.deps[0])
    if producer is None or producer.plan_required:
        return None
    if producer.family not in {"quantize", "rmsnorm_quant"} or len(producer.deps) != 1:
        return None
    if users.get(producer.op_id) != [op.op_id]:
        return None
    if producer.quant.quantization_scope.text_or("") == "moe_dispatch_expert_input":
        return None
    return producer


class _PairedFfn(NamedTuple):
    """Matched Megatron-style FFN block (fused ``gate_up`` or split ``(gate, up)``)."""

    producers: tuple[OpSpec, ...]
    branch_casts: tuple[OpSpec | None, ...]
    act_op: OpSpec
    pre_quant: OpSpec | None
    down_op: OpSpec


def _resolve_split_branch(
    dep_id: str,
    *,
    cat: str,
    by_id: Mapping[str, OpSpec],
    users: Mapping[str, list[str]],
) -> tuple[OpSpec, OpSpec | None] | None:
    dep_op = by_id.get(dep_id)
    if dep_op is None:
        return None
    bcast: OpSpec | None = None
    prod: OpSpec | None = dep_op
    if dep_op.family == "cast" and len(dep_op.deps) == 1 and len(users.get(dep_op.op_id) or ()) == 1:
        bcast = dep_op
        prod = by_id.get(dep_op.deps[0])
    if prod is None or len(users.get(prod.op_id) or ()) != 1:
        return None
    if prod.execution.moe.ffn_role.text_or("") != "gate_up" or prod.execution.moe.ffn_category.text_or("") != cat:
        return None
    return prod, bcast


def _match_paired_ffn(
    op: OpSpec, role: str, by_id: Mapping[str, OpSpec],
    users: Mapping[str, list[str]],
) -> _PairedFfn | None:
    """Match ``(gate_up | gate+up) -> activation [-> quant] -> down`` for Megatron Local-TP."""
    if role not in {ROLE_DENSE_MLP_UP, ROLE_SHARED_EXPERT_UP}:
        return None
    if op.execution.moe.ffn_role.text_or("") != "gate_up":
        return None
    cat = op.execution.moe.ffn_category.text_or("")
    act_users = users.get(op.op_id) or []
    if len(act_users) != 1:
        return None
    first_user = by_id.get(act_users[0])
    if first_user is None:
        return None
    first_cast: OpSpec | None = None
    if first_user.family == "cast":
        cast_users = users.get(first_user.op_id) or []
        if len(cast_users) != 1:
            return None
        first_cast = first_user
        act_op = by_id.get(cast_users[0])
    else:
        act_op = first_user
    if act_op is None or act_op.execution.moe.ffn_role.text_or("") != "activation":
        return None
    if len(act_op.deps) == 1:
        producers: tuple[OpSpec, ...] = (op,)
        branch_casts: tuple[OpSpec | None, ...] = (first_cast,)
    elif len(act_op.deps) == 2:
        b0 = _resolve_split_branch(act_op.deps[0], cat=cat, by_id=by_id, users=users)
        b1 = _resolve_split_branch(act_op.deps[1], cat=cat, by_id=by_id, users=users)
        if b0 is None or b1 is None:
            return None
        p0, c0 = b0
        p1, c1 = b1
        if p0.op_id == p1.op_id or p0.deps != p1.deps or p0.stage != p1.stage:
            return None
        if op.op_id != p0.op_id:
            return None
        producers = (p0, p1)
        branch_casts = (c0, c1)
    else:
        return None
    next_users = users.get(act_op.op_id) or []
    if len(next_users) != 1:
        return None
    nxt = by_id.get(next_users[0])
    if nxt is None:
        return None
    pre_quant: OpSpec | None = None
    down = nxt
    if nxt.execution.moe.ffn_role.text_or("") != "down":
        if nxt.family not in {"quantize", "rmsnorm_quant"}:
            return None
        down_users = users.get(nxt.op_id) or []
        if len(down_users) != 1:
            return None
        pre_quant = nxt
        consumer_down = by_id.get(down_users[0])
        if consumer_down is None or consumer_down.execution.moe.ffn_role.text_or("") != "down":
            return None
        down = consumer_down
    if down.execution.moe.ffn_category.text_or("") != cat:
        return None
    return _PairedFfn(
        producers=producers,
        branch_casts=branch_casts,
        act_op=act_op,
        pre_quant=pre_quant,
        down_op=down,
    )


def _scale_activation_op(
    act_op: OpSpec, *, rows: int, local_w: int, old_rows: int, old_w: int,
    dep_ids: tuple[str, ...], width: int,
) -> OpSpec:
    ratio = (float(rows) * float(local_w)) / float(max(1, old_rows * old_w))
    return replace(
        act_op, deps=dep_ids,
        local_shape=(int(rows), int(local_w)),
        padded_shape=(align_up(int(rows), ALIGN_ELEMENT), align_up(int(local_w), ALIGN_ELEMENT)),
        launch_shape=(int(rows), int(local_w)),
        semantic_shape=(int(rows), int(local_w)),
        vector_ops=float(act_op.vector_ops) * ratio,
        hbm_bytes=float(act_op.hbm_bytes) * ratio,
        mte2_bytes=float(act_op.mte2_bytes) * ratio,
        mte3_bytes=float(act_op.mte3_bytes) * ratio,
        sharding=replace(act_op.sharding, local_tp_applied=Slot.of(True), local_tp_width=Slot.of(width)),
    )


def _rewrite_paired_ffn(
    paired: _PairedFfn,
    *, role: str, down_role: str, factor: int, stride: int,
    group: Sequence[int], total_tok: int, pad_tok: int,
    quant: QuantSpec | None, op_scope: op_enums.CaptureProducerScope, column_pre: OpSpec | None,
) -> tuple[OpSpec, ...]:
    """Emit one Megatron-style FFN block: AllGather -> (gate_up | gate+up) -> act -> [quant] -> down -> RS."""
    gate_up = paired.producers[0]
    act_op = paired.act_op
    pre_quant = paired.pre_quant
    down = paired.down_op
    m, _, hidden = (int(gate_up.local_shape[0]), int(gate_up.local_shape[1]),
                    int(gate_up.local_shape[2]))
    inter_w = int(down.local_shape[2])
    local_w = _local_output_width(inter_w, factor)
    act_dt = _activation_format(gate_up, gate_up.dtype or FALLBACK_ACTIVATION)
    if column_pre is not None:
        act_dt = column_pre.quant.input_format.text_or(act_dt)
    out_dt = down.quant.output_format.text_or(FALLBACK_OUTPUT)
    gathered_tok = factor * pad_tok
    gather = _collective(
        gate_up, suffix="gather", family="allgather", recipe="ring_allgather",
        local_rows=pad_tok,
        shape=(gathered_tok, hidden), role=role, group=group, width=factor,
        deps=column_pre.deps if column_pre is not None else gate_up.deps,
        scope=op_scope, dtype=act_dt, stride=stride,
    )
    if column_pre is not None:
        gather = gather.with_ports(replace(gather.ports, input_bindings=column_pre.ports.input_bindings))
    emitted: list[OpSpec] = [gather]
    column_input = _column_gemm_input(gate_up, column_pre, gather.op_id, gathered_tok, factor, emitted)
    is_split = len(paired.producers) > 1
    act_dep_ids: list[str] = []
    for prod, bcast in zip(paired.producers, paired.branch_casts, strict=True):
        if column_pre is not None:
            prod = replace(prod, ports=replace(prod.ports, input_bindings=column_input.ports.input_bindings,
                                               activation_producer=column_input.ports.activation_producer))
        p_gemm = _rewrite_matrix(
            prod, gemm_id=f"{prod.op_id}:local_tp:gemm",
            rows=gathered_tok, cols=local_w if is_split else 2 * local_w, reduced=hidden,
            partition=ROLE_COLUMN, width=factor, dep_ids=column_input.deps,
            weight_ratio=float(local_w) / float(max(1, inter_w)),
            quant=quant,
        )
        emitted.append(p_gemm)
        if bcast is not None:
            bc_old_rows = max(1, bcast.sharding.local_tp_template_rows.value_or(m))
            scaled_bc = _scale_activation_op(
                bcast, rows=gathered_tok, local_w=local_w, old_rows=bc_old_rows, old_w=inter_w,
                dep_ids=(p_gemm.op_id,), width=factor,
            )
            emitted.append(scaled_bc)
            act_dep_ids.append(scaled_bc.op_id)
        else:
            act_dep_ids.append(p_gemm.op_id)
    act_old_rows = max(1, act_op.sharding.local_tp_template_rows.value_or(m))
    scaled_act = _scale_activation_op(
        act_op, rows=gathered_tok, local_w=local_w, old_rows=act_old_rows, old_w=inter_w,
        dep_ids=tuple(act_dep_ids), width=factor,
    )
    emitted.append(scaled_act)
    down_dep = scaled_act.op_id
    scale_ratio: float | None = None
    if pre_quant is not None:
        requant = _received_quantizer(
            pre_quant, rows=gathered_tok, local_k=local_w, full_k=inter_w,
            exchange_id=scaled_act.op_id, width=factor,
        )
        emitted.append(requant)
        down_dep = requant.op_id
        pq_old_rows = max(1, pre_quant.sharding.local_tp_template_rows.value_or(m))
        scale_ratio = (float(gathered_tok) / float(pq_old_rows)
                       * float(local_w) / float(max(1, inter_w)))
    down_gemm = _rewrite_matrix(
        down, gemm_id=f"{down.op_id}:local_tp:gemm",
        rows=gathered_tok, cols=hidden, reduced=local_w,
        partition=ROLE_ROW, width=factor, dep_ids=(down_dep,),
        weight_ratio=float(local_w) / float(max(1, inter_w)),
        quant=quant, scale_ratio=scale_ratio,
    )
    restore = _collective(
        down, suffix="reduce_scatter", family="reduce_scatter",
        recipe="ring_reduce_scatter",
        local_rows=pad_tok,
        shape=(pad_tok, hidden), role=down_role, group=group, width=factor,
        deps=(down_gemm.op_id,), scope=op_scope, dtype=out_dt,
        public_id=down.op_id, stride=stride,
    )
    emitted.extend((down_gemm, restore))
    return tuple(emitted)


def _logits_tp_gather(
    op: OpSpec, by_id: Mapping[str, OpSpec], users: Mapping[str, list[str]],
) -> OpSpec | None:
    """Trailing TP ``allgather`` replaced when DP-axis LM-head TP owns full vocab."""
    for uid in users.get(op.op_id) or ():
        cand = by_id.get(uid)
        if (cand is not None and cand.family == "allgather"
                and cand.op_id == f"{op.op_id}_gather"
                and cand.deps == (op.op_id,)
                and cand.sharding.group_axis == Slot.of(AxisName("tp"))):
            return cand
    return None


def _rewrite_column_projection(
    op: OpSpec, *, role: str, factor: int, stride: int,
    group: Sequence[int], total_tok: int, pad_tok: int,
    quant: QuantSpec | None, op_scope: op_enums.CaptureProducerScope, by_id: Mapping[str, OpSpec],
    users: Mapping[str, list[str]],
    model: ModelSpec | None = None,
    shared_gathers: dict[_GatherKey, str] | None = None,
    column_pre: OpSpec | None = None,
) -> tuple[OpSpec, ...]:
    m, n, k = (int(op.local_shape[0]), int(op.local_shape[1]), int(op.local_shape[2]))
    act = _activation_format(op, op.dtype or FALLBACK_ACTIVATION)
    gather_deps = op.deps
    gather_bindings: Slot[tuple[PortBindingRecord, ...]] = EMPTY_SLOT
    if column_pre is not None:
        act = column_pre.quant.input_format.text_or(act)
        gather_deps, gather_bindings = column_pre.deps, column_pre.ports.input_bindings
    operands = op.execution.operands.value_or(OperandExecutionDeclaration())
    scale_binding: PortBindingRecord | None = None
    scale_identity: _ScaleGatherKey | None = None
    if column_pre is None:
        explicit = op.ports.input_bindings.value_or(())
        scale_producer = domain_id_text(operands.activation_scale_producer)
        scale_binding = next((binding for binding in explicit if binding.port.value in {
            "activation_scales", "scale",
        }), None)
        if scale_binding is None and scale_producer:
            scale_binding = PortBindingRecord(NodeId(scale_producer), PortName("activation_scales"))
        for dep in ((scale_binding.producer.value,) if scale_binding is not None else op.deps):
            values = produced_values(by_id[dep]) if dep in by_id else ()
            name = scale_binding.port.value if scale_binding is not None else "activation_scales"
            value = next((value for value in values if value["output"] == name), None)
            if value is not None:
                scale_binding = PortBindingRecord(NodeId(dep), PortName(name))
                layout = value.get("layout")
                scale_identity = (scale_binding, value["dtype"], tuple(value["logical_shape"]),
                                  tuple(value["storage_shape"]), tuple(layout["strides"]) if layout else (),
                                  layout["offset"] if layout else 0)
                break
        gather_bindings = Slot.of(tuple(binding for binding in explicit
                                       if binding.port.value not in {"activation_scales", "scale"}))
        if scale_binding is not None and scale_binding.producer.value in gather_deps and len(gather_deps) > 1:
            payload_source = domain_id_text(op.ports.payload_producer) or domain_id_text(op.ports.activation_producer)
            if scale_binding.producer.value != payload_source and not any(
                binding.producer == scale_binding.producer for binding in gather_bindings.value
            ):
                gather_deps = tuple(dep for dep in gather_deps if dep != scale_binding.producer.value)
    out = op.quant.output_format.text_or(FALLBACK_OUTPUT)
    gemm_id = f"{op.op_id}:local_tp:gemm"
    full_n = n
    is_logits = role in {ROLE_LOGITS, ROLE_DRAFT_LOGITS}
    is_logits_exit = op.recipe == "vocab_logits"
    token_work = op.execution.token_work
    vocab = n
    if is_logits:
        tp_gather = _logits_tp_gather(op, by_id, users)
        if tp_gather is not None:
            full_n = tp_gather.local_shape[-1]
        elif stride > 1 and not _is_globally_replicated(op, role, None, model):
            full_n = n * stride
        full_n = token_work.vocab_padded_size.value_or(full_n)
        model_vocab = model.vocab_size if _layer_scope(op) != "draft" and model is not None else full_n
        vocab = token_work.vocab_size.value_or(model_vocab)
        full_n = max(full_n, vocab)
    slices = _packed_slices(op)
    local_n = _packed_local_width(slices, factor, full_n, quant, role=role)
    restore_payload = _column_restore_reshard_bytes(
        slices, pad_tok=pad_tok, width=factor, local_n=local_n,
        full_n=full_n, dtype=out, is_logits=is_logits,
    )
    col_rows = factor * pad_tok if is_logits else total_tok
    restore_n = factor * local_n if is_logits else full_n
    ports = replace(op.ports, packed_projection_slices=_localize_packed_slices(slices, factor, col_rows))
    if is_logits:
        token_work = replace(token_work, vocab_size=Slot.of(vocab),
                             vocab_padded_size=Slot.of(restore_n), vocab_cols_per_rank=Slot.of(local_n))
        if ports.component_exit.value_or(False):
            ports = replace(ports, primary_output=EMPTY_SLOT, component_exit=EMPTY_SLOT, output_layout=EMPTY_SLOT,
                            tensor_outputs=(), source_views=())
    localized = replace(op, ports=ports, execution=replace(op.execution, token_work=token_work))
    gather_key = None if is_logits else (
        int(op.stage), op_scope, gather_deps, int(factor), int(stride),
        tuple(int(rank) for rank in group), int(col_rows), int(k), str(act), str(op.stream or ""),
        gather_bindings.value_or(()), scale_identity,
    )
    scale_shape = scale_identity[2] if scale_identity is not None else ()
    gather_scales = bool(scale_shape) and scale_shape[0] == m and col_rows != m
    emitted: list[OpSpec] = []
    shared_gather_id = shared_gathers.get(gather_key) if (gather_key is not None and shared_gathers is not None) else None
    if shared_gather_id is not None:
        if gather_scales:
            scale_binding = PortBindingRecord(NodeId(f"{shared_gather_id}_scales"), PortName("activation_scales"))
        localized = _column_gemm_input(localized, column_pre, shared_gather_id, col_rows, factor, emitted, scale_binding)
        gemm = _rewrite_matrix(localized, gemm_id=gemm_id, rows=col_rows, cols=local_n, reduced=k,
                               partition=ROLE_COLUMN, width=factor, dep_ids=localized.deps,
                               weight_ratio=float(local_n) / float(max(1, n)), quant=quant)
        restore = _collective(op, suffix="exchange", family="alltoall", recipe="alltoall",
                              payload=restore_payload,
                              shape=(m, restore_n),
                              role=role, group=group, width=factor, deps=(gemm.op_id,), scope=op_scope,
                              dtype=out, public_id=op.op_id, stride=stride)
        restore = restore.with_ports(replace(restore.ports, packed_projection_slices=op.ports.packed_projection_slices))
        return (*emitted, gemm, restore)
    if is_logits_exit and pad_tok > m:
        pad = vocab_pad_rows(
            op_id=f"{op.op_id}:local_tp:pad", deps=gather_deps, stage=op.stage, requests=op.requests,
            phase=op.phase, dtype=act, rows=m, padded_rows=pad_tok, width=k,
        )
        emitted.append(replace(pad, capture=op.capture, stream=op.stream,
                               ports=replace(pad.ports, input_bindings=gather_bindings)))
        gather_deps = (pad.op_id,)
        gather_bindings = EMPTY_SLOT
    gather = _collective(op, suffix="gather", family="allgather", recipe="ring_allgather",
                         local_rows=pad_tok, shape=(col_rows, k), role=role, group=group, width=factor,
                         deps=gather_deps, scope=op_scope, dtype=act, stride=stride)
    gather = gather.with_ports(replace(gather.ports, input_bindings=gather_bindings))
    if is_logits_exit:
        gather = gather.with_ports(replace(
            gather.ports, input_shape=Slot.of((pad_tok, k)), output_shape=Slot.of((col_rows, k)),
        ))
    if gather_key is not None and shared_gathers is not None:
        shared_gathers[gather_key] = gather.op_id
    emitted.append(gather)
    if gather_scales and scale_binding is not None and scale_identity is not None:
        scale_dtype = scale_identity[1]
        columns = math.prod(scale_shape[1:])
        gathered_shape = (col_rows, *scale_shape[1:])
        scale_gather = _collective(
            op, suffix="gather_scales", family="allgather", recipe="ring_allgather",
            local_rows=pad_tok, shape=(col_rows, columns), role=role, group=group, width=factor,
            deps=(scale_binding.producer.value,), scope=op_scope, dtype=scale_dtype, stride=stride,
        )
        emitted.append(scale_gather.with_ports(replace(
            scale_gather.ports, input_bindings=Slot.of((scale_binding,)),
            tensor_outputs=(TensorGeometry(PortName("activation_scales"), Slot.of(DTypeCode(scale_dtype)),
                                           Slot.of(gathered_shape)),),
        )))
        scale_binding = PortBindingRecord(NodeId(scale_gather.op_id), PortName("activation_scales"))
    localized = _column_gemm_input(localized, column_pre, gather.op_id, col_rows, factor, emitted, scale_binding)
    gemm = _rewrite_matrix(localized, gemm_id=gemm_id, rows=col_rows, cols=local_n, reduced=k,
                           partition=ROLE_COLUMN, width=factor, dep_ids=localized.deps,
                           weight_ratio=float(local_n) / float(max(1, n)), quant=quant)
    restore = _collective(op, suffix="exchange", family="alltoall", recipe="alltoall",
                          payload=restore_payload, shape=(pad_tok if is_logits_exit else m, restore_n),
                          role=role, group=group, width=factor, deps=(gemm.op_id,), scope=op_scope,
                          dtype=out, public_id=op.op_id, stride=stride)
    restore = restore.with_ports(replace(restore.ports, packed_projection_slices=op.ports.packed_projection_slices))
    if is_logits_exit:
        restore = restore.with_ports(replace(
            restore.ports, input_shape=Slot.of((col_rows, local_n)), output_shape=Slot.of((factor, pad_tok, local_n)),
        ))
        restore = publish_logits(restore, rows=int(token_work.selected_token_rows.value_or(float(m))),
                                 vocab=vocab, storage_rows=pad_tok, storage_vocab=restore_n)
    return (*emitted, gemm, restore)


def _rewrite_single_projection(
    op: OpSpec, *, role: str, partition: _Partition, factor: int, stride: int,
    group: Sequence[int], total_tok: int, pad_tok: int,
    quant: QuantSpec | None, op_scope: op_enums.CaptureProducerScope, by_id: Mapping[str, OpSpec],
    users: Mapping[str, list[str]],
    model: ModelSpec | None = None,
    shared_gathers: dict[_GatherKey, str] | None = None,
    column_pre: OpSpec | None = None,
) -> tuple[OpSpec, ...]:
    if partition == ROLE_COLUMN:
        return _rewrite_column_projection(
            op, role=role, factor=factor, stride=stride, group=group, total_tok=total_tok, pad_tok=pad_tok,
            quant=quant, op_scope=op_scope, by_id=by_id, users=users, model=model, shared_gathers=shared_gathers,
            column_pre=column_pre,
        )
    m, n, k = (int(op.local_shape[0]), int(op.local_shape[1]), int(op.local_shape[2]))
    act = _activation_format(op, op.dtype or FALLBACK_ACTIVATION)
    out = op.quant.output_format.text_or(FALLBACK_OUTPUT)
    gemm_id = f"{op.op_id}:local_tp:gemm"
    if partition == ROLE_GROUP_A:
        groups = max(1, op.execution.lowering.matrix_groups.value_or(1))
        lg = groups // factor
        ex = _collective(op, suffix="exchange", family="alltoall", recipe="alltoall",
                         payload=_local_tp_reshard_bytes(
                             "alltoall", local_rows=pad_tok, cols=lg * k, width=factor, dtype=act,
                         ),
                         shape=(total_tok * lg, k), role=role, group=group,
                         width=factor, deps=op.deps, scope=op_scope, dtype=act, stride=stride)
        gemm = _rewrite_matrix(op, gemm_id=op.op_id, rows=total_tok * lg, cols=n, reduced=k,
                               partition=partition, width=factor, dep_ids=(ex.op_id,),
                               weight_ratio=1 / float(factor), quant=quant, groups=lg)
        return (ex, gemm)
    if partition == ROLE_GROUP_B:
        gemm = _rewrite_matrix(op, gemm_id=gemm_id, rows=total_tok, cols=n, reduced=k // factor,
                               partition=partition, width=factor, dep_ids=op.deps, weight_ratio=1 / float(factor),
                               quant=quant, groups=1)
        restore = _collective(op, suffix="reduce_scatter", family="reduce_scatter", recipe="ring_reduce_scatter",
                              local_rows=pad_tok,
                              shape=(m, n),
                              role=role, group=group, width=factor, deps=(gemm.op_id,), scope=op_scope,
                              dtype=out, public_id=op.op_id, stride=stride)
        return (gemm, restore)
    local_k = _local_dimension(k, factor, quant)
    source = op.deps
    pre = _row_pre_quantizer(op, by_id, users)
    exchange_dtype = act
    if pre is not None:
        exchange_dtype = pre.quant.input_format.text_or(act)
        source = pre.deps
    out_ops: list[OpSpec] = []
    if len(source) == 1 and k == factor * local_k:
        # HCCL sees packed destination shards as rows of K/local_tp elements.
        # The producer can expose the same buffer as token/head/head-dim axes.
        view = replace(barrier_op(
            op_id=f"{op.op_id}:local_tp:exchange_view", deps=source,
            stage=op.stage, layer=op.layer, requests=op.requests, phase=op.phase,
            recipe="local_tp_exchange_view", shape=(m * factor, local_k),
            ports=OpPortContract(alias_of=Slot.of(NodeId(source[0])), materialized=Slot.of(False)),
        ), dtype=exchange_dtype)
        out_ops.append(view)
        source = (view.op_id,)
    ex = _collective(op, suffix="exchange", family="alltoall", recipe="alltoall",
                     payload=_local_tp_reshard_bytes(
                         "alltoall", local_rows=pad_tok, cols=local_k,
                         width=factor, dtype=exchange_dtype,
                     ),
                     shape=(total_tok, local_k), role=role, group=group, width=factor,
                     deps=source, scope=op_scope, dtype=exchange_dtype, stride=stride)
    out_ops.append(ex)
    gemm_dep, scale_ratio = ex.op_id, None
    if pre is not None:
        requantized = _received_quantizer(
            pre, rows=total_tok, local_k=local_k, full_k=k,
            exchange_id=ex.op_id, width=factor)
        out_ops.append(requantized)
        gemm_dep = requantized.op_id
        scale_ratio = (float(total_tok) / float(max(1, m))
                       * float(local_k) / float(max(1, k)))
    gemm = _rewrite_matrix(op, gemm_id=gemm_id, rows=total_tok, cols=n, reduced=local_k,
                           partition=partition, width=factor, dep_ids=(gemm_dep,),
                           weight_ratio=float(local_k) / float(max(1, k)),
                           quant=quant,
                           scale_ratio=scale_ratio)
    restore = _collective(op, suffix="reduce_scatter", family="reduce_scatter", recipe="ring_reduce_scatter",
                          local_rows=pad_tok,
                          shape=(m, n),
                          role=role, group=group, width=factor, deps=(gemm.op_id,), scope=op_scope,
                          dtype=out, public_id=op.op_id, stride=stride)
    out_ops.extend((gemm, restore))
    return tuple(out_ops)


def lower_local_projection_tp(
    ops: Sequence[OpSpec], *, model: ModelSpec, runtime: Software, machine: Hardware,
    replica: int, cohort_views: Mapping[int, Sequence[RequestView] | None], scope: op_enums.CaptureProducerScope,
    peer_rows: Mapping[tuple[int, str], Mapping[int, int]] | None = None,
    policy: PerLinearShardingPolicy | None = None,
) -> tuple[OpSpec, ...]:
    """Rewrite declared dense projection regions for node-local TP."""
    if policy is None and not runtime.parallel.linear_sharding.placements:
        return tuple(ops)

    _validate_local_projection_placement(machine, runtime.parallel)
    by_id = {op.op_id: op for op in ops}
    users: dict[str, list[str]] = {}
    for consumer in ops:
        for dependency in consumer.deps:
            users.setdefault(dependency, []).append(consumer.op_id)
    paired_blocks: dict[str, _PairedFfn] = {}
    paired_members: set[str] = set()
    retire: set[str] = set()
    dep_aliases: dict[str, str] = {}
    for candidate in ops:
        candidate_role = _role(candidate)
        if not candidate_role or candidate.sharding.local_tp_applied.value_or(False):
            continue
        factor, _ = _effective_factor(candidate, candidate_role, runtime, model, policy)
        if factor <= 1:
            continue
        if candidate_role in {ROLE_LOGITS, ROLE_DRAFT_LOGITS}:
            tp_gather = _logits_tp_gather(candidate, by_id, users)
            if tp_gather is not None:
                retire.add(tp_gather.op_id)
                dep_aliases[tp_gather.op_id] = candidate.op_id
        matched = _match_paired_ffn(candidate, candidate_role, by_id, users)
        if matched is not None:
            paired_blocks[candidate.op_id] = matched
            for extra_prod in matched.producers[1:]:
                paired_members.add(extra_prod.op_id)
            for bcast in matched.branch_casts:
                if bcast is not None:
                    paired_members.add(bcast.op_id)
            paired_members.update((matched.act_op.op_id, matched.down_op.op_id))
            if matched.pre_quant is not None:
                paired_members.add(matched.pre_quant.op_id)
            continue
        if (candidate.op_id not in paired_members
                and _partition_kind(candidate_role, candidate) == ROLE_ROW):
            pre = _row_pre_quantizer(candidate, by_id, users)
            if pre is not None:
                retire.add(pre.op_id)
    column_quantizers, producer_changes = _column_pre_quantizers(ops, by_id, users, runtime, model, policy)
    norm_aliases = {old: norm.op_id for old, norm in producer_changes.items() if norm is not None and old != norm.op_id}
    rewritten: list[OpSpec] = []
    shared_gathers: dict[_GatherKey, str] = {}
    for op in ops:
        if op.op_id in retire or op.op_id in paired_members:
            continue
        if op.op_id in producer_changes:
            if (producer := producer_changes[op.op_id]) is not None:
                rewritten.append(producer)
            continue
        if op.op_id not in column_quantizers and any(dep in norm_aliases for dep in op.deps):
            op = replace(op, deps=tuple(norm_aliases.get(dep) or dep for dep in op.deps),
                         ports=replace(op.ports, input_bindings=Slot.of(tuple(
                             replace(binding, producer=NodeId(norm_aliases[binding.producer.value]))
                             if binding.producer.value in norm_aliases else binding
                             for binding in op.ports.input_bindings.value_or(())
                         ))))
        if dep_aliases and any(d in dep_aliases for d in op.deps):
            op = replace(op, deps=tuple(dep_aliases.get(d, d) for d in op.deps))
        role = _role(op)
        if not role or op.sharding.local_tp_applied.value_or(False):
            rewritten.append(op)
            continue
        factor, stride = _effective_factor(op, role, runtime, model, policy)
        if factor <= 1:
            rewritten.append(op)
            continue
        partition = _partition_kind(role, op)
        group = _groups_for(machine, runtime, replica, op.stage, factor, stride=stride)
        lowering = op.execution.lowering
        if op.source_boundary or lowering.implementation.present:
            kernel = lowering.kernel.value.value if lowering.kernel.present else "source"
            impl = lowering.implementation.value_or("") or kernel
            adapter = _RETARGET_ADAPTERS.get().get(impl)
            if adapter is None:
                raise ModelingError(f"local_tp_source_placement_unsupported:{impl}")
            op = adapter(op, width=factor, role=role, group=group, partition=partition)
        quant = _quant_for_op(model, op)
        m, k = int(op.local_shape[0]), int(op.local_shape[2])
        op_scope = _layer_scope(op) or scope or "target"
        op_peers = (peer_rows or {}).get((int(op.stage), op.op_id))
        groups = max(1, op.execution.lowering.matrix_groups.value_or(1)) if partition == ROLE_GROUP_A else 1
        if (partition == ROLE_GROUP_A and groups % factor != 0) or (
                partition == ROLE_GROUP_B and k % factor != 0):
            raise ModelingError("local_tp_group_geometry_indivisible")
        logits = op.recipe == "vocab_logits"
        counts = _row_counts({} if logits else cohort_views, group, m // groups, op_peers)
        total_tok, pad_tok = sum(counts), max(counts, default=0)
        if total_tok <= 0 and not logits:
            rewritten.append(_empty_passthrough(op, factor))
            if op.op_id in paired_blocks:
                matched = paired_blocks[op.op_id]
                for extra_prod in matched.producers[1:]:
                    rewritten.append(_empty_passthrough(extra_prod, factor))
                rewritten.append(_empty_passthrough(matched.down_op, factor))
            continue
        if op.op_id in paired_blocks:
            matched = paired_blocks[op.op_id]
            down_role = (ROLE_DENSE_MLP_DOWN if role == ROLE_DENSE_MLP_UP
                         else ROLE_SHARED_EXPERT_DOWN)
            rewritten.extend(_rewrite_paired_ffn(
                matched, role=role, down_role=down_role,
                factor=factor, stride=stride, group=group,
                total_tok=total_tok, pad_tok=pad_tok, quant=quant,
                op_scope=op_scope, column_pre=column_quantizers.get(op.op_id),
            ))
            continue
        rewritten.extend(_rewrite_single_projection(
            op, role=role, partition=partition, factor=factor, stride=stride,
            group=group, total_tok=total_tok, pad_tok=pad_tok, quant=quant,
            op_scope=op_scope, by_id=by_id, users=users,
            model=model, shared_gathers=shared_gathers, column_pre=column_quantizers.get(op.op_id),
        ))
    return tuple(rewritten)


def _synth_idle_block(
    tmpl: OpSpec, paired: _PairedFfn | None,
    dep_ids: tuple[str, ...],
) -> list[OpSpec]:
    """Build zero-row template ops for an idle peer, keeping paired FFN structure intact."""
    if paired is None:
        z_local = (0, int(tmpl.local_shape[1]), int(tmpl.local_shape[2]))
        z_pad = (0, int(tmpl.padded_shape[1]), int(tmpl.padded_shape[2]))
        z_launch = (0, int(tmpl.launch_shape[1]), int(tmpl.launch_shape[2]))
        work = tmpl.execution.token_work
        if _role(tmpl) in {ROLE_LOGITS, ROLE_DRAFT_LOGITS}:
            work = replace(work, selected_token_rows=Slot.of(0.0))
        return [replace(tmpl, requests=(), deps=dep_ids, local_shape=z_local, padded_shape=z_pad,
                        launch_shape=z_launch, flops=0.0, matrix_flops_typed=(), vector_ops=0.0,
                        hbm_bytes=0.0, mte2_bytes=0.0, mte3_bytes=0.0,
                        execution=replace(tmpl.execution, token_work=work))]
    chain: list[OpSpec] = []
    act_dep_ids: list[str] = []
    for prod, bcast in zip(paired.producers, paired.branch_casts, strict=True):
        z_local = (0, int(prod.local_shape[1]), int(prod.local_shape[2]))
        z_pad = (0, int(prod.padded_shape[1]), int(prod.padded_shape[2]))
        z_launch = (0, int(prod.launch_shape[1]), int(prod.launch_shape[2]))
        z_prod = replace(prod, requests=(), deps=dep_ids, local_shape=z_local, padded_shape=z_pad,
                         launch_shape=z_launch, flops=0.0, matrix_flops_typed=(), vector_ops=0.0,
                         hbm_bytes=0.0, mte2_bytes=0.0, mte3_bytes=0.0)
        chain.append(z_prod)
        if bcast is not None:
            bc_rows = max(1, int(bcast.local_shape[0]))
            bc_shape = (0, *tuple(int(d) for d in bcast.local_shape[1:]))
            z_bc = replace(bcast, requests=(), deps=(z_prod.op_id,),
                           local_shape=bc_shape, padded_shape=bc_shape,
                           launch_shape=bc_shape, semantic_shape=bc_shape,
                           sharding=replace(bcast.sharding, local_tp_template_rows=Slot.of(bc_rows)))
            chain.append(z_bc)
            act_dep_ids.append(z_bc.op_id)
        else:
            act_dep_ids.append(z_prod.op_id)
    act_tmpl, pq_tmpl, down_tmpl = paired.act_op, paired.pre_quant, paired.down_op
    act_rows = max(1, int(act_tmpl.local_shape[0]))
    act_shape = (0, *tuple(int(d) for d in act_tmpl.local_shape[1:]))
    synth_act = replace(act_tmpl, requests=(), deps=tuple(act_dep_ids),
                        local_shape=act_shape, padded_shape=act_shape,
                        launch_shape=act_shape, semantic_shape=act_shape,
                        sharding=replace(act_tmpl.sharding, local_tp_template_rows=Slot.of(act_rows)))
    chain.append(synth_act)
    down_dep = synth_act.op_id
    if pq_tmpl is not None:
        pq_rows = max(1, int(pq_tmpl.local_shape[0]))
        pq_shape = (0, *tuple(int(d) for d in pq_tmpl.local_shape[1:]))
        synth_pq = replace(pq_tmpl, requests=(), deps=(synth_act.op_id,),
                           local_shape=pq_shape, padded_shape=pq_shape,
                           launch_shape=pq_shape, semantic_shape=pq_shape,
                           sharding=replace(pq_tmpl.sharding, local_tp_template_rows=Slot.of(pq_rows)))
        chain.append(synth_pq)
        down_dep = synth_pq.op_id
    dz_local = (0, int(down_tmpl.local_shape[1]), int(down_tmpl.local_shape[2]))
    dz_pad = (0, int(down_tmpl.padded_shape[1]), int(down_tmpl.padded_shape[2]))
    dz_launch = (0, int(down_tmpl.launch_shape[1]), int(down_tmpl.launch_shape[2]))
    synth_down = replace(down_tmpl, requests=(), deps=(down_dep,),
                         local_shape=dz_local, padded_shape=dz_pad, launch_shape=dz_launch,
                         flops=0.0, matrix_flops_typed=(), vector_ops=0.0,
                         hbm_bytes=0.0, mte2_bytes=0.0, mte3_bytes=0.0)
    chain.append(synth_down)
    return chain


def _resize_tensor_ports(
    ports: tuple[TensorGeometry, ...], shape: tuple[int, int],
) -> tuple[TensorGeometry, ...]:
    if not ports:
        return ()
    first = ports[0]
    layout = first.layout
    if layout.present:
        lay = layout.value
        layout = Slot.of(replace(
            lay,
            shape=Slot.of(shape),
            strides=(shape[1], 1),
            storage_shape=Slot.of(shape) if lay.storage_shape.present else EMPTY_SLOT,
            storage_elements=Slot.of(shape[0] * shape[1]) if lay.storage_elements.present else EMPTY_SLOT,
        ))
    return (replace(first, shape=Slot.of(shape), layout=layout), *ports[1:])


def _resize_vocab_collective(
    op: OpSpec, input_shape: tuple[int, int], output_shape: tuple[int, int], link_bytes: float,
) -> OpSpec:
    return replace(
        op, local_shape=output_shape, semantic_shape=output_shape, padded_shape=output_shape,
        launch_shape=output_shape, link_bytes=link_bytes,
        ports=replace(
            op.ports,
            input_shape=Slot.of(input_shape),
            output_shape=Slot.of(output_shape),
            tensor_inputs=_resize_tensor_ports(op.ports.tensor_inputs, input_shape),
            tensor_outputs=_resize_tensor_ports(op.ports.tensor_outputs, output_shape),
        ),
    )


def _align_scoped_vocab_heads(
    graphs: Mapping[int, Sequence[OpSpec]], runtime: Software, model: ModelSpec,
) -> dict[int, tuple[OpSpec, ...]]:
    """Use one wire row count per scoped LM-head call across its DP group."""
    width = vocab_tp_width(runtime)
    if width <= 1 or len(graphs) <= 1:
        return {replica: tuple(ops) for replica, ops in graphs.items()}
    head_rows: dict[tuple[int, int, str], int] = {}
    for replica, ops in graphs.items():
        for op in ops:
            if op.family == "alltoall" and op.op_id.endswith("logits_vocab_gather") and op.ports.component_exit.value_or(False):
                key = (replica // width, op.stage, op.op_id)
                rows = op.local_shape[0]
                head_rows[key] = max(head_rows.setdefault(key, rows), rows)
    result: dict[int, tuple[OpSpec, ...]] = {}
    for replica, ops in graphs.items():
        by_id = {op.op_id: op for op in ops}
        changes: dict[str, tuple[OpSpec, ...]] = {}
        for restored in ops:
            padded = head_rows.get((replica // width, restored.stage, restored.op_id))
            if padded is None or padded == restored.local_shape[0]:
                continue
            head = by_id[restored.deps[0]]
            gather = by_id[head.deps[0]]
            pad_id = f"{head.op_id}_hidden_pad"
            prior_pad = by_id.get(pad_id)
            gathered_rows, cols, hidden = head.local_shape
            rows = int(restored.execution.token_work.selected_token_rows.value)
            pad = vocab_pad_rows(
                op_id=pad_id, deps=prior_pad.deps if prior_pad is not None else gather.deps,
                stage=head.stage, requests=head.requests, phase=head.phase,
                dtype=gather.dtype, rows=rows, padded_rows=padded, width=hidden,
            )
            pad = replace(pad, capture=gather.capture, stream=gather.stream)
            updated_gather = _resize_vocab_collective(
                gather, (padded, hidden), (padded * width, hidden),
                _local_tp_reshard_bytes("allgather", local_rows=padded, cols=hidden, width=width, dtype=gather.dtype),
            )
            if prior_pad is None:
                changes[gather.op_id] = (pad, replace(updated_gather, deps=(pad_id,)))
            else:
                changes[pad_id] = (pad,)
                changes[gather.op_id] = (updated_gather,)
            changes[head.op_id] = (_rewrite_matrix(
                head, gemm_id=head.op_id, rows=padded * width, cols=cols, reduced=hidden,
                partition=ROLE_COLUMN, width=width, dep_ids=head.deps, weight_ratio=1.0,
                quant=None if gathered_rows else _quant_for_op(model, head),
            ),)
            storage_vocab = restored.local_shape[-1]
            exchange = _resize_vocab_collective(
                restored, (padded * width, cols), (padded, storage_vocab),
                _local_tp_reshard_bytes("alltoall", local_rows=padded, cols=cols, width=width, dtype=restored.dtype),
            )
            changes[restored.op_id] = (publish_logits(
                exchange, rows=rows, vocab=restored.execution.token_work.vocab_size.value,
                storage_rows=padded, storage_vocab=storage_vocab,
            ),)
        aligned: list[OpSpec] = []
        for op in ops:
            if replacement := changes.get(op.op_id):
                aligned.extend(replacement)
            else:
                aligned.append(op)
        result[replica] = tuple(aligned)
    return result


def lower_local_projection_tp_cohort(
    graphs: Mapping[int, Sequence[OpSpec]],
    *,
    model: ModelSpec,
    runtime: Software,
    machine: Hardware,
    policy: PerLinearShardingPolicy | None = None,
) -> dict[int, tuple[OpSpec, ...]]:
    """Cohort-level local-TP rewrite using actual per-rank operator rows and idle synthesis."""
    graphs = _align_scoped_vocab_heads(graphs, runtime, model)
    if not graphs or (policy is None and not runtime.parallel.linear_sharding.placements):
        return {int(r): tuple(ops) for r, ops in graphs.items()}
    from mindie_agent.sim.prediction.topology import Topology

    _validate_local_projection_placement(machine, runtime.parallel)
    topo = Topology(machine, runtime.parallel)
    identifiers = [tuple(op.op_id for op in ops) for ops in graphs.values()]
    homogeneous = all(ids == identifiers[0] for ids in identifiers)
    ordered_occ: list[tuple[int, str]] = []
    template_by_occ: dict[tuple[int, str], tuple[OpSpec, frozenset[str], int, int, _PairedFfn | None]] = {}
    paired_down_keys: set[tuple[int, str]] = set()
    peer_rows: dict[tuple[int, str], dict[int, int]] = {}
    op_maps = {int(r): {op.op_id: op for op in ops} for r, ops in graphs.items()}
    for r, ops in sorted(graphs.items()):
        seq = tuple(ops)
        r_by_id = op_maps[int(r)]
        r_users: dict[str, list[str]] = {}
        for consumer in seq:
            for dep in consumer.deps:
                r_users.setdefault(dep, []).append(consumer.op_id)
        for idx, op in enumerate(seq):
            role = _role(op)
            if not role or op.sharding.local_tp_applied.value_or(False):
                continue
            factor, stride = _effective_factor(op, role, runtime, model, policy)
            if factor <= 1:
                continue
            key = (int(op.stage), op.op_id)
            if key not in template_by_occ:
                paired = _match_paired_ffn(op, role, r_by_id, r_users)
                if paired is not None:
                    for extra_prod in paired.producers[1:]:
                        paired_down_keys.add((int(op.stage), extra_prod.op_id))
                    for bcast in paired.branch_casts:
                        if bcast is not None:
                            paired_down_keys.add((int(op.stage), bcast.op_id))
                    paired_down_keys.add((int(op.stage), paired.down_op.op_id))
                ordered_occ.append(key)
                template_by_occ[key] = (
                    op, frozenset() if homogeneous else
                    frozenset(x.op_id for x in seq[idx + 1:]),
                    factor, stride, paired)
            grp_div = max(1, op.execution.lowering.matrix_groups.value_or(1)) if _partition_kind(role, op) == ROLE_GROUP_A else 1
            tok_m = int(op.local_shape[0]) // grp_div
            for rk in topo.ranks(int(r), int(op.stage)):
                peer_rows.setdefault(key, {})[int(rk)] = tok_m
    ext_roots = tuple({
        d: None for r0, ops in sorted(graphs.items()) for item in ops
        for d in item.deps if d not in op_maps[int(r0)]
    })
    augmented: dict[int, list[OpSpec]] = {int(r): list(ops) for r, ops in graphs.items()}
    prev_synth: dict[tuple[int, int], str] = {}
    for stage, op_id in ordered_occ:
        if (stage, op_id) in paired_down_keys:
            continue
        tmpl, after_ids, factor, stride, paired = template_by_occ[(stage, op_id)]
        for r in sorted(augmented):
            if op_id in op_maps[r]:
                prev_synth[(r, stage)] = paired.down_op.op_id if paired is not None else op_id
                continue
            group = _groups_for(machine, runtime, r, stage, factor, stride=stride)
            for rk in topo.ranks(r, stage):
                peer_rows.setdefault((stage, op_id), {}).setdefault(int(rk), 0)
                if paired is not None:
                    for extra_prod in paired.producers[1:]:
                        peer_rows.setdefault((stage, extra_prod.op_id), {}).setdefault(int(rk), 0)
                    peer_rows.setdefault((stage, paired.down_op.op_id), {}).setdefault(int(rk), 0)
            if sum(peer_rows[(stage, op_id)].get(int(rk), 0) for rk in group) <= 0:
                continue
            existing_ids = {item.op_id for item in augmented[r]}
            dep_ids = tuple(d for d in tmpl.deps if d in existing_ids) or (
                (prev_synth[(r, stage)],) if (r, stage) in prev_synth
                else ("iteration_input",) if "iteration_input" in existing_ids else ext_roots[:1])
            chain = _synth_idle_block(tmpl, paired, dep_ids)
            min_idx = max((i + 1 for i, x in enumerate(augmented[r]) if x.op_id in dep_ids), default=0)
            insert_at = next((i for i in range(min_idx, len(augmented[r]))
                              if augmented[r][i].op_id in after_ids), len(augmented[r]))
            for offset, synth in enumerate(chain):
                augmented[r].insert(insert_at + offset, synth)
                op_maps[r][synth.op_id] = synth
            prev_synth[(r, stage)] = chain[-1].op_id
    return {r: lower_local_projection_tp(ops, model=model, runtime=runtime, machine=machine,
                                         replica=r, cohort_views={}, scope="target", peer_rows=peer_rows,
                                         policy=policy)
            for r, ops in augmented.items()}


_AGMM_CONSUMER_FAMILIES = frozenset({
    "gemm", "qkv_projection", "gate_up_projection", "projection",
})
_MMRS_PRODUCER_FAMILIES = frozenset({
    "gemm", "output_projection", "o_projection", "down_projection", "projection",
})
_FLOAT_DTYPES = frozenset({"bf16", "fp16"})
_FLOAT_DTYPE_ALIASES = MappingProxyType({"bfloat16": "bf16", "float16": "fp16"})
_MC2_OVERLAP_GROUP_AXES = frozenset({"tp", "local_tp"})
_GEMM_SHAPE_RANK = 3
_SINGLE_CHUNK = 1
_MIN_TP_WORLD = 2
_NO_PORTS: Mapping[str, str | int | Mapping[str | int, str | int]] = MappingProxyType({})


def _canonical_mc2_dtype(raw: str | None) -> str:
    norm = str(raw or "").strip().lower()
    return _FLOAT_DTYPE_ALIASES.get(norm, norm)


def _native_float_gemm_dtypes(
    gemm: OpSpec, *, comm_dtype: str | None = None,
) -> tuple[str, str] | None:
    """Return ``(compute_dtype, output_dtype)`` iff all GEMM operands are matching FP16/BF16."""
    if gemm.execution.lowering.matrix_groups.value_or(1) != 1:
        return None
    pabi = gemm.precision_abi.value if gemm.precision_abi.present else None
    comp_dt = _canonical_mc2_dtype(
        gemm.quant.compute_format.text_or("")
        or (pabi.compute_dtype if pabi is not None else None)
        or gemm.dtype
    )
    out_dt = _canonical_mc2_dtype(
        gemm.quant.output_format.text_or("")
        or (pabi.output_dtype if pabi is not None else None)
        or comp_dt
    )
    act_dt = _canonical_mc2_dtype(
        _activation_format(gemm, "")
        or (pabi.input_dtype if pabi is not None else None)
        or comp_dt
    )
    weight_dt = _canonical_mc2_dtype(
        gemm.quant.weight_format.text_or("")
        or (pabi.weight_dtype if pabi is not None else None)
        or comp_dt
    )
    if (
        comp_dt not in _FLOAT_DTYPES
        or out_dt != comp_dt
        or act_dt != comp_dt
        or weight_dt != comp_dt
    ):
        return None
    matrix_flops = tuple((term.dtype.value, term.flops) for term in gemm.matrix_flops_typed) or gemm.matrix_flops
    if any(amount and _canonical_mc2_dtype(dtype) != comp_dt for dtype, amount in matrix_flops):
        return None
    if comm_dtype and _canonical_mc2_dtype(comm_dtype) != comp_dt:
        return None
    return comp_dt, out_dt


def _tp_world_size(comm: OpSpec, m_dim: int) -> int:
    sharding = comm.sharding
    steps = sharding.steps.value_or(0)
    if steps > 0 and m_dim % (steps + 1) == 0:
        return steps + 1
    width = sharding.local_tp_width.value_or(sharding.comm_group_size.value_or(len(sharding.group_ranks)))
    return width if width >= _MIN_TP_WORLD and m_dim % width == 0 else 0


def _gemm_dims(op: OpSpec) -> tuple[int, int, int] | None:
    shape = tuple(op.local_shape or op.semantic_shape or ())
    if len(shape) != _GEMM_SHAPE_RANK:
        return None
    m_dim, n_dim, k_dim = int(shape[0]), int(shape[1]), int(shape[2])
    if m_dim <= 0 or n_dim <= 0 or k_dim <= 0:
        return None
    return m_dim, n_dim, k_dim


def _build_mc2_fused_op(
    *,
    comm: OpSpec,
    gemm: OpSpec,
    abi: str,
    recipe_id: str,
    deps: tuple[str, ...],
    members: tuple[OpSpec, OpSpec],
) -> OpSpec | None:
    from mindie_agent.sim.prediction.fusion_regions import fold_fusion_execution

    dims = _gemm_dims(gemm)
    if dims is None:
        return None
    m_dim, n_dim, k_dim = dims
    world = _tp_world_size(comm, m_dim)
    if world < _MIN_TP_WORLD or m_dim % world != 0:
        return None
    dtypes = _native_float_gemm_dtypes(gemm, comm_dtype=comm.dtype)
    if dtypes is None:
        return None
    comp_dt, out_dt = dtypes
    execution = fold_fusion_execution(gemm, members, implementation=recipe_id)
    transport = replace(
        execution.transport.value_or(TransportExecutionDeclaration()),
        mc2_contract=Slot.of(Mc2MatrixDeclaration(
            tokens_local=Slot.of(m_dim // world), internal_chunks=Slot.of(_SINGLE_CHUNK),
            independent_buffers=Slot.of(True),
        )),
    )
    return replace(
        gemm, family=abi, recipe=recipe_id, deps=deps, link_bytes=comm.link_bytes,
        ports=replace(
            gemm.ports,
            input_shape=Slot.of((m_dim, k_dim if abi == "all_gather_matmul" else n_dim)),
            output_shape=Slot.of((m_dim, n_dim) if abi == "all_gather_matmul" else (m_dim // world, n_dim)),
        ),
        quant=replace(gemm.quant, compute_format=Slot.of(op_enums.parse_numeric_format(comp_dt)), output_format=Slot.of(op_enums.parse_numeric_format(out_dt))),
        sharding=replace(
            gemm.sharding, group_axis=comm.sharding.group_axis, comm_group_size=Slot.of(world),
            group_ranks=comm.sharding.group_ranks,
        ),
        execution=replace(execution, transport=Slot.of(transport)),
    )


def tp_mc2_overlap_fusion(ops: Sequence[OpSpec], source_dtype: str) -> list[OpSpec]:
    """Fuse TP or Local-TP ``allgather -> gemm`` and ``gemm -> reduce_scatter`` into MC2 ops."""
    from mindie_agent.sim.prediction.rewrite_mhc_rules import users_map
    from mindie_agent.sim.prediction.values.rewrite import rewire_replacements

    del source_dtype
    by_id = {op.op_id: op for op in ops}
    users = users_map(ops)
    replacements, removed, aliases = {}, set(), {}

    for ag in ops:
        if ag.plan_required or ag.family != "allgather" or ag.op_id in removed:
            continue
        axis = ag.sharding.group_axis
        if (axis.value.value if axis.present else "") not in _MC2_OVERLAP_GROUP_AXES:
            continue
        ag_users = users.get(ag.op_id, [])
        if len(ag_users) != 1:
            continue
        gemm = by_id.get(ag_users[0])
        if (gemm is None or gemm.plan_required or gemm.op_id in replacements
                or gemm.family not in _AGMM_CONSUMER_FAMILIES
                or gemm.stage != ag.stage or (gemm.stream or "") != (ag.stream or "")):
            continue
        new_deps = tuple({
            dep: None for d in gemm.deps for dep in (ag.deps if d == ag.op_id else (d,))
        })
        fused = _build_mc2_fused_op(
            comm=ag, gemm=gemm,
            abi="all_gather_matmul", recipe_id="mc2_all_gather_matmul",
            deps=new_deps, members=(ag, gemm),
        )
        if fused is not None:
            replacements[gemm.op_id] = fused
            removed.add(ag.op_id)
            aliases[ag.op_id] = gemm.op_id

    for rs in ops:
        if rs.plan_required or rs.family != "reduce_scatter" or rs.op_id in removed:
            continue
        axis = rs.sharding.group_axis
        if (axis.value.value if axis.present else "") not in _MC2_OVERLAP_GROUP_AXES or len(rs.deps) != 1:
            continue
        gemm = by_id.get(rs.deps[0])
        if (gemm is None or gemm.plan_required or gemm.op_id in replacements
                or gemm.op_id in removed or gemm.family not in _MMRS_PRODUCER_FAMILIES
                or gemm.stage != rs.stage or (gemm.stream or "") != (rs.stream or "")
                or users.get(gemm.op_id) != [rs.op_id]):
            continue
        fused = _build_mc2_fused_op(
            comm=rs, gemm=gemm,
            abi="matmul_reduce_scatter", recipe_id="mc2_matmul_reduce_scatter",
            deps=gemm.deps, members=(gemm, rs),
        )
        if fused is not None:
            replacements[gemm.op_id] = fused
            removed.add(rs.op_id)
            aliases[rs.op_id] = gemm.op_id

    if not replacements:
        return list(ops)
    return rewire_replacements(
        ops, replacements=replacements,
        aliases={**{old: old for old in replacements}, **aliases},
        removed=removed, ports=_NO_PORTS,
    )
