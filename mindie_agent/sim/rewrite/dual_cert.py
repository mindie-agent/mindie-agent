# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Replica-preserving primal-dual lower bounds and optimality certificate checking.

[Role] Assemble replica-scoped physical demands, solve exact rational Farkas
  dual programs and checked critical paths, and verify optimality certificates
  with zero dependency on ``mindie_sim.optimization``.
[Invariants] All atomic ops, semantic aliases, and event DAG nodes/edges are
  keyed strictly by ``(replica, op_id)`` so parallel replicas never splice
  phantom cross-replica chains (``L* <= T_feasible`` always). Boundary copy
  obligations track read (``mte2 > 0``) and terminal store (``mte3 > 0``)
  independently; ``sort_topk`` only emits admitted schedulers with positive rate.
[Timeouts & Locks] Finite Bland pivots and linear DAG traversal; no locks or I/O.
[Side-Effect Policy] Pure read-only certificate and demand analysis.
"""
from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import partial
from itertools import product
from math import floor, gcd, lcm, prod
from operator import mul
from time import perf_counter
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Literal,
    Protocol,
    SupportsFloat,
    SupportsIndex,
    SupportsInt,
    TypeAlias,
    TypedDict,
    TypeGuard,
    TypeVar,
    runtime_checkable,
)

from mindie_agent.sim.backends.matrix_precision import (
    PACKED_FP4_FORMATS,
    resolve_matrix_precision,
)
from mindie_agent.sim.catalog.hardware_family import BYTES_PER_GB, resolve_sku_host_dma_rates
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import (
    CanonicalValueEncoder,
    DTypeCode,
    canonical_sha256,
    domain_id_text,
    parse_dtype_code,
)
from mindie_agent.sim.ir.ceiling_ir import (
    DagEdge,
    DualBoundCertificate,
    EventDagSpec,
    FarkasCertificate,
)
from mindie_agent.sim.ir.linear_sharding import QuantFormatSpec
from mindie_agent.sim.ir.op_contracts import PackedProjectionSlice
from mindie_agent.sim.ir.op_domain_contracts import StructureMembership
from mindie_agent.sim.ir.op_extended_contracts import (
    CollectiveExecutionDeclaration,
    MatrixBackingDeclaration,
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
    RegionAddressRun,
    RegionTensorObligation,
    RewriteExecutionDeclaration,
    TransportExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import (
    LinearSemantics,
    NormPointwiseSemantics,
    RecurrentSemantics,
    SaturationMode,
    VectorSemantics,
)
from mindie_agent.sim.ir.subgraph_conservation import MatrixEngine, SemanticWorkItem
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, Slot
from mindie_agent.sim.prediction.runtime.leaf_lowering import resolve_leaf_service_modes
from mindie_agent.sim.prediction.runtime.memory_physics import AddressRun
from mindie_agent.sim.prediction.runtime.periodic_runs import _partition_runs
from mindie_agent.sim.primitives.loader import validate_table_sku_compatibility
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.common import ModelingError, _elem_bits_for_dtype, dtype_bytes
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec, datapath_for_die
from mindie_agent.sim.schema.device_input import TransferChannels
from mindie_agent.sim.schema.hardware import Device, Hardware, PhysicalRankMap
from mindie_agent.sim.schema.hardware_links import Link
from mindie_agent.sim.schema.json_wire import plain_json_value
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import LayerPlan
from mindie_agent.sim.schema.operators import (
    OpSpec,
    control_dependency_names,
    input_port_entries,
)
from mindie_agent.sim.schema.parallel import ParallelSpec, ReshardAction
from mindie_agent.sim.schema.scenario import BOUND_SCOPES as BOUND_SCOPES
from mindie_agent.sim.schema.scenario import BoundScope
from mindie_agent.sim.schema.stack import RuntimeQuantPlan
from mindie_agent.sim.schema.step import (
    BINARY64_ULP_SHIFT,
    C11_ULP_GUARD_FACTOR,
    ENDPOINT_ROUND_GUARD_NS,
    MS_PER_SECOND,
    NS_PER_SECOND,
    OpOccurrence,
    RankOps,
    ReplayMemoryContract,
    inward_floor_ns,
)
from mindie_agent.sim.schema.step import NS_PER_MS as NS_PER_MS
from mindie_agent.sim.schema.subgraphs import SemanticRegion
from mindie_agent.sim.templates.contracts import (
    BilinearContractionSpec,
    FusedRegionSummary,
    TensorRangeObligation,
    _external_reads,
    _obligation_runs,
    _record_produced,
    _union_obligations,
)

from .reload_bounds import (
    SECTOR_BYTES,
    CompulsoryHbmCut,
    EpochAccount,
    _compute_compulsory_hbm_cut_and_reads,
    _DirectionalRecord,
    _SectorSet,
    build_surplus_coupling_sites,
    direct_mac_pebble_reload_bound,
    extract_directional_access_records,
    verify_epoch_trace,
)
from .schema import FuseRegion, PortRef

build_band_collective_plan_from_reshard = CanonicalOriginSpine.build_band_collective_plan_from_reshard
publish_evaluated_transport_receipt = CanonicalOriginSpine.publish_evaluated_transport_receipt
VALID_HOST_DIRECTIONS = CanonicalOriginSpine.VALID_HOST_DIRECTIONS
RootComplexKey = CanonicalOriginSpine.RootComplexKey
host_transfer_demand = CanonicalOriginSpine.host_transfer_demand
Topology = CanonicalOriginSpine.Topology
bind_contraction_operands = CanonicalOriginSpine.bind_contraction_operands
project_directed_transport_obligations = CanonicalOriginSpine.project_directed_transport_obligations
project_rank_reshard_actions = CanonicalOriginSpine.project_rank_reshard_actions
_representation = CanonicalOriginSpine.projection_representation


if TYPE_CHECKING:
    from mindie_agent.sim.ir.bindings import ResolvedHardwareEnv
    from mindie_agent.sim.prediction.runtime.l2_residency import AdmissionMemoryView
    from mindie_agent.sim.schema.case import Case
    from mindie_agent.sim.schema.physical_mechanisms import StreamPlan

    from .apply import AppliedPlan, ResolvedScenario, TemplateBinding


_T = TypeVar("_T")
_ReceiptRowValue = TypeVar("_ReceiptRowValue", covariant=True)
_Scope: TypeAlias = tuple[int, int, int]
@dataclass(frozen=True, slots=True)
class _OpEvidence:
    """Typed runtime declarations shared by the certificate passes."""
    source_rank: int | None
    matrix: MatrixExecutionDeclaration
    backing: MatrixBackingDeclaration
    operands: OperandExecutionDeclaration
    rewrite: RewriteExecutionDeclaration
    transport: TransportExecutionDeclaration


_DeclaredOp: TypeAlias = tuple[OpSpec, _OpEvidence]
_RankOp: TypeAlias = tuple[int, OpSpec, _OpEvidence]
_RankEntry: TypeAlias = "OpSpec | _RankOperators"
_RankEntries: TypeAlias = "Iterable[_RankEntry] | Mapping[int | str, _RankEntry]"
_OpContractKey: TypeAlias = tuple[str, int, int, tuple[str, ...], tuple[int, ...], str, str, str, str]
_OpSite: TypeAlias = tuple[int, str]
_Aliases: TypeAlias = Mapping[_OpSite, _OpSite] | Mapping[_OpSite | str, _OpSite]
_Resource: TypeAlias = tuple[int, int, int, str]
_DemandRow: TypeAlias = dict[_Resource, Fraction]
_IntModes: TypeAlias = tuple[tuple[int, ...], ...]
_ReceiptKey: TypeAlias = str | int | tuple[int | str, ...]
_ReceiptValue: TypeAlias = (
    "str | bytes | int | float | JsonNull | None | Sequence[_ReceiptValue] | "
    "Collection[_ReceiptValue] | Mapping[_ReceiptKey, _ReceiptValue]"
)


class _OperandBinding(TypedDict):
    allocation_id: str
    byte_intervals: tuple[tuple[int, int], ...]
    broadcast: bool
    dtype: str
    elem_bits: int
    shape: tuple[int, int]
    layout_kind: str
    k_injective_map: bool
    strides: tuple[int, ...]


_OperandPair: TypeAlias = tuple[_OperandBinding, _OperandBinding]
_MatrixOpBase: TypeAlias = tuple[int, int, int, OpSpec, _OpEvidence]
_MatrixOp: TypeAlias = "tuple[int, int, int, OpSpec, _OpEvidence, _OperandPair | None]"
_SummaryResolver: TypeAlias = "Callable[[ResolvedScenario, RankOps, OpSpec, TemplateBinding | None, AppliedPlan, StreamPlan | None], FusedRegionSummary | None]"
_SummaryFactory: TypeAlias = Callable[[], _SummaryResolver]
_IntervalBound: TypeAlias = Callable[[int, int, int, frozenset[_OpSite], bool], int]


def _slot_entry(slot: Slot[_T]) -> _T | None:
    return slot.value if slot.present else None


@runtime_checkable
class _RankOperators(Protocol):
    @property
    def ops(self) -> tuple[OpSpec, ...]: ...


@runtime_checkable
class _Replica(Protocol):
    @property
    def replica(self) -> int: ...


@runtime_checkable
class _OpIdentifier(Protocol):
    @property
    def op_id(self) -> str: ...


@runtime_checkable
class _GraphOpSpecs(Protocol):
    @property
    def op_specs(self) -> _RankEntries: ...


@runtime_checkable
class _ScenarioAtomicOps(Protocol):
    @property
    def atomic_ops(self) -> _RankEntries | None: ...


@runtime_checkable
class _ScenarioAtomicGraph(Protocol):
    @property
    def atomic_graph(self) -> _GraphOpSpecs | _RankOperators | _RankEntries: ...


@runtime_checkable
class _ScenarioCase(Protocol):
    @property
    def case(self) -> Case | None: ...


@runtime_checkable
class _ScenarioAtomicStep(Protocol):
    @property
    def atomic_step(self) -> _ScenarioCase | None: ...


@runtime_checkable
class _ScenarioMachine(Protocol):
    @property
    def machine(self) -> Hardware | None: ...


@runtime_checkable
class _ScenarioRegions(Protocol):
    @property
    def semantic_regions(self) -> tuple[SemanticRegion, ...]: ...


@runtime_checkable
class _ScenarioSummaries(Protocol):
    @property
    def region_summaries(self) -> tuple[FusedRegionSummary, ...]: ...


@runtime_checkable
class _ScenarioPlacements(Protocol):
    @property
    def die_placements(self) -> tuple[tuple[int, tuple[int, int]], ...]: ...


@runtime_checkable
class _ScenarioQuant(Protocol):
    @property
    def runtime_quant_plan(self) -> RuntimeQuantPlan | None: ...


@runtime_checkable
class _ScenarioContractions(Protocol):
    @property
    def bilinear_contractions(self) -> tuple[BilinearContractionSpec, ...]: ...


@runtime_checkable
class _ScenarioSectors(Protocol):
    @property
    def sector_bytes(self) -> int: ...


@runtime_checkable
class _ScenarioDirectionalAccesses(Protocol):
    @property
    def directional_hbm_accesses(self) -> Iterable[_DirectionalRecord]: ...


@runtime_checkable
class _ScenarioMemoryView(Protocol):
    @property
    def admission_memory_view(self) -> AdmissionMemoryView: ...


@runtime_checkable
class _TopologyGeometry(Protocol):
    @property
    def ranks_per_node(self) -> int: ...

    @property
    def dies_per_package(self) -> int: ...


@runtime_checkable
class _TopologyChannels(Protocol):
    @property
    def transfer_channels(self) -> TransferChannels: ...


@runtime_checkable
class _TopologyPlacement(Protocol):
    def validate_placement(self, parallel: ParallelSpec) -> PhysicalRankMap: ...


def _entry_ops(entry: _RankEntry) -> tuple[OpSpec, ...]:
    return entry.ops if isinstance(entry, _RankOperators) else (entry,)


def _rank_entry_values(entries: _RankEntries | None) -> Iterable[_RankEntry]:
    return entries.values() if isinstance(entries, Mapping) else (entries or ())


def _scenario_entries(scenario: _ScenarioAtomicOps | ResolvedScenario) -> _RankEntries | None:
    return scenario.atomic_ops if isinstance(scenario, _ScenarioAtomicOps) else None


@runtime_checkable
class _ScenarioReplicaOps(Protocol):
    @property
    def atomic_ops(self) -> Iterable[_Replica]: ...


@runtime_checkable
class _HoistedSites(Protocol):
    @property
    def hoisted_load_time_sites(self) -> tuple[tuple[int, str], ...]: ...


@runtime_checkable
class _LinkScope(Protocol):
    @property
    def link_scope(self) -> str: ...


def _hoist_replicas(scenario: _T) -> set[int]:
    entries = scenario.atomic_ops if isinstance(scenario, _ScenarioReplicaOps) else ()
    return {entry.replica for entry in entries}


def _declared_hoisted_sites(applied: _T) -> tuple[tuple[int, str], ...]:
    return applied.hoisted_load_time_sites if isinstance(applied, _HoistedSites) else ()


def _entry_replica(entry: _T, default: int) -> int:
    return entry.replica if isinstance(entry, _Replica) else default


def _declared_link_scope(op: _T) -> str:
    return op.link_scope if isinstance(op, _LinkScope) else ""


def _scenario_regions(scenario: _ScenarioRegions | ResolvedScenario) -> tuple[SemanticRegion, ...]:
    return scenario.semantic_regions if isinstance(scenario, _ScenarioRegions) else ()


def _scenario_placements(scenario: _ScenarioPlacements | ResolvedScenario) -> tuple[tuple[int, tuple[int, int]], ...]:
    return scenario.die_placements if isinstance(scenario, _ScenarioPlacements) else ()


def _scenario_quant(scenario: _ScenarioQuant | ResolvedScenario | None) -> RuntimeQuantPlan | None:
    return scenario.runtime_quant_plan if isinstance(scenario, _ScenarioQuant) else None


def _scenario_contractions(scenario: _ScenarioContractions) -> tuple[BilinearContractionSpec, ...]:
    return scenario.bilinear_contractions if isinstance(scenario, _ScenarioContractions) else ()



class _KdaParts(TypedDict, total=False):
    composed: tuple[OpSpec, _OpEvidence, PackedProjectionSlice | None]
    f_a: tuple[OpSpec, _OpEvidence, PackedProjectionSlice | None]
    f_b: tuple[OpSpec, _OpEvidence]


_EMPTY_MATRIX = MatrixExecutionDeclaration()
_EMPTY_BACKING = MatrixBackingDeclaration()
_EMPTY_OPERANDS = OperandExecutionDeclaration()
_EMPTY_REWRITE = RewriteExecutionDeclaration()
_EMPTY_TRANSPORT = TransportExecutionDeclaration()
_EMPTY_COLLECTIVE = CollectiveExecutionDeclaration()


def _op_evidence(op: OpSpec) -> _OpEvidence:
    execution = op.execution
    occurrence = _slot_entry(execution.lowering.occurrence) or _slot_entry(execution.lowering.op_occ)
    call = _slot_entry(execution.memory.memfabric_call)
    rank = _slot_entry(occurrence.rank) if occurrence is not None else None
    if rank is None and call is not None:
        rank = _slot_entry(call.source_rank) if call.source_rank.present else _slot_entry(call.rank)
    matrix = execution.matrix.value_or(_EMPTY_MATRIX)
    return _OpEvidence(
        rank, matrix, matrix.backing.value_or(_EMPTY_BACKING), execution.operands.value_or(_EMPTY_OPERANDS),
        execution.rewrite.value_or(_EMPTY_REWRITE), execution.transport.value_or(_EMPTY_TRANSPORT),
    )


def _transport_mapping(value: _T) -> TypeGuard[Mapping[str, _ReceiptValue]]:
    # Receipt publishers supply string-keyed resource rows.
    return isinstance(value, Mapping)


def _transport_items(value: _T) -> Iterable[_ReceiptValue]:
    if _transport_iterable(value):
        return value
    raise TypeError(f"'{type(value).__name__}' object is not iterable")


def _transport_iterable(value: _T) -> TypeGuard[Iterable[_ReceiptValue]]:
    return isinstance(value, Iterable)


def _trimmed_label(value: _T) -> str:
    return str(value or "").strip()


def _is_list_or_tuple(value: _T) -> bool:
    return isinstance(value, (tuple, list))


def _exact_int(value: _T) -> bool:
    return type(value) is int


def _declared_machine(source: _T) -> Hardware | None:
    return source.machine if isinstance(source, _ScenarioMachine) else None


def _declares_transfer_channels(machine: Hardware) -> bool:
    return isinstance(machine, _TopologyChannels)


def _positive_int(value: int | None) -> TypeGuard[int]:
    return type(value) is int and value > 0


def _float_value(value: _T) -> float:
    if isinstance(value, (str, bytes, bytearray, SupportsFloat, SupportsIndex)):
        return float(value)
    raise TypeError(f"float() argument must be a string or a real number, not '{type(value).__name__}'")


def _int_value(value: _T) -> int:
    if isinstance(value, (str, bytes, bytearray, SupportsInt, SupportsIndex)):
        return int(value)
    raise TypeError(f"int() argument must be a string, a bytes-like object or a real number, not '{type(value).__name__}'")


def _numeric_amount(value: float) -> bool:
    return isinstance(value, (int, float))


def _has_op_spec(value: OpSpec) -> bool:
    return isinstance(value, OpSpec)


_HARDWARE_RATE_METRICS: Mapping[str, tuple[tuple[str, str, Literal["aic_count", "aiv_count"] | None], ...]] = MappingProxyType({
    "hbm_bus_r": (("P01_datacopy", "hbm_read_bytes_per_s", None),),
    "hbm_bus_w": (("P01_datacopy", "hbm_write_bytes_per_s", None),),
    "mte2_total": (
        ("P01_datacopy", "mte2_aic_hit_bytes_per_s_per_core", "aic_count"),
        ("P01_datacopy", "mte2_aiv_hit_bytes_per_s_per_core", "aiv_count"),
    ),
    "write_total": (
        ("P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic", "aic_count"),
        ("P04_mte3_store", "mte3_store_bytes_per_s_per_aiv", "aiv_count"),
    ),
    "l2_bw": (("P05_l2_residency_reuse", "l2_die_bytes_per_s", None),),
    "cube": (("P06_mmad", "cube_only_rate", "aic_count"),),
    "vector": (("P07_vec_alu", "vec_alu_ops_per_s_per_aiv", "aiv_count"),),
    "simt": (("P11_simt", "simt_ops_per_s_per_aiv", "aiv_count"),),
})
_LINK_RATE_METRICS = (
    ("P18_hccl_collective_band", "link_bytes_per_s"),
    ("P19_direct_peer_window", "peer_bytes_per_s"),
)
_HOST_SOLO_H2D_PIPE = "host_solo:h2d"
_HOST_SOLO_D2H_PIPE = "host_solo:d2h"
_HOST_RC_PIPE_PREFIX = "host_rc:"
_HOST_DMA_RATE_METRICS: Mapping[str, tuple[str, str]] = MappingProxyType({
    _HOST_SOLO_H2D_PIPE: ("P20_host_dma_sync", "host_h2d_bytes_per_s"),
    _HOST_SOLO_D2H_PIPE: ("P20_host_dma_sync", "host_d2h_bytes_per_s"),
    "h2d": ("P20_host_dma_sync", "host_h2d_bytes_per_s"),
    "d2h": ("P20_host_dma_sync", "host_d2h_bytes_per_s"),
})
_HOST_RC_RATE_METRICS: Mapping[str, tuple[str, str]] = MappingProxyType({
    "h2d": ("P20_host_dma_sync", "host_rc_h2d_bytes_per_s"),
    "d2h": ("P20_host_dma_sync", "host_rc_d2h_bytes_per_s"),
})
_DIRECTED_TRANSPORT_PIPE_PREFIX = "transport_res:"
_LINK_PIPE_PREFIXES = (
    "link:", "link_rx:", "link_switch:", "link_switch_id:", _DIRECTED_TRANSPORT_PIPE_PREFIX,
)
_MMAD_MODES = MappingProxyType({
    "bfloat16": "bf16", "float16": "fp16", "float32": "fp32",
    "w4a8": "int8", "a8w4_mx": "mxfp8", "fp8": "fp8_e4m3",
})
_FLOPS_PER_TFLOP = 10**12
_COLD_WEIGHT_FAMILIES = frozenset({
    "gemm", "linear", "qkv_projection", "output_projection", "gate_up_projection",
    "down_projection", "projection", "lm_head", "logits",
    "grouped_gemm", "grouped_matmul", "grouped_moe",
    "allgather_matmul", "all_gather_matmul", "matmul_reduce_scatter",
})
_CAST_LOWERING_FAMILIES = frozenset({"cast", "format_cast", "dtype_cast"})
_PRE_LOWERING_NON_COMPUTE_FAMILIES = frozenset({
    "copy", "tensor_copy", "view", "reshape", "transpose", "permute",
    "barrier", "eager_split_barrier", "d2h_sync", "host_d2h_sync",
    "pad", "unpad", "slice", "split", "concat", "prefetch", "release",
    "event", "sync", "control",
}) | _CAST_LOWERING_FAMILIES
_PERSISTENT_WRITE_FAMILIES = frozenset({"cache_store", "kv_cache_write"})
_PERSISTENT_STATE_FAMILIES = frozenset({
    "cache_store", "cache_load", "cache_transfer", "kv_cache_write",
    "recover_ssm", "state_gather", "state_scatter", "state_transfer",
    "conv_state_copy", "engram_gather", "engram_rh2d",
})
_GROUPED_MAPPING_DOMAINS = frozenset({
    "aggregate_experts", "equal_expert_groups", "integer_expert_groups",
})
_COLLECTIVE_FAMILIES = frozenset({
    "allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv",
    "pp_p2p", "tp_allreduce", "matmul_reduce_scatter", "allgather_matmul", "all_gather_matmul",
    "mc2_protocol", "mc2_transport",
    "engram_ids", "engram_broadcast", "kv_offload_exchange",
})
_POINT_TO_POINT_COLLECTIVES = frozenset({
    "alltoall", "alltoallv", "pp_p2p", "p2p", "mc2_protocol", "mc2_transport",
})
_LAYOUT_GATHER_FAMILIES = frozenset({"allgather", "all_gather"})
_LAYOUT_GATHER_COMPUTE_FAMILIES = frozenset({"allgather_matmul", "all_gather_matmul"})
_MC2_DEDUP_FAMILIES = frozenset({"mc2_protocol", "mc2_transport"})
_ENGINE_PIPE_MAP = MappingProxyType({"cube": "cube", "aiv_simd": "vector", "aiv_simt": "simt"})
_PAIR_LEN = 2
_MATRIX_2D_RANK = 2
_MATRIX_SHAPE_RANK = 3
_BITS_PER_BYTE = 8
_AIC_SRAM_POOLS = ("l1", "l0a", "l0b", "l0c")
_PORT_LINK_SEMANTICS = frozenset({"per_port", "fully_connected", "mesh"})
_VISIBILITY_RANK: Mapping[str, int] = MappingProxyType({"owner": 0, "die": 1, "device": 2, "host": 3})
_PURE_VIEW_FAMILIES = frozenset({"view", "reshape"})
_DTYPE_ALIASES: Mapping[str, str] = MappingProxyType({
    "bfloat16": "bf16",
    "float16": "fp16",
    "float32": "fp32",
    "float64": "fp64",
    "fp8_e4m3fn": "fp8_e4m3",
    "fp4_e2m1": "fp4",
})
_LOSSLESS_WIDEN_TARGETS: Mapping[str, frozenset[str]] = MappingProxyType({
    "bf16": frozenset({"bf16", "fp32", "fp64"}),
    "fp16": frozenset({"fp16", "fp32", "fp64"}),
    "fp32": frozenset({"fp32", "fp64"}),
    "fp64": frozenset({"fp64"}),
    "fp8_e5m2": frozenset({"fp8_e5m2", "fp16", "fp32", "fp64"}),
    "fp8_e4m3": frozenset({"fp8_e4m3", "fp16", "fp32", "fp64"}),
    "fp4": frozenset({"fp4", "fp8_e4m3", "fp8_e5m2", "fp16", "bf16", "fp32", "fp64"}),
    "int8": frozenset({"int8", "int16", "int32", "int64", "fp16", "fp32", "fp64"}),
    "uint8": frozenset({"uint8", "int16", "int32", "int64", "fp16", "fp32", "fp64"}),
    "int16": frozenset({"int16", "int32", "int64", "fp32", "fp64"}),
    "int32": frozenset({"int32", "int64", "fp64"}),
    "int64": frozenset({"int64"}),
})
_ATTNRES_BYPASS_OPS_PER_ELEM = 2
_ATTNRES_NORM_OPS_PER_ELEM = 5
_ATTNRES_MIX_OPS_PER_ELEM = 2
_ATTNRES_SCORE_WEIGHT_BYTES_PER_ELEM = 4
_CONTROL_DEP_FAMILIES = frozenset({"barrier", "eager_split_barrier", "event", "sync", "control"})


def _link_switch_pipe(link_spec: Link) -> str | None:
    if not link_spec.switch_capacity_bytes_per_ms.present:
        return None
    sw_id = _trimmed_label(link_spec.switch_id)
    return f"link_switch_id:{sw_id}" if sw_id else f"link_switch:{link_spec.name}"


def _eligible_links_for_op(demands: _Demands, die: int, op: OpSpec | None) -> tuple[Link, ...]:
    eligible = [lnk for lnk in demands.links.values() if not lnk.members or die in lnk.members]
    scope = _trimmed_label(_declared_link_scope(op)).lower()
    if scope and scope not in {"any", "undeclared"}:
        scoped = [lnk for lnk in eligible if str(lnk.scope.value_or("") or "").strip().lower() == scope]
        if scoped:
            eligible = scoped
    return tuple(eligible)

__all__ = (
    "BoundScope", "BOUND_SCOPES",
    "ResourceChoiceProgram", "FarkasCertificate", "EpochAccount", "DagEdge",
    "EventDagSpec", "DualBoundCertificate", "DualSubgradientReport",
    "FixedPlanLowerBound", "GlobalSpaceLowerBound", "ResourceOrCriticalPathWitness",
    "FeasibleSpaceCoverageWitness", "MandatoryDataflowChainWitness", "ScopedDualBoundCertificate",
    "BINARY64_ULP_SHIFT", "C11_ULP_GUARD_FACTOR", "ENDPOINT_ROUND_GUARD_NS",
    "check_farkas_dual", "eval_checked_path", "check_optimality_certificate",
    "verify_epoch_trace", "inward_floor_ns", "solve_farkas_dual",
    "solve_checked_critical_path", "solve_dual_lower_bound",
    "build_dual_inputs_from_scenario", "build_global_pre_lowering_inputs",
    "solve_global_pre_lowering_bound", "compute_global_compulsory_lower_bound_ns",
    "canonical_region_summaries", "summary_matches_canonical",
    "_check_region_summary_bindings",
    "_pure_copy_boundary", "_weight_allocation_id", "_cold_weight_read",
    "derive_default_obligations", "_atomic_ops", "_semantic_ops", "_unique_ops",
    "_engine_modes", "_scenario_rank_ops", "_machine", "certified_capacity_per_second",
)


def certified_capacity_per_second(
    table: PrimitiveTable, pipe: str, dtype: str, path: DatapathCapabilitySpec | None,
) -> Fraction | None:
    if not isinstance(table, PrimitiveTable):
        raise ModelingError(f"primitive_table_type_invalid:{type(table).__name__}")
    if pipe == "link_egress" or pipe.startswith(_LINK_PIPE_PREFIXES):
        if path is not None and table.arch_preset != path.arch_id:
            return None
        caps = [
            val
            for primitive, metric in _LINK_RATE_METRICS
            if (cell := table.cell(primitive)).supported and metric in cell.metrics
            and (val := Fraction(str(table.certified_upper_capacity(primitive, metric)))) > 0
        ]
        return max(caps) if caps else None
    if pipe in _HOST_DMA_RATE_METRICS or pipe.startswith(_HOST_RC_PIPE_PREFIX):
        if path is not None and table.arch_preset != path.arch_id:
            return None
        pair = (
            _HOST_DMA_RATE_METRICS[pipe]
            if pipe in _HOST_DMA_RATE_METRICS
            else _HOST_RC_RATE_METRICS.get(pipe.rsplit(":", 1)[-1])
        )
        if pair is None:
            return None
        primitive, metric = pair
        cell = table.cell(primitive)
        if not (cell.supported and metric in cell.metrics):
            return None
        val = Fraction(str(table.certified_upper_capacity(primitive, metric)))
        return val if val > 0 else None
    if path is None or table.arch_preset != path.arch_id:
        return None
    metrics = _HARDWARE_RATE_METRICS.get(pipe)
    if metrics is None:
        return None
    total = Fraction()
    for primitive, metric, owners in metrics:
        count = 1 if owners is None else (path.aic_count if owners == "aic_count" else path.aiv_count)
        if not count:
            continue
        cell = table.cell(primitive)
        mode = (dtype if dtype in cell.modes else _MMAD_MODES.get(dtype, dtype)) if pipe == "cube" else None
        if (mode is not None and mode not in cell.modes) or cell.mode_status(Slot.of(mode) if mode is not None else EMPTY_SLOT) == "unsupported":
            return None
        total += Fraction(str(table.certified_upper_capacity(primitive, metric, mode=Slot.of(mode) if mode is not None else EMPTY_SLOT))) * count
    return total if total > 0 else None


@dataclass(frozen=True, slots=True)
class ResourceChoiceProgram:
    num_resources: int
    global_work: tuple[int, ...]
    site_modes: tuple[tuple[tuple[int, ...], ...], ...]


@dataclass(frozen=True, slots=True)
class ResourceOrCriticalPathWitness:
    resource_dual: FarkasCertificate
    path_edges: tuple[int, ...]
    sink_node_id: int
    path_ns: int

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "resource_dual": encode(self.resource_dual),
            "path_edges": encode(self.path_edges),
            "sink_node_id": encode(self.sink_node_id),
            "path_ns": encode(self.path_ns),
        }


@dataclass(frozen=True, slots=True)
class FixedPlanLowerBound:
    plan_sha256: str
    l_fixed_plan_ns: int
    bottleneck_witness: ResourceOrCriticalPathWitness

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "plan_sha256": encode(self.plan_sha256),
            "l_fixed_plan_ns": encode(self.l_fixed_plan_ns),
            "bottleneck_witness": encode(self.bottleneck_witness),
        }


@dataclass(frozen=True, slots=True)
class MandatoryDataflowChainWitness:
    """Serial obligations and their minimum elapsed time over all implementations."""

    obligation_ids: tuple[str, ...]
    minimum_chain_ns: int

    def __post_init__(self) -> None:
        if not self.obligation_ids or self.minimum_chain_ns <= 0:
            raise ModelingError("invalid_mandatory_dataflow_chain_witness")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "obligation_ids": encode(self.obligation_ids),
            "minimum_chain_ns": encode(self.minimum_chain_ns),
        }


@dataclass(frozen=True, slots=True)
class FeasibleSpaceCoverageWitness:
    obligation_ids: tuple[str, ...]
    min_bytes_or_flops_across_all_impls: int
    serial_dependency_chain_proof: Slot[MandatoryDataflowChainWitness] = EMPTY_SLOT

    def __post_init__(self) -> None:
        work = self.min_bytes_or_flops_across_all_impls
        chain = self.serial_dependency_chain_proof
        if (not self.obligation_ids or work < 0 or (work == 0 and not chain.present)
                or (chain.present and not set(chain.value.obligation_ids).issubset(self.obligation_ids))):
            raise ModelingError("invalid_feasible_space_coverage_witness")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "obligation_ids": encode(self.obligation_ids),
            "min_bytes_or_flops_across_all_impls": encode(self.min_bytes_or_flops_across_all_impls),
            "serial_dependency_chain_proof": encode(self.serial_dependency_chain_proof),
        }


@dataclass(frozen=True, slots=True)
class GlobalSpaceLowerBound:
    """INV-SOUND-GLOBAL-BOUND-AND-SURFACE applies to each published term."""

    verified_logical_sha256: str
    l_star_lean_ns: int
    l_global_ns: int
    term_witnesses: tuple[FeasibleSpaceCoverageWitness, ...]

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "verified_logical_sha256": encode(self.verified_logical_sha256),
            "l_star_lean_ns": encode(self.l_star_lean_ns),
            "l_global_ns": encode(self.l_global_ns),
            "term_witnesses": encode(self.term_witnesses),
        }

    def __post_init__(self) -> None:
        if (not self.verified_logical_sha256 or self.l_global_ns != self.l_star_lean_ns
                or self.l_global_ns < 0 or (self.l_global_ns > 0 and not self.term_witnesses)):
            raise ModelingError("invalid_global_space_lower_bound")


@dataclass(frozen=True, slots=True)
class _FeasibleSpaceProgram(ResourceChoiceProgram):
    """Resource relaxation emitted by the semantic obligation assembler."""

    verified_logical_sha256: str
    resource_obligation_ids: tuple[str, ...]
    min_bytes_or_flops_across_all_impls: int
    resource_relaxation_sha256: str


@dataclass(frozen=True, slots=True)
class ScopedDualBoundCertificate(DualBoundCertificate):
    """Preserve the legacy certificate API while binding publication to its scope."""

    fixed_plan_bound: Slot[FixedPlanLowerBound] = EMPTY_SLOT
    global_bound: Slot[GlobalSpaceLowerBound] = EMPTY_SLOT
    scope_sha256: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            **DualBoundCertificate.canonical_fields(self, encode),
            "fixed_plan_bound": encode(self.fixed_plan_bound),
            "global_bound": encode(self.global_bound),
            "scope_sha256": encode(self.scope_sha256),
        }


@dataclass(frozen=True, slots=True)
class DualSubgradientReport:
    resource_names: tuple[str, ...]
    weights: tuple[Fraction, ...]
    tight_resources: tuple[str, ...]
    lp_optimum_ns: Fraction
    solve_ms: float

    def wire_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "resource_names": encode(self.resource_names),
            "weights": encode(self.weights),
            "tight_resources": encode(self.tight_resources),
            "lp_optimum_ns": encode(self.lp_optimum_ns),
            "solve_ms": encode(self.solve_ms),
        }


def _dot(left: Iterable[int], right: Iterable[int]) -> int:
    multiply: Callable[[int, int], int] = mul
    return sum(map(multiply, left, right))


def _sparse_dot(terms: Iterable[tuple[int, int]], vector: Sequence[int]) -> int:
    return sum(value * vector[i] for i, value in terms)


def check_farkas_dual(prog: ResourceChoiceProgram, cert: FarkasCertificate) -> bool:
    lam = cert.lambda_num
    terms = tuple((i, value) for i, value in enumerate(lam) if value)
    return (
        cert.scale_d > 0
        and len(prog.global_work) == len(lam) == prog.num_resources
        and all(value >= 0 for value in lam)
        and sum(lam) <= cert.scale_d
        and len(cert.mu_num) == len(prog.site_modes)
        and all(
            modes and all(len(mode) == prog.num_resources and mu <= _sparse_dot(terms, mode) for mode in modes)
            for mu, modes in zip(cert.mu_num, prog.site_modes, strict=True)
        )
        and cert.lower_bound_ns * cert.scale_d <= _sparse_dot(terms, prog.global_work) + sum(cert.mu_num)
    )


def _is_valid_acyclic_dag(dag: EventDagSpec) -> bool:
    quanta, size = dag.node_quantum_ns, len(dag.node_quantum_ns)
    if not size or any(q < 0 for q in quanta):
        return False
    outgoing: list[list[int]] = [[] for _ in quanta]
    indegree = [0] * size
    for e in dag.edges:
        if not (0 <= e.src < size and 0 <= e.dst < size and e.src != e.dst and e.wire_ns >= 0):
            return False
        outgoing[e.src].append(e.dst)
        indegree[e.dst] += 1
    ready, visited = deque(i for i, deg in enumerate(indegree) if not deg), 0
    while ready:
        visited += 1
        for nxt in outgoing[ready.popleft()]:
            indegree[nxt] -= 1
            if not indegree[nxt]:
                ready.append(nxt)
    return visited == size


def eval_checked_path(dag: EventDagSpec, edge_indices: tuple[int, ...], sink_id: int) -> int | None:
    quanta = dag.node_quantum_ns
    if not 0 <= sink_id < len(quanta) or quanta[sink_id] < 0:
        return None
    total, head, seen = quanta[sink_id], sink_id, {sink_id}
    for index in reversed(edge_indices):
        if not 0 <= index < len(dag.edges):
            return None
        edge = dag.edges[index]
        if edge.dst != head or not 0 <= edge.src < len(quanta) or edge.src in seen:
            return None
        if quanta[edge.src] < 0 or edge.wire_ns < 0:
            return None
        total += quanta[edge.src] + edge.wire_ns
        head = edge.src
        seen.add(head)
    return total


def _resource_relaxation_digest(prog: ResourceChoiceProgram) -> str:
    return canonical_sha256((prog.num_resources, prog.global_work, prog.site_modes))


def _global_space_bound(prog: ResourceChoiceProgram, farkas: FarkasCertificate) -> Slot[GlobalSpaceLowerBound]:
    if not isinstance(prog, _FeasibleSpaceProgram):
        return EMPTY_SLOT
    obligations, work = prog.resource_obligation_ids, prog.min_bytes_or_flops_across_all_impls
    if not obligations or work <= 0 or prog.resource_relaxation_sha256 != canonical_sha256((
        prog.verified_logical_sha256, obligations, work, _resource_relaxation_digest(prog),
    )):
        return EMPTY_SLOT
    lower = max(0, farkas.lower_bound_ns)
    witness = FeasibleSpaceCoverageWitness(obligations, work)
    return Slot.of(GlobalSpaceLowerBound(prog.verified_logical_sha256, lower, lower, (witness,)))


def _fixed_problem_digest(prog: ResourceChoiceProgram, dag: EventDagSpec) -> str:
    return canonical_sha256((_resource_relaxation_digest(prog), dag.node_quantum_ns,
                             tuple((edge.src, edge.dst, edge.wire_ns) for edge in dag.edges)))


def check_optimality_certificate(
    prog: ResourceChoiceProgram, dag: EventDagSpec, cert: DualBoundCertificate,
) -> bool:
    """Verify the scoped proof and published numbers.

    INV-CERT-PUBLISHED-FIELD and INV-SOUND-GLOBAL-BOUND-AND-SURFACE.
    """
    if not _is_valid_acyclic_dag(dag):
        return False
    path = eval_checked_path(dag, cert.path_edges, cert.sink_node_id)
    if path is None or not check_farkas_dual(prog, cert.farkas):
        return False
    fixed = max(0, cert.farkas.lower_bound_ns, path)
    if not isinstance(cert, ScopedDualBoundCertificate):
        return cert.bound_scope == "current_op" and cert.l_global_ns == 0 and cert.l_star_lean_ns == fixed
    if not cert.fixed_plan_bound.present:
        return False
    plan_sha = cert.fixed_plan_bound.value.plan_sha256
    if cert.scope_sha256 != canonical_sha256((cert.bound_scope, plan_sha, _fixed_problem_digest(prog, dag))):
        return False
    expected = FixedPlanLowerBound(
        plan_sha, fixed, ResourceOrCriticalPathWitness(cert.farkas, cert.path_edges, cert.sink_node_id, path),
    )
    if cert.fixed_plan_bound != Slot.of(expected):
        return False
    if cert.bound_scope == "current_op":
        return not cert.global_bound.present and cert.l_global_ns == 0 and cert.l_star_lean_ns == fixed
    if not 0 <= cert.l_global_ns <= max(0, cert.farkas.lower_bound_ns):
        return False
    global_bound = _global_space_bound(prog, cert.farkas)
    lower = global_bound.value.l_global_ns if global_bound.present else 0
    return cert.global_bound == global_bound and cert.l_global_ns == cert.l_star_lean_ns == lower


def _price(weights: Sequence[int], base: Sequence[int], sites: Sequence[_IntModes]) -> tuple[int, ...]:
    def price_mode(mode: tuple[int, ...]) -> int:
        return _dot(weights, mode)

    selected = [min(modes, key=price_mode) for modes in sites]
    columns: zip[tuple[int, ...]] = zip(base, *selected, strict=True)
    return tuple(sum(values) for values in columns)


def _solve_master(base: Sequence[int], sites: Sequence[_IntModes]) -> tuple[tuple[Fraction, ...], set[int], Fraction]:
    size = len(base)
    columns: list[tuple[int, ...] | None] = [None] * size + [_price((0,) * size, base, sites)]

    def priced_column(index: int) -> tuple[int, ...]:
        column = columns[index]
        assert column is not None
        return column
    basis = list(range(size))
    inverse = [[int(i == j) for j in range(size)] for i in range(size)]
    rhs = [1] * size
    denom = 1
    warm_bases: set[tuple[int, ...]] = set()
    bland = False
    while True:
        x = [0] * size
        for variable, row in zip(basis, inverse, strict=True):
            if variable >= size:
                x = [a + b for a, b in zip(x, row, strict=True)]
        key = tuple(sorted(basis))
        if key in warm_bases:
            bland = True
            warm_bases.clear()
        if not bland:
            warm_bases.add(key)

        column = _price(x, base, sites)
        reduced = _dot(x, column) - denom
        slack_index = min(range(size), key=x.__getitem__)
        if reduced >= 0 and x[slack_index] >= 0:
            slack = {var for var, value in zip(basis, rhs, strict=True) if var < size and value > 0}
            normalization = sum(x)
            return tuple(Fraction(value, normalization) for value in x), slack, Fraction(denom, normalization)

        if bland:
            entering = next((j for j, value in enumerate(x) if value < 0), None)
            if entering is None:
                entering = next((j for j in range(size, len(columns)) if _dot(x, priced_column(j)) < denom), None)
        else:
            entering = slack_index if x[slack_index] < min(0, reduced) else None
        if entering is None:
            if column not in columns:
                columns.append(column)
            entering = columns.index(column)

        if entering < size:
            direction = [row[entering] for row in inverse]
        else:
            direction = [_dot(row, priced_column(entering)) for row in inverse]
        leaving = None
        for i, value in enumerate(direction):
            if value <= 0:
                continue
            if leaving is None:
                leaving = i
                continue
            left, right = rhs[i] * direction[leaving], rhs[leaving] * value
            if left < right or (left == right and basis[i] < basis[leaving]):
                leaving = i
        if leaving is None:
            raise ModelingError("dual_bound_simplex_unbounded")
        pivot = direction[leaving]
        pivot_row = inverse[leaving]
        pivot_rhs = rhs[leaving]
        for i, factor in enumerate(direction):
            if i != leaving:
                inverse[i] = [(a * pivot - b * factor) // denom for a, b in zip(inverse[i], pivot_row, strict=True)]
                rhs[i] = (rhs[i] * pivot - pivot_rhs * factor) // denom
        basis[leaving] = entering
        denom = pivot


def _independent_masters(base: Sequence[int], sites: Sequence[_IntModes]) -> tuple[tuple[Fraction, ...], set[int]]:
    members = [{i for mode in modes for i, work in enumerate(mode) if work} for modes in sites]
    connected: defaultdict[int, list[int]] = defaultdict(list)
    for site, rows in enumerate(members):
        for row in rows:
            connected[row].append(site)
    unseen = set(connected)
    weights = [Fraction(0)] * len(base)
    optimum: int | Fraction = max((base[i] for i in range(len(base)) if i not in unseen), default=0)
    tight = {i for i, value in enumerate(base) if i not in unseen and value == optimum}
    for i in tight:
        weights[i] = Fraction(1, len(tight)) if optimum else Fraction(0)
    while unseen:
        pending = [min(unseen)]
        rows, group = set(), set()
        while pending:
            row = pending.pop()
            if row in rows:
                continue
            rows.add(row)
            for site in connected[row]:
                if site not in group:
                    group.add(site)
                    pending.extend(members[site])
        unseen.difference_update(rows)
        indices = sorted(rows)
        fixed = tuple(base[i] for i in indices)
        modes = [tuple(tuple(mode[i] for i in indices) for mode in sites[j]) for j in sorted(group)]
        shift = max(1, 1 - min(fixed))
        shifted = tuple(value + shift for value in fixed)
        if min(fixed) < 0:
            shifted += (shift,)
            modes = [tuple(mode + (0,) for mode in site) for site in modes]
        solution, slack, objective = _solve_master(shifted, modes)
        value = objective - shift
        if value > optimum:
            weights = [Fraction(0)] * len(base)
            for i, weight in zip(indices, solution, strict=True):
                weights[i] = weight
            optimum, tight = value, set()
        if value == optimum:
            tight.update(row for i, row in enumerate(indices) if i not in slack)
    return tuple(weights), tight


def solve_farkas_dual(prog: ResourceChoiceProgram) -> tuple[FarkasCertificate, DualSubgradientReport]:
    start = perf_counter()
    size = prog.num_resources
    if len(prog.global_work) != size or any(
        not modes or any(len(mode) != size for mode in modes) for modes in prog.site_modes
    ):
        raise ValueError("inconsistent resource-choice dimensions")
    names = tuple(f"r{i}" for i in range(size))
    zero_modes: list[tuple[int, ...]] = []
    if all(w <= 0 for w in prog.global_work):
        for modes in prog.site_modes:
            mode = next((candidate for candidate in modes if max(candidate, default=0) <= 0), None)
            if mode is None:
                break
            zero_modes.append(mode)
    if len(zero_modes) == len(prog.site_modes) and all(w <= 0 for w in prog.global_work):
        weights = (Fraction(0),) * size
        zero_work: zip[tuple[int, ...]] = zip(prog.global_work, *zero_modes, strict=True)
        tight = tuple(name for name, values in zip(names, zero_work, strict=True) if sum(values) == 0)
    else:
        base = list(prog.global_work)
        sites = []
        for modes in prog.site_modes:
            work_by_resource: zip[tuple[int, ...]] = zip(*modes, strict=True)
            minimum = tuple(min(values) for values in work_by_resource)
            base = [a + b for a, b in zip(base, minimum, strict=True)]
            residuals = tuple({
                tuple(a - b for a, b in zip(mode, minimum, strict=True)): None
                for mode in modes
            })
            if all(any(mode) for mode in residuals):
                sites.append(residuals)
        if not sites:
            optimum = max(0, *base)
            tied = [i for i, value in enumerate(base) if value == optimum]
            weights = tuple(
                Fraction(1, len(tied)) if i in tied and optimum else Fraction(0) for i in range(size)
            )
            tight = tuple(names[i] for i in tied)
        else:
            weights, active = _independent_masters(base, sites)
            tight = tuple(name for i, name in enumerate(names) if i in active)

    scale = lcm(*(value.denominator for value in weights))
    lam = tuple(int(value * scale) for value in weights)
    terms = tuple((i, value) for i, value in enumerate(lam) if value)
    mu = tuple(min(_sparse_dot(terms, mode) for mode in modes) for modes in prog.site_modes)
    objective = Fraction(_sparse_dot(terms, prog.global_work) + sum(mu), scale)
    cert = FarkasCertificate(scale, lam, mu, max(0, objective.numerator // objective.denominator))
    if not check_farkas_dual(prog, cert):
        raise ModelingError("dual_bound_farkas_certificate_invalid")
    return cert, DualSubgradientReport(names, weights, tight, objective, (perf_counter() - start) * MS_PER_SECOND)


def solve_checked_critical_path(dag: EventDagSpec) -> tuple[tuple[int, ...], int, int]:
    quanta = dag.node_quantum_ns
    size = len(quanta)
    if not size or any(q < 0 for q in quanta):
        raise ValueError("event DAG requires nonnegative node quanta")
    outgoing: list[list[tuple[int, DagEdge]]] = [[] for _ in quanta]
    indegree = [0] * size
    for index, edge in enumerate(dag.edges):
        if not (0 <= edge.src < size and 0 <= edge.dst < size and edge.wire_ns >= 0):
            raise ValueError("invalid event DAG edge")
        outgoing[edge.src].append((index, edge))
        indegree[edge.dst] += 1
    ready = deque(i for i, degree in enumerate(indegree) if not degree)
    distance = list(quanta)
    parent: list[int | None] = [None] * size
    visited = 0
    while ready:
        src = ready.popleft()
        visited += 1
        for index, edge in outgoing[src]:
            dst = edge.dst
            candidate = distance[src] + edge.wire_ns + quanta[dst]
            if candidate > distance[dst]:
                distance[dst], parent[dst] = candidate, index
            indegree[dst] -= 1
            if not indegree[dst]:
                ready.append(dst)
    if visited != size:
        raise ValueError("cyclic event DAG")
    sink = node = max(range(size), key=distance.__getitem__)
    reverse_path = []
    while (parent_index := parent[node]) is not None:
        reverse_path.append(parent_index)
        node = dag.edges[parent_index].src
    path = tuple(reversed(reverse_path))
    if eval_checked_path(dag, path, sink) != distance[sink]:
        raise ModelingError("dual_bound_critical_path_mismatch")
    return path, sink, distance[sink]


def solve_dual_lower_bound(
    prog: ResourceChoiceProgram,
    dag: EventDagSpec,
    *,
    cert_cls: type[DualBoundCertificate] = DualBoundCertificate,
    bound_scope: BoundScope = "current_op",
    plan_sha256: str = "",
) -> tuple[ScopedDualBoundCertificate, DualSubgradientReport]:
    """INV-SOUND-GLOBAL-BOUND-AND-SURFACE: publish only universally covered terms."""
    if cert_cls is not DualBoundCertificate and cert_cls is not ScopedDualBoundCertificate:
        raise ModelingError("dual_bound_certificate_class_unsupported")
    farkas, report = solve_farkas_dual(prog)
    path, sink, path_ns = solve_checked_critical_path(dag)
    problem_digest = _fixed_problem_digest(prog, dag)
    plan_sha = plan_sha256 or problem_digest
    digest = canonical_sha256((bound_scope, plan_sha, problem_digest))
    global_bound = _global_space_bound(prog, farkas) if bound_scope == "global_pre_lowering" else EMPTY_SLOT
    global_ns = global_bound.value.l_global_ns if global_bound.present else 0
    fixed = max(0, farkas.lower_bound_ns, path_ns)
    fixed_bound = Slot.of(FixedPlanLowerBound(
        plan_sha, fixed, ResourceOrCriticalPathWitness(farkas, path, sink, path_ns),
    ))
    cert = ScopedDualBoundCertificate(
        farkas, path, sink, fixed if bound_scope == "current_op" else global_ns,
        bound_scope=bound_scope, l_global_ns=global_ns,
        fixed_plan_bound=fixed_bound, global_bound=global_bound, scope_sha256=digest,
    )
    if not check_optimality_certificate(prog, dag, cert):
        raise ModelingError("dual_bound_optimality_certificate_invalid")
    return cert, report


def _unique_ops(entries: _RankEntries | None) -> tuple[OpSpec, ...]:
    by_id: dict[str, OpSpec] = {}
    for entry in _rank_entry_values(entries):
        for op in _entry_ops(entry):
            if isinstance(op, _OpIdentifier):
                by_id.setdefault(op.op_id, op)
    return tuple(by_id.values())


def _scenario_rank_ops(scenario: ResolvedScenario) -> Iterator[tuple[int, OpSpec]]:
    entries = _scenario_entries(scenario)
    if entries is None:
        graph = scenario.atomic_graph if isinstance(scenario, _ScenarioAtomicGraph) else ()
        if isinstance(graph, _GraphOpSpecs):
            entries = graph.op_specs
        elif isinstance(graph, _RankOperators):
            entries = graph.ops
        else:
            entries = graph
    if isinstance(entries, Mapping):
        for rep_key, entry in entries.items():
            rep_id = int(_entry_replica(entry, rep_key if isinstance(rep_key, int) else 0))
            for op in _entry_ops(entry):
                if isinstance(op, OpSpec):
                    yield rep_id, op
        return
    for entry in entries or ():
        rep_id = int(_entry_replica(entry, 0))
        for op in _entry_ops(entry):
            if isinstance(op, OpSpec):
                yield rep_id, op


def _atomic_ops(scenario: ResolvedScenario) -> tuple[tuple[int, OpSpec], ...]:
    """Return deduplicated ``(replica, OpSpec)`` pairs preserving replica identity."""
    by_key: dict[tuple[int, str], OpSpec] = {}
    for replica, op in _scenario_rank_ops(scenario):
        by_key.setdefault((replica, op.op_id), op)
    return tuple((replica, op) for (replica, _op_id), op in by_key.items())


def _op_contract_key(op: OpSpec) -> _OpContractKey | None:
    rewrite = op.execution.rewrite.value if op.execution.rewrite.present else None
    if (
        rewrite is None
        or not rewrite.pure.value_or(False)
        or rewrite.load_time.value_or(False)
        or rewrite.state_effect.value_or(False)
        or op.execution.attention.cache_visible.value_or(False)
        or op.ports.output_port_aliases
        or (isinstance(op.execution.memory, ReplayMemoryContract) and op.execution.memory.writes)
        or op.link_bytes
    ):
        return None
    ports = op.ports.input_port_versions
    if not op.semantics.present or not ports or any(not port.data_version.present for port in ports):
        return None
    return (
        op.family, op.stage, op.layer, op.requests, op.local_shape, op.dtype, op.layout,
        canonical_sha256(ports), canonical_sha256(op.semantics.value),
    )


def _proven_hoisted_sites(scenario: ResolvedScenario, applied: AppliedPlan | None) -> frozenset[tuple[int, str]]:
    """Return proven replica-scoped ``(replica, op_id)`` sites hoisted to load time."""
    if applied is None:
        return frozenset()
    scoped = _declared_hoisted_sites(applied)
    if scoped:
        return frozenset((int(replica), str(op_id)) for replica, op_id in scoped)
    if not applied.hoisted_load_time:
        return frozenset()
    replicas = _hoist_replicas(scenario) or {0}
    return frozenset((int(replica), str(op_id)) for replica in replicas for op_id in applied.hoisted_load_time)


def _resolved_op_deps(op: OpSpec, meta: _OpEvidence, in_graph: AbstractSet[str] | None = None) -> tuple[str, ...]:
    """Collect declared data/control prerequisite op IDs strictly from ``deps``, ports, and control edges."""
    found: list[str] = []
    seen: set[str] = set()

    def _add(dep: str) -> None:
        if (isinstance(dep, str) and dep and dep != op.op_id and dep not in seen
                and (in_graph is None or dep in in_graph)):
            seen.add(dep)
            found.append(dep)

    for dep in op.deps:
        _add(dep)
    for producer, _ in input_port_entries(op):
        _add(producer)
    for edge in op.ports.control_edges.value_or(()):
        _add(edge.predecessor.value)
    for port in op.ports.tensor_inputs:
        if port.producer.present:
            _add(port.producer.value.value)
    return tuple(found)


def _hoisted_source_port(op: OpSpec, meta: _OpEvidence, src_id: str) -> tuple[str, int]:
    """Resolve the ``(port_name, version)`` consumed from a single hoisted source op."""
    for tensor in op.ports.tensor_inputs:
        if tensor.producer.present and tensor.producer.value.value == src_id:
            name = tensor.producer_port.value_or(tensor.port).value
            version = tensor.data_version.value_or(0)
            return name, version if type(version) is int and version >= 0 else 0
    for dep, port_ref in input_port_entries(op):
        if dep == src_id:
            suffix = port_ref.removeprefix(f"{src_id}:") if isinstance(port_ref, str) else "out"
            return (suffix or "out"), 0
    return "out", 0


def _semantic_ops(
    scenario: ResolvedScenario,
    *,
    hoisted_sites: frozenset[tuple[int, str]] = frozenset(),
) -> tuple[list[_RankOp], dict[tuple[int, str], tuple[int, str]]]:
    """Deduplicate pure identical-contract ops strictly within each replica."""
    raw_ops = list(_atomic_ops(scenario))
    by_replica: dict[int, list[_DeclaredOp]] = defaultdict(list)
    for replica, op in raw_ops:
        by_replica[replica].append((op, _op_evidence(op)))
    valid_hoisted: set[tuple[int, str]] = set()
    for replica, items in by_replica.items():
        in_graph = {op.op_id for op, _ in items}
        candidates = [
            (op, meta, set(_resolved_op_deps(op, meta, in_graph)))
            for op, meta in items
            if (meta.rewrite.load_time.value_or(False) or (replica, op.op_id) in hoisted_sites)
            and not op.link_bytes
            and not meta.rewrite.state_effect.value_or(False)
        ]
        ready: set[str] = set()
        progressed = True
        while progressed:
            progressed = False
            for op, _, deps in candidates:
                if op.op_id not in ready and deps <= ready:
                    ready.add(op.op_id)
                    progressed = True
        for oid in ready:
            valid_hoisted.add((replica, oid))
    seen: dict[tuple[int, _OpContractKey], _OpSite] = {}
    aliases: dict[tuple[int, str], tuple[int, str]] = {}
    operations: list[_RankOp] = []
    for replica, op in raw_ops:
        evidence = _op_evidence(op)
        if (replica, op.op_id) in valid_hoisted:
            aliases[replica, op.op_id] = (replica, op.op_id)
            continue
        key = _op_contract_key(op)
        if key is not None:
            scoped_key = (replica, key)
            if scoped_key in seen:
                aliases[replica, op.op_id] = seen[scoped_key]
                continue
            seen[scoped_key] = (replica, op.op_id)
        operations.append((replica, op, evidence))
    return operations, aliases


def _machine(scenario: _ScenarioMachine | _ScenarioAtomicStep | _ScenarioCase | None) -> Hardware | None:
    machine = _declared_machine(scenario)
    if machine is not None:
        return machine
    return _declared_machine(_scenario_case(scenario))


def _weight_allocation_id(meta: _OpEvidence) -> str | None:
    allocation = meta.backing.allocation_id
    return allocation.value.value if allocation.present else None


def _cold_weight_read(
    op: OpSpec, meta: _OpEvidence, die: int, *, require_explicit_id: bool = False,
) -> TensorRangeObligation | None:
    if op.mte2_bytes <= 0 or op.family not in _COLD_WEIGHT_FAMILIES:
        return None
    explicit_id = _weight_allocation_id(meta)
    residency = op.execution.memory.initial_residency.text_or("")
    if explicit_id is not None:
        if residency != "hbm_cold":
            return None
        identity = explicit_id
    else:
        if require_explicit_id or residency in {"l2_warm", "onchip_resident"} or op.hbm_bytes <= 0:
            return None
        identity = f"weight:{op.op_id}"
    problem = _slot_entry(meta.matrix.catlass_problem)
    base = max(0, problem.b_base_byte.value_or(0)) if problem is not None else 0
    version = max(0, meta.backing.weight_tensor_version.value_or(meta.backing.tensor_version.value_or(0)))
    if problem is not None:
        version = max(0, problem.b_version.value_or(version))
    ranges = tuple((span.start, span.stop) for span in meta.backing.weight_ranges)
    if not ranges:
        ranges = _derive_cold_weight_ranges(op, meta, op.mte2_bytes, explicit_id, base) or ()
    return TensorRangeObligation(die, identity, version, ranges, "hbm_cold", "owner") if ranges else None


def _derive_cold_weight_ranges(
    op: OpSpec, meta: _OpEvidence, mte2_bytes: float, explicit_id: str | None, decl_base: int,
) -> tuple[tuple[int, int], ...] | None:
    """Resolve cold-weight byte ranges, preserving disjoint routed + shared weights."""
    routed_raw = op.execution.moe.routed_weight_read_bytes.value_or(0.0)
    total_raw = meta.operands.weight_bytes.value_or(0.0)
    cap = min(mte2_bytes, op.hbm_bytes) if explicit_id is None else mte2_bytes
    l2_hit = max(0.0, meta.operands.admitted_l2_read_hit_bytes.value_or(0.0))
    slot_rescaled = op.sharding.ep_alltoall_weight_scale.value_or(1.0) < 1.0
    if (
        total_raw > routed_raw > 0
        and not (slot_rescaled and op.quant.packed_weight_bytes.value_or(0) == routed_raw)
    ):
        total_touched = int(min(total_raw, cap) - l2_hit)
        if total_touched < 1:
            return None
        routed_touched = min(int(routed_raw), total_touched)
        shared_touched = total_touched - routed_touched
        if routed_touched >= 1 and shared_touched >= 1:
            return (
                (decl_base, decl_base + routed_touched),
                (decl_base + routed_touched, decl_base + routed_touched + shared_touched),
            )
        return ((decl_base, decl_base + total_touched),)
    size = routed_raw or op.quant.packed_weight_bytes.value_or(0) or total_raw
    touched = min(size, cap) - l2_hit
    if not touched >= 1:
        return None
    return ((decl_base, decl_base + int(touched)),)


def _persistent_cache_write(
    op: OpSpec, meta: _OpEvidence, die: int, replica: int, stage: int,
) -> TensorRangeObligation | None:
    """Derive mandatory device-visible HBM write obligation for persistent KV cache stores."""
    state_write = op.execution.recurrent.state_write_bytes
    if not (op.execution.attention.cache_visible.value_or(False)
            or state_write.present or op.family in _PERSISTENT_WRITE_FAMILIES):
        return None
    mte3 = int(state_write.value if state_write.present else op.mte3_bytes)
    if mte3 <= 0:
        return None
    hbm = int(op.hbm_bytes or 0)
    write_sz = min(mte3, hbm) if hbm > 0 else mte3
    if write_sz <= 0:
        return None
    alloc_id = f"cache_store:r{replica}.p{stage}:{op.op_id}"
    version = max(0, meta.backing.tensor_version.value_or(0))
    return TensorRangeObligation(
        die, alloc_id, version, ((0, write_sz),), "onchip_resident", "device",
    )


def _pure_copy_boundary(
    op: OpSpec, meta: _OpEvidence, die: int, replica: int, stage: int, consumed: set[tuple[int, str]],
    aliases: _Aliases | None = None,
    *,
    include_read: bool = True,
) -> tuple[TensorRangeObligation | None, TensorRangeObligation | None, int, int]:
    """Return ``(read_hbm_ob, write_hbm_ob, mte2_copy_bytes, write_copy_bytes)`` independently."""
    hbm = int(op.hbm_bytes or 0)
    mte2 = int(op.mte2_bytes or 0)
    mte3 = int(op.mte3_bytes or 0)
    warm = op.execution.memory.initial_residency.text_or("") == "l2_warm"
    read_ob = write_ob = None
    mte2_copy = write_copy = 0
    read_claimed = 0
    alias_map = aliases or {}
    full_deps = _resolved_op_deps(op, meta)
    runtime_deps = tuple(
        dep for dep in full_deps
        if (replica, dep) not in alias_map or alias_map[replica, dep] != (replica, dep)
    )
    hoisted_deps = tuple(
        dep for dep in full_deps
        if (replica, dep) in alias_map and alias_map[replica, dep] == (replica, dep)
    )
    if include_read and not runtime_deps:
        if len(hoisted_deps) == 1:
            src_port, src_ver = _hoisted_source_port(op, meta, hoisted_deps[0])
            read_alloc_id = f"hoisted:r{replica}:{hoisted_deps[0]}:{src_port}"
            read_ver = src_ver
        else:
            read_alloc_id = f"boundary_in:r{replica}.p{stage}:{op.op_id}"
            read_ver = 0
        if mte2 > 0:
            mte2_copy = mte2
            if hbm > 0 and not warm:
                read_sz = min(mte2, hbm)
                if read_sz > 0:
                    read_claimed = read_sz
                    read_ob = TensorRangeObligation(
                        die, read_alloc_id, read_ver,
                        ((0, read_sz),), "hbm_cold", "owner",
                    )
        elif mte3 == 0 and hbm > 0 and not warm:
            read_claimed = hbm
            read_ob = TensorRangeObligation(
                die, read_alloc_id, read_ver,
                ((0, hbm),), "hbm_cold", "owner",
            )
    if (replica, op.op_id) not in consumed:
        if mte3 > 0:
            write_copy = mte3
            rem_hbm = max(0, hbm - read_claimed)
            if rem_hbm > 0 and not warm:
                write_sz = min(mte3, rem_hbm)
                if write_sz > 0:
                    write_ob = TensorRangeObligation(
                        die, f"boundary_out:r{replica}.p{stage}:{op.op_id}", 0,
                        ((0, write_sz),), "onchip_resident", "device",
                    )
        elif mte2 == 0 and hbm > 0 and not warm and read_ob is None:
            write_ob = TensorRangeObligation(
                die, f"boundary_out:r{replica}.p{stage}:{op.op_id}", 0,
                ((0, hbm),), "onchip_resident", "device",
            )
    return read_ob, write_ob, mte2_copy, write_copy


def _needs_gather_boundary_write(op: OpSpec, is_sink: bool) -> bool:
    return is_sink and op.family in _LAYOUT_GATHER_FAMILIES and op.mte3_bytes > 0


def _resolve_op_precision(op: OpSpec, stage_devices: Sequence[Device], policy: str) -> OpSpec:
    if not stage_devices or not _has_op_spec(op):
        return op
    return resolve_matrix_precision(op, devices=stage_devices, policy=policy)


def _region_address_run(run: RegionAddressRun) -> AddressRun:
    return AddressRun(base_byte=run.base_byte, rows=run.rows, row_bytes=run.row_bytes, stride_bytes=run.stride_bytes)


def _region_obligation(declaration: RegionTensorObligation) -> TensorRangeObligation:
    return TensorRangeObligation(
        die=declaration.die,
        allocation_id=declaration.allocation_id.value,
        tensor_version=declaration.tensor_version,
        ranges=tuple((span.start, span.stop) for span in declaration.ranges),
        initial_residency=declaration.initial_residency.value_or("hbm_cold"),
        required_final_visibility=declaration.required_final_visibility.value_or("device"),
        address_runs=tuple(map(_region_address_run, declaration.address_runs)),
    )


def _declared_tensor_traffic(
    op: OpSpec, meta: _OpEvidence, die: int, replica: int, stage: int,
) -> tuple[tuple[TensorRangeObligation, ...], tuple[TensorRangeObligation, ...]]:
    """Collect explicit tensor coverage and required state publication."""
    memory = op.execution.memory
    reads = tuple(map(_region_obligation, memory.reads)) if isinstance(memory, ReplayMemoryContract) else ()
    writes = tuple(map(_region_obligation, memory.writes)) if isinstance(memory, ReplayMemoryContract) else ()
    if (not writes and (publication := _persistent_cache_write(op, meta, die, replica, stage)) is not None):
        writes = (publication,)
    return reads, writes


def _check_initial_residency_consistency(obligations: Sequence[TensorRangeObligation]) -> None:
    """Reject contradictory authoritative initial residencies on overlapping byte ranges."""
    grouped: dict[tuple[int, str, int], list[TensorRangeObligation]] = defaultdict(list)
    for ob in obligations:
        grouped[ob.die, ob.allocation_id, ob.tensor_version].append(ob)
    for (die, alloc_id, ver), entries in grouped.items():
        if len({entry.initial_residency for entry in entries}) <= 1:
            continue
        tagged = [(run, entry.initial_residency) for entry in entries for run in _obligation_runs(entry)]
        for conflict, _ in _partition_runs(tagged, lambda labels: Slot.of(True) if len(labels) > 1 else EMPTY_SLOT):
            if conflict:
                raise ModelingError(f"dual_cert_contradictory_initial_residency:{die}:{alloc_id}:{ver}")


def _uncovered_obligations(
    required: Sequence[TensorRangeObligation],
    explicit: Sequence[TensorRangeObligation],
    *,
    direction: Literal["read", "write"],
) -> tuple[TensorRangeObligation, ...]:
    """Subtract qualifying explicit byte sets from required obligations before sector union."""
    if direction == "read":
        _check_initial_residency_consistency(explicit)
        if not required:
            return ()
        if not explicit:
            return tuple(required)
        covered_r: dict[tuple[int, str, int], set[AddressRun]] = {}
        _record_produced(covered_r, explicit)
        return tuple(_external_reads(required, covered_r))
    if direction == "write":
        if not required:
            return ()
        if not explicit:
            return tuple(required)
        residuals: list[TensorRangeObligation] = []
        for req in required:
            req_rank = _VISIBILITY_RANK.get(req.required_final_visibility, 0)
            qualifying = tuple(
                ob for ob in explicit
                if ob.die == req.die
                and ob.allocation_id == req.allocation_id
                and ob.tensor_version == req.tensor_version
                and _VISIBILITY_RANK.get(ob.required_final_visibility, -1) >= req_rank
            )
            if not qualifying:
                residuals.append(req)
                continue
            covered_w: dict[tuple[int, str, int], set[AddressRun]] = {}
            _record_produced(covered_w, qualifying)
            residuals.extend(_external_reads((req,), covered_w))
        return tuple(residuals)
    raise ValueError(f"unknown obligation direction {direction!r}")


def _adjusted_cold_weight_read(
    op: OpSpec,
    meta: _OpEvidence,
    die: int,
    subtract_weight_bytes: int,
    canonical_alloc_id: str | None = None,
) -> TensorRangeObligation | None:
    """Derive cold-weight obligation after stripping choice-site weight bytes."""
    cold = _cold_weight_read(op, meta, die)
    if cold is None:
        return None
    if subtract_weight_bytes <= 0 and canonical_alloc_id is None:
        return cold
    if subtract_weight_bytes > 0 and len(cold.ranges) == 1 and not cold.address_runs:
        lo, hi = cold.ranges[0]
        rem = (hi - lo) - subtract_weight_bytes
        if rem <= 0:
            return None
        return replace(
            cold,
            allocation_id=canonical_alloc_id or cold.allocation_id,
            ranges=((lo, lo + rem),),
        )
    return replace(cold, allocation_id=canonical_alloc_id or cold.allocation_id)


def _mla_prolog_memory(
    op: OpSpec, sources: Mapping[tuple[int, str], OpSpec], die: int, replica: int, stage: int,
) -> tuple[tuple[TensorRangeObligation, ...], tuple[TensorRangeObligation, ...]]:
    """Keep source operands whose compulsory bytes fit the fused phase's HBM work."""
    reads: list[TensorRangeObligation] = []
    writes: list[TensorRangeObligation] = []
    for phase in op.execution.fusion.fusion_phases:
        source = sources.get((replica, domain_id_text(phase.source_id, phase.name)))
        if source is None or phase.hbm_bytes.value_or(0.0) <= 0:
            continue
        adjusted = replace(source, hbm_bytes=min(source.hbm_bytes, phase.hbm_bytes.value))
        evidence = _op_evidence(adjusted)
        read = _cold_weight_read(adjusted, evidence, die)
        if read is not None and sum(stop - start for start, stop in read.ranges) <= adjusted.hbm_bytes:
            reads.append(read)
        if write := _persistent_cache_write(adjusted, evidence, die, replica, stage):
            writes.append(write)
    return tuple(reads), tuple(writes)


def derive_default_obligations(
    scenario: ResolvedScenario, demands: _Demands, aliases: _Aliases, covered: AbstractSet[tuple[int, int, str]], rank_ops_fn: Callable[[ResolvedScenario], Iterable[tuple[int, OpSpec]]], *,
    mem_covered: AbstractSet[tuple[int, int, str]] | None=None, summary_writes_by_site: Mapping[tuple[int, int, str], Sequence[TensorRangeObligation]] | None=None, pp_log: _PpIntervalOwnershipLog | None=None,
    suppressed_ops: set[tuple[int, str]] | frozenset[tuple[int, str]] = frozenset(),
    partial_adjustments: Mapping[tuple[int, str], tuple[int, int, str | None, tuple[int, int, int] | None]] | None = None,
) -> tuple[tuple[FusedRegionSummary, ...], dict[int, tuple[int, int]]]:
    """Derive per-(replica, stage, die, op) default obligations and die placements.

    [Cohesive-Pipeline] Single-pass current-op default compute, communication, and
    interval-subtracted read/write obligation derivation.
    """
    case = _scenario_case(scenario)
    dies = tuple(demands.devices)
    parallel = (case.runtime.parallel if case is not None else None)
    tp_width = (int(parallel.tp) * int(parallel.pcp)) if parallel is not None else 1
    pp_stages = int(parallel.pp) if parallel is not None else 1
    default_dt = str((case.model.compute_dtype if case is not None else "") or "").strip()
    matrix_policy = str((case.runtime.matrix_compute_policy if case is not None else "auto") or "auto")

    rank_ops = tuple(rank_ops_fn(scenario))
    atomic_sources = {(replica, op.op_id): op for replica, op in _atomic_ops(scenario)}
    consumed = {(replica, dep) for replica, op in rank_ops for dep in _resolved_op_deps(op, _op_evidence(op))}
    multi_rank = len(demands.devices) > 1
    mem_cov = covered if mem_covered is None else mem_covered
    summary_writes = summary_writes_by_site or {}
    adj_map = partial_adjustments or {}

    topology = _scenario_topology(scenario, demands)
    active_rank_ops: list[_RankOp] = []
    op_occurrences_by_stage_id: dict[tuple[int, str], set[OpOccurrence]] = defaultdict(set)
    all_replicas_set: set[int] = set()
    for replica, op in rank_ops:
        if (replica, op.op_id) in aliases or op.op_id in aliases or (replica, op.op_id) in suppressed_ops:
            continue
        meta = _op_evidence(op)
        stage, die = _resolve_op_die(op, meta, replica, dies, tp_width, pp_stages)
        occ = OpOccurrence(replica=replica, stage=stage, rank=EMPTY_SLOT if die is None else Slot.of(die), op_id=op.op_id)
        active_rank_ops.append((replica, op, meta))
        op_occurrences_by_stage_id[(stage, op.op_id)].add(occ)
        all_replicas_set.add(replica)
    all_replicas = tuple(sorted(all_replicas_set))
    rank_actions_by_occ = _project_reshard_actions_by_occ(
        active_rank_ops, parallel=parallel, dies=dies, tp_width=tp_width, pp_stages=pp_stages,
    )
    region_reshards_by_op: dict[str, list[ReshardAction]] = defaultdict(list)
    for reg in tuple(_scenario_regions(scenario) or ()):
        for act in reg.irreducible_reshards or ():
            act_oid = _trimmed_label(act.op_id)
            if act_oid:
                region_reshards_by_op[act_oid].append(act)

    matrix_work: dict[tuple[int, int, int, str], int] = defaultdict(int)
    vector_work: dict[tuple[int, int, int], int] = defaultdict(int)
    link_work: dict[tuple[int, int, int], int] = defaultdict(int)
    switch_work: dict[str, int] = defaultdict(int)
    shared_link_work: dict[str, int] = defaultdict(int)
    directed_work: dict[str, Fraction] = defaultdict(Fraction)
    directed_rates: dict[str, Fraction] = {}
    pair_rail_bytes: dict[tuple[str, int, str], Fraction] = defaultdict(Fraction)
    pair_rail_peers: dict[tuple[str, int, str], set[int]] = defaultdict(set)
    pair_rail_unit_bps: dict[tuple[str, int, str], Fraction] = {}
    mte2_copy_work: dict[tuple[int, int, int], int] = defaultdict(int)
    write_copy_work: dict[tuple[int, int, int], int] = defaultdict(int)
    read_obs: list[TensorRangeObligation] = []
    write_obs: list[TensorRangeObligation] = []
    placements: dict[int, tuple[int, int]] = {}
    stage_devices_cache: dict[tuple[int, int], tuple[Device, ...]] = {}
    seen: set[tuple[int, int, str]] = set()
    seen_comm: set[OpOccurrence] = set()
    seen_invocations: set[str] = set()
    charged_mc2_phases: set[tuple[int, int, str]] = set()

    for replica, op in rank_ops:
        if (replica, op.op_id) in aliases or op.op_id in aliases or (replica, op.op_id) in suppressed_ops:
            continue
        meta = _op_evidence(op)
        stage, die = _resolve_op_die(op, meta, replica, dies, tp_width, pp_stages)
        occ = OpOccurrence(replica=replica, stage=stage, rank=EMPTY_SLOT if die is None else Slot.of(die), op_id=op.op_id)
        placements.setdefault(die, (replica, stage))
        key = (replica, stage, op.op_id)
        owners = frozenset(((replica, op.op_id),)) if pp_log is not None else frozenset()
        adj = adj_map.get((replica, op.op_id))
        sub_flops = adj[0] if adj is not None else 0
        sub_wt_bytes = adj[1] if adj is not None else 0
        canon_wt_alloc = adj[2] if adj is not None else None
        has_matrix = has_vector = has_link = False
        if key not in seen and key not in covered:
            seen.add(key)
            has_matrix, has_vector = _accumulate_op_compute(
                op, meta, demands=demands, replica=replica, stage=stage, die=die,
                dies=dies, tp_width=tp_width, pp_stages=pp_stages, default_dt=default_dt,
                matrix_policy=matrix_policy, stage_devices_cache=stage_devices_cache,
                matrix_work=matrix_work, vector_work=vector_work, pp_log=pp_log,
                subtract_flops=sub_flops,
            )
        if occ not in seen_comm and key not in covered and (
            multi_rank or bool(demands.links)
        ):
            seen_comm.add(occ)
            mc2_key = _mc2_dedup_key(replica, op, meta)
            if mc2_key is None or mc2_key not in charged_mc2_phases:
                proj_act = rank_actions_by_occ.get(occ)
                reg_act = _select_region_reshard(
                    region_reshards_by_op.get(op.op_id, ()), occ, topology, all_replicas,
                )
                eff_act = _prefer_reshard_action(proj_act, reg_act)
                charged = _charge_op_directed_comm(
                    demands, topology, op, meta,
                    occ=occ, action=eff_act,
                    op_occurrences_by_stage_id=op_occurrences_by_stage_id,
                    seen_invocations=seen_invocations, is_global=False,
                    link_work=link_work, switch_work=switch_work, shared_link_work=shared_link_work,
                    directed_work=directed_work, directed_rates=directed_rates,
                    pair_rail_bytes=pair_rail_bytes, pair_rail_peers=pair_rail_peers,
                    pair_rail_unit_bps=pair_rail_unit_bps, pp_log=pp_log, owners=owners,
                )
                if charged:
                    has_link = True
                    if mc2_key is not None:
                        charged_mc2_phases.add(mc2_key)

        has_explicit_mem = False
        has_host_transfer = False
        for host_dir, host_bytes in _extract_op_host_transfers(op):
            if demands.charge_host_transfer(
                (replica, stage, die), host_dir, host_bytes, pp_log=pp_log, owners=owners,
            ):
                has_host_transfer = True
        req_pwrite = _persistent_cache_write(op, meta, die, replica, stage)
        if key not in mem_cov:
            explicit_reads: tuple[TensorRangeObligation, ...] = ()
            explicit_writes: tuple[TensorRangeObligation, ...] = ()
            memory = op.execution.memory
            if isinstance(memory, ReplayMemoryContract) and (memory.reads or memory.writes):
                explicit_reads = tuple(map(_region_obligation, memory.reads))
                explicit_writes = tuple(map(_region_obligation, memory.writes))
                for obligation in (*explicit_reads, *explicit_writes):
                    placements.setdefault(obligation.die, (replica, stage))
            elif op.family == "native_fusion" and op.execution.fusion.fusion_role.text_or() == "mla_prolog":
                explicit_reads, explicit_writes = _mla_prolog_memory(op, atomic_sources, die, replica, stage)
            has_explicit_mem = bool(explicit_reads or explicit_writes)
            read_obs.extend(explicit_reads)
            write_obs.extend(explicit_writes)
            if pp_log is not None:
                for ob in explicit_reads:
                    pp_log.read_obs.append((owners, ob))
                for ob in explicit_writes:
                    pp_log.write_obs.append((owners, ob))
            cold = _adjusted_cold_weight_read(op, meta, die, sub_wt_bytes, canon_wt_alloc)
            cold_res = _uncovered_obligations((cold,) if cold is not None else (), explicit_reads, direction="read")
            if cold_res:
                read_obs.extend(cold_res)
                has_explicit_mem = True
                if pp_log is not None and owners:
                    for ob in cold_res:
                        pp_log.read_obs.append((owners, ob))
            pwrite_res = _uncovered_obligations(
                (req_pwrite,) if req_pwrite is not None else (), explicit_writes, direction="write",
            )
            if pwrite_res:
                write_obs.extend(pwrite_res)
                has_explicit_mem = True
                if pp_log is not None and owners:
                    for ob in pwrite_res:
                        pp_log.write_obs.append((owners, ob))
        elif req_pwrite is not None:
            pwrite_res = _uncovered_obligations(
                (req_pwrite,), summary_writes.get(key, ()), direction="write",
            )
            if pwrite_res:
                write_obs.extend(pwrite_res)
                has_explicit_mem = True
                if pp_log is not None and owners:
                    for ob in pwrite_res:
                        pp_log.write_obs.append((owners, ob))

        is_pure_copy = not (
            has_explicit_mem or has_matrix or has_vector or has_link or has_host_transfer or op.vector_ops
        )
        if key not in covered and key not in mem_cov and (
            is_pure_copy or _needs_gather_boundary_write(op, (replica, op.op_id) not in consumed)
        ):
            b_read, b_write, b_mte2, b_mte3 = _pure_copy_boundary(
                op, meta, die, replica, stage, consumed, aliases, include_read=is_pure_copy,
            )
            if b_read is not None:
                read_obs.append(b_read)
                if pp_log is not None:
                    pp_log.read_obs.append((owners, b_read))
            if b_write is not None:
                write_obs.append(b_write)
                if pp_log is not None:
                    pp_log.write_obs.append((owners, b_write))
            if b_mte2 > 0:
                mte2_copy_work[replica, stage, die] += b_mte2
                if pp_log is not None:
                    pp_log.fixed_charges.append((owners, (replica, stage, die), "mte2_total", b_mte2, ""))
            if b_mte3 > 0:
                write_copy_work[replica, stage, die] += b_mte3
                if pp_log is not None:
                    pp_log.fixed_charges.append((owners, (replica, stage, die), "write_total", b_mte3, ""))

    _check_initial_residency_consistency(read_obs)
    for (replica, stage, die), byte_count in link_work.items():
        demands.charge((replica, stage, die), "link_egress", byte_count)
    for sw_pipe, byte_count in switch_work.items():
        demands.charge((0, 0, -1), sw_pipe, byte_count)
    for lnk_pipe, byte_count in shared_link_work.items():
        demands.charge((0, 0, -1), lnk_pipe, byte_count)
    _flush_directed_obligations(
        demands, directed_work, directed_rates,
        pair_rail_bytes, pair_rail_peers, pair_rail_unit_bps,
        is_global=False,
    )
    for (replica, stage, die), byte_count in mte2_copy_work.items():
        demands.charge((replica, stage, die), "mte2_total", byte_count)
    for (replica, stage, die), byte_count in write_copy_work.items():
        demands.charge((replica, stage, die), "write_total", byte_count)

    work_items: list[SemanticWorkItem] = []
    for (replica, stage, die, dt), flops in matrix_work.items():
        path = demands.paths.get(die)
        engines: tuple[MatrixEngine, ...] = ("cube", "aiv_simt") if path and path.simt_ub_carveout_bytes else ("cube",)
        work_items.append(SemanticWorkItem(
            f"mac:r{replica}.p{stage}.d{die}:{dt}", "matrix_mac", parse_dtype_code(dt), flops, engines,
            die=die, replica=replica, pp_stage=stage,
        ))
    for (replica, stage, die), ops_count in vector_work.items():
        path = demands.paths.get(die)
        engines = ("aiv_simd", "aiv_simt") if path and path.simt_ub_carveout_bytes else ("aiv_simd",)
        work_items.append(SemanticWorkItem(
            f"vec:r{replica}.p{stage}.d{die}", "vector_alu", DTypeCode.FP32, ops_count, engines,
            die=die, replica=replica, pp_stage=stage,
        ))

    if not (work_items or read_obs or write_obs):
        return (), placements
    return (FusedRegionSummary(
        tier="K1",
        region_id="scenario_compulsory_floor",
        op_ids=(),
        semantic_work=tuple(work_items),
        issued_cube_flops_by_dtype=(),
        vector_ops_by_pipe=(),
        comm_wire_bytes_by_link=(),
        stars_launch_count=0,
        aicpu_metadata_ms=Fraction(),
        sram_peaks_bytes=(),
        spec=EMPTY_SLOT,
    ).with_obligations(tuple(read_obs), tuple(write_obs)),), placements


def _extract_op_host_transfers(op: OpSpec) -> tuple[tuple[str, float], ...]:
    """Extract host DMA payloads from typed lowering work and memory calls."""
    by_dir: dict[str, float] = {}
    work = op.execution.lowering.resource_work
    if work.present:
        for term in work.value.extended:
            if term.pipe in {"h2d_dma", "d2h_dma"} and term.unit == "bytes":
                direction = term.pipe.removesuffix("_dma")
                by_dir[direction] = by_dir.get(direction, 0.0) + term.amount
    call = op.execution.memory.memfabric_call
    if call.present:
        direction = call.value.direction.value_or("read")
        payload = call.value.payload_bytes.value_or(0.0)
        if direction in VALID_HOST_DIRECTIONS and payload > 0.0:
            by_dir[direction] = max(by_dir.get(direction, 0.0), payload)
    return tuple((d, by_dir[d]) for d in ("h2d", "d2h") if by_dir.get(d, 0.0) > 0.0)


def _host_transfer_required_pre_lowering(op: OpSpec, *, case_obj: Case | None, direction: str) -> bool:
    """Require semantic host placement before charging DMA in the global bound."""
    memory = op.execution.memory
    if memory.storage_mode.text_or("").strip().lower().startswith("host"):
        return True
    if direction == "h2d" and op.family == "engram_rh2d":
        return case_obj is not None and bool(case_obj.runtime.engram_cpu_offload)
    if op.family != f"kv_offload_{direction}" or not memory.memfabric_call.present:
        return False
    call = memory.memfabric_call.value
    host_scope = call.source_scope if direction == "h2d" else call.destination_scope
    return host_scope.text_or("") == "host" and call.payload_bytes.value_or(0.0) > 0.0


def _physical_rate_ceilings(hw: ResolvedHardwareEnv) -> dict[str, float]:
    """Envelope the Track A service rows, including calibrated and clock-scaled rates."""
    arch = hw.microarch.value if hw.microarch.present else None
    overlay = hw.rate_overlay.value if hw.rate_overlay.present else None
    rates = {name: arch.chip_pipe_rate(name) for name, rate in arch.pipe_rates_per_s if rate > 0} if arch else {}
    if overlay is not None:
        for pipe, rate in overlay.rates:
            rates[pipe] = max(rates.get(pipe, 0.0), rate)
    for _, mode in resolve_leaf_service_modes(hw).items():
        rates[mode.role] = max(rates.get(mode.role, 0.0), mode.rate_per_s, mode.physical_rate_per_s)
    vector_peak = max((rate for _, rate in hw.vector_peaks_tflops), default=0.0) * _FLOPS_PER_TFLOP
    rates["vector"] = max(rates.get("vector", 0.0), vector_peak)
    rates["simt"] = max(rates.get("simt", 0.0), rates["vector"])
    rates["mte2_total"] = max(rates.get("mte2", 0.0), sum(rates.get(p, 0.0) for p in ("mte2_aic", "mte2_aiv")))
    rates["write_total"] = sum(rates.get(p, 0.0) for p in ("fixpipe", "mte3"))
    rates["l2_bw"] = max(rates.get("l2", 0.0), hw.l2_service_bytes_per_s)
    read_rate = overlay.hbm_read_rate if overlay is not None else None
    write_rate = overlay.hbm_write_rate if overlay is not None else None
    rates["hbm_bus_r"] = max(
        (arch.hbm_read_gbps if arch else hw.hbm_peak_gbps) * BYTES_PER_GB,
        read_rate.value if read_rate is not None and read_rate.status == "present" else 0.0,
    )
    rates["hbm_bus_w"] = max(
        (arch.hbm_write_gbps if arch else hw.hbm_peak_gbps) * BYTES_PER_GB,
        write_rate.value if write_rate is not None and write_rate.status == "present" else 0.0,
    )
    return rates


class _Demands:
    def __init__(
        self, scenario: ResolvedScenario, primitive_table: PrimitiveTable | None, rate_mode: str,
        hardware_env: ResolvedHardwareEnv | None = None,
    ) -> None:
        if rate_mode not in {"engine_ceiling", "certified_upper", "certified_upper_capacity"}:
            raise ValueError(f"unknown lower-bound rate mode {rate_mode}")
        if primitive_table is not None and not isinstance(primitive_table, PrimitiveTable):
            raise ModelingError(f"primitive_table_type_invalid:{type(primitive_table).__name__}")
        self.certified = rate_mode != "engine_ceiling"
        if self.certified and primitive_table is None:
            raise ModelingError("dual_cert_primitive_table_required")
        self.table = primitive_table
        self.hardware_env = hardware_env if self.certified else None
        self.physical_rates = _physical_rate_ceilings(self.hardware_env) if self.hardware_env is not None else {}
        machine = _machine(scenario)
        self.machine = machine
        if machine is None:
            raise AttributeError("'NoneType' object has no attribute 'get'")
        dma_rates = resolve_sku_host_dma_rates(machine)
        self.host_dma_rates = {key: plain_json_value(value) for key, value in dma_rates.items()}
        self.devices = {device.rank: device for device in (machine.dies if machine is not None else ())}
        self.paths = {die: datapath_for_die(device) for die, device in self.devices.items()}
        self.links = {link.name: link for link in (machine.links if machine is not None else ())}
        self.directed_resource_rates: dict[str, Fraction] = {}
        if self.table is not None:
            for device in self.devices.values():
                if device.sku:
                    validate_table_sku_compatibility(self.table, device.sku)
        self.fixed: defaultdict[_Resource, Fraction] = defaultdict(Fraction)
        self.sites: list[Sequence[_DemandRow]] = []
        self.mandatory_bytes_or_flops = 0

    def _host_solo_physical_rate(self, scope: _Scope, direction: str) -> Fraction:
        candidates: list[Fraction] = []
        phys = self.host_dma_rates.get(f"{direction}_physical_ceiling_bps")
        if phys is not None and _float_value(phys) > 0.0:
            candidates.append(Fraction(str(_float_value(phys))))
        svc = self.host_dma_rates.get(f"{direction}_service_bps")
        if svc is not None and _float_value(svc) > 0.0:
            candidates.append(Fraction(str(_float_value(svc))))
        device = self.devices.get(scope[-1])
        if device is not None:
            device_rates = dict(device.rates)
            dev_rate = float(device_rates.get(direction, 0.0) or 0.0)
            if dev_rate > 0.0:
                candidates.append(Fraction(str(dev_rate)))
        if self.machine is not None:
            solo_gbps = self.machine.host_solo_bw_gbps(direction)
            if solo_gbps.present:
                candidates.append(Fraction(str(solo_gbps.value)) * Fraction(int(BYTES_PER_GB)))
        return max(candidates) if candidates else Fraction(0)

    def _host_rc_physical_rate(self, direction: str) -> Fraction:
        rc_source = str(self.host_dma_rates.get(f"{direction}_rc_physical_ceiling_source") or "")
        rc_phys = self.host_dma_rates.get(f"{direction}_rc_physical_ceiling_bps")
        if rc_source == "explicit_transfer_channel_node_peak" and rc_phys is not None and _float_value(rc_phys) > 0.0:
            return Fraction(str(_float_value(rc_phys)))
        candidates: list[Fraction] = []
        if rc_phys is not None and _float_value(rc_phys) > 0.0:
            candidates.append(Fraction(str(_float_value(rc_phys))))
        if self.machine is not None:
            rc_gbps = self.machine.host_root_complex_ceiling_gbps(direction)
            if rc_gbps.present:
                candidates.append(Fraction(str(rc_gbps.value)) * Fraction(int(BYTES_PER_GB)))
        return max(candidates) if candidates else Fraction(0)

    def charge_host_transfer(
        self,
        scope: _Scope,
        direction: str,
        payload_bytes: float,
        *,
        pp_log: _PpIntervalOwnershipLog | None = None,
        owners: frozenset[tuple[int, str]] = frozenset(),
    ) -> bool:
        """Charge physical per-die solo and shared RootComplex host DMA cuts via canonical ports."""
        payload = float(payload_bytes or 0.0)
        if direction not in VALID_HOST_DIRECTIONS or payload <= 0.0:
            return False
        payload_frac = Fraction(str(payload))
        solo_pipe = f"host_solo:{direction}"
        charged = False
        if self.rate(scope, solo_pipe) > 0:
            self.charge(scope, solo_pipe, payload_frac)
            if pp_log is not None and owners:
                pp_log.fixed_charges.append((owners, scope, solo_pipe, payload_frac, ""))
            charged = True
        device = self.devices.get(scope[-1])
        if device is not None and self.machine is not None:
            rc_demands = host_transfer_demand(self.machine, device, direction, payload)
            for res_name, amt in rc_demands.items():
                if res_name.startswith(_HOST_RC_PIPE_PREFIX) and float(amt) > 0.0:
                    amt_frac = Fraction(str(float(amt)))
                    if self.rate((0, 0, -1), res_name) > 0:
                        self.charge((0, 0, -1), res_name, amt_frac)
                        if pp_log is not None and owners:
                            pp_log.fixed_charges.append((owners, (0, 0, -1), res_name, amt_frac, ""))
                        charged = True
        elif device is not None:
            rc_key = RootComplexKey(
                node=int(device.node),
                root_complex_id=str(device.root_complex_id or "rc0"),
                direction=direction,
            )
            rc_pipe = rc_key.resource_name()
            if self.rate((0, 0, -1), rc_pipe) > 0:
                self.charge((0, 0, -1), rc_pipe, payload_frac)
                if pp_log is not None and owners:
                    pp_log.fixed_charges.append((owners, (0, 0, -1), rc_pipe, payload_frac, ""))
                charged = True
        return charged

    def register_directed_rate(self, pipe: str, rate_bytes_per_s: Fraction) -> None:
        if rate_bytes_per_s <= 0:
            return
        prev = self.directed_resource_rates.get(pipe)
        if prev is None or rate_bytes_per_s > prev:
            self.directed_resource_rates[pipe] = rate_bytes_per_s

    def rate(self, scope: _Scope, pipe: str, dtype: str="") -> Fraction | float:
        engine = self.engine_rate(scope, pipe, dtype)
        if not self.certified:
            return engine
        physical = self.physical_rate(pipe, dtype)
        if max(engine, physical) <= 0:
            return Fraction()
        assert self.table is not None
        path = self.paths.get(scope[-1]) if scope[-1] >= 0 else next(iter(self.paths.values()), None)
        capacity = certified_capacity_per_second(self.table, pipe, dtype, path)
        if capacity is None and physical <= 0:
            return Fraction()
        return max(capacity or Fraction(), Fraction(engine), physical)

    def physical_rate(self, pipe: str, dtype: str) -> Fraction:
        hw = self.hardware_env
        if hw is None:
            return Fraction()
        if pipe == "cube":
            name = _MMAD_MODES.get(dtype, dtype)
            key = next((alias for src, alias in reversed(hw.cube_peak_aliases) if src == name), name)
            peaks = dict(hw.cube_peaks_tflops)
            # An admitted semantic precision can be issued using an aliased native mode.
            nominal = peaks.get(key, max(peaks.values(), default=0.0)) * _FLOPS_PER_TFLOP
            calibrated = 0.0
            if hw.rate_overlay.present:
                calibrated = next(
                    (peak for mode, peak in reversed(hw.rate_overlay.value.compute_peaks) if mode == key), 0.0,
                )
            return Fraction(str(max(nominal, calibrated)))
        if hw.fabric.present:
            if pipe.startswith(_HOST_RC_PIPE_PREFIX) or pipe in _HOST_DMA_RATE_METRICS:
                tier = hw.fabric.value.tier("host_d2h" if pipe.endswith("d2h") else "host_h2d")
                if tier.found:
                    host = tier.value
                    return Fraction(str(max(host.physical_peak_gbps, host.node_rc_ceiling_gbps.value_or(0.0)))) * int(BYTES_PER_GB)
            if pipe == "link_egress" or pipe.startswith(_LINK_PIPE_PREFIXES):
                # Allow all eligible fabric tiers and rails to contribute concurrently.
                width = max(len(self.devices), hw.fabric.value.ranks_per_node)
                return sum((
                    Fraction(str(tier.physical_peak_gbps)) * int(BYTES_PER_GB) * tier.rails
                    * (max(1, width - 1) if tier.semantics == "per_pair" else 1)
                    for tier in hw.fabric.value.tiers if tier.scope != "host"
                ), Fraction())
        return Fraction(str(self.physical_rates.get(pipe, 0.0)))

    def engine_rate(self, scope: _Scope, pipe: str, dtype: str) -> Fraction | float:
        if pipe.startswith(_DIRECTED_TRANSPORT_PIPE_PREFIX):
            return self.directed_resource_rates.get(pipe, Fraction(0))
        if pipe in {_HOST_SOLO_H2D_PIPE, "h2d", _HOST_SOLO_D2H_PIPE, "d2h"}:
            direction = "d2h" if pipe.endswith("d2h") else "h2d"
            return self._host_solo_physical_rate(scope, direction)
        if pipe.startswith(_HOST_RC_PIPE_PREFIX):
            direction = pipe.rsplit(":", 1)[-1]
            return self._host_rc_physical_rate(direction) if direction in VALID_HOST_DIRECTIONS else Fraction(0)
        if pipe == "link_egress":
            die = scope[-1]
            total = Fraction(0)
            for egress_link in self.links.values():
                if die not in egress_link.members and egress_link.members:
                    continue
                base_bpms = Fraction(egress_link.effective_peak_capacity_bytes_per_ms)
                ep_rates = [Fraction(r) for rank, r in egress_link.endpoint_rates if rank == die]
                if egress_link.semantics == "per_pair":
                    peers = (
                        sum(1 for rank in egress_link.members if rank != die)
                        if egress_link.members else max(1, len(self.devices) - 1)
                    )
                    egress_bpms = base_bpms * max(1, peers)
                    if ep_rates:
                        egress_bpms = min(egress_bpms, max(ep_rates))
                elif egress_link.semantics in _PORT_LINK_SEMANTICS:
                    egress_bpms = max(ep_rates) if ep_rates else base_bpms
                else:
                    egress_bpms = max((base_bpms, *ep_rates))
                if egress_link.switch_capacity_bytes_per_ms.present:
                    egress_bpms = min(egress_bpms, Fraction(egress_link.switch_capacity_bytes_per_ms.value))
                total += MS_PER_SECOND * egress_bpms
            return total
        if pipe.startswith("link_switch_id:"):
            sw_id = pipe.removeprefix("link_switch_id:")
            caps = [
                Fraction(lnk.switch_capacity_bytes_per_ms.value)
                for lnk in self.links.values()
                if _trimmed_label(lnk.switch_id) == sw_id
                and lnk.switch_capacity_bytes_per_ms.present
            ]
            return MS_PER_SECOND * max(caps) if caps else 0
        if pipe.startswith("link_switch:"):
            link = self.links.get(pipe.removeprefix("link_switch:"))
            return (
                MS_PER_SECOND * Fraction(link.switch_capacity_bytes_per_ms.value)
                if (link is not None and link.switch_capacity_bytes_per_ms.present)
                else 0
            )
        if pipe.startswith("link_rx:"):
            link = self.links.get(pipe.removeprefix("link_rx:"))
            if link is None:
                return 0
            die = scope[-1]
            base_bpms = Fraction(link.effective_peak_capacity_bytes_per_ms)
            ep_rates = [Fraction(r) for rank, r in link.endpoint_rates if rank == die]
            cap_bpms = max(ep_rates) if ep_rates else base_bpms
            if link.switch_capacity_bytes_per_ms.present:
                cap_bpms = min(cap_bpms, Fraction(link.switch_capacity_bytes_per_ms.value))
            return MS_PER_SECOND * cap_bpms
        if pipe.startswith("link:"):
            link = self.links.get(pipe.removeprefix("link:"))
            if link is None:
                return 0
            die = scope[-1]
            base_bpms = Fraction(link.effective_peak_capacity_bytes_per_ms)
            ep_rates = [Fraction(r) for rank, r in link.endpoint_rates if rank == die]
            if link.semantics == "per_pair" and die >= 0:
                peers = (
                    sum(1 for rank in link.members if rank != die)
                    if link.members else max(1, len(self.devices) - 1)
                )
                cap_bpms = base_bpms * max(1, peers)
                if ep_rates:
                    cap_bpms = min(cap_bpms, max(ep_rates))
            elif link.semantics in _PORT_LINK_SEMANTICS and die >= 0:
                cap_bpms = max(ep_rates) if ep_rates else base_bpms
            else:
                cap_bpms = base_bpms
            if link.switch_capacity_bytes_per_ms.present:
                cap_bpms = min(cap_bpms, Fraction(link.switch_capacity_bytes_per_ms.value))
            return MS_PER_SECOND * cap_bpms
        device = self.devices.get(scope[-1])
        if device is None:
            return 0
        path = self.paths[scope[-1]]
        rates = dict(device.rates)
        if pipe == "cube":
            return device.peak(dtype)
        if pipe == "vector":
            return rates.get("vector", 0)
        if pipe == "simt":
            return rates.get("simt", rates.get("vector", 0))
        if pipe == "hbm_bus_r":
            return max(Fraction(path.require_hbm_read_bytes_per_s()), Fraction(rates.get("hbm", 0)))
        if pipe == "hbm_bus_w":
            return max(Fraction(path.require_hbm_write_bytes_per_s()), Fraction(rates.get("hbm", 0)))
        if pipe == "mte2_total":
            split = sum(Fraction(rates.get(key, 0)) for key in ("mte2_aic", "mte2_aiv"))
            return split if split > 0 else Fraction(rates.get("mte2", 0))
        if pipe == "write_total":
            return sum(Fraction(rates.get(key, 0)) for key in ("fixpipe", "mte3"))
        return rates.get(pipe, rates.get("l2", 0) if pipe == "l2_bw" else 0)

    def charge(self, scope: _Scope, pipe: str, work: int | Fraction, *, dtype: str="", rate_pipe: str | None=None, rows: _DemandRow | None=None) -> None:
        rate = self.rate(scope, rate_pipe or pipe, dtype)
        if rate > 0 and work > 0:
            destination = self.fixed if rows is None else rows
            destination[(*scope, pipe)] += Fraction(work) * NS_PER_SECOND / Fraction(rate)
            if rows is None and (pipe in {"hbm_bus_r", "hbm_bus_w", "cube", "link_egress"}
                                 or pipe.startswith((_HOST_RC_PIPE_PREFIX, "host_solo:", *_LINK_PIPE_PREFIXES))):
                # The largest compulsory transfer is itself a floor, even if other charges overlap it.
                self.mandatory_bytes_or_flops = max(self.mandatory_bytes_or_flops, floor(work))

    def transfer(self, scope: _Scope, direction: str, size: int | Fraction, *, rows: _DemandRow | None=None, copy: bool=True) -> None:
        read = direction == "read"
        own = "hbm_bus_r" if read else "hbm_bus_w"
        other = "hbm_bus_w" if read else "hbm_bus_r"
        path = self.paths.get(scope[-1])
        self.charge(scope, own, size, rows=rows)
        # The certified cut admits independent read/write progress. A fixed
        # interleave penalty would require a lower bound on every replay's alpha.
        if path is not None and not self.certified:
            self.charge(scope, other, Fraction(path.hbm_rw_alpha) * size, rate_pipe=own, rows=rows)
        if copy:
            self.charge(scope, "mte2_total" if read else "write_total", size, rows=rows)

    def add_site(self, modes: Sequence[_DemandRow], *, keep_site: bool = False) -> None:
        if len(modes) == 1 and not keep_site:
            for resource, ns in modes[0].items():
                self.fixed[resource] += ns
        elif modes:
            self.sites.append(modes)

    def program(self) -> tuple[ResourceChoiceProgram, tuple[str, ...]]:
        resources = tuple(sorted(self.fixed.keys() | {
            resource for modes in self.sites for mode in modes for resource in mode
        }))
        names = tuple(f"{pipe}@r{replica}.p{stage}.d{die}" for replica, stage, die, pipe in resources)
        fixed = tuple(inward_floor_ns(self.fixed[resource]) for resource in resources)
        sites = tuple(
            tuple(tuple(inward_floor_ns(mode.get(resource, Fraction())) for resource in resources) for mode in modes)
            for modes in self.sites
        )
        return ResourceChoiceProgram(len(resources), fixed, sites), names

    def stage_lower_bound_ns(self, replica: int, stage: int, die: int | None = None) -> int:
        """Solve the exact rational Farkas lower bound restricted to die-owned ``(replica, stage[, die])``."""
        def _keep(key: tuple[int, int, int, str]) -> bool:
            if die is not None:
                return key[0] == replica and key[1] == stage and key[2] == die
            return key[0] == replica and key[1] == stage and key[2] >= 0

        fixed = {k: v for k, v in self.fixed.items() if _keep(k)}
        sites = [
            [{k: v for k, v in mode.items() if _keep(k)} for mode in modes]
            for modes in self.sites
            if any(_keep(k) for mode in modes for k in mode)
        ]
        resources = tuple(sorted(fixed.keys() | {k for modes in sites for mode in modes for k in mode}))
        if not resources:
            return 0
        prog = ResourceChoiceProgram(
            len(resources),
            tuple(inward_floor_ns(fixed.get(res, Fraction())) for res in resources),
            tuple(
                tuple(tuple(inward_floor_ns(mode.get(res, Fraction())) for res in resources) for mode in modes)
                for modes in sites
            ),
        )
        return solve_farkas_dual(prog)[0].lower_bound_ns

    def total_lower_bound_ns(self) -> int:
        """Solve exact Farkas lower bound across all accumulated resources in this sub-demand."""
        program, _ = self.program()
        if not program.num_resources:
            return 0
        return solve_farkas_dual(program)[0].lower_bound_ns

    def clone_empty(self) -> _Demands:
        """Create an empty demand accumulator sharing validated hardware tables."""
        clone = _Demands.__new__(_Demands)
        clone.certified = self.certified
        clone.table = self.table
        clone.hardware_env = self.hardware_env
        clone.physical_rates = self.physical_rates
        clone.machine = self.machine
        clone.host_dma_rates = self.host_dma_rates
        clone.devices = self.devices
        clone.paths = self.paths
        clone.links = self.links
        clone.directed_resource_rates = dict(self.directed_resource_rates)
        clone.fixed = defaultdict(Fraction)
        clone.sites = []
        return clone


def _engine_modes(demands: _Demands, item: SemanticWorkItem) -> list[_DemandRow]:
    scope = item.replica, item.pp_stage, item.die
    modes: list[_DemandRow] = []
    for engine in {engine: None for engine in item.admitted_engines}:
        mode: _DemandRow = defaultdict(Fraction)
        pipe = _ENGINE_PIPE_MAP[engine]
        demands.charge(scope, pipe, item.logical_ops, dtype=item.dtype if pipe == "cube" else "", rows=mode)
        modes.append(mode)
    if item.inline_epilogue_absorbable:
        modes.append({})
    path = demands.paths.get(item.die)
    if (
        item.kind == "sort_topk"
        and path
        and path.simt_ub_carveout_bytes
        and "radix_hist256" in item.admissible_schedulers
    ):
        radix: _DemandRow = defaultdict(Fraction)
        demands.charge(scope, "vector", item.logical_ops, rate_pipe="radix_hist256", rows=radix)
        if radix:
            modes.append(radix)
    return modes


def _die_buffers(demands: _Demands, die: int) -> dict[str, int]:
    device = demands.devices.get(die)
    raw = device.buffers if device is not None else ()
    if not raw and (path := demands.paths.get(die)) is not None:
        raw = path.buffers
    return {str(k): int(v) for k, v in raw if isinstance(v, (int, float)) and v > 0}


def _die_l2_capacity_bytes(demands: _Demands, die: int) -> int:
    return int(_die_buffers(demands, die).get("l2", 0))


def _die_onchip_sram_bytes(demands: _Demands, die: int) -> int:
    bufs = _die_buffers(demands, die)
    path = demands.paths.get(die)
    aic_n = max(1, int(path.aic_count)) if path is not None else 1
    aiv_n = max(1, int(path.aiv_count)) if path is not None else 1
    aic_bytes = sum(bufs.get(pool, 0) for pool in _AIC_SRAM_POOLS)
    ub_bytes = bufs.get("ub", 0)
    return aic_n * aic_bytes + aiv_n * ub_bytes


def _intervals_overlap(
    left: Sequence[tuple[int, int]], right: Sequence[tuple[int, int]],
) -> bool:
    """Return True iff sorted half-open byte intervals intersect (or either set is unproven/empty)."""
    if not left or not right:
        return True
    i = j = 0
    while i < len(left) and j < len(right):
        a_lo, a_hi = left[i]
        b_lo, b_hi = right[j]
        if max(a_lo, b_lo) < min(a_hi, b_hi):
            return True
        if a_hi <= b_hi:
            i += 1
        else:
            j += 1
    return False


def _prove_distinct_contraction_operands(
    operand_pair: _OperandPair | None,
) -> bool:
    """Fail-closed proof that contraction operands A and B occupy disjoint physical byte storage."""
    if operand_pair is None:
        return False
    bind_a, bind_b = operand_pair
    alloc_a = str(bind_a.get("allocation_id") or "").strip()
    alloc_b = str(bind_b.get("allocation_id") or "").strip()
    if not alloc_a or not alloc_b:
        return False
    if alloc_a != alloc_b:
        return True
    int_a = bind_a.get("byte_intervals")
    int_b = bind_b.get("byte_intervals")
    if not _is_list_or_tuple(int_a) or not _is_list_or_tuple(int_b):
        return False
    return not _intervals_overlap(int_a, int_b)


def _operand_k_injective(bind: _OperandBinding, outer_u: int, red_k: int) -> bool:
    """Exact fail-closed K-injectivity check over affine strides (via ``gcd``) or native layouts."""
    if outer_u <= 0 or red_k <= 0 or bind.get("broadcast"):
        return False
    elem_bits = bind.get("elem_bits")
    if type(elem_bits) is not int or elem_bits <= 0:
        return False
    shape = bind.get("shape")
    if not _is_list_or_tuple(shape) or len(shape) != _MATRIX_2D_RANK:
        return False
    s0, s1 = shape[0], shape[1]
    if not _exact_int(s0) or not _exact_int(s1):
        return False
    if (s0, s1) == (outer_u, red_k):
        transposed = False
    elif (s0, s1) == (red_k, outer_u):
        transposed = True
    else:
        return False
    layout_kind = str(bind.get("layout_kind") or "").strip().lower()
    if layout_kind != "strided":
        return bind.get("k_injective_map") is True
    strides = bind.get("strides")
    if not _is_list_or_tuple(strides) or len(strides) != _MATRIX_2D_RANK:
        return False
    if not _exact_int(strides[0]) or not _exact_int(strides[1]):
        return False
    st_o, st_k = (strides[1], strides[0]) if transposed else (strides[0], strides[1])
    if (outer_u > 1 and st_o == 0) or (red_k > 1 and st_k == 0):
        return False
    if outer_u == 1 or red_k == 1:
        return True
    abs_o, abs_k = abs(st_o), abs(st_k)
    divisor = gcd(abs_o, abs_k)
    return not ((abs_k // divisor) < outer_u and (abs_o // divisor) < red_k)


def _prove_k_injective_contraction(
    op: OpSpec,
    meta: _OpEvidence,
    m: int,
    n: int,
    k: int,
    operand_pair: _OperandPair | None,
) -> bool:
    """Fail-closed proof that (i, k) and (j, k) map injectively without broadcast or grouping."""
    if operand_pair is None:
        return False
    lowering = op.execution.lowering
    semantics = op.semantics.value if op.semantics.present else None
    if isinstance(semantics, LinearSemantics) and semantics.group_mode != "none":
        return False
    if lowering.matrix_groups.value_or(1) != 1 or meta.matrix.grouped.present:
        return False
    if lowering.matrix_mapping_domain.text_or("").strip().lower() in _GROUPED_MAPPING_DOMAINS:
        return False
    return _operand_k_injective(operand_pair[0], m, k) and _operand_k_injective(operand_pair[1], n, k)


def _matrix_op_contraction(
    op: OpSpec,
    meta: _OpEvidence,
    *,
    replica: int,
    stage: int,
    die: int,
    capacity_bytes: int,
    operand_pair: _OperandPair | None = None,
) -> BilinearContractionSpec | None:
    if capacity_bytes <= 0 or op.execution.lowering.program_kind.text_or("") != "matmul":
        return None
    shape = op.local_shape
    if len(shape) != _MATRIX_SHAPE_RANK:
        return None
    m, n, k = (int(shape[0]), int(shape[1]), int(shape[2]))
    if m <= 0 or n <= 0 or k <= 0 or int(round(op.flops or 0)) != 2 * m * n * k:
        return None
    bound_pair = operand_pair if operand_pair is not None else bind_contraction_operands((op,)).get(op.op_id)
    if bound_pair is None:
        return None
    bits_a, bits_b = (port.get("elem_bits") for port in bound_pair)
    p_abi = _slot_entry(op.precision_abi)
    accum_dtype = p_abi.accum_dtype if p_abi is not None else "fp32"
    bits_acc = int(dtype_bytes(accum_dtype) * 8)
    if not bits_acc or type(bits_a) is not int or type(bits_b) is not int or any(
        bits <= 0 or bits != _elem_bits_for_dtype(port.get("dtype", JsonNull.NULL))
        for bits, port in zip((bits_a, bits_b), bound_pair, strict=True)
    ):
        raise ModelingError(f"contraction_operand_width_invalid:{op.op_id}")
    distinct = _prove_distinct_contraction_operands(bound_pair)
    k_injective = _prove_k_injective_contraction(op, meta, m, n, k, bound_pair)
    return BilinearContractionSpec(
        contraction_id=op.op_id,
        die=die,
        m=m,
        n=n,
        k_red=k,
        bits_a=bits_a,
        bits_b=bits_b,
        bits_acc=bits_acc,
        pool_capacity_bytes=capacity_bytes,
        cold_entry=False,
        write_free=False,
        kind="gemm",
        replica=replica,
        pp_stage=stage,
        distinct_operands=distinct,
        address_injective_across_k=k_injective,
    )


@dataclass(frozen=True, slots=True)
class _ChoiceModeSpec:
    mode_id: str
    compute_work: tuple[tuple[str, str, int], ...]
    read_obs: tuple[TensorRangeObligation, ...]
    contractions: tuple[BilinearContractionSpec, ...] = ()


@dataclass(frozen=True, slots=True)
class _RepresentationChoiceSite:
    site_key: tuple[str, int, str, int, int, int]
    owners: frozenset[tuple[int, str]]
    scope: tuple[int, int, int]
    modes: tuple[_ChoiceModeSpec, ...]


def _representation_site_key(site: _RepresentationChoiceSite) -> tuple[str, int, str, int, int, int]:
    return site.site_key


def _choice_site_components(
    choice_sites: Sequence[_RepresentationChoiceSite],
) -> list[list[_RepresentationChoiceSite]]:
    """Group choice sites into connected components over overlapping physical read keys."""
    if not choice_sites:
        return []
    ordered = sorted(choice_sites, key=_representation_site_key)
    key_to_sites: dict[tuple[int, str, int], list[int]] = defaultdict(list)
    for idx, site in enumerate(ordered):
        site_keys = {
            (ob.die, ob.allocation_id, ob.tensor_version)
            for mode in site.modes
            for ob in mode.read_obs
        }
        for key in site_keys:
            key_to_sites[key].append(idx)
    adj: list[set[int]] = [set() for _ in ordered]
    for group in key_to_sites.values():
        if len(group) > 1:
            first = group[0]
            for other in group[1:]:
                adj[first].add(other)
                adj[other].add(first)
    visited: set[int] = set()
    components: list[list[_RepresentationChoiceSite]] = []
    for idx in range(len(ordered)):
        if idx in visited:
            continue
        comp_ids: list[int] = []
        queue = deque((idx,))
        visited.add(idx)
        while queue:
            cur = queue.popleft()
            comp_ids.append(cur)
            for nxt in sorted(adj[cur]):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        components.append([ordered[i] for i in sorted(comp_ids)])
    return components


def _mode_engine_variants(
    demands: _Demands,
    scope: tuple[int, int, int],
    compute_work: tuple[tuple[str, str, int], ...],
) -> list[_DemandRow]:
    """Expand coupled matrix/vector engine alternatives for one representation mode."""
    path = demands.paths.get(scope[-1])
    has_simt = bool(path and path.simt_ub_carveout_bytes)
    choices: list[list[tuple[str, str, int]]] = []
    for kind, dt, ops_cnt in compute_work:
        if ops_cnt <= 0:
            continue
        if kind == "matrix":
            pipes = ("cube", "simt") if has_simt else ("cube",)
            choices.append([(pipe, dt if pipe == "cube" else "", ops_cnt) for pipe in pipes])
        else:
            pipes = ("vector", "simt") if has_simt else ("vector",)
            choices.append([(pipe, "", ops_cnt) for pipe in pipes])
    if not choices:
        return [{}]
    variants: list[_DemandRow] = []
    for combo in product(*choices):
        row: _DemandRow = defaultdict(Fraction)
        for pipe, dt, ops_cnt in combo:
            demands.charge(scope, pipe, ops_cnt, dtype=dt, rows=row)
        variants.append(row)
    return variants


def _mode_combo_surplus_by_die(
    combo: Sequence[_ChoiceModeSpec],
    fixed_cuts: Mapping[int, CompulsoryHbmCut],
    delta_by_die: Mapping[int, int],
) -> dict[int, int]:
    """Compute per-die pebble reload surplus for one joint choice-mode combination."""
    surplus: dict[int, int] = {}
    for mode in combo:
        for cspec in mode.contractions:
            res = direct_mac_pebble_reload_bound(cspec)
            if not res.eligible:
                continue
            cut = fixed_cuts.get(cspec.die)
            cut_total = (cut.read_bytes + cut.write_bytes) if cut is not None else 0
            surp = max(0, res.min_io_bytes - cut_total - delta_by_die.get(cspec.die, 0))
            if surp > surplus.get(cspec.die, 0):
                surplus[cspec.die] = surp
    return surplus


def _expand_combo_modes(
    demands: _Demands,
    comp: Sequence[_RepresentationChoiceSite],
    combo: Sequence[_ChoiceModeSpec],
    delta_by_die: Mapping[int, int],
    mode_surplus_by_die: Mapping[int, int],
) -> list[_DemandRow]:
    """Build coupled compute + HBM + per-mode surplus vectors for one joint mode combination."""
    per_site_variants = [
        _mode_engine_variants(demands, site.scope, mode.compute_work)
        for site, mode in zip(comp, combo, strict=True)
    ]
    scope_by_die = {site.scope[-1]: site.scope for site in comp}
    surp_dies = sorted(mode_surplus_by_die.items())
    expanded: list[_DemandRow] = []
    engine_combinations: Iterable[tuple[_DemandRow, ...]] = product(*per_site_variants)
    for eng_combo in engine_combinations:
        base_row: _DemandRow = defaultdict(Fraction)
        for part in eng_combo:
            for res, ns in part.items():
                base_row[res] += ns
        for die, dbytes in delta_by_die.items():
            demands.transfer(scope_by_die[die], "read", dbytes, rows=base_row, copy=False)
        if not surp_dies:
            expanded.append(base_row)
            continue
        for dirs in product(("read", "write"), repeat=len(surp_dies)):
            s_row = defaultdict(Fraction, base_row)
            for (die, surp), direction in zip(surp_dies, dirs, strict=True):
                demands.transfer(scope_by_die[die], direction, surp, rows=s_row, copy=False)
            expanded.append(s_row)
    return expanded


def _emit_choice_sites(
    demands: _Demands,
    choice_sites: Sequence[_RepresentationChoiceSite],
    fixed_read_sectors: Mapping[tuple[int, str, int], _SectorSet],
    fixed_read_bytes: Mapping[tuple[int, str, int], int],
    fixed_cuts: Mapping[int, CompulsoryHbmCut],
    *,
    sectors: int,
    pp_log: _PpIntervalOwnershipLog | None = None,
) -> dict[int, int]:
    """Emit connected-component choice sites at identical per-site rounding boundaries."""
    max_choice_read_by_die: dict[int, int] = defaultdict(int)
    for comp in _choice_site_components(choice_sites):
        comp_modes: list[_DemandRow] = []
        comp_max_read: dict[int, int] = defaultdict(int)
        comp_owners = frozenset[_OpSite]().union(*(site.owners for site in comp))
        combinations: Iterable[tuple[_ChoiceModeSpec, ...]] = product(*(site.modes for site in comp))
        for combo in combinations:
            obs_by_key: dict[tuple[int, str, int], list[TensorRangeObligation]] = defaultdict(list)
            for mode in combo:
                for ob in mode.read_obs:
                    obs_by_key[ob.die, ob.allocation_id, ob.tensor_version].append(ob)
            delta_by_die: dict[int, int] = defaultdict(int)
            for key, obs in obs_by_key.items():
                base_set = fixed_read_sectors.get(key)
                merged = _SectorSet(
                    set(base_set.intervals) if base_set is not None else set(),
                    set(base_set.strided) if base_set is not None else set(),
                )
                for ob in obs:
                    merged.add(ob, sectors)
                delta = max(0, merged.measure(sectors) - fixed_read_bytes.get(key, 0))
                if delta > 0:
                    delta_by_die[key[0]] += delta
            for die, dbytes in delta_by_die.items():
                if dbytes > comp_max_read[die]:
                    comp_max_read[die] = dbytes
            mode_surplus = _mode_combo_surplus_by_die(combo, fixed_cuts, delta_by_die)
            comp_modes.extend(_expand_combo_modes(demands, comp, combo, delta_by_die, mode_surplus))
        if comp_modes:
            demands.add_site(comp_modes, keep_site=True)
            if pp_log is not None and comp_owners:
                pp_log.sites.append((comp_owners, tuple(comp_modes)))
        for die, max_b in comp_max_read.items():
            max_choice_read_by_die[die] += max_b
    return max_choice_read_by_die


def _charge_onchip_pebble_reload(
    demands: _Demands,
    placements: Mapping[int, tuple[int, int]],
    onchip_by_die: Mapping[int, list[BilinearContractionSpec]],
) -> None:
    """Charge on-chip L1/UB red-blue pebble reload strictly to ``l2_bw`` + ``mte2_total``/``write_total``."""
    for die, specs in sorted(onchip_by_die.items()):
        if not specs:
            continue
        best = max(
            (res.min_io_bytes for spec in specs if (res := direct_mac_pebble_reload_bound(spec)).eligible),
            default=0,
        )
        if best <= 0:
            continue
        first = specs[0]
        scope: _Scope = (*placements.get(die, (first.replica, first.pp_stage)), die)
        read_mode: _DemandRow = defaultdict(Fraction)
        demands.charge(scope, "l2_bw", best, rows=read_mode)
        demands.charge(scope, "mte2_total", best, rows=read_mode)
        write_mode: _DemandRow = defaultdict(Fraction)
        demands.charge(scope, "l2_bw", best, rows=write_mode)
        demands.charge(scope, "write_total", best, rows=write_mode)
        modes = [m for m in (read_mode, write_mode) if m]
        if modes:
            demands.add_site(modes)


def _memory_demands(
    demands: _Demands,
    scenario: ResolvedScenario,
    summaries: Sequence[FusedRegionSummary],
    placements: Mapping[int, tuple[int, int]],
    contractions: Sequence[BilinearContractionSpec],
    *,
    matrix_ops: Sequence[_MatrixOp | _MatrixOpBase]=(),
    enforce_l2_floor: bool = False,
    choice_sites: Sequence[_RepresentationChoiceSite] = (),
    pp_log: _PpIntervalOwnershipLog | None = None,
    access_records: Sequence[_DirectionalRecord] = (),
) -> None:
    by_die: defaultdict[int, list[BilinearContractionSpec]] = defaultdict(list)
    onchip_by_die: dict[int, list[BilinearContractionSpec]] = defaultdict(list)
    for spec in contractions:
        die_l2 = _die_l2_capacity_bytes(demands, spec.die)
        die_sram = _die_onchip_sram_bytes(demands, spec.die)
        l2_fast = die_l2 + die_sram if die_l2 > 0 else 0
        hbm_spec = (
            replace(spec, pool_capacity_bytes=max(spec.pool_capacity_bytes, l2_fast))
            if enforce_l2_floor and l2_fast > 0 else spec
        )
        by_die[spec.die].append(hbm_spec)
        if die_sram > 0 and spec.pool_capacity_bytes <= die_sram:
            onchip_by_die[spec.die].append(replace(spec, pool_capacity_bytes=die_sram, cold_entry=False))
    for entry in matrix_ops:
        replica, stage, die, op, meta = entry[0], entry[1], entry[2], entry[3], entry[4]
        operand_pair = entry[5] if len(entry) > 5 else None
        die_l2 = _die_l2_capacity_bytes(demands, die)
        die_sram = _die_onchip_sram_bytes(demands, die)
        if die_l2 > 0:
            l2_spec = _matrix_op_contraction(
                op, meta, replica=replica, stage=stage, die=die,
                capacity_bytes=die_l2 + die_sram, operand_pair=operand_pair,
            )
            if l2_spec is not None:
                by_die[die].append(l2_spec)
        if die_sram > 0:
            sram_spec = _matrix_op_contraction(
                op, meta, replica=replica, stage=stage, die=die,
                capacity_bytes=die_sram, operand_pair=operand_pair,
            )
            if sram_spec is not None:
                onchip_by_die[die].append(sram_spec)
    match scenario:
        case _ScenarioSectors(sector_bytes=sectors):
            pass
        case _:
            sectors = SECTOR_BYTES
    all_access_records: list[_DirectionalRecord] = list(access_records)
    all_access_records.extend(extract_directional_access_records(scenario.directional_hbm_accesses if isinstance(scenario, _ScenarioDirectionalAccesses) else None))
    all_access_records.extend(extract_directional_access_records(scenario.admission_memory_view if isinstance(scenario, _ScenarioMemoryView) else None))
    cuts, fixed_read_sectors, fixed_read_bytes = _compute_compulsory_hbm_cut_and_reads(
        summaries, sector_bytes=sectors, access_records=all_access_records, use_missed_coverage=True,
    )
    for die, cut in cuts.items():
        specs = by_die.get(die, ())
        default = (specs[0].replica, specs[0].pp_stage) if specs else (0, 0)
        scope = (*placements.get(die, default), die)
        demands.transfer(scope, "read", cut.read_bytes, copy=False)
        demands.transfer(scope, "write", cut.write_bytes, copy=False)
    max_choice_read_by_die: dict[int, int] = {}
    if choice_sites:
        max_choice_read_by_die = _emit_choice_sites(
            demands, choice_sites, fixed_read_sectors, fixed_read_bytes, cuts,
            sectors=sectors, pp_log=pp_log,
        )
    adjusted_cuts = {
        die: (
            replace(cut, read_bytes=cut.read_bytes + max_choice_read_by_die[die])
            if die in max_choice_read_by_die else cut
        )
        for die, cut in cuts.items()
    }
    for die, extra in max_choice_read_by_die.items():
        if die not in adjusted_cuts and extra > 0:
            adjusted_cuts[die] = CompulsoryHbmCut(die, extra, 0, 1, 0)
    for die, specs in by_die.items():
        first = specs[0]
        scope = (*placements.get(die, (first.replica, first.pp_stage)), die)
        results = tuple(direct_mac_pebble_reload_bound(spec) for spec in specs)
        for site in build_surplus_coupling_sites(
            adjusted_cuts, results, write_free_by_die={die: all(spec.write_free for spec in specs)},
        ):
            modes = []
            for coupling in site.modes:
                mode: _DemandRow = defaultdict(Fraction)
                demands.transfer(scope, coupling.direction, site.surplus_bytes, rows=mode, copy=False)
                modes.append(mode)
            demands.add_site(modes)
    _charge_onchip_pebble_reload(demands, placements, onchip_by_die)


def summary_matches_canonical(summary: FusedRegionSummary, canonical: FusedRegionSummary) -> bool:
    """Verify caller-supplied obligations, work and spec match the canonical recipe."""
    return (
        summary.tier == canonical.tier
        and summary.region_id == canonical.region_id
        and tuple(summary.op_ids) == tuple(canonical.op_ids)
        and summary.spec == canonical.spec
        and tuple(summary.semantic_work) == tuple(canonical.semantic_work)
        and _union_obligations(summary.read_obligations) == _union_obligations(canonical.read_obligations)
        and _union_obligations(summary.write_obligations) == _union_obligations(canonical.write_obligations)
    )


_DEFAULT_SUMMARY_RESOLVER_FACTORY: _SummaryFactory | None = None


def _register_summary_resolver(factory: _SummaryFactory) -> _SummaryFactory:
    global _DEFAULT_SUMMARY_RESOLVER_FACTORY
    _DEFAULT_SUMMARY_RESOLVER_FACTORY = factory
    return factory


def canonical_region_summaries(scenario: ResolvedScenario, applied: AppliedPlan, *, resolver: _SummaryResolver | None=None) -> dict[tuple[int, int, str], FusedRegionSummary]:
    """Derive canonical per-site summaries for catalog-bound regions."""
    templates = {
        (_entry_replica(binding, 0), binding.target_op): binding
        for binding in applied.template_bindings
    }
    atomic = {entry.replica: entry for entry in scenario.atomic_ops}
    streams = {stream.rank: stream for stream in applied.streams}
    if resolver is None:
        if _DEFAULT_SUMMARY_RESOLVER_FACTORY is None:
            raise RuntimeError("Canonical summary resolver is not registered")
        resolver = _DEFAULT_SUMMARY_RESOLVER_FACTORY()
    canonical = {}
    for entry in applied.executable:
        rank_atomic = atomic.get(entry.replica)
        if rank_atomic is None:
            continue
        stream = streams.get(entry.replica)
        for op in entry.ops:
            summary = resolver(
                scenario, rank_atomic, op, templates.get((entry.replica, op.op_id)), applied, stream,
            )
            if summary is not None:
                canonical[entry.replica, op.stage, op.op_id] = summary
    return canonical


def _check_region_summary_bindings(scenario: ResolvedScenario, applied: AppliedPlan, summaries: Sequence[FusedRegionSummary], *, require_catalog: bool = False) -> None:
    if not summaries:
        return
    from .apply import _die

    resolve_die: Callable[[ResolvedScenario, int, int], Device] = _die

    fusions = {f"rewrite:{edit.edit_id}" for edit in applied.plan.edits if isinstance(edit.operation, FuseRegion)}
    members = {region: atoms for region, atoms in applied.absorbed_by_region().items() if region in fusions}
    members.update(
        (binding.target_op, (binding.target_op,))
        for binding in applied.template_bindings
        if binding.target_op not in members
    )
    bound: defaultdict[tuple[str, tuple[str, ...]], set[_Scope]] = defaultdict(set)
    for rank in applied.executable:
        for op in rank.ops:
            if op.op_id in members and (op.op_id not in fusions or op.family == "rewrite_fused"):
                die = resolve_die(scenario, rank.replica, op.stage).rank
                bound[op.op_id, members[op.op_id]].add((rank.replica, op.stage, die))
    canonical = canonical_region_summaries(scenario, applied)
    for summary in summaries:
        work_sites = {(item.replica, item.pp_stage, item.die) for item in summary.semantic_work}
        dies = {item.die for group in (summary.read_obligations, summary.write_obligations) for item in group}
        key = summary.region_id, tuple(summary.op_ids)
        matches = sorted(
            site for site in bound.get(key, ())
            if (not work_sites or work_sites == {site}) and (not dies or dies == {site[-1]})
        )
        chosen = next((
            site for site in matches
            if (
                (expected := canonical.get((site[0], site[1], summary.region_id))) is not None
                and summary_matches_canonical(summary, expected)
            )
            or (expected is None and not require_catalog)
        ), None)
        if chosen is None:
            raise ModelingError(f"LEDGER_RECONCILIATION_ERROR:unbound_region_summary:{summary.region_id}")
        bound[key].remove(chosen)


def _summary_is_aliased(summary: FusedRegionSummary, aliases: Mapping[tuple[int, str], tuple[int, str]]) -> bool:
    replicas = {item.replica for item in summary.semantic_work} or {0}
    return any((rep, op_id) in aliases for rep in replicas for op_id in summary.op_ids)


def _op_has_scenario_compute_or_comm(op: OpSpec, meta: _OpEvidence) -> bool:
    """Return True iff scenario op already declares compute, communication, or semantic work."""
    return bool(
        (op.flops or 0) > 0
        or any(fl > 0 for _, fl in (op.matrix_flops or ()))
        or _semantic_vector_operations(op) > 0
        or int(op.link_bytes or 0) > 0
    )


def _op_has_scenario_hbm_proof(op: OpSpec, meta: _OpEvidence) -> bool:
    """Return whether the scenario supplies compulsory HBM evidence for this op."""
    if _cold_weight_read(op, meta, 0, require_explicit_id=True) is not None:
        return True
    if _persistent_cache_write(op, meta, 0, 0, 0) is not None:
        return True
    return (
        not _op_has_scenario_compute_or_comm(op, meta)
        and op.execution.memory.initial_residency.text_or("") != "l2_warm"
        and int(op.hbm_bytes or 0) > 0
    )


def _summary_covered_sites(
    summaries: list[FusedRegionSummary],
    op_meta_by_site: Mapping[tuple[int, str], _DeclaredOp],
    op_meta_by_id: Mapping[str, list[_DeclaredOp]],
) -> tuple[set[tuple[int, int, str]], dict[tuple[int, int, str], list[TensorRangeObligation]]]:
    """Return ``(mem_covered_keys, summary_writes_by_site)`` without blanket persistent shortcuts."""
    del op_meta_by_id
    covered: set[tuple[int, int, str]] = set()
    summary_writes: dict[tuple[int, int, str], list[TensorRangeObligation]] = defaultdict(list)
    for summary in summaries:
        work_coords = {(item.replica, item.pp_stage) for item in summary.semantic_work}
        if work_coords:
            for rep, st in work_coords:
                for op_id in summary.op_ids:
                    coord = (rep, st, op_id)
                    covered.add(coord)
                    if summary.write_obligations:
                        summary_writes[coord].extend(summary.write_obligations)
            continue
        ob_dies = {ob.die for group in (summary.read_obligations, summary.write_obligations) for ob in group}
        for op_id in summary.op_ids:
            for rep, op_id_key in op_meta_by_site:
                if op_id_key != op_id:
                    continue
                op, meta = op_meta_by_site[rep, op_id]
                if ob_dies and meta.source_rank is not None and meta.source_rank not in ob_dies:
                    continue
                coord = (rep, int(op.stage), op_id)
                covered.add(coord)
                if summary.write_obligations:
                    summary_writes[coord].extend(summary.write_obligations)
    return covered, summary_writes


def _matched_summary_ops(
    summary: FusedRegionSummary,
    op_meta_by_site: Mapping[tuple[int, str], _DeclaredOp],
    op_meta_by_id: Mapping[str, list[_DeclaredOp]],
) -> list[_DeclaredOp]:
    """Resolve scenario atomic ``(op, meta)`` pairs referenced by ``summary.op_ids``."""
    op_ids = tuple(summary.op_ids or ())
    if not op_ids:
        return []
    replicas = {item.replica for item in summary.semantic_work}
    matched: list[_DeclaredOp] = []
    for op_id in op_ids:
        if replicas:
            for rep in replicas:
                pair = op_meta_by_site.get((rep, op_id))
                if pair is not None:
                    matched.append(pair)
        else:
            matched.extend(op_meta_by_id.get(op_id, ()))
    return matched


def _scenario_case(scenario: _ScenarioAtomicStep | _ScenarioCase | _ScenarioMachine | None) -> Case | None:
    if scenario is None:
        return None
    atomic = scenario.atomic_step if isinstance(scenario, _ScenarioAtomicStep) else None
    from_atomic = atomic.case if isinstance(atomic, _ScenarioCase) else None
    return from_atomic or (scenario.case if isinstance(scenario, _ScenarioCase) else None)


def _layer_plan_map(case_obj: Case | None) -> dict[int, LayerPlan]:
    model = (case_obj.model if case_obj is not None else None)
    plans = (model.layer_plans if model is not None else ()) or ()
    return {int(plan.index): plan for plan in plans}


def _op_model_scope(op: OpSpec, meta: _OpEvidence) -> str:
    layer_scope = meta.rewrite.model_scope.text_or("").strip().lower()
    if op.phase in {"draft", "draft_prefill"} or op.op_id.startswith("draft") or layer_scope in {"draft", "mtp", "dspark"}:
        return "draft"
    if op.op_id.startswith("media") or op.family.startswith("vision_"):
        return "vision"
    return "target"


def _kda_decay_composition_admissible(plan: LayerPlan | None, model: ModelSpec | None, parallel: ParallelSpec | None) -> bool:
    """Return True iff the source KDA layer satisfies the offline BF16 F_b @ F_a composition contract."""
    if plan is None or model is None:
        return False
    if str(plan.attention or "") != "kda":
        return False
    heads = int(plan.linear_value_heads or plan.linear_heads or 0)
    keys = int(plan.linear_key_heads or plan.linear_heads or 0)
    dk = int(plan.linear_key_head_dim or plan.linear_head_dim or 0)
    tp = max(1, int((parallel.tp if parallel is not None else 1) or 1))
    if (
        heads <= 0 or heads != keys or heads % tp != 0 or dk <= 0
        or plan.gate_rank
        or dk != int(plan.linear_head_dim or 0)
        or str(model.activation_dtype or "").lower() != "bf16"
    ):
        return False
    from mindie_agent.sim.catalog.weight_layer_terms import layer_weight_terms

    if not any(term.name == "kda_composed_f" for term in layer_weight_terms(plan, model)):
        return False
    from mindie_agent.sim.catalog.quant import projection_quant
    from mindie_agent.sim.prediction.operators.kda.leaf import _resolve_kda_f_quant


    quant = _resolve_kda_f_quant(projection_quant(model.quant.value, plan))
    if any(quant.for_category("kda." + role).format_for("kda." + role) != "bf16"
           for role in ("b", "f_a", "f_b", "f", "g")):
        return False
    return len({_representation(quant, "kda." + role) for role in ("b", "f", "g")}) == 1


def _kda_term_packed_bytes(plan: LayerPlan | None, model: ModelSpec | None, parallel: ParallelSpec | None, term_name: str) -> int:
    """Resolve the originating catalog term in its declared per-rank scope."""
    from mindie_agent.sim.catalog.weight_layer_terms import layer_weight_terms
    from mindie_agent.sim.catalog.weight_terms import term_bytes

    if plan is not None and model is not None and parallel is not None:
        term = next((item for item in layer_weight_terms(plan, model) if item.name == term_name), None)
        if term is not None:
            quant = model.quant.value if model.quant.present else term.quant.value
            return int(round(term_bytes(term, quant, parallel)))
    raise ModelingError(f"kda_packed_weight_term_required:{term_name}")


def _extract_kda_decay_sites(
    operations: Sequence[_RankOp],
    *,
    origin_case: Case | None,
    dies: tuple[int, ...],
    tp_width: int,
    pp_stages: int,
    restrict_to_realized: bool,
    covered: AbstractSet[tuple[int, int, str]],
    suppressed_ops: set[tuple[int, str]],
    partial_adjustments: dict[tuple[int, str], tuple[int, int, str | None, tuple[int, int, int] | None]],
) -> list[_RepresentationChoiceSite]:
    """Identify canonical KDA decay representation-choice sites across both realizations."""
    plans_by_layer = _layer_plan_map(origin_case)
    model = (origin_case.model if origin_case is not None else None)
    parallel = (origin_case.runtime.parallel if origin_case is not None else None)
    by_site: dict[tuple[str, int, int, int, int], _KdaParts] = {}
    for replica, op, meta in operations:
        stage, die = _resolve_op_die(op, meta, replica, dies, tp_width, pp_stages)
        if (replica, stage, op.op_id) in covered or op.execution.lowering.program_kind.text_or("") != "matmul":
            continue
        slices = {part.port.value: part for part in op.ports.packed_projection_slices}
        cat = domain_id_text(meta.matrix.quant_category)
        scope_tag = _op_model_scope(op, meta)
        skey = (scope_tag, int(op.layer), replica, stage, die)
        f_slice = slices.get("kda.f") or slices.get("f")
        if f_slice is not None or cat == "kda.f":
            by_site.setdefault(skey, {})["composed"] = (op, meta, f_slice)
            continue
        fa_slice = slices.get("kda.f_a") or slices.get("f_a")
        if fa_slice is not None or cat == "kda.f_a":
            by_site.setdefault(skey, {})["f_a"] = (op, meta, fa_slice)
        elif cat == "kda.f_b":
            by_site.setdefault(skey, {})["f_b"] = (op, meta)

    sites: list[_RepresentationChoiceSite] = []
    for (scope_tag, layer_idx, replica, stage, die), parts in sorted(by_site.items()):
        plan = plans_by_layer.get(layer_idx)
        bg_alloc = f"kda_bg:{scope_tag}:r{replica}.p{stage}.l{layer_idx}"
        fb_alloc = f"kda_fb:{scope_tag}:r{replica}.p{stage}.l{layer_idx}"
        fa_alloc = f"kda_fa:{scope_tag}:r{replica}.p{stage}.l{layer_idx}"
        f_alloc = f"kda_f:{scope_tag}:r{replica}.p{stage}.l{layer_idx}"
        owners: set[tuple[int, str]] = set()
        if "composed" in parts:
            op, composed_fields, f_slice = parts["composed"]
            if len(op.local_shape) != _MATRIX_SHAPE_RANK:
                continue
            tokens, total_n, hidden = (int(op.local_shape[0]), int(op.local_shape[1]), int(op.local_shape[2]))
            d_local = f_slice.columns.stop - f_slice.columns.start if f_slice is not None else total_n
            r_dim = int(((plan.linear_key_head_dim or plan.linear_head_dim) if plan is not None else 0) or 0)
            w_f = _kda_term_packed_bytes(plan, model, parallel, "kda_composed_f")
            packed_with_others = f_slice is not None and total_n > d_local
            w_bg = 0
            if packed_with_others:
                total_wt = int(op.quant.packed_weight_bytes.value_or(0) or composed_fields.operands.weight_bytes.value_or(0.0))
                w_bg = max(0, total_wt - w_f)
                partial_adjustments[replica, op.op_id] = (2 * tokens * d_local * hidden, w_f, bg_alloc, (tokens, total_n - d_local, hidden))
            else:
                suppressed_ops.add((replica, op.op_id))
            owners.add((replica, op.op_id))
            comp_ob = TensorRangeObligation(
                die, bg_alloc if packed_with_others else f_alloc, 0,
                ((w_bg, w_bg + w_f),) if packed_with_others else ((0, w_f),), "hbm_cold", "owner",
            )
            mode_comp = _ChoiceModeSpec("kda_composed", (("matrix", "bf16", 2 * tokens * d_local * hidden),), (comp_ob,))
            if restrict_to_realized or r_dim <= 0:
                modes: tuple[_ChoiceModeSpec, ...] = (mode_comp,)
            else:
                w_fa = _kda_term_packed_bytes(plan, model, parallel, "kda_f_a")
                w_fb = _kda_term_packed_bytes(plan, model, parallel, "kda_f_b")
                fa_ob = TensorRangeObligation(
                    die, bg_alloc if packed_with_others else fa_alloc, 0,
                    ((w_bg, w_bg + w_fa),) if packed_with_others else ((0, w_fa),), "hbm_cold", "owner",
                )
                fb_ob = TensorRangeObligation(die, fb_alloc, 0, ((0, w_fb),), "hbm_cold", "owner")
                mode_fact = _ChoiceModeSpec(
                    "kda_factored",
                    (("matrix", "bf16", 2 * tokens * (r_dim * hidden + d_local * r_dim)),),
                    (fa_ob, fb_ob),
                )
                modes = (mode_fact, mode_comp)
            sites.append(_RepresentationChoiceSite(
                (scope_tag, layer_idx, "kda_decay", replica, stage, die),
                frozenset(owners), (replica, stage, die), modes,
            ))
            continue

        if "f_a" not in parts or "f_b" not in parts:
            continue
        fa_op, fa_meta, fa_slice = parts["f_a"]
        fb_op, _ = parts["f_b"]
        if len(fa_op.local_shape) != _MATRIX_SHAPE_RANK or len(fb_op.local_shape) != _MATRIX_SHAPE_RANK:
            continue
        tokens, total_n, hidden = (int(fa_op.local_shape[0]), int(fa_op.local_shape[1]), int(fa_op.local_shape[2]))
        r_dim = fa_slice.columns.stop - fa_slice.columns.start if fa_slice is not None else total_n
        d_local = int(fb_op.local_shape[1])
        w_fa = _kda_term_packed_bytes(plan, model, parallel, "kda_f_a")
        w_fb = _kda_term_packed_bytes(plan, model, parallel, "kda_f_b")
        packed_with_others = fa_slice is not None and total_n > r_dim
        w_bg = 0
        if packed_with_others:
            total_wt = int(fa_op.quant.packed_weight_bytes.value_or(0) or fa_meta.operands.weight_bytes.value_or(0.0))
            w_bg = max(0, total_wt - w_fa)
            partial_adjustments[replica, fa_op.op_id] = (2 * tokens * r_dim * hidden, w_fa, bg_alloc, (tokens, total_n - r_dim, hidden))
        else:
            suppressed_ops.add((replica, fa_op.op_id))
        owners.add((replica, fa_op.op_id))
        suppressed_ops.add((replica, fb_op.op_id))
        owners.add((replica, fb_op.op_id))
        fa_ob = TensorRangeObligation(
            die, bg_alloc if packed_with_others else fa_alloc, 0,
            ((w_bg, w_bg + w_fa),) if packed_with_others else ((0, w_fa),), "hbm_cold", "owner",
        )
        fb_ob = TensorRangeObligation(die, fb_alloc, 0, ((0, w_fb),), "hbm_cold", "owner")
        mode_fact = _ChoiceModeSpec(
            "kda_factored",
            (("matrix", "bf16", 2 * tokens * (r_dim * hidden + d_local * r_dim)),),
            (fa_ob, fb_ob),
        )
        if restrict_to_realized or not _kda_decay_composition_admissible(plan, model, parallel):
            modes = (mode_fact,)
        else:
            w_f = _kda_term_packed_bytes(plan, model, parallel, "kda_composed_f")
            comp_ob = TensorRangeObligation(
                die, bg_alloc if packed_with_others else f_alloc, 0,
                ((w_bg, w_bg + w_f),) if packed_with_others else ((0, w_f),), "hbm_cold", "owner",
            )
            mode_comp = _ChoiceModeSpec("kda_composed", (("matrix", "bf16", 2 * tokens * d_local * hidden),), (comp_ob,))
            modes = (mode_fact, mode_comp)
        sites.append(_RepresentationChoiceSite(
            (scope_tag, layer_idx, "kda_decay", replica, stage, die),
            frozenset(owners), (replica, stage, die), modes,
        ))
    return sites


def _attnres_slot_name(group_key: str, op_id: str) -> str:
    token = group_key or op_id
    if ".attention." in token:
        return "attn_res:attention"
    if ".ffn." in token:
        return "attn_res:ffn"
    if token.startswith("final.") or ".final." in token:
        return "attn_res:final"
    return f"attn_res:{token}"


def _native_attnres_choice_site(
    op: OpSpec,
    meta: _OpEvidence,
    *,
    scope_tag: str,
    layer_idx: int,
    slot_name: str,
    replica: int,
    stage: int,
    die: int,
    proj_alloc: str,
    restrict_to_realized: bool,
    is_global: bool,
    suppressed_ops: set[tuple[int, str]],
) -> _RepresentationChoiceSite:
    """Build one representation-choice site from a native ``attn_res_prefix`` op."""
    kernels = op.execution.kernels
    hyper = _slot_entry(kernels.value.hyper_connection) if kernels.present else None
    tokens = hyper.tokens if hyper is not None else (op.local_shape[0] if op.local_shape else 1)
    hidden = hyper.hidden_size if hyper is not None else (op.local_shape[-1] if op.local_shape else 0)
    has_out_norm = bool(hyper is not None and hyper.attn_res.present and hyper.attn_res.value.output_norm)
    native_vec_floor = tokens * (
        _ATTNRES_BYPASS_OPS_PER_ELEM * hidden
        + (_ATTNRES_NORM_OPS_PER_ELEM * hidden if has_out_norm else 0)
    )
    native_vec = (
        0 if hyper is None or (is_global and slot_name == "attn_res:final" and not has_out_norm)
        else native_vec_floor
    )
    cold = _cold_weight_read(op, meta, die)
    suppressed_ops.add((replica, op.op_id))
    mode_native = _ChoiceModeSpec(
        "attn_res_native",
        (("vector", "fp32", native_vec),) if native_vec > 0 else (),
        (cold,) if cold is not None else (),
    )
    if restrict_to_realized or hidden <= 0:
        modes: tuple[_ChoiceModeSpec, ...] = (mode_native,)
    elif slot_name == "attn_res:final":
        modes = (_ChoiceModeSpec("attn_res_absent", (), ()), mode_native)
    else:
        gen_vec = tokens * (
            (_ATTNRES_NORM_OPS_PER_ELEM + _ATTNRES_MIX_OPS_PER_ELEM) * hidden
            + (_ATTNRES_NORM_OPS_PER_ELEM * hidden if has_out_norm else 0)
        )
        gen_ob = TensorRangeObligation(
            die, proj_alloc, 0, ((0, _ATTNRES_SCORE_WEIGHT_BYTES_PER_ELEM * hidden),), "hbm_cold", "owner",
        )
        mode_generic = _ChoiceModeSpec(
            "attn_res_generic",
            (("matrix", "fp32", 2 * tokens * hidden), ("vector", "fp32", gen_vec)),
            (gen_ob,),
        )
        modes = (mode_generic, mode_native)
    return _RepresentationChoiceSite(
        (scope_tag, layer_idx, slot_name, replica, stage, die),
        frozenset(((replica, op.op_id),)), (replica, stage, die), modes,
    )


def _generic_attnres_choice_site(
    matched_group: StructureMembership,
    *,
    by_rep_id: Mapping[tuple[int, str], _DeclaredOp],
    consumers_by_rep: Mapping[tuple[int, str], list[str]],
    plan: LayerPlan | None,
    model: ModelSpec | None,
    dies: tuple[int, ...],
    tp_width: int,
    pp_stages: int,
    scope_tag: str,
    layer_idx: int,
    slot_name: str,
    replica: int,
    stage: int,
    die: int,
    proj_alloc: str,
    restrict_to_realized: bool,
    is_global: bool,
    covered: AbstractSet[tuple[int, int, str]],
    suppressed_ops: set[tuple[int, str]],
) -> _RepresentationChoiceSite | None:
    """Build one representation-choice site from a generic decomposed AttentionResidual group."""
    member_ids = tuple(oid.value for oid in matched_group.member_ids if (replica, oid.value) in by_rep_id)
    if not member_ids or any((replica, int(by_rep_id[replica, oid][0].stage), oid) in covered for oid in member_ids):
        return None
    site_ids = list(member_ids)
    anchor_id = member_ids[-1]
    post_consumers = consumers_by_rep.get((replica, anchor_id), ())
    has_out_norm = False
    if len(post_consumers) == 1 and (replica, post_consumers[0]) in by_rep_id:
        norm_op, norm_meta = by_rep_id[replica, post_consumers[0]]
        norm_stage, norm_die = _resolve_op_die(norm_op, norm_meta, replica, dies, tp_width, pp_stages)
        if (
            norm_op.family == "rmsnorm"
            and int(norm_op.layer) == layer_idx
            and (norm_stage, norm_die) == (stage, die)
            and (replica, norm_stage, norm_op.op_id) not in covered
        ):
            site_ids.append(norm_op.op_id)
            has_out_norm = True
    anchor = by_rep_id[replica, anchor_id][0]
    tokens = anchor.local_shape[0] if anchor.local_shape else 1
    hidden = anchor.local_shape[-1] if len(anchor.local_shape) >= _MATRIX_2D_RANK else 0
    mat_flops_by_dt: dict[str, int] = defaultdict(int)
    gen_vec = 0
    gen_reads: list[TensorRangeObligation] = []
    for oid in site_ids:
        m_op, m_meta = by_rep_id[replica, oid]
        suppressed_ops.add((replica, oid))
        if not (is_global and m_op.family in _PRE_LOWERING_NON_COMPUTE_FAMILIES):
            pairs = m_op.matrix_flops or ((m_op.dtype, m_op.flops),)
            for dt, fl in pairs:
                if fl > 0:
                    if not dt:
                        raise ModelingError(f"dual_obligations_dtype_missing:{m_op.op_id}")
                    mat_flops_by_dt[dt] += int(fl)
            vec = _semantic_vector_operations(m_op)
            if vec > 0:
                gen_vec += vec
        cold = _cold_weight_read(m_op, m_meta, die)
        if cold is not None:
            gen_reads.append(replace(cold, allocation_id=proj_alloc))
            if hidden <= 0 and len(m_op.local_shape) == _MATRIX_SHAPE_RANK:
                hidden = int(m_op.local_shape[2])
    compute_items: list[tuple[str, str, int]] = [
        ("matrix", dt, fl) for dt, fl in sorted(mat_flops_by_dt.items()) if fl > 0
    ]
    if gen_vec > 0:
        compute_items.append(("vector", "fp32", gen_vec))
    mode_generic = _ChoiceModeSpec("attn_res_generic", tuple(compute_items), tuple(gen_reads))
    native_admissible = (
        hidden > 0
        and (plan is None or int(plan.residual_block_size or 0) > 0)
        and model is not None
        and model.activation_dtype.lower() in {"bf16", "bfloat16"}
    )
    if restrict_to_realized or not native_admissible:
        modes: tuple[_ChoiceModeSpec, ...] = (mode_generic,)
    else:
        native_vec_floor = tokens * (
            _ATTNRES_BYPASS_OPS_PER_ELEM * hidden
            + (_ATTNRES_NORM_OPS_PER_ELEM * hidden if has_out_norm else 0)
        )
        mode_native = _ChoiceModeSpec(
            "attn_res_native",
            (("vector", "fp32", native_vec_floor),) if native_vec_floor > 0 else (),
            (),
        )
        modes = (mode_generic, mode_native)
    return _RepresentationChoiceSite(
        (scope_tag, layer_idx, slot_name, replica, stage, die),
        frozenset((replica, oid) for oid in site_ids), (replica, stage, die), modes,
    )


def _extract_attnres_sites(
    operations: Sequence[_RankOp],
    *,
    origin_case: Case | None,
    dies: tuple[int, ...],
    tp_width: int,
    pp_stages: int,
    restrict_to_realized: bool,
    is_global: bool,
    covered: AbstractSet[tuple[int, int, str]],
    suppressed_ops: set[tuple[int, str]],
) -> list[_RepresentationChoiceSite]:
    """Identify canonical block attention-residual choice sites across generic & native realizations."""
    plans_by_layer = _layer_plan_map(origin_case)
    model = (origin_case.model if origin_case is not None else None)
    by_rep_id = {(rep, op.op_id): (op, meta) for rep, op, meta in operations}
    consumers_by_rep: dict[tuple[int, str], list[str]] = defaultdict(list)
    for rep, op, meta in operations:
        for dep in _resolved_op_deps(op, meta):
            consumers_by_rep[rep, dep].append(op.op_id)

    seen_groups: set[tuple[int, str]] = set()
    sites: list[_RepresentationChoiceSite] = []
    for replica, op, meta in operations:
        stage, die = _resolve_op_die(op, meta, replica, dies, tp_width, pp_stages)
        if (replica, stage, op.op_id) in covered:
            continue
        matched_group = next(
            (group for group in op.execution.lowering.structure_subgraphs
             if group.role.text_or("") == "attn_res_prefix_point"),
            None,
        )
        if matched_group is None and op.family != "attn_res_prefix":
            continue
        group_key = (matched_group.key or op.op_id) if matched_group is not None else op.op_id
        if (replica, group_key) in seen_groups:
            continue
        seen_groups.add((replica, group_key))
        scope_tag = _op_model_scope(op, meta)
        layer_idx = int(op.layer)
        slot_name = _attnres_slot_name(group_key, op.op_id)
        proj_alloc = f"attn_res_proj:{scope_tag}:r{replica}.p{stage}.l{layer_idx}:{slot_name}"
        if op.family == "attn_res_prefix":
            sites.append(_native_attnres_choice_site(
                op, meta,
                scope_tag=scope_tag, layer_idx=layer_idx, slot_name=slot_name,
                replica=replica, stage=stage, die=die, proj_alloc=proj_alloc,
                restrict_to_realized=restrict_to_realized, is_global=is_global,
                suppressed_ops=suppressed_ops,
            ))
        elif matched_group is not None:
            site = _generic_attnres_choice_site(
                matched_group,
                by_rep_id=by_rep_id, consumers_by_rep=consumers_by_rep,
                plan=plans_by_layer.get(layer_idx), model=model,
                dies=dies, tp_width=tp_width, pp_stages=pp_stages,
                scope_tag=scope_tag, layer_idx=layer_idx, slot_name=slot_name,
                replica=replica, stage=stage, die=die, proj_alloc=proj_alloc,
                restrict_to_realized=restrict_to_realized, is_global=is_global,
                covered=covered, suppressed_ops=suppressed_ops,
            )
            if site is not None:
                sites.append(site)
    return sites


def _extract_representation_choice_sites(
    operations: Sequence[_RankOp],
    *,
    origin_case: Case | None,
    dies: tuple[int, ...],
    tp_width: int,
    pp_stages: int,
    restrict_to_realized: bool,
    is_global: bool,
    covered: AbstractSet[tuple[int, int, str]] = frozenset(),
) -> tuple[
    list[_RepresentationChoiceSite],
    set[tuple[int, str]],
    dict[tuple[int, str], tuple[int, int, str | None, tuple[int, int, int] | None]],
]:
    """Build canonical representation-choice sites shared across ``L_global`` and ``L_cur``."""
    suppressed_ops: set[tuple[int, str]] = set()
    partial_adjustments: dict[tuple[int, str], tuple[int, int, str | None, tuple[int, int, int] | None]] = {}
    kda_sites = _extract_kda_decay_sites(
        operations,
        origin_case=origin_case,
        dies=dies,
        tp_width=tp_width,
        pp_stages=pp_stages,
        restrict_to_realized=restrict_to_realized,
        covered=covered,
        suppressed_ops=suppressed_ops,
        partial_adjustments=partial_adjustments,
    )
    attnres_sites = _extract_attnres_sites(
        operations,
        origin_case=origin_case,
        dies=dies,
        tp_width=tp_width,
        pp_stages=pp_stages,
        restrict_to_realized=restrict_to_realized,
        is_global=is_global,
        covered=covered,
        suppressed_ops=suppressed_ops,
    )
    return kda_sites + attnres_sites, suppressed_ops, partial_adjustments


def _canonical_dtype_token(raw: str) -> str:
    tok = str(raw or "").strip().lower().replace("-", "_")
    if not tok:
        return ""
    return _DTYPE_ALIASES.get(tok, tok)


def _declared_op_output_dtype(op: OpSpec) -> str:
    return _canonical_dtype_token(
        next((tensor.dtype.value.value for tensor in op.ports.tensor_outputs if tensor.dtype.present), "")
        or (op.quant.output_dtype.value.value if op.quant.output_dtype.present else "")
        or op.quant.output_format.text_or("") or op.dtype
    )


def _declared_op_input_dtype(op: OpSpec, pred_id: str, pred_out_dt: str) -> str:
    port_dtype = next((
        tensor.dtype.value.value for tensor in op.ports.tensor_inputs
        if tensor.dtype.present and (not tensor.producer.present or tensor.producer.value.value == pred_id)
    ), "")
    abi_dtype = op.precision_abi.value.input_dtype if op.precision_abi.present else ""
    dtype_slot = op.quant.input_dtype if op.quant.input_dtype.present else op.quant.activation_format
    declared = _canonical_dtype_token(
        port_dtype or abi_dtype or (dtype_slot.value.value if dtype_slot.present else "") or op.quant.input_format.text_or("")
    )
    if declared and pred_out_dt and declared != pred_out_dt:
        return ""
    return declared or pred_out_dt


def _bijective_shape_match(child: OpSpec, parent: OpSpec) -> bool:
    for tensor in (*child.ports.tensor_inputs, *child.ports.tensor_outputs):
        if tensor.layout.present and tensor.shape.present and tensor.layout.value.strides:
            strides, shape = tensor.layout.value.strides, tensor.shape.value
            if len(strides) != len(shape) or any(
                stride == 0 and extent > 1 for stride, extent in zip(strides, shape, strict=True)
            ):
                return False
    sh_c = tuple(int(d) for d in (child.local_shape or ()))
    sh_p = tuple(int(d) for d in (parent.local_shape or ()))
    if not sh_c or not sh_p:
        return True
    if any(d <= 0 for d in sh_c) or any(d <= 0 for d in sh_p):
        return False
    if child.family in _CAST_LOWERING_FAMILIES and sh_c != sh_p:
        return prod(sh_c) == prod(sh_p)
    return prod(sh_c) == prod(sh_p)


def _has_lossy_conversion(op: OpSpec) -> bool:
    semantics = op.semantics.value if op.semantics.present else None
    if not isinstance(semantics, NormPointwiseSemantics) or not semantics.cast_spec.present:
        return op.family in _CAST_LOWERING_FAMILIES
    return semantics.cast_spec.value.saturation_mode != SaturationMode.IEEE_OVERFLOW


def _propagate_lossless_cast_roundtrips(
    operations: Sequence[_RankOp],
    aliases: Mapping[tuple[int, str], tuple[int, str]],
) -> set[tuple[int, str]]:
    """Contract terminal lossless identity cast/view chains onto canonical producers in ``L_global``."""
    by_replica: dict[int, list[_DeclaredOp]] = defaultdict(list)
    for replica, op, meta in operations:
        by_replica[replica].append((op, meta))
    contracted: set[tuple[int, str]] = set()

    for replica, items in by_replica.items():
        by_id = {op.op_id: (op, meta) for op, meta in items}
        ops_map = {op.op_id: op for op, _ in items}
        in_graph = set(by_id)
        data_deps: dict[str, tuple[str, ...]] = {}
        consumers: dict[str, list[str]] = defaultdict(list)
        for op, meta in items:
            controls = control_dependency_names(op, ops_map)
            resolved: list[str] = []
            for dep in _resolved_op_deps(op, meta):
                if dep in controls:
                    continue
                canon = aliases.get((replica, dep), (replica, dep))
                if canon[0] == replica and canon[1] in in_graph and ops_map[canon[1]].family not in _CONTROL_DEP_FAMILIES:
                    resolved.append(canon[1])
            data_deps[op.op_id] = tuple(resolved)
            for dep in resolved:
                consumers[dep].append(op.op_id)
        out_dt = {oid: _declared_op_output_dtype(op) for oid, (op, meta) in by_id.items()}

        for term_id, (term_op, _) in by_id.items():
            if consumers.get(term_id) or term_op.family not in (_CAST_LOWERING_FAMILIES | _PURE_VIEW_FAMILIES):
                continue
            chain: list[str] = []
            cur_id = term_id
            best: tuple[str, tuple[str, ...]] | None = None
            visited_chain: set[str] = set()
            while cur_id not in visited_chain:
                visited_chain.add(cur_id)
                cur_op, cur_meta = by_id[cur_id]
                if cur_op.family not in (_CAST_LOWERING_FAMILIES | _PURE_VIEW_FAMILIES):
                    break
                if (
                    cur_meta.rewrite.state_effect.value_or(False) or cur_op.execution.attention.cache_visible.value_or(False)
                    or cur_op.link_bytes or _has_lossy_conversion(cur_op)
                ):
                    break
                deps = data_deps.get(cur_id, ())
                if len(deps) != 1:
                    break
                if cur_id != term_id and consumers.get(cur_id) != [chain[-1]]:
                    break
                pred_id = deps[0]
                pred_op, _ = by_id[pred_id]
                if not _bijective_shape_match(cur_op, pred_op):
                    break
                c_out = out_dt[cur_id]
                c_in = _declared_op_input_dtype(cur_op, pred_id, out_dt[pred_id])
                if not c_out or not c_in:
                    break
                if cur_op.family in _PURE_VIEW_FAMILIES and c_in != c_out:
                    break
                chain.append(cur_id)
                src_dt = out_dt[pred_id]
                dst_dt = out_dt[term_id]
                has_cast = any(by_id[cid][0].family in _CAST_LOWERING_FAMILIES for cid in chain)
                intermediates = chain[1:]
                if (
                    has_cast and src_dt and src_dt == dst_dt
                    and all(out_dt[mid] in _LOSSLESS_WIDEN_TARGETS.get(src_dt, ()) for mid in intermediates)
                ):
                    best = (pred_id, tuple(chain))
                cur_id = pred_id
            if best is None:
                continue
            _, chosen_chain = best
            for cid in chosen_chain:
                contracted.add((replica, cid))
    return contracted


def build_dual_inputs_from_scenario(
    scenario: ResolvedScenario,
    *,
    region_summaries: tuple[FusedRegionSummary, ...] = (),
    primitive_table: PrimitiveTable | None = None,
    rate_mode: str = "engine_ceiling",
    applied: AppliedPlan | None = None,
    verify_summaries: bool = True,
    semantic_origin: ResolvedScenario | None = None,
) -> tuple[ResourceChoiceProgram, EventDagSpec, tuple[str, ...]]:
    """Build replica-preserving resource-choice and event-DAG dual lower-bound inputs.

    [Cohesive-Pipeline] Single-pass current-op dual demand, semantic-site specialization,
    unified interval-coverage cut, and separator-keyed causal event-DAG assembly.
    """
    if applied is not None and verify_summaries:
        _check_region_summary_bindings(scenario, applied, region_summaries, require_catalog=True)
    elif applied is None and not region_summaries:
        region_summaries = (scenario.region_summaries if isinstance(scenario, _ScenarioSummaries) else ())
    demands = _Demands(scenario, primitive_table, rate_mode)
    hoisted_sites = _proven_hoisted_sites(scenario, applied)
    operations, aliases = _semantic_ops(scenario, hoisted_sites=hoisted_sites)
    summaries = tuple(summary for summary in region_summaries if not _summary_is_aliased(summary, aliases))
    contractions = _scenario_contractions(scenario)
    placements = dict(_scenario_placements(scenario))
    op_meta_by_site = {(replica, op.op_id): (op, meta) for replica, op, meta in operations}
    op_meta_by_id: dict[str, list[_DeclaredOp]] = defaultdict(list)
    for _replica, op, meta in operations:
        op_meta_by_id[op.op_id].append((op, meta))
    work_summaries: list[FusedRegionSummary] = []
    grounded_mem: list[FusedRegionSummary] = []
    for summary in summaries:
        matched = _matched_summary_ops(summary, op_meta_by_site, op_meta_by_id)
        if not matched or not any(_op_has_scenario_compute_or_comm(op, meta) for op, meta in matched):
            work_summaries.append(summary)
        if not matched or any(_op_has_scenario_hbm_proof(op, meta) for op, meta in matched):
            grounded_mem.append(summary)
    covered = {
        (item.replica, item.pp_stage, op_id)
        for summary in work_summaries
        for item in summary.semantic_work
        for op_id in summary.op_ids
    }
    mem_covered, summary_writes_by_site = _summary_covered_sites(grounded_mem, op_meta_by_site, op_meta_by_id)

    dies_tuple = tuple(demands.devices)
    case_obj = _scenario_case(scenario)
    origin_case = _scenario_case(semantic_origin) or case_obj
    parallel_obj = (case_obj.runtime.parallel if case_obj is not None else None)
    tp_width = (int(parallel_obj.tp) * int(parallel_obj.pcp)) if parallel_obj is not None else 1
    pp_stages = int(parallel_obj.pp) if parallel_obj is not None else 1
    quant_plan = _scenario_quant(scenario) or _scenario_quant(semantic_origin)

    choice_sites, suppressed_ops, partial_adjustments = _extract_representation_choice_sites(
        operations,
        origin_case=origin_case,
        dies=dies_tuple,
        tp_width=tp_width,
        pp_stages=pp_stages,
        restrict_to_realized=True,
        is_global=False,
        covered=covered | mem_covered,
    )
    has_pp_p2p = any(op.family == "pp_p2p" for _, op, _ in operations)
    pp_log = _PpIntervalOwnershipLog() if has_pp_p2p else None
    defaults, derived_places = derive_default_obligations(
        scenario, demands, aliases, covered, _scenario_rank_ops,
        mem_covered=mem_covered, summary_writes_by_site=summary_writes_by_site, pp_log=pp_log,
        suppressed_ops=suppressed_ops, partial_adjustments=partial_adjustments,
    )
    if pp_log is not None:
        for summary in grounded_mem:
            if summary.op_ids:
                reps = {item.replica for item in summary.semantic_work} or {0}
                pp_log.mem_summaries.append((frozenset((r, oid) for r in reps for oid in summary.op_ids), summary))
        in_graph_sites = {(rep, op.op_id) for rep, op, _ in operations}
        for spec in contractions:
            if (spec.replica, spec.contraction_id) in in_graph_sites:
                pp_log.contractions.append((frozenset(((spec.replica, spec.contraction_id),)), spec))
    work_summaries.extend(defaults)
    memory_summaries = (*grounded_mem, *defaults)
    for die, coord in derived_places.items():
        placements.setdefault(die, coord)
    seen: set[tuple[int, int, int, str]] = set()

    def add_work(item: SemanticWorkItem, owners: frozenset[tuple[int, str]] = frozenset()) -> None:
        key = item.replica, item.pp_stage, item.die, item.work_id
        if key not in seen:
            seen.add(key)
            demands.add_site(_engine_modes(demands, item))
            if pp_log is not None and owners:
                pp_log.work_items.append((owners, item))

    for summary in work_summaries:
        s_reps = {item.replica for item in summary.semantic_work} or {0}
        s_owners = frozenset((r, oid) for r in s_reps for oid in summary.op_ids) if summary.op_ids else frozenset()
        for item in summary.semantic_work:
            add_work(item, s_owners)

    mat_ops = _collect_matrix_ops(
        operations, demands, dies_tuple, tp_width, pp_stages,
        quant_plan=quant_plan, suppressed_ops=suppressed_ops, partial_adjustments=partial_adjustments,
    )
    if pp_log is not None:
        for entry in mat_ops:
            pp_log.matrix_ops.append((frozenset(((entry[0], entry[3].op_id),)), entry))
    _memory_demands(
        demands, scenario, memory_summaries, placements, contractions,
        matrix_ops=mat_ops, choice_sites=choice_sites, pp_log=pp_log,
    )
    program, names = demands.program()
    pp_dag = _build_pp_causal_event_dag(
        demands, operations, aliases=aliases,
        dies=dies_tuple, tp_width=tp_width, pp_stages=pp_stages,
        interval_bound_fn=(
            (lambda r, st, die, owned, is_sep: pp_log.interval_owned_lower_bound_ns(
                demands, scenario, placements, r, st, die, owned,
                enforce_l2_floor=False, is_separator=is_sep,
            ))
            if pp_log is not None else None
        ),
    )
    if pp_dag is not None:
        return program, pp_dag, names
    has_work = any(w > 0 for w in program.global_work) or any(
        w > 0 for modes in program.site_modes for mode in modes for w in mode
    )
    anchors = len(operations) or len(memory_summaries)
    if not (has_work and anchors > 0):
        raise ModelingError("dual_cert_missing_certification_evidence")
    return program, EventDagSpec((0,) * anchors, ()), names


def _resolve_op_die(
    op: OpSpec, meta: _OpEvidence, replica: int, dies: tuple[int, ...], tp_width: int, pp_stages: int,
) -> tuple[int, int]:
    stage = int(op.stage)
    die_idx = (replica * pp_stages + stage) * tp_width
    default_die = dies[die_idx] if 0 <= die_idx < len(dies) else (dies[0] if dies else 0)
    die = meta.source_rank if meta.source_rank is not None and (not dies or meta.source_rank in dies) else default_die
    return stage, die


def _op_has_declared_output_dtype(op: OpSpec, meta: _OpEvidence) -> bool:
    return bool(
        op.dtype
        or op.precision_abi.present
        or op.quant.output_dtype.present
        or op.quant.output_format.present
        or op.ports.tensor_outputs
        or op.quant.activation_format.present
        or op.quant.input_format.present
    )


def _collect_matrix_ops(
    operations: list[_RankOp],
    demands: _Demands,
    dies: tuple[int, ...],
    tp_width: int,
    pp_stages: int,
    *,
    quant_plan: RuntimeQuantPlan | None=None,
    suppressed_ops: set[tuple[int, str]] | frozenset[tuple[int, str]] = frozenset(),
    partial_adjustments: Mapping[tuple[int, str], tuple[int, int, str | None, tuple[int, int, int] | None]] | None = None,
) -> tuple[_MatrixOp, ...]:
    del demands
    matmul_reps = {
        replica for replica, op, meta in operations
        if (replica, op.op_id) not in suppressed_ops and op.execution.lowering.program_kind.text_or("") == "matmul"
    }
    if not matmul_reps:
        return ()
    by_replica: dict[int, list[OpSpec]] = defaultdict(list)
    for replica, op, meta in operations:
        if replica in matmul_reps and (op.execution.lowering.program_kind.text_or("") == "matmul" or _op_has_declared_output_dtype(op, meta)):
            by_replica[replica].append(op)
    bindings_by_rep = {
        rep: bind_contraction_operands(ops, quant_plan=quant_plan)
        for rep, ops in by_replica.items()
    }
    adj_map = partial_adjustments or {}
    out: list[_MatrixOp] = []
    for replica, op, meta in operations:
        if (replica, op.op_id) in suppressed_ops or op.execution.lowering.program_kind.text_or("") != "matmul":
            continue
        stage, die = _resolve_op_die(op, meta, replica, dies, tp_width, pp_stages)
        eff_op = op
        bound = bindings_by_rep.get(replica, {}).get(op.op_id)
        adj = adj_map.get((replica, op.op_id))
        if adj is not None and adj[3] is not None:
            rem_m, rem_n, rem_k = adj[3]
            if rem_m <= 0 or rem_n <= 0 or rem_k <= 0:
                continue
            eff_op = replace(
                op,
                local_shape=(rem_m, rem_n, rem_k),
                flops=float(2 * rem_m * rem_n * rem_k),
            )
            if bound is not None:
                bind_a, bind_b = bound
                adj_b = bind_b.copy()
                adj_b["shape"] = (rem_n, rem_k)
                bound = (bind_a, adj_b)
        out.append((replica, stage, die, eff_op, meta, bound))
    return tuple(out)


class _PpIntervalOwnershipLog:
    """Per-occurrence demand provenance enforcing disjoint exclusive interval ownership."""

    def __init__(self) -> None:
        self.matrix_work: list[tuple[frozenset[tuple[int, str]], int, int, int, str, int]] = []
        self.vector_work: list[tuple[frozenset[tuple[int, str]], int, int, int, int]] = []
        self.work_items: list[tuple[frozenset[tuple[int, str]], SemanticWorkItem]] = []
        self.fixed_charges: list[tuple[frozenset[tuple[int, str]], tuple[int, int, int], str, int | Fraction, str]] = []
        self.sites: list[tuple[frozenset[tuple[int, str]], tuple[_DemandRow, ...]]] = []
        self.read_obs: list[tuple[frozenset[tuple[int, str]], TensorRangeObligation]] = []
        self.write_obs: list[tuple[frozenset[tuple[int, str]], TensorRangeObligation]] = []
        self.mem_summaries: list[tuple[frozenset[tuple[int, str]], FusedRegionSummary]] = []
        self.matrix_ops: list[tuple[frozenset[tuple[int, str]], _MatrixOp]] = []
        self.contractions: list[tuple[frozenset[tuple[int, str]], BilinearContractionSpec]] = []
        self._key_owners_built = False
        self._read_key_owners: dict[tuple[int, str, int], set[tuple[int, str]] | None] = {}
        self._write_key_owners: dict[tuple[int, str, int], set[tuple[int, str]] | None] = {}

    def _ensure_key_owners(self) -> None:
        if self._key_owners_built:
            return
        self._key_owners_built = True

        def _register(table: dict[tuple[int, str, int], set[tuple[int, str]] | None],
                      owners: frozenset[tuple[int, str]], ob: TensorRangeObligation) -> None:
            key = (ob.die, ob.allocation_id, ob.tensor_version)
            if not owners:
                table[key] = None
                return
            cur = table.get(key, set())
            if cur is None:
                return
            cur.update(owners)
            table[key] = cur

        for owners, ob in self.read_obs:
            _register(self._read_key_owners, owners, ob)
        for owners, ob in self.write_obs:
            _register(self._write_key_owners, owners, ob)
        for owners, summary in self.mem_summaries:
            for ob in summary.read_obligations:
                _register(self._read_key_owners, owners, ob)
            for ob in summary.write_obligations:
                _register(self._write_key_owners, owners, ob)

    def _ob_exclusively_owned(
        self,
        table: Mapping[tuple[int, str, int], set[tuple[int, str]] | None],
        ob: TensorRangeObligation,
        member_ops: frozenset[tuple[int, str]],
    ) -> bool:
        key_owners = table.get((ob.die, ob.allocation_id, ob.tensor_version))
        return key_owners is not None and bool(key_owners) and key_owners <= member_ops

    def interval_owned_lower_bound_ns(
        self,
        demands: _Demands,
        scenario: ResolvedScenario,
        placements: Mapping[int, tuple[int, int]],
        replica: int,
        stage: int,
        die: int,
        member_ops: frozenset[tuple[int, str]],
        *,
        enforce_l2_floor: bool,
        is_separator: bool = False,
    ) -> int:
        if not member_ops:
            return 0
        self._ensure_key_owners()
        sub = demands.clone_empty()
        if is_separator:
            for owners, scope, pipe, work, dt in self.fixed_charges:
                if owners and owners <= member_ops:
                    sub.charge(scope, pipe, work, dtype=dt)
            return sub.total_lower_bound_ns()

        sub_mat: dict[tuple[int, str], int] = defaultdict(int)
        sub_vec: dict[int, int] = defaultdict(int)
        for owners, rep, st, d_id, dt, flops in self.matrix_work:
            if rep == replica and st == stage and d_id == die and owners and owners <= member_ops:
                sub_mat[d_id, dt] += flops
        for owners, rep, st, d_id, ops_cnt in self.vector_work:
            if rep == replica and st == stage and d_id == die and owners and owners <= member_ops:
                sub_vec[d_id] += ops_cnt
        for (d_id, dt), flops in sub_mat.items():
            path = sub.paths.get(d_id)
            engines: tuple[MatrixEngine, ...] = ("cube", "aiv_simt") if path and path.simt_ub_carveout_bytes else ("cube",)
            sub.add_site(_engine_modes(sub, SemanticWorkItem(
                f"pp_mac:r{replica}.p{stage}.d{d_id}:{dt}", "matrix_mac", parse_dtype_code(dt), flops, engines,
                die=d_id, replica=replica, pp_stage=stage,
            )))
        for d_id, ops_cnt in sub_vec.items():
            path = sub.paths.get(d_id)
            engines = ("aiv_simd", "aiv_simt") if path and path.simt_ub_carveout_bytes else ("aiv_simd",)
            sub.add_site(_engine_modes(sub, SemanticWorkItem(
                f"pp_vec:r{replica}.p{stage}.d{d_id}", "vector_alu", DTypeCode.FP32, ops_cnt, engines,
                die=d_id, replica=replica, pp_stage=stage,
            )))
        for owners, item in self.work_items:
            if (item.replica, item.pp_stage, item.die) == (replica, stage, die) and owners and owners <= member_ops:
                sub.add_site(_engine_modes(sub, item))
        for owners, scope, pipe, work, dt in self.fixed_charges:
            if scope == (replica, stage, die) and owners and owners <= member_ops:
                sub.charge(scope, pipe, work, dtype=dt)
        for owners, modes in self.sites:
            if owners and owners <= member_ops:
                filtered = [
                    {k: v for k, v in mode.items() if (k[0], k[1], k[2]) == (replica, stage, die)}
                    for mode in modes
                ]
                if any(filtered):
                    sub.add_site(filtered, keep_site=True)
        sub_reads = tuple(
            ob for owners, ob in self.read_obs
            if ob.die == die and owners and owners <= member_ops
            and self._ob_exclusively_owned(self._read_key_owners, ob, member_ops)
        )
        sub_writes = tuple(
            ob for owners, ob in self.write_obs
            if ob.die == die and owners and owners <= member_ops
            and self._ob_exclusively_owned(self._write_key_owners, ob, member_ops)
        )
        sub_summaries = [
            summary for owners, summary in self.mem_summaries
            if owners and owners <= member_ops
            and all(ob.die == die and self._ob_exclusively_owned(self._read_key_owners, ob, member_ops)
                    for ob in summary.read_obligations)
            and all(ob.die == die and self._ob_exclusively_owned(self._write_key_owners, ob, member_ops)
                    for ob in summary.write_obligations)
        ]
        if sub_reads or sub_writes:
            sub_summaries.append(FusedRegionSummary(
                tier="K1",
                region_id=f"pp_owned:r{replica}.p{stage}.d{die}",
                op_ids=(),
                semantic_work=(),
                issued_cube_flops_by_dtype=(),
                vector_ops_by_pipe=(),
                comm_wire_bytes_by_link=(),
                stars_launch_count=0,
                aicpu_metadata_ms=Fraction(),
                sram_peaks_bytes=(),
                spec=EMPTY_SLOT,
            ).with_obligations(sub_reads, sub_writes))
        sub_mat_ops = tuple(
            entry for owners, entry in self.matrix_ops
            if (entry[0], entry[1], entry[2]) == (replica, stage, die) and owners and owners <= member_ops
        )
        sub_contractions = tuple(
            spec for owners, spec in self.contractions
            if (spec.replica, spec.pp_stage, spec.die) == (replica, stage, die) and owners and owners <= member_ops
        )
        if sub_summaries or sub_mat_ops or sub_contractions:
            _memory_demands(
                sub, scenario, tuple(sub_summaries), placements, sub_contractions,
                matrix_ops=sub_mat_ops, enforce_l2_floor=enforce_l2_floor,
            )
        return sub.stage_lower_bound_ns(replica, stage, die=die)


def _topo_sort_replica_ops(
    items: Sequence[_DeclaredOp],
    replica: int,
    aliases: Mapping[tuple[int, str], tuple[int, str]],
) -> tuple[list[str], dict[str, set[str]], dict[str, set[str]]] | None:
    """Build acyclic prerequisite DAG for one replica strictly from declared deps/ports/control edges."""
    in_graph = {op.op_id for op, _ in items}
    parents: dict[str, set[str]] = {oid: set() for oid in in_graph}
    children: dict[str, set[str]] = {oid: set() for oid in in_graph}
    for op, meta in items:
        for dep in _resolved_op_deps(op, meta):
            canon = aliases.get((replica, dep), (replica, dep))
            if canon[0] == replica and canon[1] in in_graph and canon[1] != op.op_id:
                parents[op.op_id].add(canon[1])
                children[canon[1]].add(op.op_id)
    indeg = {oid: len(ps) for oid, ps in parents.items()}
    ready = deque(op.op_id for op, _ in items if indeg[op.op_id] == 0)
    topo: list[str] = []
    while ready:
        cur = ready.popleft()
        topo.append(cur)
        for nxt in children[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
    if len(topo) != len(items):
        return None
    return topo, parents, children


def _split_weakly_connected(
    member_ids: Sequence[str],
    parents: Mapping[str, set[str]],
    children: Mapping[str, set[str]],
) -> list[tuple[str, ...]]:
    """Split a signature class into weakly connected components over induced DAG edges."""
    allowed = set(member_ids)
    visited: set[str] = set()
    components: list[tuple[str, ...]] = []
    for start in member_ids:
        if start in visited:
            continue
        comp: list[str] = []
        queue = deque((start,))
        visited.add(start)
        while queue:
            cur = queue.popleft()
            comp.append(cur)
            for nxt in (parents[cur] | children[cur]) & allowed:
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        components.append(tuple(comp))
    return components


def _build_replica_pp_dag_nodes(
    replica: int,
    items: Sequence[_DeclaredOp],
    aliases: Mapping[tuple[int, str], tuple[int, str]],
    *,
    dies: tuple[int, ...],
    tp_width: int,
    pp_stages: int,
    interval_bound_fn: _IntervalBound | None,
    quanta: list[int],
    edges: list[DagEdge],
    seen_edges: set[tuple[int, int]],
) -> None:
    """Append separator-keyed nodes and universal-quantifier edges for one replica."""
    graph = _topo_sort_replica_ops(items, replica, aliases)
    if graph is None:
        return
    topo, parents, children = graph
    by_id = {op.op_id: (op, meta) for op, meta in items}
    seps = [oid for oid in topo if by_id[oid][0].family == "pp_p2p"]
    if not seps:
        return
    sep_idx = {oid: idx for idx, oid in enumerate(seps)}
    p_strict: dict[str, int] = {}
    p_incl: dict[str, int] = {}
    anc_ops: dict[str, int] = {}
    op_bit = {oid: (1 << idx) for idx, oid in enumerate(topo)}
    for oid in topo:
        pmask = 0
        amask = 0
        for dep in parents[oid]:
            pmask |= p_incl[dep]
            amask |= anc_ops[dep] | op_bit[dep]
        p_strict[oid] = pmask
        p_incl[oid] = pmask | (1 << sep_idx[oid]) if oid in sep_idx else pmask
        anc_ops[oid] = amask
    s_strict: dict[str, int] = {}
    s_incl: dict[str, int] = {}
    for oid in reversed(topo):
        smask = 0
        for nxt in children[oid]:
            smask |= s_incl[nxt]
        s_strict[oid] = smask
        s_incl[oid] = smask | (1 << sep_idx[oid]) if oid in sep_idx else smask

    sep_node_ids: dict[int, int] = {}
    for idx, oid in enumerate(seps):
        op, meta = by_id[oid]
        st, die = _resolve_op_die(op, meta, replica, dies, tp_width, pp_stages)
        node_id = len(quanta)
        sep_node_ids[idx] = node_id
        q_ns = (
            interval_bound_fn(replica, st, die, frozenset(((replica, oid),)), True)
            if interval_bound_fn is not None else 0
        )
        quanta.append(q_ns)

    classes: dict[tuple[int, int, int, int], list[str]] = defaultdict(list)
    for oid in topo:
        if oid in sep_idx:
            continue
        op, meta = by_id[oid]
        if p_strict[oid] == 0 and s_strict[oid] == 0:
            continue
        st, die = _resolve_op_die(op, meta, replica, dies, tp_width, pp_stages)
        classes[st, die, p_strict[oid], s_strict[oid]].append(oid)

    intervals: list[tuple[int, int, int, tuple[str, ...], int]] = []
    for (st, die, pmask, smask), member_list in sorted(classes.items()):
        for comp in _split_weakly_connected(member_list, parents, children):
            node_id = len(quanta)
            members = frozenset((replica, oid) for oid in comp)
            q_ns = (
                interval_bound_fn(replica, st, die, members, False)
                if interval_bound_fn is not None else 0
            )
            quanta.append(q_ns)
            comp_mask = 0
            for oid in comp:
                comp_mask |= op_bit[oid]
            intervals.append((node_id, pmask, smask, comp, comp_mask))

    def _add_edge(src: int, dst: int) -> None:
        if src != dst and (src, dst) not in seen_edges:
            seen_edges.add((src, dst))
            edges.append(DagEdge(src, dst, 0))

    for i1 in range(len(seps)):
        for i2, oid2 in enumerate(seps):
            if i1 != i2 and ((p_strict[oid2] >> i1) & 1):
                _add_edge(sep_node_ids[i1], sep_node_ids[i2])
    for node_id, pmask, smask, _comp, _mask in intervals:
        for idx in range(len(seps)):
            if (pmask >> idx) & 1:
                _add_edge(sep_node_ids[idx], node_id)
            if (smask >> idx) & 1:
                _add_edge(node_id, sep_node_ids[idx])
    for idx_a, (node_a, _pa, sa, _ca, mask_a) in enumerate(intervals):
        for idx_b, (node_b, pb, _sb, comp_b, _mask_b) in enumerate(intervals):
            if idx_a == idx_b or (sa & pb):
                continue
            if all((anc_ops[oid_b] & mask_a) == mask_a for oid_b in comp_b):
                _add_edge(node_a, node_b)


def _build_pp_causal_event_dag(
    demands: _Demands,
    operations: list[_RankOp],
    *,
    aliases: Mapping[tuple[int, str], tuple[int, str]] | None = None,
    dies: tuple[int, ...] = (),
    tp_width: int = 1,
    pp_stages: int = 1,
    interval_bound_fn: _IntervalBound | None=None,
) -> EventDagSpec | None:
    """Build a separator-keyed PP causal ``EventDagSpec`` with universal-quantifier edges."""
    by_replica: dict[int, list[_DeclaredOp]] = defaultdict(list)
    for replica, op, meta in operations:
        by_replica[replica].append((op, meta))
    eff_dies = dies or tuple(demands.devices)
    alias_map = aliases or {}
    quanta: list[int] = []
    edges: list[DagEdge] = []
    seen_edges: set[tuple[int, int]] = set()
    for replica, items in sorted(by_replica.items()):
        _build_replica_pp_dag_nodes(
            replica, items, alias_map,
            dies=eff_dies, tp_width=tp_width, pp_stages=pp_stages,
            interval_bound_fn=interval_bound_fn,
            quanta=quanta, edges=edges, seen_edges=seen_edges,
        )
    if not edges and not any(q > 0 for q in quanta):
        return None
    dag = EventDagSpec(tuple(quanta), tuple(edges))
    return dag if _is_valid_acyclic_dag(dag) else None


def _charge_scoped_link_bytes(
    demands: _Demands,
    *,
    replica: int,
    stage: int,
    die: int,
    op: OpSpec | None,
    byte_count: int,
    link_work: dict[tuple[int, int, int], int],
    switch_work: dict[str, int],
    shared_link_work: dict[str, int],
    pp_log: _PpIntervalOwnershipLog | None = None,
    owners: frozenset[tuple[int, str]] = frozenset(),
) -> None:
    if byte_count <= 0:
        return
    if demands.engine_rate((replica, stage, die), "link_egress", "") > 0:
        link_work[replica, stage, die] += byte_count
        if pp_log is not None and owners:
            pp_log.fixed_charges.append((owners, (replica, stage, die), "link_egress", byte_count, ""))
    eligible = _eligible_links_for_op(demands, die, op) if op is not None else tuple(
        lnk for lnk in demands.links.values() if not lnk.members or die in lnk.members
    )
    sw_pipes = {_link_switch_pipe(lnk) for lnk in eligible}
    if len(eligible) >= 1 and len(sw_pipes) == 1:
        only_sw = next(iter(sw_pipes))
        if only_sw is not None:
            switch_work[only_sw] += byte_count
            if pp_log is not None and owners:
                pp_log.fixed_charges.append((owners, (0, 0, -1), only_sw, byte_count, ""))
    if len(eligible) == 1 and eligible[0].semantics not in {"per_pair", *_PORT_LINK_SEMANTICS}:
        pipe_name = f"link:{eligible[0].name}"
        shared_link_work[pipe_name] += byte_count
        if pp_log is not None and owners:
            pp_log.fixed_charges.append((owners, (0, 0, -1), pipe_name, byte_count, ""))


def _vector_rows_by_rank(op: OpSpec, ranks: tuple[int, ...], shape_rows: int) -> tuple[int, ...]:
    """Read per-rank row extents where the sharding contract owns every rank."""
    sharding = op.sharding
    if not sharding.group_rows or not sharding.group_ranks or len(sharding.group_ranks) != len(sharding.group_rows):
        return ()
    by_rank = dict(zip(sharding.group_ranks, sharding.group_rows, strict=True))
    if not set(ranks) <= by_rank.keys() or any(rows < 0 for rows in by_rank.values()):
        raise ModelingError(f"dual_vector_rank_rows_invalid:{op.op_id}")
    if sharding.rank_owned_rows.present and sharding.rank_owned_rows.value != shape_rows:
        return ()
    return tuple(by_rank[rank] for rank in ranks)


def _semantic_vector_operations(op: OpSpec) -> int:
    semantics = op.semantics.value if op.semantics.present else None
    if isinstance(semantics, VectorSemantics):
        return sum(term.operations for term in semantics.terms)
    if isinstance(semantics, NormPointwiseSemantics) and semantics.variance_reduction.present and op.local_shape:
        rows = prod(op.local_shape[:-1])
        return rows * max(0, op.local_shape[-1] - 1)
    return 0


def _global_vector_work(
    op: OpSpec, operations: int, *, die: int, ranks: tuple[int, ...], parallel: ParallelSpec | None,
) -> tuple[tuple[int, int], ...]:
    """Keep row-wise work on its owners, including uneven and replicated shards."""
    amount = Fraction(operations)
    if not op.local_shape or parallel is None or not ranks:
        return ((die, int(amount)),)
    shape_rows = prod(op.local_shape[:-1]) if len(op.local_shape) >= _MATRIX_2D_RANK else op.local_shape[0]
    if shape_rows <= 0:
        return ((die, int(amount)),)
    rows = _vector_rows_by_rank(op, ranks, shape_rows)
    if not rows:
        return ((die, int(amount)),)
    total_rows = sum(rows)
    if not total_rows:
        return ()
    demand_rows = shape_rows if (die in ranks and rows[ranks.index(die)] == shape_rows) else total_rows
    per_row = amount / demand_rows
    return tuple((rank, int(per_row * count)) for rank, count in zip(ranks, rows, strict=True) if count)


def _accumulate_op_compute(
    op: OpSpec,
    meta: _OpEvidence,
    *,
    demands: _Demands,
    replica: int,
    stage: int,
    die: int,
    dies: tuple[int, ...],
    tp_width: int,
    pp_stages: int,
    default_dt: str,
    matrix_policy: str,
    stage_devices_cache: dict[tuple[int, int], tuple[Device, ...]],
    matrix_work: dict[tuple[int, int, int, str], int],
    vector_work: dict[tuple[int, int, int], int],
    pp_log: _PpIntervalOwnershipLog | None = None,
    subtract_flops: int = 0,
    global_parallel: ParallelSpec | None = None,
) -> tuple[bool, bool]:
    resolved_op = op
    weight_fmt = str(op.quant.weight_format.text_or("") or (op.quant.weight_dtype.value.value if op.quant.weight_dtype.present else "")).strip().lower()
    if weight_fmt in PACKED_FP4_FORMATS and isinstance(op, OpSpec):
        sd_key = (replica, stage)
        stage_devices = stage_devices_cache.get(sd_key)
        if stage_devices is None:
            die_idx = (replica * pp_stages + stage) * tp_width
            stage_ranks = (
                dies[die_idx:die_idx + tp_width]
                if 0 <= die_idx < len(dies)
                else ((die,) if die in demands.devices else ())
            )
            stage_devices = tuple(demands.devices[r] for r in stage_ranks if r in demands.devices)
            stage_devices_cache[sd_key] = stage_devices
        resolved_op = _resolve_op_precision(op, stage_devices, matrix_policy)
    dtype = str(resolved_op.dtype or default_dt).strip()
    pairs = resolved_op.matrix_flops or ((dtype, resolved_op.flops),)
    has_matrix = has_vector = False
    owners = frozenset(((replica, op.op_id),)) if pp_log is not None else frozenset()
    rem_sub = max(0, int(subtract_flops))
    for dt, flops in pairs:
        if flops > 0:
            if not str(dt).strip():
                raise ModelingError(f"dual_obligations_dtype_missing:{op.op_id}")
            fl_int = int(flops)
            if rem_sub > 0:
                take = min(fl_int, rem_sub)
                fl_int -= take
                rem_sub -= take
            if fl_int > 0:
                matrix_work[replica, stage, die, str(dt)] += fl_int
                if pp_log is not None:
                    pp_log.matrix_work.append((owners, replica, stage, die, str(dt), fl_int))
                has_matrix = True
    if operations := _semantic_vector_operations(op):
        offset = (replica * pp_stages + stage) * tp_width
        rank_work = _global_vector_work(
            op, operations, die=die, ranks=dies[offset:offset + tp_width], parallel=global_parallel,
        )
        for rank, vec_ops in rank_work:
            if vec_ops <= 0:
                continue
            vector_work[replica, stage, rank] += vec_ops
            if pp_log is not None:
                pp_log.vector_work.append((owners, replica, stage, rank, vec_ops))
            has_vector = True
    return has_matrix, has_vector


def _speculative_recurrent_work_item(
    op: OpSpec,
    meta: _OpEvidence,
    *,
    replica: int,
    stage: int,
    die: int,
    default_dt: str,
    path: DatapathCapabilitySpec | None,
) -> SemanticWorkItem | None:
    """Model linear-attention recurrence as a lowering-invariant Cube/AIV choice site."""
    if op.family != "recurrent_scan" or path is None or int(path.aic_count) <= 0:
        return None
    kernels = op.execution.kernels
    kernel = _slot_entry(kernels.value.recurrent) if kernels.present else None
    raw_lengths = op.execution.attention.sequence_tokens or (kernel.lengths if kernel is not None else ())
    lengths = tuple(q for q in raw_lengths if q > 0)
    if not lengths:
        return None
    semantics = op.semantics.value if op.semantics.present else None
    recurrent = op.execution.recurrent
    if not isinstance(semantics, RecurrentSemantics):
        return None
    heads = semantics.v_heads_local
    dk = recurrent.dk.value_or(semantics.head_k_dim)
    dv = recurrent.dv.value_or(semantics.head_v_dim)
    if not (_positive_int(heads) and _positive_int(dk) and _positive_int(dv)):
        return None
    state_ops = 2 * sum(lengths) * int(heads) * int(dk) * int(dv)
    if state_ops <= 0:
        return None
    raw_dt = (op.dtype or default_dt).strip().lower()
    if not raw_dt:
        raise ModelingError(f"dual_obligations_dtype_missing:{op.op_id}")
    eff_dt = "bf16" if raw_dt in {"fp32", "float32"} else raw_dt
    engines: tuple[Literal["cube", "aiv_simd", "aiv_simt"], ...] = (
        ("cube", "aiv_simd", "aiv_simt") if path.simt_ub_carveout_bytes else ("cube", "aiv_simd")
    )
    return SemanticWorkItem(
        f"pre_rec:r{replica}.p{stage}.d{die}:{op.op_id}", "matrix_mac", parse_dtype_code(eff_dt), state_ops, engines,
        die=die, replica=replica, pp_stage=stage,
    )


class _DirectedTopology(Protocol):
    @property
    def machine(self) -> _TopologyGeometry: ...

    def ranks(self, replica: int, stage: int, /) -> Iterable[int]: ...


class _CollectiveReceiptPublisher(Protocol[_ReceiptRowValue]):
    def __call__(
        self, *, op_id: str, replica: int, stage: int, family: str,
        group_axis: str, group_size: int, source_ranks: frozenset[int] | None,
    ) -> Mapping[str, _ReceiptRowValue]: ...


def _scenario_topology(scenario: ResolvedScenario | None, demands: _Demands) -> _DirectedTopology | None:
    """Resolve physical ``Topology`` for directed obligation lowering when declared."""
    machine = _machine(scenario)
    if machine is None or not demands.links or not isinstance(machine, _TopologyGeometry):
        return None
    case_obj = _scenario_case(scenario)
    parallel = (case_obj.runtime.parallel if case_obj is not None else None)
    if parallel is None:
        if not _declares_transfer_channels(machine):
            return None
        parallel = ParallelSpec(tp=max(1, len(demands.devices)))
    if isinstance(machine, _TopologyPlacement):
        machine.validate_placement(parallel)
    return Topology(machine, parallel)


def _link_for_resource_name(demands: _Demands, res_name: str) -> tuple[str | None, Link | None]:
    """Match a canonical topology resource string back to its physical ``Link``."""
    text = str(res_name or "")
    if ":link:" in text:
        tail = text.split(":link:", 1)[1]
    elif text.startswith("link:"):
        tail = text[len("link:"):]
    else:
        return None, None
    best_name: str | None = None
    best_link: Link | None = None
    for lnk_name, lnk_spec in demands.links.items():
        if ((tail == lnk_name or tail.startswith(f"{lnk_name}:"))
                and (best_name is None or len(lnk_name) > len(best_name))):
            best_name = lnk_name
            best_link = lnk_spec
    return best_name, best_link


def _parse_pair_endpoints(res_name: str) -> tuple[int | None, int | None]:
    text = str(res_name or "")
    if ":pair:" in text:
        pair_part = text.rsplit(":pair:", 1)[1]
    elif ":pair" in text:
        pair_part = text.rsplit(":pair", 1)[1]
    elif text.startswith("pair:"):
        pair_part = text[len("pair:"):]
    else:
        return None, None
    pair_part = pair_part.split(":", 1)[0]
    sep = "->" if "->" in pair_part else (">" if ">" in pair_part else "")
    if not sep:
        return None, None
    left, right = pair_part.split(sep, 1)
    left = left[1:] if left.startswith("r") else left
    right = right[1:] if right.startswith("r") else right
    if left.isdigit() and right.isdigit():
        return int(left), int(right)
    return None, None


def _parse_port_rank(res_name: str) -> int | None:
    tokens = str(res_name or "").split(":")
    is_shared_port = "port" in tokens
    for token in tokens:
        if token.startswith("port") and len(token) > len("port") and token[len("port"):].isdigit():
            return int(token[len("port"):])
        if token.startswith("rank") and len(token) > len("rank") and token[len("rank"):].isdigit():
            return int(token[len("rank"):])
        if not is_shared_port and len(token) > 1 and token[0] == "r" and token[1:].isdigit():
            return int(token[1:])
    return None


def _directed_resource_ceiling_bps(
    demands: _Demands,
    res_name: str,
    entry: Mapping[str, _T],
    *,
    rank: int | None = None,
) -> Fraction:
    """Sound per-resource ceiling capacity (bytes/s) aligned with Engine physical rates."""
    raw_cap = _float_value(entry.get("capacity_bytes_per_ms", 0.0) or 0.0)
    raw_bpms = Fraction(str(raw_cap)) if raw_cap > 0.0 else Fraction(0)
    kind = str(entry.get("kind") or "")
    if kind in {"switch", "die_injection"}:
        return MS_PER_SECOND * raw_bpms if raw_bpms > 0 else Fraction(0)
    _, lnk = _link_for_resource_name(demands, res_name)
    if lnk is None:
        return MS_PER_SECOND * raw_bpms if raw_bpms > 0 else Fraction(0)
    peak_bpms = Fraction(lnk.effective_peak_capacity_bytes_per_ms or 0.0)
    ep_rates_raw = lnk.endpoint_rates or ()
    if rank is not None and ep_rates_raw:
        ep_rates = [Fraction(r) for r_id, r in ep_rates_raw if int(r_id) == int(rank) and float(r) > 0.0]
        if ep_rates:
            peak_bpms = min(peak_bpms, max(ep_rates)) if lnk.semantics == "per_pair" else max(ep_rates)
    sw_cap = _slot_entry(lnk.switch_capacity_bytes_per_ms)
    if sw_cap is not None and float(sw_cap) > 0.0:
        peak_bpms = min(peak_bpms, Fraction(sw_cap))
    eff_bpms = max(raw_bpms, peak_bpms)
    return MS_PER_SECOND * eff_bpms if eff_bpms > 0 else Fraction(0)


def _mc2_dedup_key(replica: int, op: OpSpec, meta: _OpEvidence) -> tuple[int, int, str] | None:
    """Identify MC2 dispatch/combine phase key so fused protocol+transport bill 1x."""
    if op.family not in _MC2_DEDUP_FAMILIES:
        return None
    phase = meta.transport.mc2_phase
    mc2_phase = _slot_entry(phase.value.kind) if phase.present else None
    if mc2_phase not in {"dispatch", "combine"}:
        return None
    return (int(replica), int(op.layer), mc2_phase)


def _prefer_reshard_action(
    projected: ReshardAction | None,
    from_region: ReshardAction | None,
) -> ReshardAction | None:
    if projected is None:
        return from_region
    if from_region is None:
        return projected
    if from_region.directed_peer_bytes and not projected.directed_peer_bytes:
        return from_region
    if projected.directed_peer_bytes and not from_region.directed_peer_bytes:
        return projected
    if from_region.directional_bytes_per_rank > projected.directional_bytes_per_rank:
        return from_region
    return projected


def _project_reshard_actions_by_occ(
    entries: Sequence[_RankOp],
    *,
    parallel: ParallelSpec | None,
    dies: tuple[int, ...],
    tp_width: int,
    pp_stages: int,
) -> dict[OpOccurrence, ReshardAction]:
    """Project per-occurrence ``ReshardAction``s using each occurrence's physical die rank."""
    if parallel is None:
        return {}
    by_die_group: dict[tuple[int, int, int], list[OpSpec]] = defaultdict(list)
    for replica, op, meta in entries:
        stage, die = _resolve_op_die(op, meta, replica, dies, tp_width, pp_stages)
        by_die_group[(replica, stage, die)].append(op)
    out: dict[OpOccurrence, ReshardAction] = {}
    for (replica, stage, die), ops in by_die_group.items():
        actions = project_rank_reshard_actions(ops, parallel=parallel, source_rank=die)
        for op in ops:
            act = actions.get(op.op_id)
            if act is not None:
                out[OpOccurrence(replica=replica, stage=stage, rank=EMPTY_SLOT if die is None else Slot.of(die), op_id=op.op_id)] = act
    return out


def _action_belongs_to_replica(
    action: ReshardAction,
    replica: int,
    stage: int,
    topology: _DirectedTopology | None,
    replicas: Sequence[int],
) -> bool:
    """True when ``action``'s participant ranks cover this replica (or belong to no other replica)."""
    if not action.group_ranks or topology is None or len(replicas) <= 1:
        return True
    act_ranks = {int(r) for r in action.group_ranks}
    stage_ranks = {int(r) for r in topology.ranks(replica, stage)}
    if not stage_ranks or not act_ranks.isdisjoint(stage_ranks):
        return True
    for other_rep in replicas:
        if other_rep == replica:
            continue
        other_ranks = {int(r) for r in topology.ranks(other_rep, stage)}
        if not act_ranks.isdisjoint(other_ranks):
            return False
    return True


def _select_region_reshard(
    actions: Sequence[ReshardAction],
    occ: OpOccurrence,
    topology: _DirectedTopology | None,
    replicas: Sequence[int],
) -> ReshardAction | None:
    """Select the region ``ReshardAction`` matching full ``OpOccurrence`` coordinates."""
    if not actions:
        return None
    stage_ranks = (
        {int(r) for r in topology.ranks(occ.replica, occ.stage)}
        if topology is not None
        else ({int(occ.rank.value)} if occ.rank.present else set())
    )
    fallback_generic: ReshardAction | None = None
    for act in actions:
        if act.source_stage.present and act.source_stage.value != int(occ.stage):
            continue
        if act.group_ranks:
            act_ranks = {int(r) for r in act.group_ranks}
            if (occ.rank.present and int(occ.rank.value) in act_ranks) or (
                stage_ranks and not act_ranks.isdisjoint(stage_ranks)
            ):
                return act
        elif fallback_generic is None:
            fallback_generic = act
    if fallback_generic is not None:
        return fallback_generic
    if len(actions) == 1 and _action_belongs_to_replica(actions[0], occ.replica, occ.stage, topology, replicas):
        return actions[0]
    return None


def _resolve_directed_source_filter(
    topology: _DirectedTopology,
    occ: OpOccurrence,
    op_occurrences_by_stage_id: Mapping[tuple[int, str], set[OpOccurrence]],
    action: ReshardAction | None,
    plan_ranks: Collection[int],
) -> frozenset[int] | None:
    """Preserve full physical invocation receipts when all ranks are present; else scope to stage."""
    stage_ranks = tuple(int(r) for r in topology.ranks(occ.replica, occ.stage))
    if not stage_ranks:
        return None
    if action is not None and action.directed_peer_bytes:
        return None
    if plan_ranks and set(plan_ranks) <= set(stage_ranks):
        return None
    present_ranks: set[int] = set()
    for peer_occ in op_occurrences_by_stage_id.get((occ.stage, occ.op_id), ()):
        present_ranks.update(int(r) for r in topology.ranks(peer_occ.replica, peer_occ.stage))
    if plan_ranks and set(plan_ranks) <= present_ranks:
        return None
    return frozenset(stage_ranks)


def _record_directed_pipe(
    demands: _Demands,
    pipe_name: str,
    b_val: Fraction,
    rate_bps: Fraction,
    *,
    directed_work: dict[str, Fraction],
    directed_rates: dict[str, Fraction],
    pp_log: _PpIntervalOwnershipLog | None = None,
    owners: frozenset[tuple[int, str]] = frozenset(),
) -> None:
    if b_val <= 0 or rate_bps <= 0:
        return
    directed_work[pipe_name] += b_val
    prev = directed_rates.get(pipe_name)
    if prev is None or rate_bps > prev:
        directed_rates[pipe_name] = rate_bps
    demands.register_directed_rate(pipe_name, directed_rates[pipe_name])
    if pp_log is not None and owners:
        pp_log.fixed_charges.append((owners, (0, 0, -1), pipe_name, b_val, ""))


def _link_members_set(link: Link | None, all_ranks: frozenset[int]) -> frozenset[int]:
    members = (link.members if link is not None else ()) or ()
    return frozenset(int(r) for r in members) if members else all_ranks


def _has_alternate_path(
    links: Mapping[str, Link],
    all_ranks: frozenset[int],
    src: int,
    dst: int,
    *,
    excluded_link: str | None = None,
    excluded_pair: tuple[str, int, int] | None = None,
    excluded_switch: str | None = None,
) -> bool:
    """True when ``src`` can reach ``dst`` after removing the specified link/pair/switch."""
    if src == dst:
        return True
    visited = {src}
    queue = deque([src])
    while queue:
        cur = queue.popleft()
        for lnk_name, lnk in links.items():
            if excluded_link is not None and lnk_name == excluded_link:
                continue
            if excluded_switch is not None and _trimmed_label(lnk.switch_id) == excluded_switch:
                continue
            members = _link_members_set(lnk, all_ranks)
            if cur not in members:
                continue
            for nxt in members:
                if nxt == cur or nxt in visited:
                    continue
                if excluded_pair is not None and lnk_name == excluded_pair[0] and {cur, nxt} == {excluded_pair[1], excluded_pair[2]}:
                    continue
                if nxt == dst:
                    return True
                visited.add(nxt)
                queue.append(nxt)
    return False


def _local_relay_component(
    links: Mapping[str, Link],
    all_ranks: frozenset[int],
    start_rank: int,
    *,
    excluded_link: str,
) -> frozenset[int]:
    """Return all ranks reachable from ``start_rank`` without traversing ``excluded_link``."""
    visited = {start_rank}
    queue = deque([start_rank])
    while queue:
        cur = queue.popleft()
        for lnk_name, lnk in links.items():
            if lnk_name == excluded_link:
                continue
            members = _link_members_set(lnk, all_ranks)
            if cur not in members:
                continue
            for nxt in members:
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
    return frozenset(visited)


def _node_local_relay_ranks(
    links: Mapping[str, Link],
    all_ranks: frozenset[int],
    start_rank: int,
    node_id: int,
    rpn: int,
) -> frozenset[int]:
    """Return ranks on ``node_id`` reachable from ``start_rank`` over intra-node links."""
    node_ranks = frozenset(r for r in all_ranks if r // rpn == node_id)
    if len(node_ranks) <= 1:
        return frozenset({start_rank})
    visited = {start_rank}
    queue = deque([start_rank])
    while queue:
        cur = queue.popleft()
        for lnk in links.values():
            members = _link_members_set(lnk, all_ranks)
            if cur not in members:
                continue
            for nxt in members:
                if nxt in node_ranks and nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
    return frozenset(visited)


def _switch_is_unavoidable_cut(
    links: Mapping[str, Link],
    all_ranks: frozenset[int],
    lnk_name: str | None,
    lnk_spec: Link | None,
    group_ranks: tuple[int, ...],
) -> bool:
    """True only when removing the switch disconnects at least one pair in ``group_ranks``."""
    if not links:
        return True
    sw_id = _trimmed_label(lnk_spec.switch_id) if lnk_spec is not None else ""
    if not sw_id and lnk_name is None:
        return False
    ranks = tuple({rank: None for rank in group_ranks}) if group_ranks else tuple(sorted(all_ranks))
    if len(ranks) < _PAIR_LEN:
        return False
    anchor = ranks[0]
    return any(
        not _has_alternate_path(
            links, all_ranks, anchor, peer,
            excluded_switch=(sw_id or None),
            excluded_link=(None if sw_id else lnk_name),
        )
        for peer in ranks[1:]
    )


def _accumulate_directed_obligations(
    demands: _Demands,
    topology: _DirectedTopology,
    obs: Mapping[str, _T],
    *,
    action: ReshardAction | None,
    is_global: bool,
    directed_work: dict[str, Fraction],
    directed_rates: dict[str, Fraction],
    pair_rail_bytes: dict[tuple[str, int, str], Fraction],
    pair_rail_peers: dict[tuple[str, int, str], set[int]],
    pair_rail_unit_bps: dict[tuple[str, int, str], Fraction],
    pp_log: _PpIntervalOwnershipLog | None = None,
    owners: frozenset[tuple[int, str]] = frozenset(),
) -> bool:
    """[Cohesive-Pipeline] Accumulate sound directed pair/port/die/switch constraints from canonical receipts."""
    resources = obs.get("resources")
    if not _transport_mapping(resources) or not resources:
        return False
    if is_global and action is not None and not action.irreducible:
        return False
    byte_key = "payload_bytes" if is_global else "wire_bytes"
    coll = str(obs.get("collective") or (action.kind if action is not None else "") or "").strip().lower()
    has_explicit_peers = bool(action is not None and action.directed_peer_bytes)
    rpn = max(1, int(topology.machine.ranks_per_node or 1))
    raw_participants = (
        obs.get("participants")
        or obs.get("ranks")
        or obs.get("group")
        or tuple(r for grp in _transport_items(obs.get("groups") or ()) for r in _transport_items(grp))
    )
    group_ranks = tuple(_int_value(r) for r in _transport_items(raw_participants))
    all_ranks = frozenset(int(r) for r in demands.devices) | frozenset(group_ranks)
    charged_any = False

    for res_name in sorted(resources):
        entry = resources[res_name]
        if not _transport_mapping(entry):
            continue
        if is_global and bool(entry.get("route_specific")):
            continue
        raw_b = _float_value(entry.get(byte_key, 0.0) or 0.0)
        if raw_b <= 0.0:
            continue
        b_val = Fraction(str(raw_b))
        kind = str(entry.get("kind") or "")

        if kind == "pair":
            src_r, dst_r = _parse_pair_endpoints(res_name)
            lnk_name, lnk_spec = _link_for_resource_name(demands, res_name)
            unit_bps = _directed_resource_ceiling_bps(demands, res_name, entry)
            if unit_bps <= 0:
                continue
            if (
                lnk_spec is not None
                and lnk_spec.semantics == "per_pair"
                and lnk_name is not None
                and src_r is not None
                and dst_r is not None
            ):
                allow_rail = (
                    not is_global
                    or not _has_alternate_path(demands.links, all_ranks, src_r, dst_r, excluded_link=lnk_name)
                )
                if allow_rail:
                    for r_id, peer_id, direction in ((src_r, dst_r, "tx"), (dst_r, src_r, "rx")):
                        pkey = (lnk_name, r_id, direction)
                        pair_rail_bytes[pkey] += b_val
                        pair_rail_peers[pkey].add(peer_id)
                        prev_u = pair_rail_unit_bps.get(pkey)
                        if prev_u is None or unit_bps > prev_u:
                            pair_rail_unit_bps[pkey] = unit_bps
                    charged_any = True
                pair_is_bridge = (
                    not is_global
                    or not _has_alternate_path(
                        demands.links, all_ranks, src_r, dst_r, excluded_pair=(lnk_name, src_r, dst_r),
                    )
                )
                if (has_explicit_peers or coll in {"pp_p2p", "p2p"}) and pair_is_bridge:
                    _record_directed_pipe(
                        demands, f"{_DIRECTED_TRANSPORT_PIPE_PREFIX}{res_name}", b_val, unit_bps,
                        directed_work=directed_work, directed_rates=directed_rates,
                        pp_log=pp_log, owners=owners,
                    )
                    charged_any = True
                continue
            if is_global and src_r is not None and dst_r is not None and _has_alternate_path(
                demands.links, all_ranks, src_r, dst_r,
                excluded_pair=(lnk_name or "", src_r, dst_r) if lnk_name else None,
                excluded_link=(None if lnk_name else res_name),
            ):
                continue
            _record_directed_pipe(
                demands, f"{_DIRECTED_TRANSPORT_PIPE_PREFIX}{res_name}", b_val, unit_bps,
                directed_work=directed_work, directed_rates=directed_rates,
                pp_log=pp_log, owners=owners,
            )
            charged_any = True
            continue

        if kind in {"tx_port", "rx_port"}:
            port_rank = _parse_port_rank(res_name)
            port_bps = _directed_resource_ceiling_bps(demands, res_name, entry, rank=port_rank)
            if port_bps <= 0:
                continue
            if is_global and str(entry.get("scope") or "") == "cross_node" and port_rank is not None:
                node_id = port_rank // rpn
                relay_ranks = _node_local_relay_ranks(demands.links, all_ranks, port_rank, node_id, rpn)
                if len(relay_ranks) > 1:
                    pipe = f"{_DIRECTED_TRANSPORT_PIPE_PREFIX}node_cut:{entry.get('channel') or 'inter'}:n{node_id}:{kind}"
                    _record_directed_pipe(
                        demands, pipe, b_val, port_bps * len(relay_ranks),
                        directed_work=directed_work, directed_rates=directed_rates,
                        pp_log=pp_log, owners=owners,
                    )
                else:
                    _record_directed_pipe(
                        demands, f"{_DIRECTED_TRANSPORT_PIPE_PREFIX}{res_name}", b_val, port_bps,
                        directed_work=directed_work, directed_rates=directed_rates,
                        pp_log=pp_log, owners=owners,
                    )
                charged_any = True
                continue
            if is_global and port_rank is not None and demands.links:
                lnk_name, lnk_spec = _link_for_resource_name(demands, res_name)
                if lnk_name is None:
                    continue
                comp = _local_relay_component(demands.links, all_ranks, port_rank, excluded_link=lnk_name)
                peers = tuple(r for r in group_ranks if r != port_rank)
                if peers and all(p in comp for p in peers):
                    continue
                if len(comp) > 1:
                    lnk_members = _link_members_set(lnk_spec, all_ranks)
                    comp_ports = sum(1 for r in comp if r in lnk_members)
                    if comp_ports <= 0:
                        continue
                    pipe = f"{_DIRECTED_TRANSPORT_PIPE_PREFIX}comp_cut:{lnk_name}:c{min(comp)}:{kind}"
                    _record_directed_pipe(
                        demands, pipe, b_val, port_bps * comp_ports,
                        directed_work=directed_work, directed_rates=directed_rates,
                        pp_log=pp_log, owners=owners,
                    )
                    charged_any = True
                    continue
            _record_directed_pipe(
                demands, f"{_DIRECTED_TRANSPORT_PIPE_PREFIX}{res_name}", b_val, port_bps,
                directed_work=directed_work, directed_rates=directed_rates,
                pp_log=pp_log, owners=owners,
            )
            charged_any = True
            continue

        if kind == "switch" and is_global:
            lnk_name, lnk_spec = _link_for_resource_name(demands, res_name)
            if not _switch_is_unavoidable_cut(demands.links, all_ranks, lnk_name, lnk_spec, group_ranks):
                continue

        cap_bps = _directed_resource_ceiling_bps(demands, res_name, entry)
        if cap_bps > 0:
            _record_directed_pipe(
                demands, f"{_DIRECTED_TRANSPORT_PIPE_PREFIX}{res_name}", b_val, cap_bps,
                directed_work=directed_work, directed_rates=directed_rates,
                pp_log=pp_log, owners=owners,
            )
            charged_any = True
    return charged_any


def _flush_directed_obligations(
    demands: _Demands,
    directed_work: Mapping[str, Fraction],
    directed_rates: Mapping[str, Fraction],
    pair_rail_bytes: Mapping[tuple[str, int, str], Fraction],
    pair_rail_peers: Mapping[tuple[str, int, str], set[int]],
    pair_rail_unit_bps: Mapping[tuple[str, int, str], Fraction],
    *,
    is_global: bool = False,
) -> None:
    """Commit accumulated directed pair/port/die/switch obligations into ``_Demands``."""
    for (lnk_name, rank, direction), total_b in sorted(pair_rail_bytes.items()):
        if total_b <= 0:
            continue
        unit_bps = pair_rail_unit_bps.get((lnk_name, rank, direction), Fraction(0))
        if unit_bps <= 0:
            continue
        peers_cnt = max(1, len(pair_rail_peers.get((lnk_name, rank, direction), ())))
        lnk_spec = demands.links.get(lnk_name)
        if lnk_spec is not None and lnk_spec.members:
            phys_peers = max(1, sum(1 for r in lnk_spec.members if int(r) != int(rank)))
            peers_cnt = phys_peers if is_global else min(peers_cnt, phys_peers)
        elif is_global and len(demands.devices) > 1:
            peers_cnt = max(peers_cnt, len(demands.devices) - 1)
        rail_bps = unit_bps * peers_cnt
        if lnk_spec is not None:
            ep_rates = [
                MS_PER_SECOND * Fraction(r)
                for r_id, r in (lnk_spec.endpoint_rates or ())
                if int(r_id) == int(rank) and float(r) > 0.0
            ]
            if ep_rates:
                rail_bps = min(rail_bps, max(ep_rates))
            sw_cap = _slot_entry(lnk_spec.switch_capacity_bytes_per_ms)
            if sw_cap is not None and float(sw_cap) > 0.0:
                rail_bps = min(rail_bps, MS_PER_SECOND * Fraction(sw_cap))
        pipe_name = f"{_DIRECTED_TRANSPORT_PIPE_PREFIX}pair_rail:{lnk_name}:r{rank}:{direction}"
        demands.register_directed_rate(pipe_name, rail_bps)
        demands.charge((0, 0, -1), pipe_name, total_b)

    for pipe_name, total_b in sorted(directed_work.items()):
        rate_bps = directed_rates.get(pipe_name, Fraction(0))
        if total_b > 0 and rate_bps > 0:
            demands.register_directed_rate(pipe_name, rate_bps)
            demands.charge((0, 0, -1), pipe_name, total_b)


def _consume_transport_receipt_for_dual(
    demands: _Demands,
    topology: _DirectedTopology,
    ranks: Collection[int],
    group_axis: str,
    group_size: int,
    publish_receipt: _CollectiveReceiptPublisher[_T],
    *,
    occ: OpOccurrence,
    family: str,
    action: ReshardAction | None,
    op_occurrences_by_stage_id: Mapping[tuple[int, str], set[OpOccurrence]],
    seen_invocations: set[str],
    is_global: bool,
    prepublished_receipt: Mapping[str, _T] | None,
    require_positive: bool,
    directed_work: dict[str, Fraction],
    directed_rates: dict[str, Fraction],
    pair_rail_bytes: dict[tuple[str, int, str], Fraction],
    pair_rail_peers: dict[tuple[str, int, str], set[int]],
    pair_rail_unit_bps: dict[tuple[str, int, str], Fraction],
    pp_log: _PpIntervalOwnershipLog | None = None,
    owners: frozenset[tuple[int, str]] = frozenset(),
) -> bool:
    """Consume canonical evaluated transport receipt one-way with physical invocation dedup."""
    src_filter = _resolve_directed_source_filter(
        topology, occ, op_occurrences_by_stage_id, action, ranks,
    )
    raw_receipt = (
        prepublished_receipt
        if src_filter is None and isinstance(prepublished_receipt, Mapping)
        else publish_receipt(
            op_id=occ.op_id,
            replica=occ.replica,
            stage=occ.stage,
            family=family,
            group_axis=(action.group_axis if action is not None else group_axis),
            group_size=group_size,
            source_ranks=src_filter,
        )
    )
    if require_positive and not (raw_receipt.get("resources") and _float_value(raw_receipt.get("total_wire_bytes", 0.0)) > 0.0):
        raise ModelingError(f"reshard_transport_receipt_empty:{occ.op_id}:{_slot_entry(occ.rank)}")
    if src_filter is None:
        inv_id = str(raw_receipt.get("invocation_id") or "").strip()
        if inv_id:
            if inv_id in seen_invocations:
                return True
            seen_invocations.add(inv_id)
    return _accumulate_directed_obligations(
        demands, topology, raw_receipt, action=action, is_global=is_global,
        directed_work=directed_work, directed_rates=directed_rates,
        pair_rail_bytes=pair_rail_bytes, pair_rail_peers=pair_rail_peers,
        pair_rail_unit_bps=pair_rail_unit_bps, pp_log=pp_log, owners=owners,
    )


def comm_dtype_shrink_eligible(
    source: PortRef, target: PortRef, shape: tuple[int, ...],
    *, wire_dtype: str, quant_format: QuantFormatSpec,
) -> bool:
    """The same already-quantized value and scales must survive the wire repack."""
    if (
        source != target or not source.scale_port_id or not source.producer_occ_id
        or source.quant_format_id != quant_format.format_id or not quant_format.scale_elem_bits
        or not shape or any(extent <= 0 for extent in shape)
        or (source.slice_extent and source.slice_extent != shape)
    ):
        return False
    if source.slice_offset and quant_format.group_shape:
        group_rows, group_cols = quant_format.group_shape
        if (
            len(source.slice_offset) != len(shape)
            or any(offset % group_rows if group_rows > 0 else offset for offset in source.slice_offset[:-1])
            or (source.slice_offset[-1] % group_cols if group_cols > 0 else source.slice_offset[-1])
        ):
            return False
    strides = source.strides
    if strides and (
        len(strides) != len(shape) or strides[-1] != 1
        or any(strides[i] != strides[i + 1] * shape[i + 1] for i in range(len(shape) - 1))
    ):
        return False
    payload, scales, transform = quant_format.physical_bytes(shape)
    expanded_bits = prod(shape) * _elem_bits_for_dtype(wire_dtype)
    expanded_bytes = (expanded_bits + _BITS_PER_BYTE - 1) // _BITS_PER_BYTE
    return payload + scales > 0 and payload + scales + transform < expanded_bytes


def _layout_gather_action(action: ReshardAction) -> bool:
    return action.kind in _LAYOUT_GATHER_FAMILIES and not (action.directed_peer_bytes or action.peer_matrix_bytes)


def _relax_layout_gather(op: OpSpec, meta: _OpEvidence) -> bool:
    return (
        op.family in _LAYOUT_GATHER_FAMILIES | _LAYOUT_GATHER_COMPUTE_FAMILIES
        and not op.sharding.peer_traffic.present
        and not op.execution.attention.cache_visible.value_or(False)
    )


def _charge_op_directed_comm(
    demands: _Demands,
    topology: _DirectedTopology | None,
    op: OpSpec,
    meta: _OpEvidence,
    *,
    occ: OpOccurrence,
    action: ReshardAction | None,
    op_occurrences_by_stage_id: Mapping[tuple[int, str], set[OpOccurrence]],
    seen_invocations: set[str],
    is_global: bool,
    link_work: dict[tuple[int, int, int], int],
    switch_work: dict[str, int],
    shared_link_work: dict[str, int],
    directed_work: dict[str, Fraction],
    directed_rates: dict[str, Fraction],
    pair_rail_bytes: dict[tuple[str, int, str], Fraction],
    pair_rail_peers: dict[tuple[str, int, str], set[int]],
    pair_rail_unit_bps: dict[tuple[str, int, str], Fraction],
    relax_layout_gather: bool = False,
    pp_log: _PpIntervalOwnershipLog | None = None,
    owners: frozenset[tuple[int, str]] = frozenset(),
) -> bool:
    """Charge one op occurrence's directed transport obligations (1x per invocation)."""
    if op.family == "barrier" or (relax_layout_gather and (action is None or _layout_gather_action(action))):
        return False
    replica = occ.replica
    stage = occ.stage
    die = int(occ.rank.value) if occ.rank.present else 0
    receipt = None
    plan = None
    if op.execution.moe.megamoe_geometry.present:
        if not isinstance(topology, Topology) or not occ.rank.present:
            raise ModelingError(f"megamoe_transport_placement_required:{op.op_id}")
        projected = project_directed_transport_obligations(
            (op,), topology=topology, replica=replica, source_rank=die,
        )
        rec = projected.get(op.op_id)
        if rec is None or rec["reshard"] is None or rec["plan"] is None or rec["receipt"] is None:
            raise ModelingError(f"megamoe_transport_receipt_required:{op.op_id}")
        action, plan, receipt = rec["reshard"], rec["plan"], rec["receipt"]
    elif action is not None:
        if not action.irreducible or not (action.directional_bytes_per_rank > 0 or action.directed_peer_bytes):
            return False
        if not isinstance(topology, Topology) or not occ.rank.present:
            raise ModelingError(f"reshard_transport_placement_required:{op.op_id}")
        collective = meta.transport.collective.value_or(_EMPTY_COLLECTIVE)
        sharding = op.sharding
        plan = build_band_collective_plan_from_reshard(
            topology, action, replica=replica, stage=stage, dtype=op.dtype or None,
            expansion_mode=_slot_entry(collective.hccl_expansion_mode),
            collective_algorithm=collective.protocol.value.algorithm if collective.protocol.present else None,
            metadata={
                key: value.value for key, value in (
                    ("local_tp_width", sharding.local_tp_width), ("local_tp_stride", sharding.local_tp_stride),
                    ("comm_group_size", sharding.comm_group_size),
                ) if value.present
            },
        )
        if plan is None:
            raise ModelingError(f"reshard_transport_receipt_required:{op.op_id}")

    if action is not None:
        assert topology is not None and plan is not None
        egress_b = action.directed_bytes_from(die)
        _consume_transport_receipt_for_dual(
            demands, topology, plan.ranks, plan.group_axis, plan.resolved_group_size,
            partial(publish_evaluated_transport_receipt, plan),
            occ=occ, family=op.family, action=action,
            op_occurrences_by_stage_id=op_occurrences_by_stage_id,
            seen_invocations=seen_invocations, is_global=is_global,
            prepublished_receipt=receipt, require_positive=egress_b > 0,
            directed_work=directed_work, directed_rates=directed_rates,
            pair_rail_bytes=pair_rail_bytes, pair_rail_peers=pair_rail_peers,
            pair_rail_unit_bps=pair_rail_unit_bps, pp_log=pp_log, owners=owners,
        )
        if egress_b > 0:
            _charge_scoped_link_bytes(
                demands, replica=replica, stage=stage, die=die, op=op, byte_count=egress_b,
                link_work=link_work, switch_work=switch_work, shared_link_work=shared_link_work,
                pp_log=pp_log, owners=owners,
            )
        return True

    lb = int(op.link_bytes or 0)
    if lb <= 0:
        return False
    _charge_scoped_link_bytes(
        demands, replica=replica, stage=stage, die=die, op=op, byte_count=lb,
        link_work=link_work, switch_work=switch_work, shared_link_work=shared_link_work,
        pp_log=pp_log, owners=owners,
    )
    return demands.engine_rate((replica, stage, die), "link_egress", "") > 0


def _charge_global_comm_demands(
    demands: _Demands,
    *,
    scenario: ResolvedScenario | None=None,
    regions: tuple[SemanticRegion, ...],
    replicas: tuple[int, ...],
    ordered_sites: list[_RankOp],
    op_by_site: Mapping[tuple[int, str], _DeclaredOp],
    aliases: Mapping[tuple[int, str], tuple[int, str]],
    relaxable_gathers: set[tuple[int, str]],
    parallel: ParallelSpec | None,
    dies_tuple: tuple[int, ...],
    tp_width: int,
    pp_stages: int,
    multi_rank: bool,
    placements: dict[int, tuple[int, int]],
    link_work: dict[tuple[int, int, int], int],
    switch_work: dict[str, int],
    shared_link_work: dict[str, int],
    pp_log: _PpIntervalOwnershipLog | None = None,
) -> None:
    """Bind per-occurrence ``ReshardAction`` directed obligations strictly by ``OpOccurrence``."""
    topology = _scenario_topology(scenario, demands) if scenario is not None else None
    charged_sites: set[OpOccurrence] = set()
    charged_mc2_phases: set[tuple[int, int, str]] = set()
    seen_invocations: set[str] = set()
    directed_work: dict[str, Fraction] = defaultdict(Fraction)
    directed_rates: dict[str, Fraction] = {}
    pair_rail_bytes: dict[tuple[str, int, str], Fraction] = defaultdict(Fraction)
    pair_rail_peers: dict[tuple[str, int, str], set[int]] = defaultdict(set)
    pair_rail_unit_bps: dict[tuple[str, int, str], Fraction] = {}
    op_occurrences_by_stage_id: dict[tuple[int, str], set[OpOccurrence]] = defaultdict(set)
    for replica, op, meta in ordered_sites:
        stg, die = _resolve_op_die(op, meta, replica, dies_tuple, tp_width, pp_stages)
        op_occurrences_by_stage_id[(stg, op.op_id)].add(
            OpOccurrence(replica=replica, stage=stg, rank=EMPTY_SLOT if die is None else Slot.of(die), op_id=op.op_id)
        )
    rank_actions_by_occ = _project_reshard_actions_by_occ(
        ordered_sites, parallel=parallel, dies=dies_tuple, tp_width=tp_width, pp_stages=pp_stages,
    )

    for replica in replicas:
        for reg in regions:
            reg_by_id = {oid: op_by_site[replica, oid] for oid in reg.op_ids if (replica, oid) in op_by_site}
            if not reg_by_id:
                continue
            if not (multi_rank or bool(demands.links)):
                continue
            for action in reg.irreducible_reshards:
                act_op_id = _trimmed_label(action.op_id)
                if not act_op_id:
                    continue
                if act_op_id not in reg_by_id:
                    # Regions describe the union of replica graphs. An idle
                    # replica can participate in EP without a local TP op.
                    if ((replica, act_op_id) in aliases
                            or (act_op_id in reg.op_ids and (reg.stage, act_op_id) in op_occurrences_by_stage_id)):
                        continue
                    raise ModelingError(f"dual_cert_dangling_reshard_op_id:{reg.region_id}:{act_op_id}")
                target_op, target_meta = reg_by_id[act_op_id]
                stage, die = _resolve_op_die(target_op, target_meta, replica, dies_tuple, tp_width, pp_stages)
                if not _action_belongs_to_replica(action, replica, stage, topology, replicas):
                    continue
                occ = OpOccurrence(replica=replica, stage=stage, rank=EMPTY_SLOT if die is None else Slot.of(die), op_id=act_op_id)
                if occ in charged_sites:
                    continue
                preferred_action = _prefer_reshard_action(rank_actions_by_occ.get(occ), action)
                charged_sites.add(occ)
                mc2_key = _mc2_dedup_key(replica, target_op, target_meta)
                if mc2_key is not None and mc2_key in charged_mc2_phases:
                    continue
                placements.setdefault(die, (replica, stage))
                if _charge_op_directed_comm(
                    demands, topology, target_op, target_meta,
                    occ=occ, action=preferred_action,
                    op_occurrences_by_stage_id=op_occurrences_by_stage_id,
                    seen_invocations=seen_invocations, is_global=True,
                    relax_layout_gather=(replica, act_op_id) in relaxable_gathers,
                    link_work=link_work, switch_work=switch_work, shared_link_work=shared_link_work,
                    directed_work=directed_work, directed_rates=directed_rates,
                    pair_rail_bytes=pair_rail_bytes, pair_rail_peers=pair_rail_peers,
                    pair_rail_unit_bps=pair_rail_unit_bps, pp_log=pp_log,
                    owners=frozenset(((replica, act_op_id),)) if pp_log is not None else frozenset(),
                ) and mc2_key is not None:
                    charged_mc2_phases.add(mc2_key)

    for replica, op, meta in ordered_sites:
        if op.family == "barrier":
            continue
        stage, die = _resolve_op_die(op, meta, replica, dies_tuple, tp_width, pp_stages)
        occ = OpOccurrence(replica=replica, stage=stage, rank=EMPTY_SLOT if die is None else Slot.of(die), op_id=op.op_id)
        if occ in charged_sites:
            continue
        placements.setdefault(die, (replica, stage))
        op_owners = frozenset(((replica, op.op_id),)) if pp_log is not None else frozenset()
        if not (multi_rank or bool(demands.links)):
            continue
        mc2_key = _mc2_dedup_key(replica, op, meta)
        if mc2_key is not None and mc2_key in charged_mc2_phases:
            continue
        projected = rank_actions_by_occ.get(occ)
        if _charge_op_directed_comm(
            demands, topology, op, meta,
            occ=occ, action=projected,
            op_occurrences_by_stage_id=op_occurrences_by_stage_id,
            seen_invocations=seen_invocations, is_global=True,
            relax_layout_gather=(replica, op.op_id) in relaxable_gathers,
            link_work=link_work, switch_work=switch_work, shared_link_work=shared_link_work,
            directed_work=directed_work, directed_rates=directed_rates,
            pair_rail_bytes=pair_rail_bytes, pair_rail_peers=pair_rail_peers,
            pair_rail_unit_bps=pair_rail_unit_bps, pp_log=pp_log, owners=op_owners,
        ) and mc2_key is not None:
            charged_mc2_phases.add(mc2_key)

    _flush_directed_obligations(
        demands, directed_work, directed_rates,
        pair_rail_bytes, pair_rail_peers, pair_rail_unit_bps,
        is_global=True,
    )


def _absorbed_kda_gate_sites(operations: Sequence[_RankOp]) -> set[tuple[int, str]]:
    """Identify external KDA gate-prep ops absorbed into native in-kernel recurrent KDA."""
    absorbed: set[tuple[int, str]] = set()
    sites = {(replica, op.op_id) for replica, op, _ in operations}
    for replica, op, _ in operations:
        if op.family != "recurrent_scan":
            continue
        for group in op.execution.lowering.structure_subgraphs:
            if group.role.text_or("") != "kda_recurrent":
                continue
            for member_id in group.member_ids:
                member = member_id.value
                if (replica, member) in sites and member != op.op_id and "delta_gates" in member:
                    absorbed.add((replica, member))
    return absorbed


def build_global_pre_lowering_inputs(
    scenario: ResolvedScenario,
    *,
    primitive_table: PrimitiveTable,
    rate_mode: str = "engine_ceiling",
    hardware_env: ResolvedHardwareEnv | None = None,
) -> tuple[ResourceChoiceProgram, EventDagSpec, tuple[str, ...]]:
    """Build single-source pre-lowering ``L_global`` Farkas + PP-causal dual inputs.

    [Cohesive-Pipeline] Single-pass pre-lowering demand assembly over semantic
    representation-choice sites, lossless cast propagation, unified interval coverage,
    bound contraction reload bounds, strict comm actions, and separator-keyed PP DAG.
    """
    if not isinstance(primitive_table, PrimitiveTable):
        raise ModelingError(f"primitive_table_type_invalid:{type(primitive_table).__name__}")
    demands = _Demands(scenario, primitive_table, rate_mode, hardware_env)
    operations, aliases = _semantic_ops(scenario)
    case_obj = _scenario_case(scenario)
    parallel = (case_obj.runtime.parallel if case_obj is not None else None)
    tp_width = (int(parallel.tp) * int(parallel.pcp)) if parallel is not None else 1
    pp_stages = int(parallel.pp) if parallel is not None else 1
    default_dt = str((case_obj.model.compute_dtype if case_obj is not None else "") or "").strip()
    matrix_policy = str((case_obj.runtime.matrix_compute_policy if case_obj is not None else "auto") or "auto")
    quant_plan = _scenario_quant(scenario)
    dies_tuple = tuple(demands.devices)
    multi_rank = len(demands.devices) > 1

    contracted_casts = _propagate_lossless_cast_roundtrips(operations, aliases)
    regions = tuple(_scenario_regions(scenario) or ())
    mandatory_reshards = {action.op_id for region in regions for action in region.irreducible_reshards
                          if action.irreducible and not _layout_gather_action(action)}
    graph_consumed = {
        aliases.get((replica, dep), (replica, dep))
        for replica, op, meta in operations
        for dep in _resolved_op_deps(op, meta)
    }
    relaxable_gathers = {
        (replica, op.op_id) for replica, op, meta in operations
        if (replica, op.op_id) in graph_consumed and op.op_id not in mandatory_reshards
        and _relax_layout_gather(op, meta)
    }
    layout_gathers = {
        (replica, op.op_id): (replica, deps[0])
        for replica, op, meta in operations
        if op.family in _LAYOUT_GATHER_FAMILIES and (replica, op.op_id) in relaxable_gathers
        if len(deps := _resolved_op_deps(op, meta)) == 1
    }
    aliases.update(layout_gathers)
    for site, producer in tuple(aliases.items()):
        while producer in layout_gathers and producer != site:
            producer = layout_gathers[producer]
        aliases[site] = producer
    quotient_ops = [(r, op, m) for r, op, m in operations
                    if (r, op.op_id) not in contracted_casts and (r, op.op_id) not in layout_gathers]
    op_by_site = {(replica, op.op_id): (op, meta) for replica, op, meta in quotient_ops}
    replicas = tuple(sorted({replica for replica, _, _ in quotient_ops})) or (0,)
    consumed = {
        aliases.get((replica, dep), (replica, dep))
        for replica, op, meta in quotient_ops
        for dep in _resolved_op_deps(op, meta)
    }
    has_pp_p2p = any(op.family == "pp_p2p" for _, op, _ in quotient_ops)
    pp_log = _PpIntervalOwnershipLog() if has_pp_p2p else None

    ordered_sites: list[_RankOp] = []
    seen_sites: set[tuple[int, str]] = set()
    for replica in replicas:
        for reg in regions:
            for oid in reg.op_ids:
                site = (replica, oid)
                if site in seen_sites or site not in op_by_site:
                    continue
                seen_sites.add(site)
                op, meta = op_by_site[site]
                ordered_sites.append((replica, op, meta))
    for replica, op, meta in quotient_ops:
        if (replica, op.op_id) not in seen_sites:
            seen_sites.add((replica, op.op_id))
            ordered_sites.append((replica, op, meta))

    choice_sites, suppressed_ops, partial_adjustments = _extract_representation_choice_sites(
        ordered_sites,
        origin_case=case_obj,
        dies=dies_tuple,
        tp_width=tp_width,
        pp_stages=pp_stages,
        restrict_to_realized=False,
        is_global=True,
    )
    absorbed_kda_gates = _absorbed_kda_gate_sites(ordered_sites)

    matrix_work: dict[tuple[int, int, int, str], int] = defaultdict(int)
    vector_work: dict[tuple[int, int, int], int] = defaultdict(int)
    link_work: dict[tuple[int, int, int], int] = defaultdict(int)
    switch_work: dict[str, int] = defaultdict(int)
    shared_link_work: dict[str, int] = defaultdict(int)
    mte2_copy_work: dict[tuple[int, int, int], int] = defaultdict(int)
    write_copy_work: dict[tuple[int, int, int], int] = defaultdict(int)
    read_obs: list[TensorRangeObligation] = []
    write_obs: list[TensorRangeObligation] = []
    placements: dict[int, tuple[int, int]] = dict(_scenario_placements(scenario))
    stage_devices_cache: dict[tuple[int, int], tuple[Device, ...]] = {}
    seen_work_items: set[tuple[int, int, int, str]] = set()
    eligible_mat_ops: list[_RankOp] = []
    semantic_obligations: dict[str, int] = {}

    def _add_work_item(item: SemanticWorkItem, owners: frozenset[tuple[int, str]] = frozenset()) -> None:
        wkey = (item.replica, item.pp_stage, item.die, item.work_id)
        if wkey not in seen_work_items:
            seen_work_items.add(wkey)
            modes = _engine_modes(demands, item)
            demands.add_site(modes)
            if modes and all(modes):
                semantic_obligations[f"compute:r{item.replica}.p{item.pp_stage}.d{item.die}:{item.work_id}"] = item.logical_ops
            if pp_log is not None and owners:
                pp_log.work_items.append((owners, item))

    for replica, op, meta in ordered_sites:
        stage, die = _resolve_op_die(op, meta, replica, dies_tuple, tp_width, pp_stages)
        placements.setdefault(die, (replica, stage))
        op_owners = frozenset(((replica, op.op_id),)) if pp_log is not None else frozenset()
        explicit_reads, explicit_writes = _declared_tensor_traffic(op, meta, die, replica, stage)
        read_obs.extend(explicit_reads)
        write_obs.extend(explicit_writes)
        for obligation in (*explicit_reads, *explicit_writes):
            placements.setdefault(obligation.die, (replica, stage))
        if pp_log is not None:
            pp_log.read_obs.extend((op_owners, obligation) for obligation in explicit_reads)
            pp_log.write_obs.extend((op_owners, obligation) for obligation in explicit_writes)
        if (replica, op.op_id) in suppressed_ops:
            continue
        adj = partial_adjustments.get((replica, op.op_id))
        sub_flops = adj[0] if adj is not None else 0
        sub_wt_bytes = adj[1] if adj is not None else 0
        canon_wt_alloc = adj[2] if adj is not None else None
        has_compute = False
        if op.family not in _PRE_LOWERING_NON_COMPUTE_FAMILIES and (replica, op.op_id) not in absorbed_kda_gates:
            rec_item = _speculative_recurrent_work_item(
                op, meta, replica=replica, stage=stage, die=die, default_dt=default_dt,
                path=demands.paths.get(die),
            )
            if rec_item is not None:
                _add_work_item(rec_item, op_owners)
                has_compute = True
            else:
                has_m, has_v = _accumulate_op_compute(
                    op, meta, demands=demands, replica=replica, stage=stage, die=die,
                    dies=dies_tuple, tp_width=tp_width, pp_stages=pp_stages, default_dt=default_dt,
                    matrix_policy=matrix_policy, stage_devices_cache=stage_devices_cache,
                    matrix_work=matrix_work, vector_work=vector_work, pp_log=pp_log,
                    subtract_flops=sub_flops, global_parallel=parallel,
                )
                has_compute = has_m or has_v
                if op.execution.lowering.program_kind.text_or("") == "matmul":
                    eligible_mat_ops.append((replica, op, meta))

        runtime_deps = tuple(
            dep for dep in _resolved_op_deps(op, meta)
            if (replica, dep) not in aliases or aliases[replica, dep] != (replica, dep)
        )
        is_root = not runtime_deps
        is_sink = (replica, op.op_id) not in consumed
        has_mem = bool(explicit_reads or explicit_writes)
        cold = _adjusted_cold_weight_read(op, meta, die, sub_wt_bytes, canon_wt_alloc)
        cold_res = _uncovered_obligations((cold,) if cold is not None else (), explicit_reads, direction="read")
        if cold_res:
            read_obs.extend(cold_res)
            has_mem = True
            if pp_log is not None:
                for ob in cold_res:
                    pp_log.read_obs.append((op_owners, ob))

        has_host_transfer = False
        for host_dir, host_bytes in _extract_op_host_transfers(op):
            if (_host_transfer_required_pre_lowering(op, case_obj=case_obj, direction=host_dir)
                    and demands.charge_host_transfer(
                        (replica, stage, die), host_dir, host_bytes, pp_log=pp_log, owners=op_owners,
                    )):
                has_host_transfer = True
                semantic_obligations[f"host_transfer:r{replica}.p{stage}:{op.op_id}:{host_dir}"] = floor(host_bytes)

        has_comm = op.link_bytes > 0
        cast_boundary_only = op.family in _CAST_LOWERING_FAMILIES and not (is_root and is_sink)
        is_pure_copy = (
            not (has_compute or has_mem or has_comm or has_host_transfer)
            and not (_op_has_scenario_compute_or_comm(op, meta) or op.vector_ops)
            and not cast_boundary_only
            and (is_root or is_sink)
        )
        if is_pure_copy or (
            not explicit_writes and _needs_gather_boundary_write(op, is_sink)
        ):
            b_read, b_write, b_mte2, b_mte3 = _pure_copy_boundary(
                op, meta, die, replica, stage, consumed, aliases, include_read=is_pure_copy,
            )
            if b_read is not None:
                read_obs.append(b_read)
                if pp_log is not None:
                    pp_log.read_obs.append((op_owners, b_read))
            if b_write is not None:
                write_obs.append(b_write)
                if pp_log is not None:
                    pp_log.write_obs.append((op_owners, b_write))
            if b_mte2 > 0:
                mte2_copy_work[replica, stage, die] += b_mte2
                if pp_log is not None:
                    pp_log.fixed_charges.append((op_owners, (replica, stage, die), "mte2_total", b_mte2, ""))
            if b_mte3 > 0:
                write_copy_work[replica, stage, die] += b_mte3
                if pp_log is not None:
                    pp_log.fixed_charges.append((op_owners, (replica, stage, die), "write_total", b_mte3, ""))

    _check_initial_residency_consistency(read_obs)
    _charge_global_comm_demands(
        demands,
        scenario=scenario,
        regions=regions,
        replicas=replicas,
        ordered_sites=ordered_sites,
        op_by_site=op_by_site,
        aliases=aliases,
        relaxable_gathers=relaxable_gathers,
        parallel=parallel,
        dies_tuple=dies_tuple,
        tp_width=tp_width,
        pp_stages=pp_stages,
        multi_rank=multi_rank,
        placements=placements,
        link_work=link_work,
        switch_work=switch_work,
        shared_link_work=shared_link_work,
        pp_log=pp_log,
    )

    for (replica, stage, die), byte_count in link_work.items():
        demands.charge((replica, stage, die), "link_egress", byte_count)
    for sw_pipe, byte_count in switch_work.items():
        demands.charge((0, 0, -1), sw_pipe, byte_count)
    for lnk_pipe, byte_count in shared_link_work.items():
        demands.charge((0, 0, -1), lnk_pipe, byte_count)
    for (replica, stage, die), byte_count in mte2_copy_work.items():
        demands.charge((replica, stage, die), "mte2_total", byte_count)
    for (replica, stage, die), byte_count in write_copy_work.items():
        demands.charge((replica, stage, die), "write_total", byte_count)

    for (replica, stage, die, dt), flops in matrix_work.items():
        path = demands.paths.get(die)
        engines: tuple[MatrixEngine, ...] = ("cube", "aiv_simt") if path and path.simt_ub_carveout_bytes else ("cube",)
        _add_work_item(SemanticWorkItem(
            f"pre_mac:r{replica}.p{stage}.d{die}:{dt}", "matrix_mac", parse_dtype_code(dt), flops, engines,
            die=die, replica=replica, pp_stage=stage,
        ))
    for (replica, stage, die), ops_count in vector_work.items():
        path = demands.paths.get(die)
        engines = ("aiv_simd", "aiv_simt") if path and path.simt_ub_carveout_bytes else ("aiv_simd",)
        _add_work_item(SemanticWorkItem(
            f"pre_vec:r{replica}.p{stage}.d{die}", "vector_alu", DTypeCode.FP32, ops_count, engines,
            die=die, replica=replica, pp_stage=stage,
        ))

    mem_summaries: tuple[FusedRegionSummary, ...] = ()
    if read_obs or write_obs:
        mem_summaries = (FusedRegionSummary(
            tier="K1",
            region_id="global_pre_lowering_floor",
            op_ids=(),
            semantic_work=(),
            issued_cube_flops_by_dtype=(),
            vector_ops_by_pipe=(),
            comm_wire_bytes_by_link=(),
            stars_launch_count=0,
            aicpu_metadata_ms=Fraction(),
            sram_peaks_bytes=(),
            spec=EMPTY_SLOT,
        ).with_obligations(tuple(read_obs), tuple(write_obs)),)
    contractions = _scenario_contractions(scenario)
    eligible_mat_set = {(r, op.op_id) for r, op, _ in eligible_mat_ops}
    bound_mat_ops = tuple(
        entry for entry in _collect_matrix_ops(
            ordered_sites, demands, dies_tuple, tp_width, pp_stages,
            quant_plan=quant_plan, suppressed_ops=suppressed_ops, partial_adjustments=partial_adjustments,
        )
        if (entry[0], entry[3].op_id) in eligible_mat_set
    )
    if pp_log is not None:
        for entry in bound_mat_ops:
            pp_log.matrix_ops.append((frozenset(((entry[0], entry[3].op_id),)), entry))
        in_graph_sites = {(r, op.op_id) for r, op, _ in ordered_sites}
        for spec in contractions:
            if (spec.replica, spec.contraction_id) in in_graph_sites:
                pp_log.contractions.append((frozenset(((spec.replica, spec.contraction_id),)), spec))
    _memory_demands(
        demands, scenario, mem_summaries, placements, contractions,
        matrix_ops=bound_mat_ops, enforce_l2_floor=True, choice_sites=choice_sites, pp_log=pp_log,
    )
    program, names = demands.program()
    pp_dag = _build_pp_causal_event_dag(
        demands, ordered_sites, aliases=aliases,
        dies=dies_tuple, tp_width=tp_width, pp_stages=pp_stages,
        interval_bound_fn=(
            (lambda r, st, die, owned, is_sep: pp_log.interval_owned_lower_bound_ns(
                demands, scenario, placements, r, st, die, owned,
                enforce_l2_floor=True, is_separator=is_sep,
            ))
            if pp_log is not None else None
        ),
    )
    work_floor = max(demands.mandatory_bytes_or_flops, max(semantic_obligations.values(), default=0))
    if names and work_floor:
        obligation_ids = (*names, *(key for key, work in semantic_obligations.items() if work > 0))
        logical_sha = canonical_sha256(tuple(
            (replica, op.op_id, op.family, op.deps, op.semantic_shape)
            for replica, op, _ in ordered_sites
        ))
        program = _FeasibleSpaceProgram(
            program.num_resources, program.global_work, program.site_modes, logical_sha, obligation_ids, work_floor,
            canonical_sha256((logical_sha, obligation_ids, work_floor, _resource_relaxation_digest(program))),
        )
    if pp_dag is not None:
        return program, pp_dag, names
    has_work = any(w > 0 for w in program.global_work) or any(
        w > 0 for modes in program.site_modes for mode in modes for w in mode
    )
    anchors = len(ordered_sites) or len(mem_summaries) or len(contractions)
    if not (has_work and anchors > 0):
        raise ModelingError("dual_cert_missing_certification_evidence")
    return program, EventDagSpec((0,) * anchors, ()), names


def solve_global_pre_lowering_bound(
    scenario: ResolvedScenario,
    *,
    primitive_table: PrimitiveTable,
    rate_mode: str = "engine_ceiling",
    hardware_env: ResolvedHardwareEnv | None = None,
    cert_cls: type[DualBoundCertificate] = DualBoundCertificate,
) -> tuple[DualBoundCertificate, DualSubgradientReport]:
    """Solve and check the single-source pre-lowering ``L_global`` lower-bound certificate."""
    program, dag, names = build_global_pre_lowering_inputs(
        scenario, primitive_table=primitive_table, rate_mode=rate_mode, hardware_env=hardware_env,
    )
    cert, report = solve_dual_lower_bound(
        program, dag, cert_cls=cert_cls, bound_scope="global_pre_lowering",
    )
    by_idx = dict(zip(report.resource_names, names, strict=True))
    mapped_report = replace(
        report,
        resource_names=names,
        tight_resources=tuple(by_idx.get(name, name) for name in report.tight_resources),
    )
    return cert, mapped_report


def compute_global_compulsory_lower_bound_ns(
    scenario: ResolvedScenario,
    *,
    primitive_table: PrimitiveTable,
    rate_mode: str = "engine_ceiling",
) -> int:
    """Return the certified pre-lowering lower bound ``L_global`` in nanoseconds."""
    cert, _ = solve_global_pre_lowering_bound(
        scenario, primitive_table=primitive_table, rate_mode=rate_mode,
    )
    return cert.l_star_lean_ns
