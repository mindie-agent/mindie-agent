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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import product
from math import gcd, lcm, prod
from operator import mul
from time import perf_counter
from typing import TYPE_CHECKING, Literal

from mindie_agent.sim.backends.matrix_precision import (
    PACKED_FP4_FORMATS,
    resolve_matrix_precision,
)
from mindie_agent.sim.catalog.hardware_family import BYTES_PER_GB, resolve_sku_host_dma_rates
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.primitives.loader import validate_table_sku_compatibility
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec, datapath_for_die
from mindie_agent.sim.schema.operators import OpSpec, control_dependency_names, input_port_entries
from mindie_agent.sim.schema.parallel import ParallelSpec, ReshardAction
from mindie_agent.sim.schema.scenario import BOUND_SCOPES, BoundScope
from mindie_agent.sim.schema.step import (
    BINARY64_ULP_SHIFT,
    C11_ULP_GUARD_FACTOR,
    ENDPOINT_ROUND_GUARD_NS,
    MS_PER_SECOND,
    NS_PER_SECOND,
    OpOccurrence,
    inward_floor_ns,
)
from mindie_agent.sim.schema.step import NS_PER_MS as NS_PER_MS

from .catalog_replay import _memoized_catalog_lowering
from .reload_bounds import (
    SECTOR_BYTES,
    EpochAccount,
    _compute_compulsory_hbm_cut_and_reads,
    _SectorSet,
    build_surplus_coupling_sites,
    direct_mac_pebble_reload_bound,
    extract_directional_access_records,
    verify_epoch_trace,
)
from .schema import FuseRegion

build_band_collective_plan_from_reshard = CanonicalOriginSpine.build_band_collective_plan_from_reshard
publish_evaluated_transport_receipt = CanonicalOriginSpine.publish_evaluated_transport_receipt
VALID_HOST_DIRECTIONS = CanonicalOriginSpine.VALID_HOST_DIRECTIONS
RootComplexKey = CanonicalOriginSpine.RootComplexKey
host_transfer_demand = CanonicalOriginSpine.host_transfer_demand
Topology = CanonicalOriginSpine.Topology
bind_contraction_operands = CanonicalOriginSpine.bind_contraction_operands
project_directed_transport_obligations = CanonicalOriginSpine.project_directed_transport_obligations
project_rank_reshard_actions = CanonicalOriginSpine.project_rank_reshard_actions
BilinearContractionSpec = CanonicalOriginSpine.BilinearContractionSpec
FusedRegionSummary = CanonicalOriginSpine.FusedRegionSummary
SemanticWorkItem = CanonicalOriginSpine.SemanticWorkItem
TensorRangeObligation = CanonicalOriginSpine.TensorRangeObligation
_external_reads = CanonicalOriginSpine._external_reads
_obligation_runs = CanonicalOriginSpine._obligation_runs
_partition_runs = CanonicalOriginSpine._partition_runs
_record_produced = CanonicalOriginSpine._record_produced
_union_obligations = CanonicalOriginSpine._union_obligations

if TYPE_CHECKING:
    from .apply import AppliedPlan, ResolvedScenario

_HARDWARE_RATE_METRICS = {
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
}
_LINK_RATE_METRICS = (
    ("P18_hccl_collective_band", "link_bytes_per_s"),
    ("P19_direct_peer_window", "peer_bytes_per_s"),
)
_HOST_SOLO_H2D_PIPE = "host_solo:h2d"
_HOST_SOLO_D2H_PIPE = "host_solo:d2h"
_HOST_RC_PIPE_PREFIX = "host_rc:"
_HOST_DMA_RATE_METRICS: Mapping[str, tuple[str, str]] = {
    _HOST_SOLO_H2D_PIPE: ("P20_host_dma_sync", "host_h2d_bytes_per_s"),
    _HOST_SOLO_D2H_PIPE: ("P20_host_dma_sync", "host_d2h_bytes_per_s"),
    "h2d": ("P20_host_dma_sync", "host_h2d_bytes_per_s"),
    "d2h": ("P20_host_dma_sync", "host_d2h_bytes_per_s"),
}
_HOST_RC_RATE_METRICS: Mapping[str, tuple[str, str]] = {
    "h2d": ("P20_host_dma_sync", "host_rc_h2d_bytes_per_s"),
    "d2h": ("P20_host_dma_sync", "host_rc_d2h_bytes_per_s"),
}
_DIRECTED_TRANSPORT_PIPE_PREFIX = "transport_res:"
_LINK_PIPE_PREFIXES = (
    "link:", "link_rx:", "link_switch:", "link_switch_id:", _DIRECTED_TRANSPORT_PIPE_PREFIX,
)
_MMAD_MODES = {
    "bfloat16": "bf16", "float16": "fp16", "float32": "fp32",
    "w4a8": "int8", "a8w4_mx": "mxfp8", "fp8": "fp8_e4m3",
}
_COLD_WEIGHT_FAMILIES = frozenset({
    "gemm", "linear", "qkv_projection", "output_projection", "gate_up_projection",
    "down_projection", "projection", "lm_head", "logits",
    "grouped_gemm", "grouped_matmul", "grouped_moe",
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
    "pp_p2p", "tp_allreduce", "matmul_reduce_scatter", "allgather_matmul",
    "mc2_protocol", "mc2_transport",
    "engram_ids", "engram_broadcast", "kv_offload_exchange",
})
_POINT_TO_POINT_COLLECTIVES = frozenset({
    "alltoall", "alltoallv", "pp_p2p", "p2p", "mc2_protocol", "mc2_transport",
})
_MC2_DEDUP_FAMILIES = frozenset({"mc2_protocol", "mc2_transport"})
_WEIGHT_ID_KEYS = ("weight_allocation_id", "allocation_id")
_ENGINE_PIPE_MAP = {"cube": "cube", "aiv_simd": "vector", "aiv_simt": "simt"}
_PAIR_LEN = 2
_MATRIX_2D_RANK = 2
_MATRIX_SHAPE_RANK = 3
_BITS_PER_BYTE = 8
_DEFAULT_OPERAND_BITS = 16
_DEFAULT_ACCUM_BITS = 32
_AIC_SRAM_POOLS = ("l1", "l0a", "l0b", "l0c")
_COMM_SRC_DIE_KEYS = ("source_die", "src_die", "source_rank", "src_rank", "source", "die", "rank")
_PORT_LINK_SEMANTICS = frozenset({"per_port", "fully_connected", "mesh"})
_VISIBILITY_RANK: Mapping[str, int] = {"owner": 0, "die": 1, "device": 2, "host": 3}
_PURE_VIEW_FAMILIES = frozenset({"view", "reshape"})
_DTYPE_ALIASES: Mapping[str, str] = {
    "bfloat16": "bf16",
    "float16": "fp16",
    "float32": "fp32",
    "float64": "fp64",
    "fp8_e4m3fn": "fp8_e4m3",
    "fp4_e2m1": "fp4",
}
_LOSSLESS_WIDEN_TARGETS: Mapping[str, frozenset[str]] = {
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
}
_ATTNRES_BYPASS_OPS_PER_ELEM = 2
_ATTNRES_NORM_OPS_PER_ELEM = 5
_ATTNRES_MIX_OPS_PER_ELEM = 2
_ATTNRES_SCORE_WEIGHT_BYTES_PER_ELEM = 4
_BF16_ELEMENT_BYTES = 2
_CONTROL_DEP_FAMILIES = frozenset({"barrier", "eager_split_barrier", "event", "sync", "control"})


def _resolve_comm_endpoint_die(
    meta: dict,
    keys: tuple[str, ...],
    default_die: int | None,
    dies_tuple: tuple[int, ...],
) -> int | None:
    for key in keys:
        val = meta.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and (not dies_tuple or val in dies_tuple):
            return val
    return default_die


def _link_switch_pipe(link_spec) -> str | None:
    if getattr(link_spec, "switch_capacity_bytes_per_ms", None) is None:
        return None
    sw_id = str(getattr(link_spec, "switch_id", "") or "").strip()
    return f"link_switch_id:{sw_id}" if sw_id else f"link_switch:{link_spec.name}"


def _eligible_links_for_op(demands, die: int, op) -> tuple:
    eligible = [lnk for lnk in demands.links.values() if not lnk.members or die in lnk.members]
    scope = str(getattr(op, "link_scope", "") or "").strip().lower()
    if scope and scope not in {"any", "undeclared"}:
        scoped = [lnk for lnk in eligible if str(getattr(lnk, "scope", "") or "").strip().lower() == scope]
        if scoped:
            eligible = scoped
    return tuple(eligible)

__all__ = (
    "BoundScope", "BOUND_SCOPES",
    "ResourceChoiceProgram", "FarkasCertificate", "EpochAccount", "DagEdge",
    "EventDagSpec", "DualBoundCertificate", "DualSubgradientReport",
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
        count = getattr(path, owners) if owners else 1
        if not count:
            continue
        cell = table.cell(primitive)
        mode = (dtype if dtype in cell.modes else _MMAD_MODES.get(dtype, dtype)) if pipe == "cube" else None
        if (mode is not None and mode not in cell.modes) or cell.mode_status(mode) == "unsupported":
            return None
        total += Fraction(str(table.certified_upper_capacity(primitive, metric, mode=mode))) * count
    return total if total > 0 else None


@dataclass(frozen=True, slots=True)
class ResourceChoiceProgram:
    num_resources: int
    global_work: tuple[int, ...]
    site_modes: tuple[tuple[tuple[int, ...], ...], ...]


@dataclass(frozen=True, slots=True)
class FarkasCertificate:
    scale_d: int
    lambda_num: tuple[int, ...]
    mu_num: tuple[int, ...]
    lower_bound_ns: int


@dataclass(frozen=True, slots=True)
class DagEdge:
    src: int
    dst: int
    wire_ns: int


@dataclass(frozen=True, slots=True)
class EventDagSpec:
    node_quantum_ns: tuple[int, ...]
    edges: tuple[DagEdge, ...]


@dataclass(frozen=True, slots=True)
class DualBoundCertificate:
    farkas: FarkasCertificate
    path_edges: tuple[int, ...]
    sink_node_id: int
    l_star_lean_ns: int
    bound_scope: BoundScope = "current_op"

    def __post_init__(self) -> None:
        if self.bound_scope not in BOUND_SCOPES:
            raise ModelingError(f"dual_certificate_bound_scope_invalid:{self.bound_scope!r}")


@dataclass(frozen=True, slots=True)
class DualSubgradientReport:
    resource_names: tuple[str, ...]
    weights: tuple[Fraction, ...]
    tight_resources: tuple[str, ...]
    lp_optimum_ns: Fraction
    solve_ms: float


def _dot(left, right):
    return sum(map(mul, left, right))


def _sparse_dot(terms, vector):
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
            for mu, modes in zip(cert.mu_num, prog.site_modes, strict=False)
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


def check_optimality_certificate(
    prog: ResourceChoiceProgram, dag: EventDagSpec, cert: DualBoundCertificate,
) -> bool:
    if not _is_valid_acyclic_dag(dag):
        return False
    path = eval_checked_path(dag, cert.path_edges, cert.sink_node_id)
    return (
        path is not None
        and cert.bound_scope in BOUND_SCOPES
        and check_farkas_dual(prog, cert.farkas)
        and cert.l_star_lean_ns >= 0
        and cert.l_star_lean_ns == max(cert.farkas.lower_bound_ns, path)
    )


def _price(weights, base, sites):
    selected = [min(modes, key=lambda mode: _dot(weights, mode)) for modes in sites]
    return tuple(sum(values) for values in zip(base, *selected, strict=False))


def _solve_master(base, sites):
    size = len(base)
    columns = [None] * size + [_price((0,) * size, base, sites)]
    basis = list(range(size))
    inverse = [[int(i == j) for j in range(size)] for i in range(size)]
    rhs = [1] * size
    denom = 1
    warm_bases = set()
    bland = False
    while True:
        x = [0] * size
        for variable, row in zip(basis, inverse, strict=False):
            if variable >= size:
                x = [a + b for a, b in zip(x, row, strict=False)]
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
            slack = {var for var, value in zip(basis, rhs, strict=False) if var < size and value > 0}
            normalization = sum(x)
            return tuple(Fraction(value, normalization) for value in x), slack, Fraction(denom, normalization)

        if bland:
            entering = next((j for j, value in enumerate(x) if value < 0), None)
            if entering is None:
                entering = next((j for j in range(size, len(columns)) if _dot(x, columns[j]) < denom), None)
        else:
            entering = slack_index if x[slack_index] < min(0, reduced) else None
        if entering is None:
            if column not in columns:
                columns.append(column)
            entering = columns.index(column)

        if entering < size:
            direction = [row[entering] for row in inverse]
        else:
            direction = [_dot(row, columns[entering]) for row in inverse]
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
                inverse[i] = [(a * pivot - b * factor) // denom for a, b in zip(inverse[i], pivot_row, strict=False)]
                rhs[i] = (rhs[i] * pivot - pivot_rhs * factor) // denom
        basis[leaving] = entering
        denom = pivot


def _independent_masters(base, sites):
    members = [{i for mode in modes for i, work in enumerate(mode) if work} for modes in sites]
    connected = defaultdict(list)
    for site, rows in enumerate(members):
        for row in rows:
            connected[row].append(site)
    unseen = set(connected)
    weights = [Fraction(0)] * len(base)
    optimum = max((base[i] for i in range(len(base)) if i not in unseen), default=0)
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
            for i, weight in zip(indices, solution, strict=False):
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
    zero_modes = []
    if all(w <= 0 for w in prog.global_work):
        for modes in prog.site_modes:
            mode = next((candidate for candidate in modes if max(candidate, default=0) <= 0), None)
            if mode is None:
                break
            zero_modes.append(mode)
    if len(zero_modes) == len(prog.site_modes) and all(w <= 0 for w in prog.global_work):
        weights = (Fraction(0),) * size
        tight = tuple(
            name for name, values in zip(names, zip(prog.global_work, *zero_modes, strict=False), strict=False) if sum(values) == 0
        )
    else:
        base = list(prog.global_work)
        sites = []
        for modes in prog.site_modes:
            minimum = tuple(map(min, zip(*modes, strict=False)))
            base = [a + b for a, b in zip(base, minimum, strict=False)]
            residuals = tuple(dict.fromkeys(tuple(a - b for a, b in zip(mode, minimum, strict=False)) for mode in modes))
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
    distance, parent = list(quanta), [None] * size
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
    while (index := parent[node]) is not None:
        reverse_path.append(index)
        node = dag.edges[index].src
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
) -> tuple[DualBoundCertificate, DualSubgradientReport]:
    farkas, report = solve_farkas_dual(prog)
    path, sink, path_ns = solve_checked_critical_path(dag)
    cert = cert_cls(farkas, path, sink, max(0, farkas.lower_bound_ns, path_ns), bound_scope=bound_scope)
    if not check_optimality_certificate(prog, dag, cert):
        raise ModelingError("dual_bound_optimality_certificate_invalid")
    return cert, report


def _unique_ops(entries) -> tuple[OpSpec, ...]:
    by_id: dict[str, OpSpec] = {}
    for entry in entries.values() if isinstance(entries, Mapping) else (entries or ()):
        for op in getattr(entry, "ops", (entry,)):
            if hasattr(op, "op_id"):
                by_id.setdefault(op.op_id, op)
    return tuple(by_id.values())


def _scenario_rank_ops(scenario):
    entries = getattr(scenario, "atomic_ops", None)
    if entries is None:
        graph = getattr(scenario, "atomic_graph", ())
        entries = getattr(graph, "op_specs", getattr(graph, "ops", graph))
    if isinstance(entries, Mapping):
        for rep_key, entry in entries.items():
            rep_id = int(getattr(entry, "replica", rep_key if isinstance(rep_key, int) else 0))
            for op in getattr(entry, "ops", (entry,)):
                if hasattr(op, "metadata"):
                    yield rep_id, op
        return
    for entry in entries or ():
        rep_id = int(getattr(entry, "replica", 0))
        for op in getattr(entry, "ops", (entry,)):
            if hasattr(op, "metadata"):
                yield rep_id, op


def _atomic_ops(scenario) -> tuple[tuple[int, OpSpec], ...]:
    """Return deduplicated ``(replica, OpSpec)`` pairs preserving replica identity."""
    by_key: dict[tuple[int, str], OpSpec] = {}
    for replica, op in _scenario_rank_ops(scenario):
        by_key.setdefault((replica, op.op_id), op)
    return tuple((replica, op) for (replica, _op_id), op in by_key.items())


def _op_contract_key(op, metadata):
    if (
        metadata.get("pure") is not True
        or metadata.get("load_time")
        or metadata.get("state_effect")
        or op.link_bytes
    ):
        return None
    ports = metadata.get("input_port_versions")
    contract = metadata.get("semantic_contract", metadata.get("contract"))
    if ports is None or contract is None:
        return None
    return op.family, op.stage, op.layer, op.requests, op.local_shape, op.dtype, op.layout, repr(ports), repr(contract)


def _proven_hoisted_sites(scenario, applied: AppliedPlan | None) -> frozenset[tuple[int, str]]:
    """Return proven replica-scoped ``(replica, op_id)`` sites hoisted to load time."""
    if applied is None:
        return frozenset()
    scoped = getattr(applied, "hoisted_load_time_sites", ())
    if scoped:
        return frozenset((int(replica), str(op_id)) for replica, op_id in scoped)
    if not applied.hoisted_load_time:
        return frozenset()
    replicas = {entry.replica for entry in getattr(scenario, "atomic_ops", ())} or {0}
    return frozenset((int(replica), str(op_id)) for replica in replicas for op_id in applied.hoisted_load_time)


def _resolved_op_deps(op, meta: Mapping[str, object], in_graph: set[str] | None = None) -> tuple[str, ...]:
    """Collect declared data/control prerequisite op IDs strictly from ``deps``, ports, and control edges."""
    found: list[str] = []
    seen: set[str] = set()

    def _add(dep: object) -> None:
        if (isinstance(dep, str) and dep and dep != op.op_id and dep not in seen
                and (in_graph is None or dep in in_graph)):
            seen.add(dep)
            found.append(dep)

    for dep in getattr(op, "deps", ()):
        _add(dep)
    for dep, _ in input_port_entries(getattr(op, "metadata", ())):
        _add(dep)
    for key in ("typed_inputs", "input_ports"):
        ports = meta.get(key)
        if isinstance(ports, (tuple, list)):
            for port in ports:
                if isinstance(port, Mapping):
                    _add(port.get("producer"))
    for key in ("control_deps", "declared_control_deps"):
        cdeps = meta.get(key)
        if isinstance(cdeps, (tuple, list)):
            for dep in cdeps:
                _add(dep)
    return tuple(found)


def _hoisted_source_port(op, meta: Mapping[str, object], src_id: str) -> tuple[str, int]:
    """Resolve the ``(port_name, version)`` consumed from a single hoisted source op."""
    for key in ("typed_inputs", "input_ports"):
        ports = meta.get(key)
        if isinstance(ports, (tuple, list)):
            for port in ports:
                if isinstance(port, Mapping) and port.get("producer") == src_id:
                    name = str(port.get("port") or port.get("output") or port.get("name") or "out")
                    ver = port.get("version", 0)
                    return name, (ver if type(ver) is int and ver >= 0 else 0)
    for dep, port_ref in input_port_entries(getattr(op, "metadata", ())):
        if dep == src_id:
            suffix = port_ref.removeprefix(f"{src_id}:") if isinstance(port_ref, str) else "out"
            return (suffix or "out"), 0
    return "out", 0


def _semantic_ops(
    scenario,
    *,
    hoisted_sites: frozenset[tuple[int, str]] = frozenset(),
) -> tuple[list[tuple[int, OpSpec, dict]], dict[tuple[int, str], tuple[int, str]]]:
    """Deduplicate pure identical-contract ops strictly within each replica."""
    raw_ops = list(_atomic_ops(scenario))
    by_replica: dict[int, list[tuple[OpSpec, dict]]] = defaultdict(list)
    for replica, op in raw_ops:
        by_replica[replica].append((op, dict(op.metadata)))
    valid_hoisted: set[tuple[int, str]] = set()
    for replica, items in by_replica.items():
        in_graph = {op.op_id for op, _ in items}
        candidates = [
            (op, meta, set(_resolved_op_deps(op, meta, in_graph)))
            for op, meta in items
            if (meta.get("load_time") or (replica, op.op_id) in hoisted_sites)
            and not getattr(op, "link_bytes", 0)
            and not meta.get("state_effect")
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
    seen: dict[tuple, tuple[int, str]] = {}
    aliases: dict[tuple[int, str], tuple[int, str]] = {}
    operations: list[tuple[int, OpSpec, dict]] = []
    for replica, op in raw_ops:
        metadata = dict(op.metadata)
        if (replica, op.op_id) in valid_hoisted:
            aliases[replica, op.op_id] = (replica, op.op_id)
            continue
        key = _op_contract_key(op, metadata)
        if key is not None:
            scoped_key = (replica, key)
            if scoped_key in seen:
                aliases[replica, op.op_id] = seen[scoped_key]
                continue
            seen[scoped_key] = (replica, op.op_id)
        operations.append((replica, op, metadata))
    return operations, aliases


def _machine(scenario):
    machine = getattr(scenario, "machine", None)
    if machine is not None:
        return machine
    atomic = getattr(scenario, "atomic_step", None)
    case = getattr(atomic, "case", None) or getattr(scenario, "case", None)
    return getattr(case, "machine", None)


def _weight_allocation_id(meta: Mapping[str, object]) -> str | None:
    return next((
        value for key in _WEIGHT_ID_KEYS
        if isinstance(value := meta.get(key), str) and value.strip()
    ), None)


def _cold_weight_read(
    op, meta: Mapping[str, object], die: int, *, require_explicit_id: bool = False,
) -> TensorRangeObligation | None:
    mte2_bytes = getattr(op, "mte2_bytes", 0)
    if mte2_bytes <= 0 or op.family not in _COLD_WEIGHT_FAMILIES:
        return None
    explicit_id = _weight_allocation_id(meta)
    residency = meta.get("weight_initial_residency", meta.get("initial_residency"))
    if explicit_id is not None:
        if residency != "hbm_cold":
            return None
        identity = explicit_id
    else:
        if require_explicit_id or residency in {"l2_warm", "onchip_resident"}:
            return None
        hbm_bytes = getattr(op, "hbm_bytes", 0)
        if not isinstance(hbm_bytes, (int, float)) or hbm_bytes <= 0:
            return None
        identity = f"weight:{op.op_id}"
    decl = meta.get("catlass_problem")
    raw_base = decl.get("b_base_byte", 0) if isinstance(decl, Mapping) else getattr(decl, "b_base_byte", 0)
    raw_ver = decl.get("b_version", 0) if isinstance(decl, Mapping) else getattr(decl, "b_version", 0)
    decl_base = raw_base if type(raw_base) is int and raw_base >= 0 else 0
    decl_ver = raw_ver if type(raw_ver) is int and raw_ver >= 0 else 0
    ranges = meta.get("weight_ranges", meta.get("ranges"))
    if ranges is None:
        ranges = _derive_cold_weight_ranges(op, meta, mte2_bytes, explicit_id, decl_base)
        if ranges is None:
            return None
    meta_ver = meta.get("weight_tensor_version", meta.get("tensor_version", 0))
    version = decl_ver if decl_ver else (meta_ver if type(meta_ver) is int and meta_ver >= 0 else 0)
    return TensorRangeObligation(die, identity, version, tuple(ranges), "hbm_cold", "owner")


def _derive_cold_weight_ranges(
    op, meta: Mapping[str, object], mte2_bytes: float, explicit_id: str | None, decl_base: int,
) -> tuple[tuple[int, int], ...] | None:
    """Resolve cold-weight byte ranges, preserving disjoint routed + shared weights."""
    routed_raw = meta.get("routed_weight_read_bytes")
    total_raw = meta.get("weight_bytes")
    cap = min(mte2_bytes, getattr(op, "hbm_bytes", mte2_bytes)) if explicit_id is None else mte2_bytes
    admitted_l2 = meta.get("admitted_l2_read_hit_bytes", 0)
    l2_hit = admitted_l2 if isinstance(admitted_l2, (int, float)) and admitted_l2 > 0 else 0
    slot_rescaled = (
        "expert_slot_active_weight_bytes" in meta
        or (isinstance(meta.get("deepep_weight_scale"), (int, float)) and float(meta["deepep_weight_scale"]) < 1.0)
    )
    has_routed_and_shared = (
        isinstance(routed_raw, (int, float)) and routed_raw > 0
        and isinstance(total_raw, (int, float)) and total_raw > routed_raw
        and not (slot_rescaled and meta.get("packed_weight_bytes") == routed_raw)
    )
    if has_routed_and_shared:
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
    size = (
        routed_raw
        or meta.get("touched_weight_bytes")
        or meta.get("packed_weight_bytes")
        or meta.get("weight_payload_bytes")
        or total_raw
        or meta.get("local_weight_bytes")
    )
    if not isinstance(size, (int, float)):
        return None
    touched = min(size, cap) - l2_hit
    if not touched >= 1:
        return None
    return ((decl_base, decl_base + int(touched)),)


def _persistent_cache_write(
    op, meta: Mapping[str, object], die: int, replica: int, stage: int,
) -> TensorRangeObligation | None:
    """Derive mandatory device-visible HBM write obligation for persistent KV cache stores."""
    if not (meta.get("cache_visible") or op.family in _PERSISTENT_WRITE_FAMILIES):
        return None
    mte3 = int(getattr(op, "mte3_bytes", 0) or 0)
    if mte3 <= 0:
        return None
    hbm = int(getattr(op, "hbm_bytes", 0) or 0)
    write_sz = min(mte3, hbm) if hbm > 0 else mte3
    if write_sz <= 0:
        return None
    alloc_id = str(meta.get("cache_allocation_id") or "").strip() or f"cache_store:r{replica}.p{stage}:{op.op_id}"
    raw_ver = meta.get("cache_tensor_version", meta.get("tensor_version", 0))
    version = raw_ver if type(raw_ver) is int and raw_ver >= 0 else 0
    return TensorRangeObligation(
        die, alloc_id, version, ((0, write_sz),), "onchip_resident", "device",
    )


def _pure_copy_boundary(
    op, meta: Mapping[str, object], die: int, replica: int, stage: int, consumed: set[tuple[int, str]],
    aliases: Mapping[tuple[int, str], tuple[int, str]] | None = None,
):
    """Return ``(read_hbm_ob, write_hbm_ob, mte2_copy_bytes, write_copy_bytes)`` independently."""
    hbm = int(getattr(op, "hbm_bytes", 0) or 0)
    mte2 = int(getattr(op, "mte2_bytes", 0) or 0)
    mte3 = int(getattr(op, "mte3_bytes", 0) or 0)
    warm = meta.get("initial_residency") == "l2_warm"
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
    if not runtime_deps:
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


def _resolve_op_precision(op, stage_devices, policy: str):
    if not stage_devices or not isinstance(op, OpSpec):
        return op
    return resolve_matrix_precision(op, devices=stage_devices, policy=policy, recipe=None)


def _check_initial_residency_consistency(obligations: Sequence[TensorRangeObligation]) -> None:
    """Reject contradictory authoritative initial residencies on overlapping byte ranges."""
    grouped: dict[tuple[int, str, int], list[TensorRangeObligation]] = defaultdict(list)
    for ob in obligations:
        grouped[ob.die, ob.allocation_id, ob.tensor_version].append(ob)
    for (die, alloc_id, ver), entries in grouped.items():
        if len({entry.initial_residency for entry in entries}) <= 1:
            continue
        tagged = [(run, entry.initial_residency) for entry in entries for run in _obligation_runs(entry)]
        for conflict, _ in _partition_runs(tagged, lambda labels: True if len(labels) > 1 else None):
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
        covered_r: dict[tuple[int, str, int], set] = {}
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
            covered_w: dict[tuple[int, str, int], set] = {}
            _record_produced(covered_w, qualifying)
            residuals.extend(_external_reads((req,), covered_w))
        return tuple(residuals)
    raise ValueError(f"unknown obligation direction {direction!r}")


def _adjusted_cold_weight_read(
    op: OpSpec,
    meta: Mapping[str, object],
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


def derive_default_obligations(
    scenario, demands, aliases, covered, rank_ops_fn, *,
    mem_covered=None, summary_writes_by_site=None, pp_log=None,
    suppressed_ops: set[tuple[int, str]] | frozenset[tuple[int, str]] = frozenset(),
    partial_adjustments: Mapping[tuple[int, str], tuple[int, int, str | None, tuple[int, int, int] | None]] | None = None,
):
    """Derive per-(replica, stage, die, op) default obligations and die placements.

    [Cohesive-Pipeline] Single-pass current-op default compute, communication, and
    interval-subtracted read/write obligation derivation.
    """
    atomic = getattr(scenario, "atomic_step", None)
    case = getattr(atomic, "case", None) or getattr(scenario, "case", None)
    dies = tuple(demands.devices)
    parallel = getattr(getattr(case, "runtime", None), "parallel", None)
    tp_width = (int(parallel.tp) * int(parallel.pcp)) if parallel is not None else 1
    pp_stages = int(parallel.pp) if parallel is not None else 1
    default_dt = str(getattr(getattr(case, "model", None), "compute_dtype", "") or "").strip()
    matrix_policy = str(getattr(getattr(case, "runtime", None), "matrix_compute_policy", "auto") or "auto")

    rank_ops = tuple(rank_ops_fn(scenario))
    consumed = {(replica, dep) for replica, op in rank_ops for dep in getattr(op, "deps", ())}
    multi_rank = len(demands.devices) > 1
    mem_cov = covered if mem_covered is None else mem_covered
    summary_writes = summary_writes_by_site or {}
    adj_map = partial_adjustments or {}

    topology = _scenario_topology(scenario, demands)
    active_rank_ops: list[tuple[int, OpSpec, dict]] = []
    op_occurrences_by_stage_id: dict[tuple[int, str], set[OpOccurrence]] = defaultdict(set)
    all_replicas_set: set[int] = set()
    for replica, op in rank_ops:
        if (replica, op.op_id) in aliases or op.op_id in aliases or (replica, op.op_id) in suppressed_ops:
            continue
        meta = dict(op.metadata)
        stage, die = _resolve_op_die(op, meta, replica, dies, tp_width, pp_stages)
        occ = OpOccurrence(replica=replica, stage=stage, rank=die, op_id=op.op_id)
        active_rank_ops.append((replica, op, meta))
        op_occurrences_by_stage_id[(stage, op.op_id)].add(occ)
        all_replicas_set.add(replica)
    all_replicas = tuple(sorted(all_replicas_set))
    rank_actions_by_occ = _project_reshard_actions_by_occ(
        active_rank_ops, parallel=parallel, dies=dies, tp_width=tp_width, pp_stages=pp_stages,
    )
    region_reshards_by_op: dict[str, list[ReshardAction]] = defaultdict(list)
    for reg in tuple(getattr(scenario, "semantic_regions", ()) or ()):
        for act in getattr(reg, "irreducible_reshards", ()) or ():
            act_oid = str(getattr(act, "op_id", "") or "").strip()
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
    stage_devices_cache: dict[tuple[int, int], tuple] = {}
    seen: set[tuple[int, int, str]] = set()
    seen_comm: set[OpOccurrence] = set()
    seen_invocations: set[str] = set()
    charged_mc2_phases: set[tuple[int, int, str]] = set()

    for replica, op in rank_ops:
        if (replica, op.op_id) in aliases or op.op_id in aliases or (replica, op.op_id) in suppressed_ops:
            continue
        meta = dict(op.metadata)
        stage, die = _resolve_op_die(op, meta, replica, dies, tp_width, pp_stages)
        occ = OpOccurrence(replica=replica, stage=stage, rank=die, op_id=op.op_id)
        placements.setdefault(die, (replica, stage))
        key = (replica, stage, op.op_id)
        owners = frozenset(((replica, op.op_id),)) if pp_log is not None else frozenset()
        adj = adj_map.get((replica, op.op_id))
        sub_flops = adj[0] if adj is not None else 0
        sub_wt_bytes = adj[1] if adj is not None else 0
        canon_wt_alloc = adj[2] if adj is not None else None
        has_explicit_work = bool(meta.get("semantic_work"))
        has_matrix = has_vector = has_link = False
        if not has_explicit_work and key not in seen and key not in covered:
            seen.add(key)
            has_matrix, has_vector = _accumulate_op_compute(
                op, meta, demands=demands, replica=replica, stage=stage, die=die,
                dies=dies, tp_width=tp_width, pp_stages=pp_stages, default_dt=default_dt,
                matrix_policy=matrix_policy, stage_devices_cache=stage_devices_cache,
                matrix_work=matrix_work, vector_work=vector_work, pp_log=pp_log,
                subtract_flops=sub_flops,
            )
        if occ not in seen_comm and key not in covered and not meta.get("mandatory_comm_wire_bytes_by_link") and (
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
        for host_dir, host_bytes in _extract_op_host_transfers(op, meta):
            if demands.charge_host_transfer(
                (replica, stage, die), host_dir, host_bytes, pp_log=pp_log, owners=owners,
            ):
                has_host_transfer = True
        req_pwrite = _persistent_cache_write(op, meta, die, replica, stage)
        if key not in mem_cov:
            explicit_reads = tuple(meta.get("read_obligations", ()) or ())
            explicit_writes = tuple(meta.get("write_obligations", ()) or ())
            has_explicit_mem = (
                "read_obligations" in meta
                or "write_obligations" in meta
                or bool(extract_directional_access_records(meta))
            )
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

        if (
            not (has_explicit_work or has_explicit_mem or has_matrix or has_vector or has_link or has_host_transfer)
            and key not in covered and key not in mem_cov
        ):
            b_read, b_write, b_mte2, b_mte3 = _pure_copy_boundary(
                op, meta, die, replica, stage, consumed, aliases,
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
        engines = ("cube", "aiv_simt") if path and path.simt_ub_carveout_bytes else ("cube",)
        work_items.append(SemanticWorkItem(
            f"mac:r{replica}.p{stage}.d{die}:{dt}", "matrix_mac", dt, flops, engines,
            die=die, replica=replica, pp_stage=stage,
        ))
    for (replica, stage, die), ops_count in vector_work.items():
        path = demands.paths.get(die)
        engines = ("aiv_simd", "aiv_simt") if path and path.simt_ub_carveout_bytes else ("aiv_simd",)
        work_items.append(SemanticWorkItem(
            f"vec:r{replica}.p{stage}.d{die}", "vector_alu", "fp32", ops_count, engines,
            die=die, replica=replica, pp_stage=stage,
        ))

    if not (work_items or read_obs or write_obs):
        return (), placements
    return (FusedRegionSummary(
        tier="K1", region_id="scenario_compulsory_floor", op_ids=(), semantic_work=tuple(work_items),
        issued_cube_flops_by_dtype=(), vector_ops_by_pipe=(),
        read_obligations=tuple(read_obs), write_obligations=tuple(write_obs),
        logical_transfer_bytes=0, issued_copy_bytes=0, dram_sector_bytes=0, turnaround_service_bytes=Fraction(),
        realized_l2_hit_bytes=0, comm_wire_bytes_by_link=(), stars_launch_count=0,
        aicpu_metadata_ms=Fraction(), sram_peaks_bytes=(), spec=None,
    ),), placements


def _extract_op_host_transfers(op: OpSpec, meta: Mapping[str, object]) -> tuple[tuple[str, float], ...]:
    """Extract canonical ``(direction, payload_bytes)`` host DMA transfers for one op."""
    by_dir: dict[str, float] = {}
    res_work = meta.get("resource_work")
    if isinstance(res_work, Mapping):
        for direction in VALID_HOST_DIRECTIONS:
            val = float(res_work.get(direction, 0.0) or 0.0)
            if val > 0.0:
                by_dir[direction] = max(by_dir.get(direction, 0.0), val)
    mf_call = meta.get("memfabric_call")
    if isinstance(mf_call, Mapping):
        mf_dir = str(mf_call.get("direction") or "").strip().lower()
        mf_bytes = float(mf_call.get("payload_bytes", 0.0) or 0.0)
        if mf_dir in VALID_HOST_DIRECTIONS and mf_bytes > 0.0:
            by_dir[mf_dir] = max(by_dir.get(mf_dir, 0.0), mf_bytes)
    for direction, key in (("h2d", "h2d_bytes"), ("d2h", "d2h_bytes")):
        val = float(meta.get(key, 0.0) or 0.0)
        if val > 0.0:
            by_dir[direction] = max(by_dir.get(direction, 0.0), val)
    return tuple((d, by_dir[d]) for d in ("h2d", "d2h") if by_dir.get(d, 0.0) > 0.0)


def _host_transfer_required_pre_lowering(
    op: OpSpec,
    meta: Mapping[str, object],
    *,
    case_obj: object,
    direction: str,
) -> bool:
    """True only when semantic host-origin/sink placement mandates host DMA across feasible alternatives."""
    if meta.get("host_origin_required") is False:
        return False
    if bool(meta.get("device_resident_alternative")) or bool(meta.get("optional_host_offload")):
        return False
    origin_mem = str(meta.get("origin_memory") or "").strip().lower()
    if origin_mem == "device":
        return False
    if meta.get("host_origin_required") is True or bool(meta.get("semantic_host_origin")):
        return True
    if origin_mem == "host":
        return True
    storage_mode = str(meta.get("storage_mode") or "").strip().lower()
    if storage_mode.startswith("host"):
        return True
    if direction == "h2d":
        if any(
            getattr(ob, "initial_residency", "") == "host"
            for ob in (meta.get("read_obligations") or ())
        ):
            return True
        if op.family == "engram_rh2d":
            runtime = getattr(case_obj, "runtime", None)
            if runtime is not None and bool(getattr(runtime, "engram_cpu_offload", False)):
                return True
        if op.family == "kv_offload_h2d":
            mf_call = meta.get("memfabric_call")
            if isinstance(mf_call, Mapping) and float(mf_call.get("payload_bytes", 0.0) or 0.0) > 0.0:
                return True
    elif direction == "d2h":
        if any(
            getattr(ob, "required_final_visibility", "") == "host"
            for ob in (meta.get("write_obligations") or ())
        ):
            return True
        if op.family == "kv_offload_d2h":
            mf_call = meta.get("memfabric_call")
            if isinstance(mf_call, Mapping) and float(mf_call.get("payload_bytes", 0.0) or 0.0) > 0.0:
                return True
    return False


class _Demands:
    def __init__(self, scenario, primitive_table: PrimitiveTable | None, rate_mode: str):
        if rate_mode not in {"engine_ceiling", "certified_upper", "certified_upper_capacity"}:
            raise ValueError(f"unknown lower-bound rate mode {rate_mode}")
        if primitive_table is not None and not isinstance(primitive_table, PrimitiveTable):
            raise ModelingError(f"primitive_table_type_invalid:{type(primitive_table).__name__}")
        self.certified = rate_mode != "engine_ceiling"
        if self.certified and primitive_table is None:
            raise ModelingError("dual_cert_primitive_table_required")
        self.table = primitive_table
        machine = _machine(scenario)
        self.machine = machine
        self.host_dma_rates = resolve_sku_host_dma_rates(machine)
        self.devices = {device.rank: device for device in getattr(machine, "dies", ())}
        self.paths = {die: datapath_for_die(device) for die, device in self.devices.items()}
        self.links = {link.name: link for link in getattr(machine, "links", ())}
        self.directed_resource_rates: dict[str, Fraction] = {}
        if self.table is not None:
            for device in self.devices.values():
                if getattr(device, "sku", ""):
                    validate_table_sku_compatibility(self.table, device.sku)
        self.fixed = defaultdict(Fraction)
        self.sites = []

    def _host_solo_physical_rate(self, scope, direction: str) -> Fraction:
        candidates: list[Fraction] = []
        phys = self.host_dma_rates.get(f"{direction}_physical_ceiling_bps")
        if phys is not None and float(phys) > 0.0:
            candidates.append(Fraction(str(float(phys))))
        svc = self.host_dma_rates.get(f"{direction}_service_bps")
        if svc is not None and float(svc) > 0.0:
            candidates.append(Fraction(str(float(svc))))
        device = self.devices.get(scope[-1])
        if device is not None:
            dev_rate = float(dict(device.rates).get(direction, 0.0) or 0.0)
            if dev_rate > 0.0:
                candidates.append(Fraction(str(dev_rate)))
        if self.machine is not None and hasattr(self.machine, "host_solo_bw_gbps"):
            solo_gbps = self.machine.host_solo_bw_gbps(direction)
            if solo_gbps is not None and float(solo_gbps) > 0.0:
                candidates.append(Fraction(str(float(solo_gbps))) * Fraction(int(BYTES_PER_GB)))
        return max(candidates) if candidates else Fraction(0)

    def _host_rc_physical_rate(self, direction: str) -> Fraction:
        rc_source = str(self.host_dma_rates.get(f"{direction}_rc_physical_ceiling_source") or "")
        rc_phys = self.host_dma_rates.get(f"{direction}_rc_physical_ceiling_bps")
        if rc_source == "explicit_transfer_channel_node_peak" and rc_phys is not None and float(rc_phys) > 0.0:
            return Fraction(str(float(rc_phys)))
        candidates: list[Fraction] = []
        if rc_phys is not None and float(rc_phys) > 0.0:
            candidates.append(Fraction(str(float(rc_phys))))
        if self.machine is not None and hasattr(self.machine, "host_root_complex_ceiling_gbps"):
            rc_gbps = self.machine.host_root_complex_ceiling_gbps(direction)
            if rc_gbps is not None and float(rc_gbps) > 0.0:
                candidates.append(Fraction(str(float(rc_gbps))) * Fraction(int(BYTES_PER_GB)))
        return max(candidates) if candidates else Fraction(0)

    def charge_host_transfer(
        self,
        scope,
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
                node=int(getattr(device, "node", 0)),
                root_complex_id=str(getattr(device, "root_complex_id", "") or "rc0"),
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

    def rate(self, scope, pipe, dtype=""):
        engine = self.engine_rate(scope, pipe, dtype)
        if not self.certified or engine <= 0:
            return engine
        assert self.table is not None
        path = self.paths.get(scope[-1]) if scope[-1] >= 0 else next(iter(self.paths.values()), None)
        capacity = certified_capacity_per_second(self.table, pipe, dtype, path)
        return max(capacity, engine) if capacity is not None else 0

    def engine_rate(self, scope, pipe, dtype):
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
            for link in self.links.values():
                if die not in link.members and link.members:
                    continue
                base_bpms = Fraction(link.effective_peak_capacity_bytes_per_ms)
                ep_rates = [Fraction(r) for rank, r in link.endpoint_rates if rank == die]
                if link.semantics == "per_pair":
                    peers = (
                        sum(1 for rank in link.members if rank != die)
                        if link.members else max(1, len(self.devices) - 1)
                    )
                    egress_bpms = base_bpms * max(1, peers)
                    if ep_rates:
                        egress_bpms = min(egress_bpms, max(ep_rates))
                elif link.semantics in _PORT_LINK_SEMANTICS:
                    egress_bpms = max(ep_rates) if ep_rates else base_bpms
                else:
                    egress_bpms = max((base_bpms, *ep_rates))
                if link.switch_capacity_bytes_per_ms is not None:
                    egress_bpms = min(egress_bpms, Fraction(link.switch_capacity_bytes_per_ms))
                total += MS_PER_SECOND * egress_bpms
            return total
        if pipe.startswith("link_switch_id:"):
            sw_id = pipe.removeprefix("link_switch_id:")
            caps = [
                Fraction(lnk.switch_capacity_bytes_per_ms)
                for lnk in self.links.values()
                if str(getattr(lnk, "switch_id", "") or "").strip() == sw_id
                and lnk.switch_capacity_bytes_per_ms is not None
            ]
            return MS_PER_SECOND * max(caps) if caps else 0
        if pipe.startswith("link_switch:"):
            link = self.links.get(pipe.removeprefix("link_switch:"))
            return (
                MS_PER_SECOND * Fraction(link.switch_capacity_bytes_per_ms)
                if (link is not None and link.switch_capacity_bytes_per_ms is not None)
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
            if link.switch_capacity_bytes_per_ms is not None:
                cap_bpms = min(cap_bpms, Fraction(link.switch_capacity_bytes_per_ms))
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
            if link.switch_capacity_bytes_per_ms is not None:
                cap_bpms = min(cap_bpms, Fraction(link.switch_capacity_bytes_per_ms))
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
            return max(Fraction(path.hbm_read_bytes_per_s), Fraction(rates.get("hbm", 0)))
        if pipe == "hbm_bus_w":
            return max(Fraction(path.hbm_write_bytes_per_s), Fraction(rates.get("hbm", 0)))
        if pipe == "mte2_total":
            split = sum(Fraction(rates.get(key, 0)) for key in ("mte2_aic", "mte2_aiv"))
            return split if split > 0 else Fraction(rates.get("mte2", 0))
        if pipe == "write_total":
            return sum(Fraction(rates.get(key, 0)) for key in ("fixpipe", "mte3"))
        return rates.get(pipe, rates.get("l2", 0) if pipe == "l2_bw" else 0)

    def charge(self, scope, pipe, work, *, dtype="", rate_pipe=None, rows=None):
        rate = self.rate(scope, rate_pipe or pipe, dtype)
        if rate > 0 and work > 0:
            destination = self.fixed if rows is None else rows
            destination[(*scope, pipe)] += Fraction(work) * NS_PER_SECOND / Fraction(rate)

    def transfer(self, scope, direction, size, *, rows=None, copy=True):
        read = direction == "read"
        own = "hbm_bus_r" if read else "hbm_bus_w"
        other = "hbm_bus_w" if read else "hbm_bus_r"
        path = self.paths.get(scope[-1])
        self.charge(scope, own, size, rows=rows)
        if path is not None and not self.certified:
            self.charge(scope, other, Fraction(path.hbm_rw_alpha) * size, rate_pipe=own, rows=rows)
        if copy:
            self.charge(scope, "mte2_total" if read else "write_total", size, rows=rows)

    def add_site(self, modes, *, keep_site: bool = False):
        if len(modes) == 1 and not keep_site:
            for resource, ns in modes[0].items():
                self.fixed[resource] += ns
        elif modes:
            self.sites.append(modes)

    def program(self):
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
        clone = object.__new__(_Demands)
        clone.certified = self.certified
        clone.table = self.table
        clone.devices = self.devices
        clone.paths = self.paths
        clone.links = self.links
        clone.directed_resource_rates = dict(self.directed_resource_rates)
        clone.fixed = defaultdict(Fraction)
        clone.sites = []
        return clone


def _engine_modes(demands, item):
    scope = item.replica, item.pp_stage, item.die
    modes = []
    for engine in dict.fromkeys(item.admitted_engines):
        mode = defaultdict(Fraction)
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
        radix = defaultdict(Fraction)
        demands.charge(scope, "vector", item.logical_ops, rate_pipe="radix_hist256", rows=radix)
        if radix:
            modes.append(radix)
    return modes


def _die_buffers(demands: _Demands, die: int) -> dict[str, int]:
    device = demands.devices.get(die)
    raw = getattr(device, "buffers", ()) if device is not None else ()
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


def _bits_for_dtype(raw: object, default_bits: int = _DEFAULT_OPERAND_BITS) -> int:
    tok = str(raw or "").strip().lower()
    if not tok:
        return default_bits
    try:
        return max(1, int(round(float(dtype_bytes(tok)) * _BITS_PER_BYTE)))
    except ModelingError:
        return default_bits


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
    meta: Mapping[str, object],
    operand_pair: tuple[Mapping[str, object], Mapping[str, object]] | None,
) -> bool:
    """Fail-closed proof that contraction operands A and B occupy disjoint physical byte storage."""
    if meta.get("distinct_operands") is False or operand_pair is None:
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
    if not isinstance(int_a, (tuple, list)) or not isinstance(int_b, (tuple, list)):
        return False
    return not _intervals_overlap(int_a, int_b)


def _operand_k_injective(bind: Mapping[str, object], outer_u: int, red_k: int) -> bool:
    """Exact fail-closed K-injectivity check over affine strides (via ``gcd``) or native layouts."""
    if outer_u <= 0 or red_k <= 0 or bind.get("broadcast"):
        return False
    elem_bits = bind.get("elem_bits")
    if type(elem_bits) is not int or elem_bits <= 0:
        return False
    shape = bind.get("shape")
    if not isinstance(shape, (tuple, list)) or len(shape) != _MATRIX_2D_RANK:
        return False
    s0, s1 = shape[0], shape[1]
    if type(s0) is not int or type(s1) is not int:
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
    if not isinstance(strides, (tuple, list)) or len(strides) != _MATRIX_2D_RANK:
        return False
    if type(strides[0]) is not int or type(strides[1]) is not int:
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
    meta: Mapping[str, object],
    m: int,
    n: int,
    k: int,
    operand_pair: tuple[Mapping[str, object], Mapping[str, object]] | None,
) -> bool:
    """Fail-closed proof that (i, k) and (j, k) map injectively without broadcast or grouping."""
    del op
    if meta.get("address_injective_across_k") is False or operand_pair is None:
        return False
    if meta.get("broadcast_k") or meta.get("broadcast_operands") or meta.get("broadcast"):
        return False
    if any(meta.get(key) == 0 for key in ("k_stride", "stride_a_k", "stride_b_k")):
        return False
    if int(meta.get("matrix_groups", 1) or 1) != 1:
        return False
    if str(meta.get("matrix_mapping_domain") or "").strip().lower() in _GROUPED_MAPPING_DOMAINS:
        return False
    return _operand_k_injective(operand_pair[0], m, k) and _operand_k_injective(operand_pair[1], n, k)


def _matrix_op_contraction(
    op: OpSpec,
    meta: Mapping[str, object],
    *,
    replica: int,
    stage: int,
    die: int,
    capacity_bytes: int,
    operand_pair: tuple[Mapping[str, object], Mapping[str, object]] | None = None,
) -> BilinearContractionSpec | None:
    if capacity_bytes <= 0 or meta.get("program_kind") != "matmul":
        return None
    shape = getattr(op, "local_shape", ())
    if len(shape) != _MATRIX_SHAPE_RANK:
        return None
    m, n, k = (int(shape[0]), int(shape[1]), int(shape[2]))
    if m <= 0 or n <= 0 or k <= 0 or int(round(getattr(op, "flops", 0) or 0)) != 2 * m * n * k:
        return None
    p_abi = getattr(op, "precision_abi", None)
    in_dt = (p_abi.input_dtype if p_abi is not None else "") or meta.get("activation_format") or op.dtype
    wt_dt = (p_abi.weight_dtype if p_abi is not None else "") or meta.get("weight_format") or op.dtype
    acc_dt = (p_abi.accum_dtype if p_abi is not None else "") or ""
    bits_a = _bits_for_dtype(in_dt)
    bits_b = _bits_for_dtype(wt_dt)
    bound_pair = operand_pair if operand_pair is not None else bind_contraction_operands((op,)).get(op.op_id)
    distinct = _prove_distinct_contraction_operands(meta, bound_pair)
    k_injective = _prove_k_injective_contraction(op, meta, m, n, k, bound_pair)
    return BilinearContractionSpec(
        contraction_id=op.op_id,
        die=die,
        m=m,
        n=n,
        k_red=k,
        bits_a=bits_a,
        bits_b=bits_b,
        bits_acc=_bits_for_dtype(acc_dt, _DEFAULT_ACCUM_BITS),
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


def _choice_site_components(
    choice_sites: Sequence[_RepresentationChoiceSite],
) -> list[list[_RepresentationChoiceSite]]:
    """Group choice sites into connected components over overlapping physical read keys."""
    if not choice_sites:
        return []
    ordered = sorted(choice_sites, key=lambda site: site.site_key)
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
) -> list[dict]:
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
    variants: list[dict] = []
    for combo in product(*choices):
        row: dict = defaultdict(Fraction)
        for pipe, dt, ops_cnt in combo:
            demands.charge(scope, pipe, ops_cnt, dtype=dt, rows=row)
        variants.append(row)
    return variants


def _mode_combo_surplus_by_die(
    combo: Sequence[_ChoiceModeSpec],
    fixed_cuts: Mapping[int, object],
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
) -> list[dict]:
    """Build coupled compute + HBM + per-mode surplus vectors for one joint mode combination."""
    per_site_variants = [
        _mode_engine_variants(demands, site.scope, mode.compute_work)
        for site, mode in zip(comp, combo, strict=False)
    ]
    scope_by_die = {site.scope[-1]: site.scope for site in comp}
    surp_dies = sorted(mode_surplus_by_die.items())
    expanded: list[dict] = []
    for eng_combo in product(*per_site_variants):
        base_row: dict = defaultdict(Fraction)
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
            for (die, surp), direction in zip(surp_dies, dirs, strict=False):
                demands.transfer(scope_by_die[die], direction, surp, rows=s_row, copy=False)
            expanded.append(s_row)
    return expanded


def _emit_choice_sites(
    demands: _Demands,
    choice_sites: Sequence[_RepresentationChoiceSite],
    fixed_read_sectors: Mapping[tuple[int, str, int], _SectorSet],
    fixed_read_bytes: Mapping[tuple[int, str, int], int],
    fixed_cuts: Mapping[int, object],
    *,
    sectors: int,
    pp_log: _PpIntervalOwnershipLog | None = None,
) -> dict[int, int]:
    """Emit connected-component choice sites at identical per-site rounding boundaries."""
    max_choice_read_by_die: dict[int, int] = defaultdict(int)
    for comp in _choice_site_components(choice_sites):
        comp_modes: list[dict] = []
        comp_max_read: dict[int, int] = defaultdict(int)
        comp_owners = frozenset().union(*(site.owners for site in comp))
        for combo in product(*(site.modes for site in comp)):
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
    onchip_by_die: Mapping[int, list[object]],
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
        scope = (*placements.get(die, (first.replica, first.pp_stage)), die)
        read_mode = defaultdict(Fraction)
        demands.charge(scope, "l2_bw", best, rows=read_mode)
        demands.charge(scope, "mte2_total", best, rows=read_mode)
        write_mode = defaultdict(Fraction)
        demands.charge(scope, "l2_bw", best, rows=write_mode)
        demands.charge(scope, "write_total", best, rows=write_mode)
        modes = [m for m in (read_mode, write_mode) if m]
        if modes:
            demands.add_site(modes)


def _memory_demands(
    demands,
    scenario,
    summaries,
    placements,
    contractions,
    *,
    matrix_ops=(),
    enforce_l2_floor: bool = False,
    choice_sites: Sequence[_RepresentationChoiceSite] = (),
    pp_log: _PpIntervalOwnershipLog | None = None,
    access_records: Sequence[object] = (),
):
    by_die = defaultdict(list)
    onchip_by_die: dict[int, list[object]] = defaultdict(list)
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
        replica, stage, die, op, meta = entry[:5]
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
    sectors = getattr(scenario, "sector_bytes", SECTOR_BYTES)
    all_access_records: list[object] = list(access_records)
    all_access_records.extend(extract_directional_access_records(getattr(scenario, "directional_hbm_accesses", None)))
    all_access_records.extend(extract_directional_access_records(getattr(scenario, "admission_memory_view", None)))
    cuts, fixed_read_sectors, fixed_read_bytes = _compute_compulsory_hbm_cut_and_reads(
        summaries, sector_bytes=sectors, access_records=all_access_records,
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
            from .reload_bounds import CompulsoryHbmCut
            adjusted_cuts[die] = CompulsoryHbmCut(die, extra, 0, 1, 0)
    for die, specs in by_die.items():
        first = specs[0]
        scope = (*placements.get(die, (first.replica, first.pp_stage)), die)
        results = tuple(direct_mac_pebble_reload_bound(spec) for spec in specs)
        for site in build_surplus_coupling_sites(
            adjusted_cuts, results, write_free_by_die={die: all(spec.write_free for spec in specs)},
        ):
            modes = []
            for name, _ in site.modes:
                direction = "read" if name == "mode_surplus_read" else "write"
                mode = defaultdict(Fraction)
                demands.transfer(scope, direction, site.surplus_bytes, rows=mode, copy=False)
                modes.append(mode)
            demands.add_site(modes)
    _charge_onchip_pebble_reload(demands, placements, onchip_by_die)


def summary_matches_canonical(summary, canonical) -> bool:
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


def canonical_region_summaries(scenario, applied, *, resolver=None):
    """Derive canonical per-site summaries for catalog-bound regions without importing ``catalog_replay``."""
    templates = {
        (getattr(binding, "replica", 0), binding.target_op): binding
        for binding in applied.template_bindings
    }
    atomic = {entry.replica: entry for entry in scenario.atomic_ops}
    streams = {stream.rank: stream for stream in applied.streams}
    if resolver is None:
        memo: dict = {}

        def _default_resolver(scen, rank_atomic, op, tpl, app, stream):
            resolved = _memoized_catalog_lowering(
                scen, rank_atomic, op, tpl, app, stream, memo, need_program=False,
            )
            return None if resolved is None else resolved[2]

        resolver = _default_resolver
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


def _check_region_summary_bindings(scenario, applied, summaries, *, require_catalog: bool = False):
    if not summaries:
        return
    from .apply import _die

    fusions = {f"rewrite:{edit.edit_id}" for edit in applied.plan.edits if isinstance(edit.operation, FuseRegion)}
    members = {region: atoms for region, atoms in applied.absorbed_atoms if region in fusions}
    members.update(
        (binding.target_op, (binding.target_op,))
        for binding in applied.template_bindings
        if binding.target_op not in members
    )
    bound = defaultdict(set)
    for rank in applied.executable:
        for op in rank.ops:
            if op.op_id in members and (op.op_id not in fusions or op.family == "rewrite_fused"):
                die = _die(scenario, rank.replica, op.stage).rank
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


def _op_has_scenario_compute_or_comm(op, meta: Mapping[str, object]) -> bool:
    """Return True iff scenario op already declares compute, communication, or semantic work."""
    return bool(
        meta.get("semantic_work")
        or (getattr(op, "flops", 0) or 0) > 0
        or any(fl > 0 for _, fl in (getattr(op, "matrix_flops", ()) or ()))
        or int(getattr(op, "vector_ops", 0) or 0) > 0
        or int(getattr(op, "link_bytes", 0) or 0) > 0
    )


def _op_has_scenario_hbm_proof(op, meta: Mapping[str, object]) -> bool:
    """Return True iff scenario metadata grounds compulsory HBM obligations for ``op``."""
    if any(
        getattr(ob, "initial_residency", None) == "hbm_cold"
        for ob in (meta.get("read_obligations") or ())
    ):
        return True
    if any(
        getattr(ob, "required_final_visibility", None) in {"device", "host"}
        for ob in (meta.get("write_obligations") or ())
    ):
        return True
    if _cold_weight_read(op, meta, 0, require_explicit_id=True) is not None:
        return True
    if _persistent_cache_write(op, meta, 0, 0, 0) is not None:
        return True
    return (
        not _op_has_scenario_compute_or_comm(op, meta)
        and meta.get("initial_residency") != "l2_warm"
        and int(getattr(op, "hbm_bytes", 0) or 0) > 0
    )


def _summary_covered_sites(
    summaries: list[FusedRegionSummary],
    op_meta_by_site: Mapping[tuple[int, str], tuple[OpSpec, dict]],
    op_meta_by_id: Mapping[str, list[tuple[OpSpec, dict]]],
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
                if ob_dies and meta.get("die") is not None and meta.get("die") not in ob_dies:
                    continue
                coord = (rep, int(getattr(op, "stage", 0)), op_id)
                covered.add(coord)
                if summary.write_obligations:
                    summary_writes[coord].extend(summary.write_obligations)
    return covered, summary_writes


def _matched_summary_ops(
    summary: FusedRegionSummary,
    op_meta_by_site: Mapping[tuple[int, str], tuple[OpSpec, dict]],
    op_meta_by_id: Mapping[str, list[tuple[OpSpec, dict]]],
) -> list[tuple[OpSpec, dict]]:
    """Resolve scenario atomic ``(op, meta)`` pairs referenced by ``summary.op_ids``."""
    op_ids = tuple(getattr(summary, "op_ids", ()) or ())
    if not op_ids:
        return []
    replicas = {item.replica for item in getattr(summary, "semantic_work", ())}
    matched: list[tuple[OpSpec, dict]] = []
    for op_id in op_ids:
        if replicas:
            for rep in replicas:
                pair = op_meta_by_site.get((rep, op_id))
                if pair is not None:
                    matched.append(pair)
        else:
            matched.extend(op_meta_by_id.get(op_id, ()))
    return matched


def _scenario_case(scenario):
    if scenario is None:
        return None
    atomic = getattr(scenario, "atomic_step", None)
    return getattr(atomic, "case", None) or getattr(scenario, "case", None)


def _layer_plan_map(case_obj) -> dict[int, object]:
    model = getattr(case_obj, "model", None)
    plans = getattr(model, "layer_plans", ()) or ()
    return {int(plan.index): plan for plan in plans}


def _op_model_scope(op: OpSpec, meta: Mapping[str, object]) -> str:
    layer_scope = str(meta.get("layer_scope") or "").strip().lower()
    if op.phase in {"draft", "draft_prefill"} or op.op_id.startswith("draft") or layer_scope in {"draft", "mtp", "dspark"}:
        return "draft"
    if op.op_id.startswith("media") or op.family.startswith("vision_"):
        return "vision"
    return "target"


def _kda_decay_composition_admissible(plan, model, parallel) -> bool:
    """Return True iff the source KDA layer satisfies the offline BF16 F_b @ F_a composition contract."""
    if plan is None or model is None:
        return False
    if str(getattr(plan, "attention", "") or "") != "kda":
        return False
    heads = int(getattr(plan, "linear_value_heads", 0) or getattr(plan, "linear_heads", 0) or 0)
    keys = int(getattr(plan, "linear_key_heads", 0) or getattr(plan, "linear_heads", 0) or 0)
    dk = int(getattr(plan, "linear_key_head_dim", 0) or getattr(plan, "linear_head_dim", 0) or 0)
    tp = max(1, int(getattr(parallel, "tp", 1) or 1))
    if (
        heads <= 0 or heads != keys or heads % tp != 0 or dk <= 0
        or getattr(plan, "gate_rank", 0)
        or dk != int(getattr(plan, "linear_head_dim", 0) or 0)
        or str(getattr(model, "activation_dtype", "") or "").lower() != "bf16"
    ):
        return False
    from mindie_agent.sim.catalog.quant import projection_quant
    _resolve_kda_f_quant = CanonicalOriginSpine._resolve_kda_f_quant
    _representation = CanonicalOriginSpine.projection_representation

    quant = _resolve_kda_f_quant(projection_quant(model.quant, plan))
    if any(quant.for_category("kda." + role).format_for("kda." + role) != "bf16"
           for role in ("b", "f_a", "f_b", "f", "g")):
        return False
    return len({_representation(quant, "kda." + role) for role in ("b", "f", "g")}) == 1


def _kda_term_packed_bytes(
    plan, model, parallel, term_name: str, fallback_rows: int, fallback_cols: int,
) -> int:
    """Resolve exact per-rank packed weight bytes for one KDA decay term from catalog weight terms."""
    if plan is not None and model is not None:
        from mindie_agent.sim.catalog.weight_layer_terms import layer_weight_terms
        from mindie_agent.sim.catalog.weight_terms import term_bytes
        from mindie_agent.sim.schema.parallel import ParallelSpec

        eff_par = parallel if parallel is not None else ParallelSpec()
        terms = {t.name: t for t in layer_weight_terms(plan, model)}
        term = terms.get(term_name)
        if term is not None:
            return int(round(term_bytes(term, model.quant, eff_par)))
    return int(fallback_rows) * int(fallback_cols) * _BF16_ELEMENT_BYTES


def _extract_kda_decay_sites(
    operations: Sequence[tuple[int, OpSpec, dict]],
    *,
    origin_case,
    dies: tuple[int, ...],
    tp_width: int,
    pp_stages: int,
    restrict_to_realized: bool,
    covered: set[tuple[int, int, str]],
    suppressed_ops: set[tuple[int, str]],
    partial_adjustments: dict[tuple[int, str], tuple[int, int, str | None, tuple[int, int, int] | None]],
) -> list[_RepresentationChoiceSite]:
    """Identify canonical KDA decay representation-choice sites across both realizations."""
    plans_by_layer = _layer_plan_map(origin_case)
    model = getattr(origin_case, "model", None)
    parallel = getattr(getattr(origin_case, "runtime", None), "parallel", None)
    by_site: dict[tuple[str, int, int, int, int], dict[str, object]] = {}
    for replica, op, meta in operations:
        stage, die = _resolve_op_die(op, meta, replica, dies, tp_width, pp_stages)
        if (replica, stage, op.op_id) in covered or meta.get("program_kind") != "matmul":
            continue
        slices = meta.get("packed_projection_slices") or ()
        offline = meta.get("offline_composed_weight")
        cat = str(meta.get("quant_category") or meta.get("catalog_category") or "")
        scope_tag = _op_model_scope(op, meta)
        skey = (scope_tag, int(op.layer), replica, stage, die)
        if isinstance(offline, Mapping) and offline.get("category") == "kda.f":
            f_slice = next((s for s in slices if isinstance(s, Mapping) and s.get("category") == "kda.f"), None)
            by_site.setdefault(skey, {})["composed"] = (op, meta, f_slice)
            continue
        f_slice = next((s for s in slices if isinstance(s, Mapping) and s.get("category") == "kda.f"), None)
        if f_slice is not None or cat == "kda.f":
            by_site.setdefault(skey, {})["composed"] = (op, meta, f_slice)
            continue
        fa_slice = next((s for s in slices if isinstance(s, Mapping) and s.get("category") == "kda.f_a"), None)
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
            op, meta, f_slice = parts["composed"]  # type: ignore[misc]
            if len(op.local_shape) != _MATRIX_SHAPE_RANK:
                continue
            tokens, total_n, hidden = (int(op.local_shape[0]), int(op.local_shape[1]), int(op.local_shape[2]))
            d_local = int(f_slice["shape"][1]) if isinstance(f_slice, Mapping) else total_n
            r_dim = int(getattr(plan, "linear_key_head_dim", 0) or getattr(plan, "linear_head_dim", 0) or 0)
            w_f = _kda_term_packed_bytes(plan, model, parallel, "kda_composed_f", d_local, hidden)
            w_fa = _kda_term_packed_bytes(plan, model, parallel, "kda_f_a", r_dim, hidden) if r_dim > 0 else 0
            w_fb = _kda_term_packed_bytes(plan, model, parallel, "kda_f_b", d_local, r_dim) if r_dim > 0 else 0
            packed_with_others = isinstance(f_slice, Mapping) and total_n > d_local
            w_bg = 0
            if packed_with_others:
                total_wt = int(meta.get("packed_weight_bytes") or meta.get("weight_bytes") or 0)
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
        fa_op, fa_meta, fa_slice = parts["f_a"]  # type: ignore[misc]
        fb_op, fb_meta = parts["f_b"]  # type: ignore[misc]
        if len(fa_op.local_shape) != _MATRIX_SHAPE_RANK or len(fb_op.local_shape) != _MATRIX_SHAPE_RANK:
            continue
        tokens, total_n, hidden = (int(fa_op.local_shape[0]), int(fa_op.local_shape[1]), int(fa_op.local_shape[2]))
        r_dim = int(fa_slice["shape"][1]) if isinstance(fa_slice, Mapping) else total_n
        d_local = int(fb_op.local_shape[1])
        w_fa = _kda_term_packed_bytes(plan, model, parallel, "kda_f_a", r_dim, hidden)
        w_fb = int(fb_meta.get("packed_weight_bytes") or fb_meta.get("weight_bytes") or _kda_term_packed_bytes(plan, model, parallel, "kda_f_b", d_local, r_dim))
        packed_with_others = isinstance(fa_slice, Mapping) and total_n > r_dim
        w_bg = 0
        if packed_with_others:
            total_wt = int(fa_meta.get("packed_weight_bytes") or fa_meta.get("weight_bytes") or 0)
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
            w_f = d_local * hidden * _BF16_ELEMENT_BYTES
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
    meta: Mapping[str, object],
    matched_group: Mapping[str, object] | None,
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
    view = meta.get("attn_res_view") or (matched_group.get("tensor_view") if matched_group else {}) or {}
    tokens = int(view.get("tokens_local") or view.get("tokens") or (op.local_shape[0] if op.local_shape else 1))
    hidden = int(view.get("hidden") or (op.local_shape[-1] if op.local_shape else 0))
    has_out_norm = bool(view.get("output_norm", False))
    native_vec_actual = int(getattr(op, "vector_ops", 0) or 0)
    native_vec_floor = tokens * (
        _ATTNRES_BYPASS_OPS_PER_ELEM * hidden
        + (_ATTNRES_NORM_OPS_PER_ELEM * hidden if has_out_norm else 0)
    )
    native_vec = (
        0 if (is_global and slot_name == "attn_res:final" and not has_out_norm)
        else (min(native_vec_actual, native_vec_floor) if is_global else native_vec_actual)
    )
    explicit_cold = tuple(
        ob for ob in (meta.get("read_obligations") or ())
        if getattr(ob, "initial_residency", None) == "hbm_cold"
    )
    suppressed_ops.add((replica, op.op_id))
    mode_native = _ChoiceModeSpec(
        "attn_res_native",
        (("vector", "fp32", native_vec),) if native_vec > 0 else (),
        explicit_cold,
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
    matched_group: Mapping[str, object],
    *,
    by_rep_id: Mapping[tuple[int, str], tuple[OpSpec, dict]],
    consumers_by_rep: Mapping[tuple[int, str], list[str]],
    plan,
    model,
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
    covered: set[tuple[int, int, str]],
    suppressed_ops: set[tuple[int, str]],
) -> _RepresentationChoiceSite | None:
    """Build one representation-choice site from a generic decomposed AttentionResidual group."""
    member_ids = tuple(str(oid) for oid in (matched_group.get("op_ids") or ()) if (replica, str(oid)) in by_rep_id)
    if not member_ids or any((replica, int(by_rep_id[replica, oid][0].stage), oid) in covered for oid in member_ids):
        return None
    site_ids = list(member_ids)
    anchor_id = str(matched_group.get("anchor") or member_ids[-1])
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
    view = matched_group.get("tensor_view") or {}
    tokens = int(view.get("tokens") or 1)
    hidden = int(view.get("hidden") or 0)
    mat_flops_by_dt: dict[str, int] = defaultdict(int)
    gen_vec = 0
    gen_reads: list[TensorRangeObligation] = []
    for oid in site_ids:
        m_op, m_meta = by_rep_id[replica, oid]
        suppressed_ops.add((replica, oid))
        if not (is_global and m_op.family in _PRE_LOWERING_NON_COMPUTE_FAMILIES):
            pairs = getattr(m_op, "matrix_flops", ()) or ((m_op.dtype or "fp32", getattr(m_op, "flops", 0)),)
            for dt, fl in pairs:
                if fl > 0:
                    mat_flops_by_dt[str(dt or "fp32")] += int(fl)
            vec = int(getattr(m_op, "vector_ops", 0) or 0)
            if vec > 0 and not m_meta.get("inline_epilogue_absorbable"):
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
        and (plan is None or int(getattr(plan, "residual_block_size", 0) or 0) > 0)
        and (model is None or str(getattr(model, "activation_dtype", "bf16") or "bf16").lower() == "bf16")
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
    operations: Sequence[tuple[int, OpSpec, dict]],
    *,
    origin_case,
    dies: tuple[int, ...],
    tp_width: int,
    pp_stages: int,
    restrict_to_realized: bool,
    is_global: bool,
    covered: set[tuple[int, int, str]],
    suppressed_ops: set[tuple[int, str]],
) -> list[_RepresentationChoiceSite]:
    """Identify canonical block attention-residual choice sites across generic & native realizations."""
    plans_by_layer = _layer_plan_map(origin_case)
    model = getattr(origin_case, "model", None)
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
        subgraphs = meta.get("structure_subgraphs") or ()
        matched_group = next(
            (g for g in subgraphs if isinstance(g, Mapping) and g.get("role") == "attn_res_prefix_point"),
            None,
        )
        if matched_group is None and op.family != "attn_res_prefix":
            continue
        group_key = str(matched_group.get("key") or op.op_id) if matched_group is not None else op.op_id
        if (replica, group_key) in seen_groups:
            continue
        seen_groups.add((replica, group_key))
        scope_tag = _op_model_scope(op, meta)
        layer_idx = int(op.layer)
        slot_name = _attnres_slot_name(group_key, op.op_id)
        proj_alloc = f"attn_res_proj:{scope_tag}:r{replica}.p{stage}.l{layer_idx}:{slot_name}"
        if op.family == "attn_res_prefix":
            sites.append(_native_attnres_choice_site(
                op, meta, matched_group,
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
    operations: Sequence[tuple[int, OpSpec, dict]],
    *,
    origin_case,
    dies: tuple[int, ...],
    tp_width: int,
    pp_stages: int,
    restrict_to_realized: bool,
    is_global: bool,
    covered: set[tuple[int, int, str]] = frozenset(),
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


def _canonical_dtype_token(raw: object) -> str:
    tok = str(raw or "").strip().lower().replace("-", "_")
    if not tok:
        return ""
    return _DTYPE_ALIASES.get(tok, tok)


def _declared_op_output_dtype(op: OpSpec, meta: Mapping[str, object]) -> str:
    p_abi = getattr(op, "precision_abi", None)
    if p_abi is not None and getattr(p_abi, "output_dtype", ""):
        return _canonical_dtype_token(p_abi.output_dtype)
    typed_outs = meta.get("typed_outputs")
    if isinstance(typed_outs, (tuple, list)) and typed_outs and isinstance(typed_outs[0], Mapping):
        dt = _canonical_dtype_token(typed_outs[0].get("dtype"))
        if dt:
            return dt
    for key in ("output_dtype", "output_format"):
        dt = _canonical_dtype_token(meta.get(key))
        if dt:
            return dt
    return _canonical_dtype_token(getattr(op, "dtype", ""))


def _declared_op_input_dtype(
    op: OpSpec, meta: Mapping[str, object], pred_id: str, pred_out_dt: str,
) -> str:
    declared = ""
    for key in ("typed_inputs", "input_ports"):
        ports = meta.get(key)
        if isinstance(ports, (tuple, list)):
            for port in ports:
                if isinstance(port, Mapping) and (not port.get("producer") or port.get("producer") == pred_id):
                    dt = _canonical_dtype_token(port.get("dtype"))
                    if dt:
                        declared = dt
                        break
        if declared:
            break
    if not declared:
        p_abi = getattr(op, "precision_abi", None)
        if p_abi is not None and getattr(p_abi, "input_dtype", ""):
            declared = _canonical_dtype_token(p_abi.input_dtype)
    if not declared:
        for key in ("input_dtype", "input_format", "activation_format"):
            dt = _canonical_dtype_token(meta.get(key))
            if dt:
                declared = dt
                break
    if declared and pred_out_dt and declared != pred_out_dt:
        return ""
    return declared or pred_out_dt


def _bijective_shape_match(child: OpSpec, parent: OpSpec, child_meta: Mapping[str, object]) -> bool:
    if child_meta.get("broadcast") or child_meta.get("non_bijective_layout"):
        return False
    sh_c = tuple(int(d) for d in (getattr(child, "local_shape", ()) or ()))
    sh_p = tuple(int(d) for d in (getattr(parent, "local_shape", ()) or ()))
    if not sh_c or not sh_p:
        return True
    if any(d <= 0 for d in sh_c) or any(d <= 0 for d in sh_p):
        return False
    if child.family in _CAST_LOWERING_FAMILIES and sh_c != sh_p:
        return prod(sh_c) == prod(sh_p)
    return prod(sh_c) == prod(sh_p)


def _propagate_lossless_cast_roundtrips(
    operations: Sequence[tuple[int, OpSpec, dict]],
    aliases: Mapping[tuple[int, str], tuple[int, str]],
) -> tuple[set[tuple[int, str]], dict[tuple[int, str], tuple[TensorRangeObligation, ...]]]:
    """Contract terminal lossless identity cast/view chains onto canonical producers in ``L_global``."""
    by_replica: dict[int, list[tuple[OpSpec, dict]]] = defaultdict(list)
    for replica, op, meta in operations:
        by_replica[replica].append((op, meta))
    contracted: set[tuple[int, str]] = set()
    transferred_writes: dict[tuple[int, str], list[TensorRangeObligation]] = defaultdict(list)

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
        out_dt = {oid: _declared_op_output_dtype(op, meta) for oid, (op, meta) in by_id.items()}

        for term_id, (term_op, term_meta) in by_id.items():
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
                    cur_meta.get("state_effect") or cur_meta.get("cache_visible")
                    or getattr(cur_op, "link_bytes", 0) or cur_meta.get("semantic_work")
                    or cur_meta.get("lossy") or cur_meta.get("flush_subnormals") or cur_meta.get("saturate")
                ):
                    break
                deps = data_deps.get(cur_id, ())
                if len(deps) != 1:
                    break
                if cur_id != term_id:
                    if consumers.get(cur_id) != [chain[-1]]:
                        break
                    if any(
                        getattr(ob, "required_final_visibility", None) in {"device", "host"}
                        for ob in (cur_meta.get("write_obligations") or ())
                    ):
                        break
                pred_id = deps[0]
                pred_op, _ = by_id[pred_id]
                if not _bijective_shape_match(cur_op, pred_op, cur_meta):
                    break
                c_out = out_dt[cur_id]
                c_in = _declared_op_input_dtype(cur_op, cur_meta, pred_id, out_dt[pred_id])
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
            prod_id, chosen_chain = best
            for cid in chosen_chain:
                contracted.add((replica, cid))
            term_writes = tuple(
                ob for ob in (term_meta.get("write_obligations") or ())
                if getattr(ob, "required_final_visibility", None) in {"device", "host"}
            )
            if term_writes:
                transferred_writes[replica, prod_id].extend(term_writes)
    return contracted, {k: tuple(v) for k, v in transferred_writes.items()}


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
        region_summaries = getattr(scenario, "region_summaries", ())
    demands = _Demands(scenario, primitive_table, rate_mode)
    hoisted_sites = _proven_hoisted_sites(scenario, applied)
    operations, aliases = _semantic_ops(scenario, hoisted_sites=hoisted_sites)
    summaries = tuple(summary for summary in region_summaries if not _summary_is_aliased(summary, aliases))
    contractions = getattr(scenario, "bilinear_contractions", ())
    placements = dict(getattr(scenario, "die_placements", ()))
    op_meta_by_site = {(replica, op.op_id): (op, meta) for replica, op, meta in operations}
    op_meta_by_id: dict[str, list[tuple[OpSpec, dict]]] = defaultdict(list)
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
    parallel_obj = getattr(getattr(case_obj, "runtime", None), "parallel", None)
    tp_width = (int(parallel_obj.tp) * int(parallel_obj.pcp)) if parallel_obj is not None else 1
    pp_stages = int(parallel_obj.pp) if parallel_obj is not None else 1
    quant_plan = getattr(scenario, "runtime_quant_plan", None) or getattr(semantic_origin, "runtime_quant_plan", None)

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

    quanta: list[int] = []
    event_ids: dict[tuple[int, str], int] = {}
    for replica, op, meta in operations:
        op_stage = int(getattr(op, "stage", 0))
        op_owners = frozenset(((replica, op.op_id),)) if pp_log is not None else frozenset()
        if (replica, op_stage, op.op_id) not in covered and (replica, op.op_id) not in suppressed_ops:
            for item in meta.get("semantic_work", ()):
                add_work(item, op_owners)
        if meta.get("mandatory_comm_wire_bytes_by_link"):
            stage, src_die = _resolve_op_die(op, meta, replica, dies_tuple, tp_width, pp_stages)
            _charge_explicit_comm_map(
                demands, meta, replica=replica, stage=stage, src_die=src_die, dies_tuple=dies_tuple,
                pp_log=pp_log, owners=op_owners,
            )
        for scope, direction, copy_bytes in meta.get("schedule_dependent_memory", ()):
            hit = defaultdict(Fraction)
            demands.charge(scope, "l2_bw", copy_bytes, rows=hit)
            demands.charge(scope, "mte2_total" if direction == "read" else "write_total", copy_bytes, rows=hit)
            miss = defaultdict(Fraction)
            demands.transfer(scope, direction, copy_bytes, rows=miss)
            demands.add_site((hit, miss))
            if pp_log is not None:
                pp_log.sites.append((op_owners, (hit, miss)))

        quantum = meta.get("mandatory_event_quantum_ns")
        has_deps = bool(meta.get("mandatory_event_deps"))
        if not meta.get("independent_prefetch"):
            if quantum is not None:
                if demands.certified:
                    certified = meta.get("certified_mandatory_event_quantum_ns")
                    if certified is None:
                        raise ModelingError(f"dual_cert_missing_certified_event_quantum:{op.op_id}")
                    quantum = min(quantum, certified)
                event_ids[replica, op.op_id] = len(quanta)
                quanta.append(inward_floor_ns(Fraction(quantum)))
            elif has_deps:
                raise ModelingError(f"dual_cert_missing_event_quantum_for_deps:{op.op_id}")

    edges: list[DagEdge] = []
    for replica, op, meta in operations:
        dst_key = (replica, op.op_id)
        if dst_key not in event_ids:
            continue
        raw_deps = tuple(meta.get("mandatory_event_deps", ()) or ())
        if demands.certified and raw_deps:
            certified_deps = dict(meta.get("certified_mandatory_event_deps", ()))
            checked_deps = []
            for pred, wire in raw_deps:
                if pred not in certified_deps:
                    raise ModelingError(f"dual_cert_missing_certified_event_dep:{op.op_id}:{pred}")
                checked_deps.append((pred, min(wire, certified_deps[pred])))
            raw_deps = tuple(checked_deps)
        for predecessor, wire_ns in raw_deps:
            pred_key = (
                (int(predecessor[0]), str(predecessor[1]))
                if isinstance(predecessor, tuple) and len(predecessor) == _PAIR_LEN
                else (replica, str(predecessor))
            )
            source = aliases.get(pred_key, pred_key)
            if source == dst_key or source not in event_ids:
                raise ModelingError(f"dual_cert_missing_event_dep_node:{op.op_id}:{source}")
            edges.append(DagEdge(event_ids[source], event_ids[dst_key], inward_floor_ns(Fraction(wire_ns))))

    mat_ops = _collect_matrix_ops(
        operations, demands, dies_tuple, tp_width, pp_stages,
        quant_plan=quant_plan, suppressed_ops=suppressed_ops, partial_adjustments=partial_adjustments,
    )
    if pp_log is not None:
        for entry in mat_ops:
            pp_log.matrix_ops.append((frozenset(((entry[0], entry[3].op_id),)), entry))
    op_access_records = tuple(
        rec
        for replica, op, meta in operations
        if (replica, op.op_id) not in suppressed_ops
        for rec in extract_directional_access_records(meta)
    )
    _memory_demands(
        demands, scenario, memory_summaries, placements, contractions,
        matrix_ops=mat_ops, choice_sites=choice_sites, pp_log=pp_log,
        access_records=op_access_records,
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
    merged_dag = _merge_event_dags(quanta, edges, pp_dag)
    if merged_dag is not None:
        return program, merged_dag, names
    has_work = any(w > 0 for w in program.global_work) or any(
        w > 0 for modes in program.site_modes for mode in modes for w in mode
    )
    anchors = len(operations) or len(memory_summaries)
    if not (has_work and anchors > 0):
        raise ModelingError("dual_cert_missing_certification_evidence")
    return program, EventDagSpec((0,) * anchors, ()), names


def _resolve_op_die(
    op: OpSpec, meta: Mapping[str, object], replica: int, dies: tuple[int, ...], tp_width: int, pp_stages: int,
) -> tuple[int, int]:
    stage = int(getattr(op, "stage", 0))
    die_idx = (replica * pp_stages + stage) * tp_width
    default_die = dies[die_idx] if 0 <= die_idx < len(dies) else (dies[0] if dies else 0)
    die = _resolve_comm_endpoint_die(meta, _COMM_SRC_DIE_KEYS, default_die, dies)
    assert die is not None
    return stage, die


def _op_has_declared_output_dtype(op: OpSpec, meta: Mapping[str, object]) -> bool:
    return bool(
        getattr(op, "dtype", "")
        or getattr(op, "precision_abi", None) is not None
        or meta.get("output_dtype")
        or meta.get("output_format")
        or meta.get("typed_outputs")
        or meta.get("activation_format")
        or meta.get("input_format")
    )


def _collect_matrix_ops(
    operations: list[tuple[int, OpSpec, dict]],
    demands: _Demands,
    dies: tuple[int, ...],
    tp_width: int,
    pp_stages: int,
    *,
    quant_plan=None,
    suppressed_ops: set[tuple[int, str]] | frozenset[tuple[int, str]] = frozenset(),
    partial_adjustments: Mapping[tuple[int, str], tuple[int, int, str | None, tuple[int, int, int] | None]] | None = None,
) -> tuple[tuple[int, int, int, OpSpec, dict, tuple[Mapping[str, object], Mapping[str, object]] | None], ...]:
    del demands
    matmul_reps = {
        replica for replica, op, meta in operations
        if (replica, op.op_id) not in suppressed_ops and meta.get("program_kind") == "matmul"
    }
    if not matmul_reps:
        return ()
    by_replica: dict[int, list[OpSpec]] = defaultdict(list)
    for replica, op, meta in operations:
        if replica in matmul_reps and (meta.get("program_kind") == "matmul" or _op_has_declared_output_dtype(op, meta)):
            by_replica[replica].append(op)
    bindings_by_rep = {
        rep: bind_contraction_operands(ops, quant_plan=quant_plan)
        for rep, ops in by_replica.items()
    }
    adj_map = partial_adjustments or {}
    out: list[tuple[int, int, int, OpSpec, dict, tuple[Mapping[str, object], Mapping[str, object]] | None]] = []
    for replica, op, meta in operations:
        if (replica, op.op_id) in suppressed_ops or meta.get("program_kind") != "matmul":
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
                adj_b = dict(bind_b)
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
        self.sites: list[tuple[frozenset[tuple[int, str]], tuple[dict, ...]]] = []
        self.read_obs: list[tuple[frozenset[tuple[int, str]], TensorRangeObligation]] = []
        self.write_obs: list[tuple[frozenset[tuple[int, str]], TensorRangeObligation]] = []
        self.mem_summaries: list[tuple[frozenset[tuple[int, str]], FusedRegionSummary]] = []
        self.matrix_ops: list[tuple[frozenset[tuple[int, str]], tuple]] = []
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
        scenario,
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
            engines = ("cube", "aiv_simt") if path and path.simt_ub_carveout_bytes else ("cube",)
            sub.add_site(_engine_modes(sub, SemanticWorkItem(
                f"pp_mac:r{replica}.p{stage}.d{d_id}:{dt}", "matrix_mac", dt, flops, engines,
                die=d_id, replica=replica, pp_stage=stage,
            )))
        for d_id, ops_cnt in sub_vec.items():
            path = sub.paths.get(d_id)
            engines = ("aiv_simd", "aiv_simt") if path and path.simt_ub_carveout_bytes else ("aiv_simd",)
            sub.add_site(_engine_modes(sub, SemanticWorkItem(
                f"pp_vec:r{replica}.p{stage}.d{d_id}", "vector_alu", "fp32", ops_cnt, engines,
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
                    {k: v for k, v in mode.items() if k[:3] == (replica, stage, die)}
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
                tier="K1", region_id=f"pp_owned:r{replica}.p{stage}.d{die}", op_ids=(), semantic_work=(),
                issued_cube_flops_by_dtype=(), vector_ops_by_pipe=(),
                read_obligations=sub_reads, write_obligations=sub_writes,
                logical_transfer_bytes=0, issued_copy_bytes=0, dram_sector_bytes=0,
                turnaround_service_bytes=Fraction(), realized_l2_hit_bytes=0, comm_wire_bytes_by_link=(),
                stars_launch_count=0, aicpu_metadata_ms=Fraction(), sram_peaks_bytes=(), spec=None,
            ))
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
    items: Sequence[tuple[OpSpec, dict]],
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
            for nxt in (parents.get(cur, ()) | children.get(cur, ())) & allowed:
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        components.append(tuple(comp))
    return components


def _build_replica_pp_dag_nodes(
    replica: int,
    items: Sequence[tuple[OpSpec, dict]],
    aliases: Mapping[tuple[int, str], tuple[int, str]],
    *,
    dies: tuple[int, ...],
    tp_width: int,
    pp_stages: int,
    interval_bound_fn,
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
        if meta.get("independent_prefetch") or (p_strict[oid] == 0 and s_strict[oid] == 0):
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
    operations: list[tuple[int, OpSpec, dict]],
    *,
    aliases: Mapping[tuple[int, str], tuple[int, str]] | None = None,
    dies: tuple[int, ...] = (),
    tp_width: int = 1,
    pp_stages: int = 1,
    interval_bound_fn=None,
) -> EventDagSpec | None:
    """Build a separator-keyed PP causal ``EventDagSpec`` with universal-quantifier edges."""
    by_replica: dict[int, list[tuple[OpSpec, dict]]] = defaultdict(list)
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


def _merge_event_dags(
    explicit_quanta: Sequence[int],
    explicit_edges: Sequence[DagEdge],
    pp_dag: EventDagSpec | None,
) -> EventDagSpec | None:
    """Combine explicit ``mandatory_event_*`` and PP causal DAGs as disjoint components."""
    has_explicit = bool(explicit_quanta)
    if not has_explicit and pp_dag is None:
        return None
    if not has_explicit:
        return pp_dag
    if pp_dag is None:
        return EventDagSpec(tuple(explicit_quanta), tuple(explicit_edges))
    offset = len(explicit_quanta)
    shifted = tuple(DagEdge(e.src + offset, e.dst + offset, e.wire_ns) for e in pp_dag.edges)
    merged = EventDagSpec(tuple(explicit_quanta) + pp_dag.node_quantum_ns, tuple(explicit_edges) + shifted)
    return merged if _is_valid_acyclic_dag(merged) else EventDagSpec(tuple(explicit_quanta), tuple(explicit_edges))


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


def _charge_explicit_comm_map(
    demands: _Demands,
    meta: Mapping[str, object],
    *,
    replica: int,
    stage: int,
    src_die: int,
    dies_tuple: tuple[int, ...],
    pp_log: _PpIntervalOwnershipLog | None = None,
    owners: frozenset[tuple[int, str]] = frozenset(),
) -> None:
    for link, byte_count in meta.get("mandatory_comm_wire_bytes_by_link", ()):
        link_spec = demands.links.get(link)
        if link_spec is not None and (link_spec.semantics == "per_pair" or link_spec.semantics in _PORT_LINK_SEMANTICS):
            demands.charge((replica, stage, src_die), f"link:{link}", byte_count)
            if pp_log is not None and owners:
                pp_log.fixed_charges.append((owners, (replica, stage, src_die), f"link:{link}", byte_count, ""))
            if link_spec.semantics in _PORT_LINK_SEMANTICS:
                dst_die = _resolve_comm_endpoint_die(
                    meta, ("destination_die", "dst_die", "destination_rank", "dst_rank", "destination"),
                    None, dies_tuple,
                )
                if dst_die is not None:
                    demands.charge((replica, stage, dst_die), f"link_rx:{link}", byte_count)
                    if pp_log is not None and owners:
                        pp_log.fixed_charges.append((owners, (replica, stage, dst_die), f"link_rx:{link}", byte_count, ""))
            if (sw_pipe := _link_switch_pipe(link_spec)) is not None:
                demands.charge((0, 0, -1), sw_pipe, byte_count)
                if pp_log is not None and owners:
                    pp_log.fixed_charges.append((owners, (0, 0, -1), sw_pipe, byte_count, ""))
        else:
            demands.charge((0, 0, -1), f"link:{link}", byte_count)
            if pp_log is not None and owners:
                pp_log.fixed_charges.append((owners, (0, 0, -1), f"link:{link}", byte_count, ""))
            if link_spec is not None and (sw_pipe := _link_switch_pipe(link_spec)) is not None:
                demands.charge((0, 0, -1), sw_pipe, byte_count)
                if pp_log is not None and owners:
                    pp_log.fixed_charges.append((owners, (0, 0, -1), sw_pipe, byte_count, ""))


def _accumulate_op_compute(
    op: OpSpec,
    meta: Mapping[str, object],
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
    stage_devices_cache: dict[tuple[int, int], tuple],
    matrix_work: dict[tuple[int, int, int, str], int],
    vector_work: dict[tuple[int, int, int], int],
    pp_log: _PpIntervalOwnershipLog | None = None,
    subtract_flops: int = 0,
) -> tuple[bool, bool]:
    resolved_op = op
    weight_fmt = str(meta.get("weight_format") or meta.get("weight_dtype") or "").strip().lower()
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
    dtype = str(getattr(resolved_op, "dtype", "") or default_dt).strip()
    pairs = getattr(resolved_op, "matrix_flops", ()) or ((dtype, getattr(resolved_op, "flops", 0)),)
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
    vec_ops = int(getattr(op, "vector_ops", 0) or 0)
    if vec_ops > 0 and not meta.get("inline_epilogue_absorbable"):
        vector_work[replica, stage, die] += vec_ops
        if pp_log is not None:
            pp_log.vector_work.append((owners, replica, stage, die, vec_ops))
        has_vector = True
    return has_matrix, has_vector


def _is_persistent_state_op(op: OpSpec, meta: Mapping[str, object]) -> bool:
    return bool(meta.get("state_effect") or meta.get("cache_visible") or op.family in _PERSISTENT_STATE_FAMILIES)


def _speculative_recurrent_work_item(
    op: OpSpec,
    meta: Mapping[str, object],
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
    raw_lengths = meta.get("sequence_tokens") or meta.get("lengths")
    if not isinstance(raw_lengths, (tuple, list)) or not raw_lengths:
        return None
    lengths = tuple(int(q) for q in raw_lengths if isinstance(q, int) and not isinstance(q, bool) and q > 0)
    if not lengths or sum(lengths) < 1:
        return None
    heads, dk, dv = (meta.get(k) for k in ("heads", "dk", "dv"))
    if not all(type(v) is int and v > 0 for v in (heads, dk, dv)):
        return None
    state_ops = 2 * sum(lengths) * int(heads) * int(dk) * int(dv)
    actual_mat = sum(int(fl) for _, fl in (getattr(op, "matrix_flops", ()) or ())) or int(getattr(op, "flops", 0) or 0)
    actual_vec = int(getattr(op, "vector_ops", 0) or 0)
    if state_ops <= 0 or state_ops > max(actual_mat, actual_vec):
        return None
    raw_dt = str(getattr(op, "dtype", "") or default_dt or "bf16").strip().lower()
    eff_dt = "bf16" if raw_dt in {"", "fp32", "float32"} else raw_dt
    engines: tuple[Literal["cube", "aiv_simd", "aiv_simt"], ...] = (
        ("cube", "aiv_simd", "aiv_simt") if path.simt_ub_carveout_bytes else ("cube", "aiv_simd")
    )
    return SemanticWorkItem(
        f"pre_rec:r{replica}.p{stage}.d{die}:{op.op_id}", "matrix_mac", eff_dt, state_ops, engines,
        die=die, replica=replica, pp_stage=stage,
    )


def _scenario_topology(scenario, demands: _Demands) -> Topology | None:
    """Resolve physical ``Topology`` for directed obligation lowering when declared."""
    machine = _machine(scenario)
    if (
        machine is None
        or not demands.links
        or not hasattr(machine, "ranks_per_node")
        or not hasattr(machine, "dies_per_package")
    ):
        return None
    case_obj = _scenario_case(scenario)
    parallel = getattr(getattr(case_obj, "runtime", None), "parallel", None)
    if parallel is None:
        if not hasattr(machine, "transfer_channels"):
            return None
        parallel = ParallelSpec(tp=max(1, len(demands.devices)))
    try:
        return Topology(machine, parallel)
    except (ModelingError, ValueError):
        return None


def _link_for_resource_name(demands: _Demands, res_name: str) -> tuple[str | None, object | None]:
    """Match a canonical topology resource string back to its physical ``Link``."""
    text = str(res_name or "")
    if ":link:" in text:
        tail = text.split(":link:", 1)[1]
    elif text.startswith("link:"):
        tail = text[len("link:"):]
    else:
        return None, None
    best_name: str | None = None
    best_link: object | None = None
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
    entry: Mapping[str, object],
    *,
    rank: int | None = None,
) -> Fraction:
    """Sound per-resource ceiling capacity (bytes/s) aligned with Engine physical rates."""
    raw_cap = float(entry.get("capacity_bytes_per_ms", 0.0) or 0.0)
    raw_bpms = Fraction(str(raw_cap)) if raw_cap > 0.0 else Fraction(0)
    kind = str(entry.get("kind") or "")
    if kind in {"switch", "die_injection"}:
        return MS_PER_SECOND * raw_bpms if raw_bpms > 0 else Fraction(0)
    _, lnk = _link_for_resource_name(demands, res_name)
    if lnk is None:
        return MS_PER_SECOND * raw_bpms if raw_bpms > 0 else Fraction(0)
    peak_bpms = Fraction(getattr(lnk, "effective_peak_capacity_bytes_per_ms", 0.0) or 0.0)
    ep_rates_raw = getattr(lnk, "endpoint_rates", ()) or ()
    if rank is not None and ep_rates_raw:
        ep_rates = [Fraction(r) for r_id, r in ep_rates_raw if int(r_id) == int(rank) and float(r) > 0.0]
        if ep_rates:
            peak_bpms = min(peak_bpms, max(ep_rates)) if getattr(lnk, "semantics", "") == "per_pair" else max(ep_rates)
    sw_cap = getattr(lnk, "switch_capacity_bytes_per_ms", None)
    if sw_cap is not None and float(sw_cap) > 0.0:
        peak_bpms = min(peak_bpms, Fraction(sw_cap))
    eff_bpms = max(raw_bpms, peak_bpms)
    return MS_PER_SECOND * eff_bpms if eff_bpms > 0 else Fraction(0)


def _mc2_dedup_key(replica: int, op: OpSpec, meta: Mapping[str, object]) -> tuple[int, int, str] | None:
    """Identify MC2 dispatch/combine phase key so fused protocol+transport bill 1x."""
    if op.family not in _MC2_DEDUP_FAMILIES:
        return None
    mc2_phase = str(meta.get("mc2_phase") or "").strip().lower()
    if mc2_phase not in {"dispatch", "combine"}:
        return None
    return (int(replica), int(getattr(op, "layer", 0)), mc2_phase)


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
    entries: Sequence[tuple[int, OpSpec, dict]],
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
                out[OpOccurrence(replica=replica, stage=stage, rank=die, op_id=op.op_id)] = act
    return out


def _action_belongs_to_replica(
    action: ReshardAction,
    replica: int,
    stage: int,
    topology: Topology | None,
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
    topology: Topology | None,
    replicas: Sequence[int],
) -> ReshardAction | None:
    """Select the region ``ReshardAction`` matching full ``OpOccurrence`` coordinates."""
    if not actions:
        return None
    stage_ranks = (
        {int(r) for r in topology.ranks(occ.replica, occ.stage)}
        if topology is not None
        else ({int(occ.rank)} if occ.rank is not None else set())
    )
    fallback_generic: ReshardAction | None = None
    for act in actions:
        if act.source_stage is not None and int(act.source_stage) != int(occ.stage):
            continue
        if act.group_ranks:
            act_ranks = {int(r) for r in act.group_ranks}
            if (occ.rank is not None and int(occ.rank) in act_ranks) or (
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
    topology: Topology,
    occ: OpOccurrence,
    op_occurrences_by_stage_id: Mapping[tuple[int, str], set[OpOccurrence]],
    action: ReshardAction | None,
    plan_ranks: tuple[int, ...],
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


def _link_members_set(link, all_ranks: frozenset[int]) -> frozenset[int]:
    members = getattr(link, "members", ()) or ()
    return frozenset(int(r) for r in members) if members else all_ranks


def _has_alternate_path(
    links: Mapping[str, object],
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
            if excluded_switch is not None and str(getattr(lnk, "switch_id", "") or "").strip() == excluded_switch:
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
    links: Mapping[str, object],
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
    links: Mapping[str, object],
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
    links: Mapping[str, object],
    all_ranks: frozenset[int],
    lnk_name: str | None,
    lnk_spec: object | None,
    group_ranks: tuple[int, ...],
) -> bool:
    """True only when removing the switch disconnects at least one pair in ``group_ranks``."""
    if not links:
        return True
    sw_id = str(getattr(lnk_spec, "switch_id", "") or "").strip() if lnk_spec is not None else ""
    if not sw_id and lnk_name is None:
        return False
    ranks = tuple(dict.fromkeys(group_ranks)) if group_ranks else tuple(sorted(all_ranks))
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
    topology: Topology,
    obs: Mapping[str, object],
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
    if not isinstance(resources, Mapping) or not resources:
        return False
    if is_global and action is not None and not action.irreducible:
        return False
    byte_key = "payload_bytes" if is_global else "wire_bytes"
    coll = str(obs.get("collective") or (action.kind if action is not None else "") or "").strip().lower()
    has_explicit_peers = bool(action is not None and action.directed_peer_bytes)
    rpn = max(1, int(getattr(topology.machine, "ranks_per_node", 1) or 1))
    raw_participants = (
        obs.get("participants")
        or obs.get("ranks")
        or obs.get("group")
        or tuple(r for grp in (obs.get("groups") or ()) for r in grp)
    )
    group_ranks = tuple(int(r) for r in raw_participants)
    all_ranks = frozenset(int(r) for r in demands.devices) | frozenset(group_ranks)
    charged_any = False

    for res_name in sorted(resources):
        entry = resources[res_name]
        if not isinstance(entry, Mapping):
            continue
        if is_global and bool(entry.get("route_specific")):
            continue
        raw_b = float(entry.get(byte_key, 0.0) or 0.0)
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
                and getattr(lnk_spec, "semantics", "") == "per_pair"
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
                for r_id, r in (getattr(lnk_spec, "endpoint_rates", ()) or ())
                if int(r_id) == int(rank) and float(r) > 0.0
            ]
            if ep_rates:
                rail_bps = min(rail_bps, max(ep_rates))
            sw_cap = getattr(lnk_spec, "switch_capacity_bytes_per_ms", None)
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
    topology: Topology,
    plan,
    *,
    occ: OpOccurrence,
    family: str,
    action: ReshardAction | None,
    op_occurrences_by_stage_id: Mapping[tuple[int, str], set[OpOccurrence]],
    seen_invocations: set[str],
    is_global: bool,
    prepublished_receipt: Mapping[str, object] | None,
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
        topology, occ, op_occurrences_by_stage_id, action, plan.ranks,
    )
    if src_filter is None and isinstance(prepublished_receipt, Mapping):
        receipt: Mapping[str, object] = prepublished_receipt
    else:
        receipt = publish_evaluated_transport_receipt(
            plan,
            op_id=occ.op_id,
            replica=occ.replica,
            stage=occ.stage,
            family=family,
            group_axis=(action.group_axis if action is not None else plan.group_axis),
            group_size=plan.resolved_group_size,
            source_ranks=src_filter,
        )
    if src_filter is None:
        inv_id = str(receipt.get("invocation_id") or "").strip()
        if inv_id:
            if inv_id in seen_invocations:
                return True
            seen_invocations.add(inv_id)
    return _accumulate_directed_obligations(
        demands, topology, receipt, action=action, is_global=is_global,
        directed_work=directed_work, directed_rates=directed_rates,
        pair_rail_bytes=pair_rail_bytes, pair_rail_peers=pair_rail_peers,
        pair_rail_unit_bps=pair_rail_unit_bps, pp_log=pp_log, owners=owners,
    )


def _charge_op_directed_comm(
    demands: _Demands,
    topology: Topology | None,
    op: OpSpec,
    meta: Mapping[str, object],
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
    pp_log: _PpIntervalOwnershipLog | None = None,
    owners: frozenset[tuple[int, str]] = frozenset(),
) -> bool:
    """Charge one op occurrence's directed transport obligations (1x per invocation)."""
    if op.family == "barrier":
        return False
    replica = occ.replica
    stage = occ.stage
    die = int(occ.rank) if occ.rank is not None else 0
    if isinstance(meta.get("megamoe_geometry"), Mapping) and topology is not None:
        try:
            projected = project_directed_transport_obligations(
                (op,), topology=topology, replica=replica, source_rank=die,
            )
        except (ModelingError, ValueError):
            projected = {}
        rec = projected.get(op.op_id)
        if rec is not None:
            mega_act = rec.get("reshard")
            mega_plan = rec.get("plan")
            egress_b = int(mega_act.directional_bytes_per_rank) if mega_act is not None else 0
            charged = False
            if egress_b > 0:
                _charge_scoped_link_bytes(
                    demands, replica=replica, stage=stage, die=die, op=op, byte_count=egress_b,
                    link_work=link_work, switch_work=switch_work, shared_link_work=shared_link_work,
                    pp_log=pp_log, owners=owners,
                )
                charged = True
            if mega_plan is not None and _consume_transport_receipt_for_dual(
                demands, topology, mega_plan,
                occ=occ, family=op.family, action=mega_act,
                op_occurrences_by_stage_id=op_occurrences_by_stage_id,
                seen_invocations=seen_invocations, is_global=is_global,
                prepublished_receipt=rec.get("receipt"),
                directed_work=directed_work, directed_rates=directed_rates,
                pair_rail_bytes=pair_rail_bytes, pair_rail_peers=pair_rail_peers,
                pair_rail_unit_bps=pair_rail_unit_bps, pp_log=pp_log, owners=owners,
            ):
                charged = True
            return charged

    if action is not None:
        has_work = action.irreducible and (action.directional_bytes_per_rank > 0 or bool(action.directed_peer_bytes))
        if not has_work:
            return False
        egress_b = (
            int(action.directed_bytes_from(die))
            if action.directed_peer_bytes
            else int(action.directional_bytes_per_rank)
        )
        charged = False
        if egress_b > 0:
            _charge_scoped_link_bytes(
                demands, replica=replica, stage=stage, die=die, op=op, byte_count=egress_b,
                link_work=link_work, switch_work=switch_work, shared_link_work=shared_link_work,
                pp_log=pp_log, owners=owners,
            )
            charged = True
        if topology is not None:
            try:
                plan = build_band_collective_plan_from_reshard(
                    topology, action, replica=replica, stage=stage,
                    dtype=getattr(op, "dtype", None) or None, metadata=meta,
                )
            except (ModelingError, ValueError):
                plan = None
            if plan is not None and _consume_transport_receipt_for_dual(
                demands, topology, plan,
                occ=occ, family=op.family, action=action,
                op_occurrences_by_stage_id=op_occurrences_by_stage_id,
                seen_invocations=seen_invocations, is_global=is_global,
                prepublished_receipt=None,
                directed_work=directed_work, directed_rates=directed_rates,
                pair_rail_bytes=pair_rail_bytes, pair_rail_peers=pair_rail_peers,
                pair_rail_unit_bps=pair_rail_unit_bps, pp_log=pp_log, owners=owners,
            ):
                charged = True
        return charged

    remote_frac = meta.get("remote_fraction")
    if is_global and isinstance(remote_frac, (int, float)) and not isinstance(remote_frac, bool) and 0 < float(remote_frac) < 1:
        return False
    lb = int(getattr(op, "link_bytes", 0) or 0)
    if lb <= 0:
        return False
    _charge_scoped_link_bytes(
        demands, replica=replica, stage=stage, die=die, op=op, byte_count=lb,
        link_work=link_work, switch_work=switch_work, shared_link_work=shared_link_work,
        pp_log=pp_log, owners=owners,
    )
    return demands.engine_rate((replica, stage, die), "link_egress", "") > 0


def _charge_region_explicit_comm_maps(
    demands: _Demands,
    reg_by_id: Mapping[str, tuple[OpSpec, dict]],
    *,
    replica: int,
    dies_tuple: tuple[int, ...],
    tp_width: int,
    pp_stages: int,
    charged_sites: set[OpOccurrence],
    placements: dict[int, tuple[int, int]],
    pp_log: _PpIntervalOwnershipLog | None,
) -> set[str]:
    explicit_ids: set[str] = set()
    for oid, (op, meta) in reg_by_id.items():
        if not meta.get("mandatory_comm_wire_bytes_by_link"):
            continue
        explicit_ids.add(oid)
        st, src_die = _resolve_op_die(op, meta, replica, dies_tuple, tp_width, pp_stages)
        charged_sites.add(OpOccurrence(replica=replica, stage=st, rank=src_die, op_id=oid))
        placements.setdefault(src_die, (replica, st))
        _charge_explicit_comm_map(
            demands, meta, replica=replica, stage=st, src_die=src_die, dies_tuple=dies_tuple,
            pp_log=pp_log, owners=frozenset(((replica, oid),)) if pp_log is not None else frozenset(),
        )
    return explicit_ids


def _charge_global_comm_demands(
    demands: _Demands,
    *,
    scenario=None,
    regions: tuple,
    replicas: tuple[int, ...],
    ordered_sites: list[tuple[int, OpSpec, dict]],
    op_by_site: Mapping[tuple[int, str], tuple[OpSpec, dict]],
    aliases: Mapping[tuple[int, str], tuple[int, str]],
    parallel,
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
            OpOccurrence(replica=replica, stage=stg, rank=die, op_id=op.op_id)
        )
    rank_actions_by_occ = _project_reshard_actions_by_occ(
        ordered_sites, parallel=parallel, dies=dies_tuple, tp_width=tp_width, pp_stages=pp_stages,
    )

    for replica in replicas:
        for reg in regions:
            reg_by_id = {oid: op_by_site[replica, oid] for oid in reg.op_ids if (replica, oid) in op_by_site}
            if not reg_by_id:
                continue
            explicit_ids = _charge_region_explicit_comm_maps(
                demands, reg_by_id, replica=replica, dies_tuple=dies_tuple, tp_width=tp_width,
                pp_stages=pp_stages, charged_sites=charged_sites, placements=placements, pp_log=pp_log,
            )
            if not (multi_rank or bool(demands.links)):
                continue
            for action in reg.irreducible_reshards:
                act_op_id = str(getattr(action, "op_id", "") or "").strip()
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
                occ = OpOccurrence(replica=replica, stage=stage, rank=die, op_id=act_op_id)
                charged_sites.add(occ)
                if act_op_id in explicit_ids:
                    continue
                mc2_key = _mc2_dedup_key(replica, target_op, target_meta)
                if mc2_key is not None and mc2_key in charged_mc2_phases:
                    continue
                placements.setdefault(die, (replica, stage))
                if _charge_op_directed_comm(
                    demands, topology, target_op, target_meta,
                    occ=occ, action=action,
                    op_occurrences_by_stage_id=op_occurrences_by_stage_id,
                    seen_invocations=seen_invocations, is_global=True,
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
        occ = OpOccurrence(replica=replica, stage=stage, rank=die, op_id=op.op_id)
        if occ in charged_sites:
            continue
        placements.setdefault(die, (replica, stage))
        op_owners = frozenset(((replica, op.op_id),)) if pp_log is not None else frozenset()
        if meta.get("mandatory_comm_wire_bytes_by_link"):
            _charge_explicit_comm_map(
                demands, meta, replica=replica, stage=stage, src_die=die, dies_tuple=dies_tuple,
                pp_log=pp_log, owners=op_owners,
            )
            continue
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


def _absorbed_kda_gate_sites(operations: Sequence[tuple[int, OpSpec, dict]]) -> set[tuple[int, str]]:
    """Identify external KDA gate-prep ops absorbed into native in-kernel recurrent KDA."""
    absorbed: set[tuple[int, str]] = set()
    by_rep_id = {(rep, op.op_id): (op, meta) for rep, op, meta in operations}
    for replica, op, meta in operations:
        if op.family != "recurrent_scan":
            continue
        for group in (meta.get("structure_subgraphs") or ()):
            if not isinstance(group, Mapping) or group.get("role") != "kda_recurrent":
                continue
            for member_id in (group.get("op_ids") or ()):
                m_pair = by_rep_id.get((replica, str(member_id)))
                if m_pair is not None and m_pair[0].op_id != op.op_id and "delta_gates" in m_pair[0].op_id:
                    absorbed.add((replica, m_pair[0].op_id))
    return absorbed


def build_global_pre_lowering_inputs(
    scenario: ResolvedScenario,
    *,
    primitive_table: PrimitiveTable,
    rate_mode: str = "engine_ceiling",
) -> tuple[ResourceChoiceProgram, EventDagSpec, tuple[str, ...]]:
    """Build single-source pre-lowering ``L_global`` Farkas + PP-causal dual inputs.

    [Cohesive-Pipeline] Single-pass pre-lowering demand assembly over semantic
    representation-choice sites, lossless cast propagation, unified interval coverage,
    bound contraction reload bounds, strict comm actions, and separator-keyed PP DAG.
    """
    if not isinstance(primitive_table, PrimitiveTable):
        raise ModelingError(f"primitive_table_type_invalid:{type(primitive_table).__name__}")
    demands = _Demands(scenario, primitive_table, rate_mode)
    operations, aliases = _semantic_ops(scenario)
    case_obj = _scenario_case(scenario)
    parallel = getattr(getattr(case_obj, "runtime", None), "parallel", None)
    tp_width = (int(parallel.tp) * int(parallel.pcp)) if parallel is not None else 1
    pp_stages = int(parallel.pp) if parallel is not None else 1
    default_dt = str(getattr(getattr(case_obj, "model", None), "compute_dtype", "") or "").strip()
    matrix_policy = str(getattr(getattr(case_obj, "runtime", None), "matrix_compute_policy", "auto") or "auto")
    quant_plan = getattr(scenario, "runtime_quant_plan", None)
    dies_tuple = tuple(demands.devices)
    multi_rank = len(demands.devices) > 1

    contracted_casts, transferred_writes = _propagate_lossless_cast_roundtrips(operations, aliases)
    quotient_ops = [(r, op, m) for r, op, m in operations if (r, op.op_id) not in contracted_casts]
    op_by_site = {(replica, op.op_id): (op, meta) for replica, op, meta in quotient_ops}
    replicas = tuple(sorted({replica for replica, _, _ in quotient_ops})) or (0,)
    consumed = {
        aliases.get((replica, dep), (replica, dep))
        for replica, op, meta in quotient_ops
        for dep in _resolved_op_deps(op, meta)
    }
    regions = tuple(getattr(scenario, "semantic_regions", ()) or ())
    has_pp_p2p = any(op.family == "pp_p2p" for _, op, _ in quotient_ops)
    pp_log = _PpIntervalOwnershipLog() if has_pp_p2p else None

    persistent_state_sites: set[tuple[int, str]] = set()
    ordered_sites: list[tuple[int, OpSpec, dict]] = []
    seen_sites: set[tuple[int, str]] = set()
    for replica in replicas:
        for reg in regions:
            has_state = any(slot.kind != "stateless_dit" for slot in reg.state_slots)
            for oid in reg.op_ids:
                site = (replica, oid)
                if site in seen_sites or site not in op_by_site:
                    continue
                seen_sites.add(site)
                op, meta = op_by_site[site]
                ordered_sites.append((replica, op, meta))
                if has_state:
                    persistent_state_sites.add(site)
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
    placements: dict[int, tuple[int, int]] = dict(getattr(scenario, "die_placements", ()))
    stage_devices_cache: dict[tuple[int, int], tuple] = {}
    seen_work_items: set[tuple[int, int, int, str]] = set()
    eligible_mat_ops: list[tuple[int, OpSpec, dict]] = []

    def _add_work_item(item: SemanticWorkItem, owners: frozenset[tuple[int, str]] = frozenset()) -> None:
        wkey = (item.replica, item.pp_stage, item.die, item.work_id)
        if wkey not in seen_work_items:
            seen_work_items.add(wkey)
            demands.add_site(_engine_modes(demands, item))
            if pp_log is not None and owners:
                pp_log.work_items.append((owners, item))

    for replica, op, meta in ordered_sites:
        if (replica, op.op_id) in suppressed_ops:
            continue
        stage, die = _resolve_op_die(op, meta, replica, dies_tuple, tp_width, pp_stages)
        placements.setdefault(die, (replica, stage))
        op_owners = frozenset(((replica, op.op_id),)) if pp_log is not None else frozenset()
        adj = partial_adjustments.get((replica, op.op_id))
        sub_flops = adj[0] if adj is not None else 0
        sub_wt_bytes = adj[1] if adj is not None else 0
        canon_wt_alloc = adj[2] if adj is not None else None
        has_compute = False
        if meta.get("semantic_work"):
            for item in meta["semantic_work"]:
                _add_work_item(item, op_owners)
            has_compute = True
        elif op.family not in _PRE_LOWERING_NON_COMPUTE_FAMILIES and (replica, op.op_id) not in absorbed_kda_gates:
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
                    subtract_flops=sub_flops,
                )
                has_compute = has_m or has_v
                if meta.get("program_kind") == "matmul":
                    eligible_mat_ops.append((replica, op, meta))

        runtime_deps = tuple(
            dep for dep in _resolved_op_deps(op, meta)
            if (replica, dep) not in aliases or aliases[replica, dep] != (replica, dep)
        )
        is_root = not runtime_deps
        is_sink = (replica, op.op_id) not in consumed
        in_stateful_region = (replica, op.op_id) in persistent_state_sites
        is_state_op = in_stateful_region and _is_persistent_state_op(op, meta)
        weight_id = _weight_allocation_id(meta)
        has_mem = False
        selected_reads: list[TensorRangeObligation] = []
        if "read_obligations" in meta:
            for ob in meta["read_obligations"]:
                if is_root or is_state_op or (weight_id is not None and ob.allocation_id == weight_id):
                    selected_reads.append(ob)
                    has_mem = True
        read_obs.extend(selected_reads)
        if pp_log is not None:
            for ob in selected_reads:
                pp_log.read_obs.append((op_owners, ob))
        cold = _adjusted_cold_weight_read(op, meta, die, sub_wt_bytes, canon_wt_alloc)
        cold_res = _uncovered_obligations((cold,) if cold is not None else (), selected_reads, direction="read")
        if cold_res:
            read_obs.extend(cold_res)
            has_mem = True
            if pp_log is not None:
                for ob in cold_res:
                    pp_log.read_obs.append((op_owners, ob))

        selected_writes: list[TensorRangeObligation] = []
        prop_writes = transferred_writes.get((replica, op.op_id), ())
        if prop_writes:
            selected_writes.extend(prop_writes)
            has_mem = True
        elif "write_obligations" in meta and (is_sink or is_state_op):
            selected_writes.extend(meta["write_obligations"])
            has_mem = bool(selected_writes) or has_mem
        write_obs.extend(selected_writes)
        if pp_log is not None:
            for ob in selected_writes:
                pp_log.write_obs.append((op_owners, ob))
        req_pwrite = _persistent_cache_write(op, meta, die, replica, stage)
        pwrite_res = _uncovered_obligations(
            (req_pwrite,) if req_pwrite is not None else (), selected_writes, direction="write",
        )
        if pwrite_res:
            write_obs.extend(pwrite_res)
            has_mem = True
            if pp_log is not None:
                for ob in pwrite_res:
                    pp_log.write_obs.append((op_owners, ob))

        if extract_directional_access_records(meta):
            has_mem = True
        has_host_transfer = False
        for host_dir, host_bytes in _extract_op_host_transfers(op, meta):
            if (_host_transfer_required_pre_lowering(op, meta, case_obj=case_obj, direction=host_dir)
                    and demands.charge_host_transfer(
                        (replica, stage, die), host_dir, host_bytes, pp_log=pp_log, owners=op_owners,
                    )):
                has_host_transfer = True

        has_comm = bool(int(getattr(op, "link_bytes", 0) or 0) > 0 or meta.get("mandatory_comm_wire_bytes_by_link"))
        cast_boundary_only = op.family in _CAST_LOWERING_FAMILIES and not (is_root and is_sink)
        if (
            not (has_compute or has_mem or has_comm or has_host_transfer)
            and not _op_has_scenario_compute_or_comm(op, meta)
            and not cast_boundary_only
            and (is_root or is_sink)
        ):
            b_read, b_write, b_mte2, b_mte3 = _pure_copy_boundary(
                op, meta, die, replica, stage, consumed, aliases,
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
        engines = ("cube", "aiv_simt") if path and path.simt_ub_carveout_bytes else ("cube",)
        _add_work_item(SemanticWorkItem(
            f"pre_mac:r{replica}.p{stage}.d{die}:{dt}", "matrix_mac", dt, flops, engines,
            die=die, replica=replica, pp_stage=stage,
        ))
    for (replica, stage, die), ops_count in vector_work.items():
        path = demands.paths.get(die)
        engines = ("aiv_simd", "aiv_simt") if path and path.simt_ub_carveout_bytes else ("aiv_simd",)
        _add_work_item(SemanticWorkItem(
            f"pre_vec:r{replica}.p{stage}.d{die}", "vector_alu", "fp32", ops_count, engines,
            die=die, replica=replica, pp_stage=stage,
        ))

    mem_summaries: tuple[FusedRegionSummary, ...] = ()
    if read_obs or write_obs:
        mem_summaries = (FusedRegionSummary(
            tier="K1", region_id="global_pre_lowering_floor", op_ids=(), semantic_work=(),
            issued_cube_flops_by_dtype=(), vector_ops_by_pipe=(),
            read_obligations=tuple(read_obs), write_obligations=tuple(write_obs),
            logical_transfer_bytes=0, issued_copy_bytes=0, dram_sector_bytes=0,
            turnaround_service_bytes=Fraction(), realized_l2_hit_bytes=0, comm_wire_bytes_by_link=(),
            stars_launch_count=0, aicpu_metadata_ms=Fraction(), sram_peaks_bytes=(), spec=None,
        ),)
    contractions = getattr(scenario, "bilinear_contractions", ())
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
    global_access_records = tuple(
        rec
        for replica, op, meta in ordered_sites
        if (replica, op.op_id) not in suppressed_ops
        for rec in extract_directional_access_records(meta)
    )
    _memory_demands(
        demands, scenario, mem_summaries, placements, contractions,
        matrix_ops=bound_mat_ops, enforce_l2_floor=True, choice_sites=choice_sites, pp_log=pp_log,
        access_records=global_access_records,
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
    cert_cls: type[DualBoundCertificate] = DualBoundCertificate,
) -> tuple[DualBoundCertificate, DualSubgradientReport]:
    """Solve and check the single-source pre-lowering ``L_global`` lower-bound certificate."""
    program, dag, names = build_global_pre_lowering_inputs(
        scenario, primitive_table=primitive_table, rate_mode=rate_mode,
    )
    cert, report = solve_dual_lower_bound(
        program, dag, cert_cls=cert_cls, bound_scope="global_pre_lowering",
    )
    by_idx = dict(zip(report.resource_names, names, strict=False))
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
