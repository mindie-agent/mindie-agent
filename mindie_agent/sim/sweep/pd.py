# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Search deployment placements and score complete plans against serving objectives.

[Role] Admit placements by physical capacity and evaluate candidate workloads.
[Invariants] PD goodput uses a drained request window and the allocated fleet size.
[Timeouts & Locks] Candidate maps share one monotonic deadline and bounded worker pool.
[Side-Effect Policy] Writes diagnostics through the simulation heartbeat emitter.
"""
from __future__ import annotations

import ctypes
import gc
import math
import os
import random
import sys
import time
from collections import Counter, OrderedDict, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from fractions import Fraction
from functools import partial
from heapq import nlargest
from itertools import zip_longest
from pathlib import Path
from platform import libc_ver
from typing import TYPE_CHECKING, Generic, Literal, Protocol, TypeAlias, TypeVar

from mindie_agent.contracts.ir.capability import (
    ResolvedCaptureDomainBinding,
    ResolvedDeploymentBinding,
)
from mindie_agent.contracts.ir.spine import Mode, Presence
from mindie_agent.contracts.ir.types import DeploymentRole, KvTransferProtocol
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.core.dfx_progress import SimHeartbeatEmitter
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import Deadline
from mindie_agent.sim.catalog.context_parallel import (
    legal_dcp_values,
    validate_dcp_codomain,
)
from mindie_agent.sim.catalog.speculative_state import resolve_speculative_proposals
from mindie_agent.sim.hardware_derivation import EfficiencyCurve
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir import FirstTokenCommitBoundary
from mindie_agent.sim.ir.bindings import ResourceKey, canonical_sha256
from mindie_agent.sim.ir.feature_plan import StageEAdmissionModeKind
from mindie_agent.sim.ir.linear_sharding import LinearShardingPlan
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.sla_ramp import SlaMetric, SolveCandidateReceipt
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.ir.workload_distribution import WorkloadDistributionSpec
from mindie_agent.sim.prediction.runtime.engine import (
    ACTIVE_DEADLINE_MONO,
    check_active_deadline,
)
from mindie_agent.sim.resolve import modes
from mindie_agent.sim.schema.common import (
    GAP_SCHEMA,
    ModelingError,
    SimulationDeadlineExceeded,
    UnmodeledCapabilityError,
    UnsupportedDcpError,
    dtype_bytes,
    inclusion_probability,
)
from mindie_agent.sim.schema.datapath import datapath_for_die
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.hardware_links import Link, disjoint_destination_rank_offset
from mindie_agent.sim.schema.json_codec import FrozenJsonMapping, FrozenJsonValue, freeze_json
from mindie_agent.sim.schema.json_wire import (
    JsonNull,
    JsonTree,
    PlainJsonValue,
    normalize_json_object,
    plain_json_object,
    plain_json_value,
    project_json,
    wire_mapping,
)
from mindie_agent.sim.schema.memory import ResidentMemoryReceipt
from mindie_agent.sim.schema.model import ModelSpec, RequestSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.report import SlaDimensionReceipt, SlaVerdict, TailStatus
from mindie_agent.sim.schema.runtime_contracts import Case as CaseSpec
from mindie_agent.sim.schema.runtime_contracts import Software
from mindie_agent.sim.schema.scenario_contracts import (
    DeploymentMode,
    DeploymentOutcome,
    PoolSpec,
    evaluate_macro_wall_trigger,
    missing_scenario_error,
    validate_deployment_mode,
)
from mindie_agent.sim.schema.scenario_geometry import MacroWallTrigger
from mindie_agent.sim.schema.stack_contracts import load_five_tuple_ledger
from mindie_agent.sim.schema.step import Phase, StepRequest
from mindie_agent.sim.schema.workload import (
    IterationPlan,
    RequestView,
    _prefill_step_token_budget,
    resolve_prefix_split,
)
from mindie_agent.sim.spec import (
    UNSET,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    RuntimeEnv,
    SimulationSpec,
    SpeculationSpec,
    WorkloadSpec,
)
from mindie_agent.sim.spec import ParallelSpec as SpecParallelSpec
from mindie_agent.sim.spec.overrides import Maybe
from mindie_agent.sim.sweep.engine import _software_json, c11_backend_active
from mindie_agent.sim.sweep.mapreduce import (
    BoundedMapPool,
    resolve_granted_workers,
)
from mindie_agent.sim.sweep.resize import (
    _PcpAttention,
    check_pos_int,
    materialize_machine_for_devices,
)
from mindie_agent.sim.sweep.resize import (
    check_pos_float as check_pos_float,
)
from mindie_agent.sim.sweep.workload_eval import StratifiedWorkloadEvaluator
from mindie_agent.sim.workload.sampler import sample_arrival_stream

Memory = CanonicalOriginSpine.Memory
_resolve_speculative_tokens = CanonicalOriginSpine.resolve_speculative_tokens
clear_evaluation_memos = CanonicalOriginSpine.clear_evaluation_memos
parse_case = CanonicalOriginSpine.parse_case

if TYPE_CHECKING:
    from mindie_agent.sim.frontend import FrontendCompiledStep

_TaskT = TypeVar("_TaskT")
_ResultT = TypeVar("_ResultT")
_T = TypeVar("_T")
# Each caller gets a fresh dictionary whose values satisfy both wire types.
_ReportValue = TypeVar("_ReportValue", PlainJsonValue, JsonTree)


def _record(value: JsonTree) -> Mapping[str, JsonTree]:
    return normalize_json_object(value, path="pd_expected_wire_record")


def _array(value: JsonTree) -> Sequence[JsonTree]:
    if isinstance(value, Sequence) and not isinstance(value, str):
        return value
    raise ModelingError("pd_expected_wire_array")


def _observed_number(value: JsonTree) -> Metric[float]:
    if value is None or value is JsonNull.NULL:
        return Metric.unobserved()
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return Metric.present(float(value))
    raise ModelingError("pd_expected_finite_number")


def _observed_value(metric: Metric[_T]) -> _T | None:
    return metric.value if metric.status == Presence.PRESENT.value else None


def _wire(value: _T) -> PlainJsonValue:
    return plain_json_value(project_json(value))


def _public_report(report: Mapping[str, JsonTree]) -> dict[str, _ReportValue]:
    plain = plain_json_object(wire_mapping(project_json(report), "pd_report"))
    return {key: value for key, value in plain.items()}


def _legacy_record(
    value: PoolSpec | ResolvedDeploymentBinding,
) -> dict[str, JsonTree]:
    # These report fields historically expose dataclass fields and tuple layouts.
    record: dict[str, JsonTree] = asdict(value)
    return record


def _optional(value: _T | None) -> Slot[_T]:
    return EMPTY_SLOT if value is None else Slot.of(value)


def _slot_value(slot: Slot[_T]) -> _T | None:
    return slot.value if slot.present else None


_USES_GLIBC = libc_ver()[0] == "glibc"

MS_PER_S = 1000.0
US_PER_MS = 1000.0
US_PER_SECOND = 1_000_000.0
NS_PER_MS = 1_000_000.0
BYTES_PER_GIB = float(1024 ** 3)
BYTES_PER_MS_PER_GBPS = 1_000_000.0
BYTES_PER_S_PER_GBPS = BYTES_PER_MS_PER_GBPS * MS_PER_S
PARETO_EPS = 1e-12
_VRAM_SOLVE_CACHE_MAX = 256
_STEP_PROBE_CACHE_MAX = 512
_EMBED_FALLBACK_DTYPE = "fp32"
_PREFILL_SPECULATIVE_SEED_K = 1
_VRAM_SOLVE_CACHE: OrderedDict[str, tuple[tuple[float, ...], int]] = OrderedDict()
_STEP_PROBE_CACHE: OrderedDict[str, float] = OrderedDict()


class _TransferMode(StrEnum):
    AUTO = "auto"
    DIRECT = "direct_blocking_d2d"
    OVERLAP = "layerwise_overlap_d2d"
    POOLED = "pooled_dram_ssd"

    @classmethod
    def decode(cls, raw: str | None) -> _TransferMode:
        key = (raw or cls.AUTO.value).strip().lower()
        if key in _DIRECT_ALIASES:
            return cls.DIRECT
        try:
            return cls(key)
        except ValueError as exc:
            raise ModelingError(f"invalid_pd_transfer_mode:{key}") from exc


_DIRECT_ALIASES = frozenset({"off", "direct_hbm"})
VALID_PD_TRANSFER_MODES = frozenset(mode.value for mode in _TransferMode if mode is not _TransferMode.AUTO)
AUTO_PD_TRANSFER_MODES = (_TransferMode.OVERLAP.value, _TransferMode.POOLED.value, _TransferMode.DIRECT.value)


class _ReplayStatus(StrEnum):
    MODELED = "modeled"
    INCOMPLETE = "incomplete"
    INFEASIBLE = "infeasible"


class _RequestStatus(StrEnum):
    SERVED = "served"
    UNSERVED = "unserved"


class _FirstTokenBoundary(StrEnum):
    PREFILL = "prefill_commit"
    HANDOFF = "post_handoff_commit"


class _SlaVerdict(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNRESOLVED = "UNRESOLVED"


class _SlaMetric(StrEnum):
    TTFT = "ttft_ms"
    TPOT = "tpot_ms"
    ITL = "step_latency_ms"


class _TailStatus(StrEnum):
    CERTIFIED = "certified"
    UNRESOLVED = "unresolved_tail"
    NOT_APPLICABLE = "not_applicable"


class _PlacementFailure(StrEnum):
    FLEET = "fleet"
    PAIRED = "paired"


class _SolveConstraint(StrEnum):
    ABI = "executable_abi_unavailable"
    UNMODELED = "unmodeled_capability"
    PREFILL_OOM = "prefill_hbm_oom"
    WEIGHTS_OOM = "static_weights_exceed_hbm"
    TOKEN_LIMIT = "configured_or_token_limit_zero"


class _DeploymentStatus(StrEnum):
    FEASIBLE = "feasible"
    INFEASIBLE = "infeasible"
    UNMODELED = "unmodeled"
    INCOMPLETE = "budget_incomplete"


SLA_SLACK_BOUND_TOLERANCE_MS = 0.5
MIN_DISAGGREGATED_DEVICES = 2
MIN_ADMISSION_PROBE_SEQS = 16
REGIME_HBM_CAPACITY_BOUND = "HBM_CAPACITY_BOUND"
REGIME_CONFIGURED_SEQ_CAP_BOUND = "CONFIGURED_SEQ_CAP_BOUND"
REGIME_TOKEN_BUDGET_BOUND = "TOKEN_BUDGET_BOUND"
REGIME_SLA_LATENCY_BOUND = "SLA_LATENCY_BOUND"
_VRAM_BRACKET_DOUBLING_FACTOR = 2
_PREFILL_PCP_WIDTHS = (1, 2, 4)
PREFILL_PCP_MIN_PROMPT_TOKENS = 1024
DEFAULT_CHUNKED_PREFILL_TOKENS = 8192
DEFAULT_CHUNKED_BATCH_SEQ_FLOOR = 64
STATIC_ADMIT_RECLAIM_STRIDE = 4


def _reclaim_sweep_memory() -> None:
    """Release transient structural memos, cyclic GC garbage, and Linux glibc heap pages."""
    clear_evaluation_memos()
    _VRAM_SOLVE_CACHE.clear()
    _STEP_PROBE_CACHE.clear()
    gc.collect()
    if sys.platform.startswith("linux") and _USES_GLIBC:
        ctypes.CDLL(None)["malloc_trim"](0)

def _prefill_workspace_tokens(parsed: CaseSpec, compute_tokens: int) -> int:
    """Bound prefill activation workspace to chunk size when chunked prefill is active."""
    if compute_tokens <= 0:
        return 1
    if parsed.runtime.enable_chunked_prefill:
        cap = parsed.runtime.max_num_input_tokens
        budget = _prefill_step_token_budget(
            parsed.runtime.max_num_batched_tokens, cap,
        )
        return min(compute_tokens, budget)
    return max(1, int(compute_tokens))


def _link_rate(link: Link) -> float:
    return link.capacity_bytes_per_ms


@dataclass(frozen=True, slots=True)
class _LinkTier:
    capacity_bytes_per_ms: float
    latency_us: float
    semantics: str
    name: str
    switch_capacity_bytes_per_ms: Slot[float]
    link: Slot[Link]


def _extract_machine_link_tier(
    machine: Hardware, preferred: str,
) -> _LinkTier | None:
    """Resolve the limiting link and worst latency in one fabric tier."""
    matched = [link for link in machine.links if link.name.startswith(preferred) or link.channel == preferred]
    if matched:
        chosen = min(matched, key=_link_rate)
        if chosen.capacity_bytes_per_ms > 0:
            switch = min((link.switch_capacity_bytes_per_ms.value for link in matched
                          if link.switch_capacity_bytes_per_ms.present), default=None)
            return _LinkTier(
                chosen.capacity_bytes_per_ms, max(link.propagation_us for link in matched),
                chosen.semantics or "per_port", preferred, _optional(switch), Slot.of(chosen),
            )
    channel = next((dict(values) for name, values in machine.transfer_channels if name == preferred), {})
    # Calibrated, effective, derived and peak are distinct levels of evidence.
    for key in ("calibrated_uni_bw_gbps", "effective_uni_bw_gbps", "derived_uni_bw_gbps", "uni_peak_bw_gbps"):
        if key not in channel or channel[key] is JsonNull.NULL:
            continue
        rate = _wire_number(channel[key])
        if rate <= 0:
            continue
        switch_capacity = None
        match channel:
            case {"switch_capacity_bytes_per_ms": capacity} if capacity is not JsonNull.NULL:
                switch_capacity = check_pos_float("switch_capacity_bytes_per_ms", _wire_number(capacity))
        match channel:
            case {"semantics": str(semantics)} if semantics:
                link_semantics = semantics
            case {"semantics": value} if value is not JsonNull.NULL:
                raise ModelingError("invalid_pd_channel_semantics")
            case _:
                link_semantics = "per_port"
        latency = _wire_number(channel["alpha_us"]) if "alpha_us" in channel else 0.0
        return _LinkTier(
            rate * BYTES_PER_MS_PER_GBPS, latency, link_semantics, preferred, _optional(switch_capacity), EMPTY_SLOT,
        )
    return None


def _ranks_per_node_explicit(machine: Hardware) -> bool | None:
    return next((value for key, value in machine.topology_options
                 if key == "ranks_per_node_explicit" and isinstance(value, bool)), None)


@dataclass(frozen=True, slots=True)
class _LinkBandwidth:
    bw_bytes_per_ms: float
    latency_us: float
    semantics: str
    source: str
    tier: str
    same_domain: bool
    switch_capacity_bytes_per_ms: float | None
    link: Link | None
    p_link: Link | None
    d_link: Link | None


def _resolve_pd_link_bandwidth(
    p_parsed: CaseSpec,
    d_parsed: CaseSpec,
    *,
    total_dies: int,
    kv_transfer_bw_gbps: float | None,
    same_domain: bool | None = None,
) -> _LinkBandwidth:
    """Derive P->D fabric bandwidth from active SKU links unless explicitly overridden."""
    if same_domain is None:
        def node_width(machine: Hardware) -> int:
            logical = check_pos_int("ranks_per_node", machine.ranks_per_node)
            physical = check_pos_int("physical_ranks_per_node", machine.physical_ranks_per_node)
            return physical if _ranks_per_node_explicit(machine) is False else min(logical, physical)

        same_domain = total_dies <= min(node_width(p_parsed.machine), node_width(d_parsed.machine))
    preferred = "d2d_intra_node" if same_domain else "d2d_inter_node"
    p_tier = _extract_machine_link_tier(p_parsed.machine, preferred)
    d_tier = _extract_machine_link_tier(d_parsed.machine, preferred)
    tiers = [item for item in (p_tier, d_tier) if item is not None]
    if not tiers:
        raise ModelingError("missing_required_hardware_pd_link_bandwidth")

    def capacity(item: _LinkTier) -> float:
        return item.capacity_bytes_per_ms

    chosen = min(tiers, key=capacity)
    cap_bpms = chosen.capacity_bytes_per_ms
    sw_vals = [
        rate for tier in tiers for rate in tier.switch_capacity_bytes_per_ms.entries if rate > 0.0
    ]
    if kv_transfer_bw_gbps is not None:
        cap_bpms = check_pos_float("kv_transfer_bw_gbps", kv_transfer_bw_gbps) * BYTES_PER_MS_PER_GBPS
    return _LinkBandwidth(
        bw_bytes_per_ms=cap_bpms, latency_us=max(item.latency_us for item in tiers), semantics=chosen.semantics,
        source=f"sku_link:{chosen.name}" + ("+explicit_rate" if kv_transfer_bw_gbps is not None else ""),
        tier=chosen.name, same_domain=same_domain, switch_capacity_bytes_per_ms=min(sw_vals, default=None),
        link=_slot_value(chosen.link), p_link=_slot_value(p_tier.link if p_tier is not None else chosen.link),
        d_link=_slot_value(d_tier.link if d_tier is not None else chosen.link),
    )


def _validate_pd_transfer_ingress(
    deployment: str, mode: str | None, *, bandwidth_gbps: float | None,
    bandwidth_bytes_per_s: float | None, has_pool_options: bool,
) -> tuple[str | None, float | None]:
    if bandwidth_gbps is not None and bandwidth_bytes_per_s is not None:
        raise ModelingError("conflicting_kv_transfer_bandwidth_overrides")
    selected = _TransferMode.decode(mode)
    if deployment != Mode.PD:
        if selected is not _TransferMode.AUTO or bandwidth_gbps is not None or bandwidth_bytes_per_s is not None or has_pool_options:
            raise ModelingError(f"pd_transfer_options_require_disaggregated_deployment:{deployment}")
        return None, None
    if selected is _TransferMode.AUTO:
        selected = _TransferMode.POOLED if has_pool_options else _TransferMode.DIRECT
    if selected is not _TransferMode.DIRECT:
        raise UnmodeledCapabilityError(
            capability=selected.value, entry="solve", code="SIM_CAPABILITY_GAP_V021",
            message=f"coupled_transfer_mode_unavailable:{selected}", affected_results=("pd_handoff",),
        )
    if has_pool_options:
        raise ModelingError("direct_d2d_rejects_pool_options")
    rate = bandwidth_gbps
    if bandwidth_bytes_per_s is not None:
        rate = check_pos_float("kv_transfer_bytes_per_s", bandwidth_bytes_per_s) / BYTES_PER_S_PER_GBPS
    if rate is not None:
        rate = check_pos_float("kv_transfer_bw_gbps", rate)
    return selected.value, rate


def _resolve_pd_sla_and_pool_args(
    p_parsed: CaseSpec,
    d_parsed: CaseSpec,
    *,
    prompt_tokens: int | None,
    output_tokens: int | None,
    ttft_sla_ms: float | None,
    tpot_sla_ms: float | None,
    pd_transfer_mode: str,
    pool_dram_ratio: float | None,
    pool_ssd_ratio: float,
    pool_prefix_hit_ratio: float,
    ssd_bw_gbps: float | None,
    allow_unconstrained_ttft: bool = False,
) -> tuple[int, int, float, float, str, float, float, float]:
    """Enforce Domain-1 fail-fast on scenario, SLA, and external SSD inputs."""
    resolved_ttft = ttft_sla_ms if ttft_sla_ms is not None else _slot_value(p_parsed.slo.ttft_ms)
    resolved_tpot = tpot_sla_ms if tpot_sla_ms is not None else _slot_value(d_parsed.slo.tpot_ms)
    missing = [
        name for name, val in (
            ("prompt_tokens", prompt_tokens),
            ("output_tokens", output_tokens),
            *([] if allow_unconstrained_ttft else [("ttft_sla_ms", resolved_ttft)]),
            ("tpot_sla_ms", resolved_tpot),
        ) if val is None
    ]
    if missing:
        raise missing_scenario_error(missing)
    mode = _TransferMode.decode(pd_transfer_mode)
    if mode is _TransferMode.AUTO:
        raise ModelingError(f"invalid_pd_transfer_mode:{pd_transfer_mode}")
    ssd_r = float(pool_ssd_ratio)
    hit_r = float(pool_prefix_hit_ratio)
    if not (0.0 <= ssd_r <= 1.0) or not (0.0 <= hit_r <= 1.0):
        raise ModelingError(f"invalid_pool_ratios:ssd={ssd_r},prefix_hit={hit_r}")
    if mode is not _TransferMode.POOLED and (ssd_r > 0.0 or hit_r > 0.0):
        raise ModelingError("pool_parameters_require_pooled_dram_ssd_mode")
    dram_r = (1.0 - ssd_r) if pool_dram_ratio is None else float(pool_dram_ratio)
    if not (0.0 <= dram_r <= 1.0) or abs((dram_r + ssd_r) - 1.0) > 1e-6:
        raise ModelingError(f"invalid_pool_dram_ssd_ratios:dram={dram_r},ssd={ssd_r}")
    if ssd_r > 0.0 and ssd_bw_gbps is None:
        raise missing_scenario_error(("ssd_bw_gbps",))
    prompt = check_pos_int("prompt_tokens", prompt_tokens, minimum=1)
    output = check_pos_int("output_tokens", output_tokens, minimum=1)
    ttft = (
        math.inf if (resolved_ttft is None and allow_unconstrained_ttft)
        else check_pos_float("ttft_sla_ms", resolved_ttft)
    )
    tpot = check_pos_float("tpot_sla_ms", resolved_tpot)
    return prompt, output, ttft, tpot, mode.value, dram_r, ssd_r, hit_r


def _resolve_decode_batch_bounds(
    parsed: CaseSpec,
    *,
    q_tok: int,
    b_vram: int,
    max_sequences_per_dp: int | None,
) -> tuple[int, int, int]:
    """Return ``(search_limit, configured_max_seqs, token_batch_limit)``."""
    rt_max_seqs = max(0, int(parsed.runtime.max_num_seqs))
    cfg_seqs = (
        min(rt_max_seqs, max(0, int(max_sequences_per_dp)))
        if max_sequences_per_dp is not None
        else rt_max_seqs
    )
    budget = parsed.runtime.max_num_batched_tokens
    tok_limit = (budget // max(1, int(q_tok))) if budget > 0 else int(b_vram)
    limit = max(0, min(int(b_vram), int(cfg_seqs), int(tok_limit)))
    return limit, int(cfg_seqs), int(tok_limit)


def _classify_decode_regime(
    *,
    feasible: bool,
    b_feasible: int,
    b_vram: int,
    configured_max_seqs: int,
    token_batch_limit: int,
    unused_sla_slack_ms: float,
) -> tuple[str, str]:
    """Return ``(operating_regime, limiting_constraint)`` without mislabeling caps as HBM."""
    if not feasible:
        if b_vram < 1:
            return REGIME_HBM_CAPACITY_BOUND, "static_weights_exceed_hbm"
        return REGIME_SLA_LATENCY_BOUND, "tpot_sla"
    if unused_sla_slack_ms > SLA_SLACK_BOUND_TOLERANCE_MS:
        if b_vram >= 1 and b_feasible >= b_vram:
            return REGIME_HBM_CAPACITY_BOUND, "hbm_capacity"
        if configured_max_seqs < b_vram and b_feasible >= configured_max_seqs:
            return REGIME_CONFIGURED_SEQ_CAP_BOUND, "runtime_max_seqs"
        if token_batch_limit < b_vram and b_feasible >= token_batch_limit:
            return REGIME_TOKEN_BUDGET_BOUND, "token_budget"
    return REGIME_SLA_LATENCY_BOUND, "tpot_sla"


def _single_die_decode_tps(row: EvaluatedDeploymentCandidate) -> float:
    if not row.feasible:
        return 0.0
    if isinstance(row.details, _SinglePool) and row.details.prefill.present:
        return row.sustainable_tps_per_die.value
    return row.decode_tps_per_die


def _pareto_metric(row: EvaluatedDeploymentCandidate, *, ratio_sweep: bool = False) -> float:
    if row.deployment_mode == Mode.PREFILL.value:
        return row.prefill_rps_per_die
    if row.deployment_mode == Mode.PD.value and not ratio_sweep:
        return row.goodput_cluster_tps.value
    if row.deployment_mode == Mode.DECODE.value:
        return _single_die_decode_tps(row)
    return row.goodput_tps_per_allocated_die.value


def _mark_pd_pareto(
    rows: Sequence[EvaluatedDeploymentCandidate], *, ratio_sweep: bool = False,
) -> tuple[EvaluatedDeploymentCandidate, ...]:
    """Mark tied peers without mutating the worker's candidate or its receipts."""
    from itertools import groupby

    def die_count(index: int) -> int:
        return rows[index].used_dies

    indices = sorted((i for i, row in enumerate(rows) if row.feasible), key=die_count)
    marked = [replace(row, pareto_optimal=False) if row.pareto_optimal else row for row in rows]
    prior_best = -math.inf
    for _, group in groupby(indices, key=die_count):
        peers = [(i, _pareto_metric(rows[i], ratio_sweep=ratio_sweep)) for i in group]
        local_best = max(value for _, value in peers)
        for index, value in peers:
            if prior_best < value - PARETO_EPS and local_best <= value + PARETO_EPS:
                marked[index] = replace(rows[index], pareto_optimal=True)
        prior_best = max(prior_best, local_best)
    return tuple(marked)


@dataclass(frozen=True, slots=True)
class _DeadlineResult:
    reason: str


def _run_with_sweep_deadline(
    task: _TaskT, *, worker: Callable[[_TaskT], _ResultT], deadline_monotonic: float,
) -> _ResultT | _DeadlineResult:
    active = ACTIVE_DEADLINE_MONO
    previous = (active_deadline.value if (active_deadline := active.get()).present else None)
    effective = deadline_monotonic if previous is None else min(previous, deadline_monotonic)
    token = active.set(Slot.of(effective))
    try:
        return worker(task)
    except SimulationDeadlineExceeded as exc:
        return _DeadlineResult(str(exc))
    finally:
        active.reset(token)


@contextmanager
def _active_sweep_deadline(deadline: Deadline | None) -> Iterator[None]:
    active = ACTIVE_DEADLINE_MONO
    if deadline is None:
        yield
        return
    token = active.set(Slot.of(deadline.deadline_monotonic))
    try:
        yield
    finally:
        active.reset(token)


@dataclass(frozen=True, slots=True)
class SearchCoverageSummary:
    """Disjoint terminal dispositions for one search, separate from PD role screens.

    An explicit zero replay count means the placement domain is empty. It is
    distinct from a single-pool search, where no replay domain was declared.
    A beam cutoff leaves candidates unresolved until a proof or exact replay.
    """

    total_candidates: int
    total_replay_candidates: Slot[int] = EMPTY_SLOT
    exact_evaluated: int = 0
    static_admitted: int = 0
    static_rejected: int = 0
    pruned_by_upper_bound: int = 0
    capability_gaps: int = 0
    evaluation_errors: int = 0
    role_screens_total: int = 0
    role_screens_admitted: int = 0
    role_screens_rejected: int = 0
    role_capability_gaps: int = 0
    beam_pruned_frontier: int = 0
    fleet_excluded: bool = False

    def __post_init__(self) -> None:
        counts = (
            self.total_candidates, self.evaluation_total, self.exact_evaluated, self.static_admitted,
            self.static_rejected, self.pruned_by_upper_bound, self.capability_gaps, self.evaluation_errors,
            self.role_screens_total, self.role_screens_admitted, self.role_screens_rejected,
            self.role_capability_gaps, self.beam_pruned_frontier,
        )
        if any(type(count) is not int or count < 0 for count in counts):
            raise ModelingError("invalid_search_coverage_count")
        if self.unresolved_candidates < 0:
            raise ModelingError("search_coverage_dispositions_exceed_total")
        if self.beam_pruned_frontier > self.unresolved_candidates:
            raise ModelingError("search_coverage_beam_exceeds_unresolved")
        if self.static_admitted + self.static_rejected > self.evaluation_total:
            raise ModelingError("search_coverage_screens_exceed_total")
        if self.role_screens_admitted + self.role_screens_rejected + self.role_capability_gaps > self.role_screens_total:
            raise ModelingError("search_coverage_role_screens_exceed_total")

    @property
    def evaluation_total(self) -> int:
        return self.total_replay_candidates.value_or(self.total_candidates)

    @property
    def unresolved_candidates(self) -> int:
        return (
            self.evaluation_total - self.exact_evaluated - self.static_rejected
            - self.pruned_by_upper_bound - self.capability_gaps - self.evaluation_errors
        )

    def record_evaluation(self, row: EvaluatedDeploymentCandidate) -> SearchCoverageSummary:
        """Count each returned evaluation once. Censored replays stay unresolved."""
        if row.capability_gap.present:
            return replace(self, capability_gaps=self.capability_gaps + 1)
        if row.evaluation_failed:
            return replace(self, evaluation_errors=self.evaluation_errors + 1)
        if row.sla_verdict == _SlaVerdict.UNRESOLVED:
            return self
        return replace(self, exact_evaluated=self.exact_evaluated + 1)

    def to_wire(self) -> dict[str, int]:
        """Preserve the distinct single-pool, paired and fleet-exclusion schemas."""
        fields = {
            "total_candidates": self.total_candidates, "exact_evaluated": self.exact_evaluated,
            "static_rejected": self.static_rejected, "completed_candidates": self.exact_evaluated,
            "unresolved_candidates": self.unresolved_candidates,
        }
        if self.total_replay_candidates.present:
            fields.update(
                total_replay_candidates=self.total_replay_candidates.value,
                role_screens_total=self.role_screens_total, role_screens_admitted=self.role_screens_admitted,
                role_screens_rejected=self.role_screens_rejected, role_capability_gaps=self.role_capability_gaps,
                beam_pruned_frontier=self.beam_pruned_frontier,
            )
        elif not self.fleet_excluded:
            fields.update(static_admitted=self.static_admitted, pruned_by_upper_bound=self.pruned_by_upper_bound)
        if self.capability_gaps:
            fields.update(capability_gaps=self.capability_gaps)
        if self.evaluation_errors:
            fields.update(evaluation_errors=self.evaluation_errors)
        return fields


@dataclass(frozen=True, slots=True)
class _SweepBudget:
    deadline: Deadline | None
    heartbeat: SimHeartbeatEmitter

    def map(
        self, pool: BoundedMapPool, worker: Callable[[_TaskT], _ResultT], tasks: Sequence[_TaskT],
        coverage: SearchCoverageSummary, *, exact: bool = True, on_result: Callable[[int, _ResultT], None] | None = None,
    ) -> tuple[Slot[_ResultT], ...]:
        results: list[Slot[_ResultT]] = [EMPTY_SLOT] * len(tasks)
        completed = 0
        total = coverage.evaluation_total
        workers = min(pool.effective_workers, len(tasks))
        previous = coverage.exact_evaluated
        self.heartbeat.update(previous, total, workers)

        def record(index: int, result: _ResultT | _DeadlineResult) -> None:
            nonlocal completed
            if not isinstance(result, _DeadlineResult):
                results[index] = Slot.of(result)
                completed += 1
                if on_result is not None:
                    on_result(index, result)
                if exact:
                    self.heartbeat.update(previous + completed, total, workers)

        run: Callable[[_TaskT], _ResultT | _DeadlineResult] = worker
        if self.deadline is not None:
            run = partial(_run_with_sweep_deadline, worker=worker, deadline_monotonic=self.deadline.deadline_monotonic)
        pool.map_ordered(run, tasks, deadline=self.deadline,
                         allow_partial_on_deadline=self.deadline is not None, on_item_complete=record)
        return tuple(results)

    @property
    def expired(self) -> bool:
        return self.deadline is not None and self.deadline.is_expired()


@dataclass(frozen=True, slots=True)
class _PDPlacement:
    prefill: PoolSpec
    decode: PoolSpec
    prefill_per_instance: ParallelSpec
    decode_per_instance: ParallelSpec
    rank_nodes: tuple[tuple[int, int], ...]
    rank_endpoints: tuple[tuple[int, float | None, str | None], ...]
    link: Link
    link_source: str


@dataclass(frozen=True, slots=True)
class _PDReplayTask:
    prefill: CaseSpec
    decode: CaseSpec
    allocated_dies: int
    prefill_instances: int
    decode_instances: int
    mode: str
    first_token_boundary: FirstTokenCommitBoundary
    bandwidth_gbps: float | None
    requests: tuple[RequestSpec, ...]
    ttft_ms: float
    tpot_ms: float
    itl_ms: float | None = None
    quantile: float | None = None
    decode_only_tps_per_decode_die: float | None = None
    bindings: tuple[ResolvedDeploymentBinding, ...] = ()
    max_concurrency: int | None = None
    placement: _PDPlacement | None = None
    b_vram: int | None = None
    arrival_rps: float | None = None
    fleet_ranks_per_node: int | None = None

    def to_predict_wire(self) -> dict[str, JsonTree]:
        """Encode the two resolved endpoints only at the predict/2 boundary."""
        if self.placement is None:
            raise ModelingError("pd_replay_requires_placement")
        p, d = self.prefill, self.decode
        machine = plain_json_object(p.machine.to_dict())
        runtime = _software_json(p.runtime)
        return {
            "machine": machine, "model": plain_json_object(p.model.to_dict()), "runtime": runtime,
            "slo": plain_json_object(p.slo.to_dict()),
            "workload": {"requests": [request.to_dict() for request in self.requests]},
            "connector": {"link": _wire(self.placement.link.to_dict())},
            "pools": {
                "prefill": {
                    "machine": machine, "runtime": runtime,
                    "slo": {"ttft_ms": self.ttft_ms if math.isfinite(self.ttft_ms) else None},
                },
                "decode": {
                    "machine": plain_json_object(d.machine.to_dict()), "runtime": _software_json(d.runtime),
                    "slo": {"tpot_ms": self.tpot_ms if math.isfinite(self.tpot_ms) else None},
                },
            },
        }


def _deployment_admission_mode(case: CaseSpec) -> SimulationAdmissionMode:
    # The deployment ingress stamps its explicit mode into the case sent to each worker.
    declared = case.runtime.admission.stage_e_admission_mode
    return SimulationAdmissionMode(declared or SimulationAdmissionMode.CERTIFIED_SHIPPING.value)


def _bind_deployment_admission(case: CaseSpec, mode: SimulationAdmissionMode) -> CaseSpec:
    mode = SimulationAdmissionMode(mode)
    admission_mode: StageEAdmissionModeKind = (
        "uncertified_structural_probe"
        if mode == SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
        else "certified_shipping"
    )
    updated_admission = replace(case.runtime.admission, stage_e_admission_mode=admission_mode)
    updated_runtime = replace(case.runtime, admission=updated_admission)
    return replace(case, runtime=updated_runtime)


def _replicate_endpoint(case: CaseSpec, instances: int, *, fleet_ranks_per_node: int | None = None) -> CaseSpec:
    if instances == 1:
        return case
    parallel = case.runtime.parallel
    if parallel.rank_table.present or not case.machine.homogeneous:
        raise ModelingError("pd_replay_explicit_fleet_placement_required")
    parallel = replace(parallel, dp=parallel.dp * instances)
    machine = materialize_machine_for_devices(
        case, case, parallel.world_size, fleet_ranks_per_node=_optional(fleet_ranks_per_node),
    )
    return replace(case, machine=machine, runtime=replace(case.runtime, parallel=parallel))


def _ratio_counts(total: int, p_dies: int, d_dies: int) -> Iterator[tuple[int, int]]:
    for prefill in range(1, (total - d_dies) // p_dies + 1):
        for decode in range(1, (total - prefill * p_dies) // d_dies + 1):
            yield prefill, decode


def _deployment_binding(
    case: CaseSpec, phase: Phase, role: DeploymentRole, ranks: tuple[int, ...], protocol: KvTransferProtocol,
) -> ResolvedDeploymentBinding:
    """Seal the resolved runtime's physical binding prior to serving replay."""
    spine = CanonicalOriginSpine(case)
    environment = spine.resolve_environment(StepRequest(phase, scope="model", admission_mode=_deployment_admission_mode(case)))
    policy = environment.feature_plan.essence
    capture = next((mode for name, mode in policy.capture.mode_by_phase if name == phase), policy.capture.mode)
    domains = tuple(ResolvedCaptureDomainBinding(
        item.domain, item.units, item.buckets,
        tuple(tuple((dim.axis.value, dim.extent) for dim in shape.dimensions) for shape in item.shape_signature_buckets),
        item.verify_stride, policy.capture.fallback_mode,
    ) for item in policy.capture.bucket_sets)
    runtime_env = _slot_value(environment.hardware.runtime_env)
    expansion = (("process", runtime_env.hccl_op_expansion_mode),) if runtime_env is not None else ()
    binding = ResolvedDeploymentBinding(
        "", environment.stack_policy.stack_id, "", role, environment.hardware.soc_arch,
        expansion, ((phase, capture),), domains, ranks,
        canonical_sha256((case.runtime.parallel, ranks, policy.sharding)), protocol,
        proxy_router_affinity="chain_sticky" if any(request.chain_id for request in case.workload.requests) else "round_robin",
        operating_batch_size=case.runtime.max_num_seqs,
    )
    return replace(binding, binding_sha256=canonical_sha256(binding))


_TAIL_CONFIDENCE = 0.95


def _binomial_lower_tail(count: int, trials: int, probability: float) -> float:
    """Evaluate the exact binomial CDF for the Clopper–Pearson upper endpoint test."""
    log_p, log_q = math.log(probability), math.log1p(-probability)
    scale = math.lgamma(trials + 1)
    return math.fsum(
        math.exp(scale - math.lgamma(k + 1) - math.lgamma(trials - k + 1) + k * log_p + (trials - k) * log_q)
        for k in range(count + 1)
    )


@dataclass(frozen=True, slots=True)
class _ReplaySample:
    output_tokens: int
    ttft_ms: Metric[float]
    tpot_ms: Metric[float]
    first_itl_ms: Metric[float] = Metric.not_applicable()
    arrival_ms: float = 0.0
    finish_ms: Metric[float] = Metric.unobserved()
    chain_id: int = 0

    def observed(self, metric: SlaMetric) -> Metric[float]:
        if metric == _SlaMetric.TTFT.value:
            return self.ttft_ms
        if metric == _SlaMetric.TPOT.value:
            return self.tpot_ms
        return self.first_itl_ms

    @property
    def block_end(self) -> float:
        return self.finish_ms.value if self.finish_ms.status == Presence.PRESENT.value else math.inf


def _tail_blocks(rows: Sequence[_ReplaySample]) -> Sequence[Sequence[_ReplaySample]]:
    """Keep overlapping requests and dependent sessions in the same busy block."""
    chain_ends: dict[int, float] = {}
    for row in rows:
        if row.chain_id and (row.chain_id not in chain_ends or row.block_end > chain_ends[row.chain_id]):
            chain_ends[row.chain_id] = row.block_end
    blocks: list[list[_ReplaySample]] = []
    end = -math.inf

    def arrival(sample: _ReplaySample) -> float:
        return sample.arrival_ms

    for row in sorted(rows, key=arrival):
        if row.arrival_ms >= end:
            blocks.append([])
        blocks[-1].append(row)
        end = max(end, chain_ends[row.chain_id] if row.chain_id else row.block_end)
    return blocks


def _replay_dimension(
    rows: Sequence[_ReplaySample], metric: SlaMetric,
    quantile: float | None, limit: float | None,
) -> SlaDimensionReceipt:
    def value(row: _ReplaySample) -> float | None:
        sample = row.observed(metric)
        return sample.value if sample.status == Presence.PRESENT.value else None

    verdict: SlaVerdict
    tail: TailStatus
    applicable_rows = [row for row in rows if metric == _SlaMetric.TTFT.value or row.output_tokens > 1]
    values = sorted(sample for row in applicable_rows if (sample := value(row)) is not None)
    sample_count = len(applicable_rows)
    effective_count = len(values)
    target = limit if limit is not None and math.isfinite(limit) else None
    if target is None or not sample_count:
        observed, verdict, tail = max(values, default=None), "UNCONSTRAINED", "not_applicable"
    elif quantile is None:
        observed = max(values, default=None)
        fails = observed is not None and observed > target
        verdict = "FAIL" if fails else "UNRESOLVED" if sample_count != len(values) else "PASS"
        tail = "not_applicable"
    else:
        rank = math.ceil(quantile * sample_count)
        observed = values[rank - 1] if rank <= len(values) else None
        violations = sum(value > target for value in values)
        verdict, tail = "FAIL", "unresolved_tail"
        if violations <= sample_count - rank:
            blocks = _tail_blocks(rows)
            observations = [tuple(value(row) for row in block
                                  if metric == _SlaMetric.TTFT.value or row.output_tokens > 1) for block in blocks]
            observations = [block for block in observations if block]
            effective_count = sum(all(sample is not None for sample in block) for block in observations)
            bad_blocks = sum(any(sample is None or sample > target for sample in block) for block in observations)
            # Charge each bad or censored block its maximum possible request mass.
            budget = (1 - quantile) * sample_count / (len(observations) * max(map(len, observations)))
            alpha = (1 - _TAIL_CONFIDENCE) / 2
            certified = _binomial_lower_tail(bad_blocks, len(observations), budget) <= alpha
            verdict, tail = ("PASS", "certified") if certified else ("UNRESOLVED", "unresolved_tail")
    return SlaDimensionReceipt(
        metric, quantile if quantile is not None else 1.0, "realized_ordered_trace", "device_commit",
        "sojourn" if metric == _SlaMetric.TTFT.value else "step_latency", EMPTY_SLOT if target is None else Slot.of(target), Metric.unobserved() if observed is None else Metric.present(observed), verdict,
        sample_count, float(effective_count), Metric.unobserved(), tail, "coupled_ordered_serving_replay",
        applicable=bool(sample_count),
        proof_status="certified" if tail == _TailStatus.CERTIFIED.value else "observed" if verdict in {_SlaVerdict.PASS, _SlaVerdict.FAIL} else "unresolved",
    )


def _fleet_width(task: _PDReplayTask) -> int:
    if task.fleet_ranks_per_node is not None:
        return check_pos_int("ranks_per_node", task.fleet_ranks_per_node)
    return min(
        machine.ranks_per_node if _ranks_per_node_explicit(machine) else machine.physical_ranks_per_node
        for machine in (task.prefill.machine, task.decode.machine)
    )


def _prepare_pd_replay(
    task: _PDReplayTask, binding_resolver: _DeploymentBindingResolver | None = None, *, b_vram: int | None = None,
) -> _PDReplayTask:
    p = _replicate_endpoint(task.prefill, task.prefill_instances, fleet_ranks_per_node=task.fleet_ranks_per_node)
    d = _replicate_endpoint(task.decode, task.decode_instances, fleet_ranks_per_node=task.fleet_ranks_per_node)
    p_ranks = tuple(die.rank for die in p.machine.dies)
    decode_ranks = tuple(die.rank for die in d.machine.dies)
    offset = disjoint_destination_rank_offset(p_ranks, decode_ranks)
    d_ranks = tuple(rank + offset for rank in decode_ranks)
    p_pool = PoolSpec("prefill", "prefill", len(p_ranks), p_ranks, Slot.of(p.runtime.parallel),
                      resolve_speculative_proposals(p.runtime, phase="prefill"), task.prefill_instances)
    d_pool = PoolSpec("decode", "decode", len(d_ranks), d_ranks, Slot.of(d.runtime.parallel),
                      resolve_speculative_proposals(d.runtime, phase="decode"), task.decode_instances)
    if offset and p.machine.homogeneous and d.machine.homogeneous:
        # Auto-composed endpoints use role-local numbering. Pack the ordered
        # disjoint roles onto the same physical node sequence.
        # The role-local descriptor is clipped to its active ranks. A one-rank
        # decode replica must not force every prefill rank onto a separate node.
        rpn = _fleet_width(task)
        nodes = tuple((rank, index // rpn) for index, rank in enumerate((*p_ranks, *d_ranks)))
    else:
        nodes = tuple((rank, die.node) for ranks, case in ((p_ranks, p), (d_ranks, d))
                      for rank, die in zip(ranks, case.machine.dies, strict=True))
    fabric = _resolve_pd_link_bandwidth(p, d, total_dies=len(p_ranks) + len(d_ranks),
                                        kv_transfer_bw_gbps=task.bandwidth_gbps,
                                        same_domain=len({node for _, node in nodes}) == 1)
    rank_endpoints: list[tuple[int, float | None, str | None]] = []
    for case, shift, selected in ((p, 0, fabric.p_link), (d, offset, fabric.d_link)):
        if selected is None:
            continue
        endpoint_ids = dict(selected.endpoint_ids)
        for die in case.machine.dies:
            rate = selected.endpoint_capacity_bytes_per_ms(die.rank)
            if die.rank in endpoint_ids:
                rank_endpoints.append((die.rank + shift, _slot_value(rate), endpoint_ids[die.rank]))
            elif rate.present:
                rank_endpoints.append((die.rank + shift, rate.value, None))
    link = fabric.link
    raw_switch_capacity = fabric.switch_capacity_bytes_per_ms
    switch_capacity = Slot.of(raw_switch_capacity) if raw_switch_capacity is not None else Slot()
    if link is None:
        channel = dict(dict(p.machine.transfer_channels)[fabric.tier])
        link = Link(
            fabric.tier, fabric.bw_bytes_per_ms, (0, 1), fabric.latency_us,
            channel=fabric.tier, semantics=fabric.semantics,
            switch_capacity_bytes_per_ms=switch_capacity,
            protocol=str(channel["protocol"]),
        )
    else:
        link = link.for_pd_connector(
            capacity_bytes_per_ms=fabric.bw_bytes_per_ms,
            latency_us=max(link.latency_us, fabric.latency_us - link.additional_switch_propagation_us),
            switch_capacity_bytes_per_ms=switch_capacity,
        )
    protocol = (
        KvTransferProtocol.UB_DIRECT if link.protocol.upper().startswith("UB")
        else KvTransferProtocol.HCCS_DIRECT if fabric.same_domain else KvTransferProtocol.ROCE_RDMA
    )
    bindings = task.bindings
    if binding_resolver is not None:
        bindings = binding_resolver(p, d, task.prefill_instances, task.decode_instances, task.mode)
    if not bindings:
        bindings = (
            _deployment_binding(p, "prefill", "pd_prefill", p_ranks, protocol),
            _deployment_binding(d, "decode", "pd_decode", d_ranks, protocol),
        )
    resolved = []
    for binding, pool in zip(bindings, (p_pool, d_pool), strict=True):
        rank_nodes = tuple(item for item in nodes if item[0] in pool.device_ids)
        # The stack's local connector is backed by either HCCS or UB. Keep its
        # qualified connector protocol while replay uses the selected fabric.
        connector_protocol = (binding.kv_transfer_protocol if protocol == KvTransferProtocol.UB_DIRECT
                              and binding.kv_transfer_protocol == KvTransferProtocol.HCCS_DIRECT else protocol)
        item = replace(binding, binding_sha256="", ordered_ranks=pool.device_ids,
                       kv_transfer_protocol=connector_protocol, rank_nodes=rank_nodes,
                       placement_sha256=canonical_sha256((project_json(pool), rank_nodes, protocol)))
        resolved.append(replace(item, binding_sha256=canonical_sha256(item)))
    placement = _PDPlacement(p_pool, d_pool, task.prefill.runtime.parallel, task.decode.runtime.parallel,
                             nodes, tuple(rank_endpoints), link, fabric.source)
    return replace(task, prefill=p, decode=d, bindings=tuple(resolved), placement=placement, b_vram=b_vram)


def _evaluate_case_step_via_frontend(case: CaseSpec, step: StepRequest) -> EvaluatedOriginReceipt:
    """Replay the already bound model and the exact request on the canonical frontend."""
    from mindie_agent.sim.frontend import evaluate_compiled_step

    return evaluate_compiled_step(_compile_case_step(case, step)).evaluated_origin.value


def _compile_case_step(case: CaseSpec, step: StepRequest) -> FrontendCompiledStep:
    """Admit and compile the precise request without advancing a separate runtime clock."""
    from mindie_agent.sim.frontend import compile_logical_step
    from mindie_agent.sim.resolve.case_input import case_request_to_resolved_step

    return compile_logical_step(case_request_to_resolved_step(case, step), scope=step.scope)


def _evaluate_isolated_prefill(case: CaseSpec, view: RequestView) -> EvaluatedOriginReceipt:
    return _evaluate_case_step_via_frontend(
        case, StepRequest(
            "prefill", view.q_len, view.context, scope="model",
            requests=(view,), draft_prepare=view.draft_prepare, admission_mode=_deployment_admission_mode(case),
        ),
    )


_DecodeState = TypeVar("_DecodeState")
_DecodeWork = tuple[tuple[ResourceKey, Fraction], ...]


@dataclass(frozen=True, slots=True)
class _DecodeRegime:
    """Discrete decisions that must stay fixed throughout an affine block."""

    cache: int
    geometry: int
    tiles: int
    allocation: int
    clocks: int
    release: int
    commit: int


@dataclass(frozen=True, slots=True)
class _DecodeTransition(Generic[_DecodeState]):
    state: _DecodeState
    regime: _DecodeRegime
    work: _DecodeWork
    elapsed: Fraction


@dataclass(frozen=True, slots=True)
class _AffineIncrement:
    first: Fraction
    slope: Fraction

    def at(self, index: int) -> Fraction:
        return self.first + index * self.slope

    def sum(self, count: int) -> Fraction:
        return count * self.first + (count * (count - 1) // 2) * self.slope


@dataclass(frozen=True, slots=True)
class _AffineDecodeBlock(Generic[_DecodeState]):
    start_context: int
    states: tuple[_DecodeState, ...]
    regime: _DecodeRegime
    work: tuple[tuple[ResourceKey, _AffineIncrement], ...]
    elapsed: _AffineIncrement

    @property
    def count(self) -> int:
        return len(self.states) - 1

    def prefix(self, count: int) -> _DecodeTransition[_DecodeState]:
        if not 0 <= count <= self.count:
            raise ModelingError("pd_decode_prefix_out_of_range")
        return _DecodeTransition(
            self.states[count], self.regime,
            tuple((resource, law.sum(count)) for resource, law in self.work),
            self.elapsed.sum(count),
        )

    def matches(self, index: int, transition: _DecodeTransition[_DecodeState]) -> bool:
        return (
            transition.regime == self.regime
            and transition.elapsed == self.elapsed.at(index)
            and transition.work == tuple((resource, law.at(index)) for resource, law in self.work)
        )

    def certify(
        self, entry: _DecodeState,
        step: Callable[[_DecodeState, int], _DecodeTransition[_DecodeState]],
    ) -> None:
        """Check the local recurrence at every index, including the final boundary."""
        if self.count < 1 or self.states[0] != entry:
            raise ModelingError("pd_decode_block_entry_mismatch")
        for index in range(self.count):
            check_active_deadline()
            transition = step(self.states[index], self.start_context + index)
            _validate_decode_demand(transition)
            if transition.state != self.states[index + 1] or not self.matches(index, transition):
                raise ModelingError(f"pd_decode_block_mismatch:{self.start_context + index}")


def _validate_decode_demand(transition: _DecodeTransition[_DecodeState]) -> None:
    work = transition.work
    if (transition.elapsed < 0 or any(amount < 0 for _, amount in work)
            or len({resource for resource, _ in work}) != len(work)):
        raise ModelingError("pd_decode_invalid_increment")


def _decode_block(
    start: int, entry: _DecodeState, first: _DecodeTransition[_DecodeState],
    second: _DecodeTransition[_DecodeState] | None,
) -> _AffineDecodeBlock[_DecodeState]:
    later = first if second is None else second
    return _AffineDecodeBlock(
        start, (entry, first.state), first.regime,
        tuple((resource, _AffineIncrement(base, amount - base))
              for (resource, base), (_, amount) in zip(first.work, later.work, strict=True)),
        _AffineIncrement(first.elapsed, later.elapsed - first.elapsed),
    )


def _certified_decode_blocks(
    initial: _DecodeState, prompt: int, output: int,
    step: Callable[[_DecodeState, int], _DecodeTransition[_DecodeState]],
) -> Iterator[_AffineDecodeBlock[_DecodeState]]:
    """Build exact block laws from realized transitions in causal order.

    Inspection of each literal transition certifies the trajectory once. A
    prefix of a certified block then needs only its state and affine sums.
    """
    end = prompt + max(output - 1, 0)
    context, state = prompt, initial
    pending: _DecodeTransition[_DecodeState] | None = None
    while context < end:
        check_active_deadline()
        first = step(state, context) if pending is None else pending
        _validate_decode_demand(first)
        pending = None
        if context + 1 < end:
            pending = step(first.state, context + 1)
            _validate_decode_demand(pending)
        same_domain = (
            pending is not None and first.regime == pending.regime
            and tuple(resource for resource, _ in first.work) == tuple(resource for resource, _ in pending.work)
        )
        block = _decode_block(context, state, first, pending if same_domain else None)
        trajectory = list(block.states)
        context += 1
        if same_domain:
            while context < end and pending is not None and block.matches(len(trajectory) - 1, pending):
                trajectory.append(pending.state)
                context += 1
                if context == end:
                    pending = None
                else:
                    check_active_deadline()
                    pending = step(trajectory[-1], context)
                    _validate_decode_demand(pending)
        state = trajectory[-1]
        yield replace(block, states=tuple(trajectory))


def _sum_decode_prefix(
    initial: _DecodeState, blocks: Iterable[_AffineDecodeBlock[_DecodeState]], count: int,
) -> tuple[_DecodeState, _DecodeWork, Fraction]:
    if count < 0:
        raise ModelingError("pd_decode_prefix_out_of_range")
    if count == 0:
        return initial, (), Fraction(0)
    state, elapsed = initial, Fraction(0)
    work: defaultdict[ResourceKey, Fraction] = defaultdict(Fraction)
    for block in blocks:
        if block.states[0] != state:
            raise ModelingError("pd_decode_block_entry_mismatch")
        steps = min(count, block.count)
        prefix = block.prefix(steps)
        state = prefix.state
        elapsed += prefix.elapsed
        for resource, amount in prefix.work:
            work[resource] += amount
        count -= steps
        if count == 0:
            return state, tuple(work.items()), elapsed
    raise ModelingError("pd_decode_prefix_out_of_range")


@dataclass(frozen=True, slots=True)
class _ReplayResult:
    modeled: bool
    samples: tuple[_ReplaySample, ...]
    window_ms: float
    delivered: float
    passing: float
    input_tps: float
    evidence: _ReplayEvidence


def _wire_count(value: JsonTree) -> int:
    if type(value) is not int or value < 0:
        raise ModelingError("pd_expected_nonnegative_integer")
    return value


def _wire_number(value: JsonTree) -> float:
    metric = _observed_number(value)
    if metric.status != Presence.PRESENT.value:
        raise ModelingError("pd_expected_observation")
    return metric.value


def _decode_pd_replay(report: Mapping[str, JsonTree], requests: Sequence[RequestSpec]) -> _ReplayResult:
    """Validate predict/2 once. Only connector and handoff evidence is opaque."""
    match report:
        case {
            "schema": "mindie-sim.predict/2", "deployment": "disaggregated",
            "status": (_ReplayStatus.MODELED | _ReplayStatus.INCOMPLETE | _ReplayStatus.INFEASIBLE) as status,
            "requests": raw_samples, "metrics": metrics, "execution": execution,
        }:
            sample_rows = _array(raw_samples)
        case _:
            raise ModelingError("invalid_pd_serving_replay")
    match _record(metrics):
        case {"makespan_ms": window, "served_requests": total_served, "request_tps": request_rps, "slo": slo}:
            window_ms = _wire_number(window)
        case _:
            raise ModelingError("invalid_pd_replay_metrics")
    match _record(slo):
        case {"limits": limits, "goodput_tps": goodput}:
            constrained = bool(_record(limits))
        case _:
            raise ModelingError("invalid_pd_replay_slo")
    match _record(execution):
        case {
            "prefill_replay_basis": str(prefill_basis), "decode_replay_basis": str(decode_basis),
            "peak_batch_per_dp": peaks, "peak_active_requests": peak_active,
            "handoff_bytes": handoff_bytes, "pd_handoffs": handoffs, "connector": connector,
        }:
            batches = _record(peaks)
        case _:
            raise ModelingError("invalid_pd_replay_execution")
    match batches:
        case {"prefill": prefill_peak, "decode": decode_peak}:
            p_peak, d_peak = _wire_count(prefill_peak), _wire_count(decode_peak)
        case _:
            raise ModelingError("invalid_pd_replay_peak_batch")
    if window_ms <= 0.0:
        raise ModelingError("pd_no_completed_service_window")
    seconds = window_ms / MS_PER_S
    samples: list[_ReplaySample] = []
    queued: list[float] = []
    chains = {request.request_id: request.chain_id for request in requests}
    served = generated = prompt = 0
    for row in sample_rows:
        match _record(row):
            case {
                "request_id": str(request_id), "output_tokens": output_tokens, "ttft_ms": ttft,
                "tpot_ms": tpot, "first_decode_itl_ms": itl, "arrival_ms": arrival, "finish_ms": finish,
                "admission_ms": admission, "status": (_RequestStatus.SERVED | _RequestStatus.UNSERVED) as request_status,
                "generated_tokens": generated_tokens, "prompt_tokens": prompt_tokens,
            } if request_id in chains:
                sample = _ReplaySample(
                    _wire_count(output_tokens), _observed_number(ttft), _observed_number(tpot),
                    _observed_number(itl), _wire_number(arrival), _observed_number(finish), chains.pop(request_id),
                )
                samples.append(sample)
                admitted = _observed_number(admission)
                if admitted.status == Presence.PRESENT.value:
                    queued.append(admitted.value - sample.arrival_ms)
                if request_status == _RequestStatus.SERVED:
                    served += 1
                    generated += _wire_count(generated_tokens)
                    prompt += _wire_count(prompt_tokens)
            case _:
                raise ModelingError("invalid_pd_replay_request")
    if chains or served != _wire_count(total_served):
        raise ModelingError("pd_replay_request_count_mismatch")
    delivered = generated / seconds
    passing = _wire_number(goodput) if constrained else delivered
    evidence = _ReplayEvidence(
        prefill_basis, decode_basis, tuple(map(_freeze_evidence, _array(handoffs))), _freeze_evidence(connector),
        len(samples), served, generated, _wire_count(peak_active), p_peak, d_peak,
        Metric.present(max(queued)) if queued else Metric.unobserved(), _wire_number(request_rps),
        _wire_count(handoff_bytes),
    )
    return _ReplayResult(status == _ReplayStatus.MODELED, tuple(samples), window_ms, delivered, passing, prompt / seconds, evidence)


def _isolated_decode_evaluator(task: _PDReplayTask, placement: _PDPlacement) -> _ReplayResult:
    """Replay INV-PD-DECODE-SUM and INV-PD-DECODE-SUM-STATEFUL on the shared clock.

    Each decode step observes the scheduler's current context and the engine's
    resident state. Commit and release advance that state before the next step.
    """
    def admit(case: CaseSpec, plans: Mapping[int, IterationPlan]) -> None:
        views = tuple(view for plan in plans.values() for view in plan.requests if not view.padding)
        if not views:
            return
        phase = views[0].phase
        req_phase: Literal["prefill", "decode"] = "prefill" if phase == modes.ExecutionPhase.PREFILL else "decode"
        step_req = StepRequest(
            req_phase,
            max(1, max(v.q_len for v in views)),
            max(0, max(v.context for v in views)),
            sequences=len(views),
            scope="model",
            requests=views,
            admission_mode=_deployment_admission_mode(case),
        )
        # The shared serving engine executes this iteration with its resident state.
        # Admission needs the audited program, never a second isolated execution.
        _compile_case_step(case, step_req)

    # Worker processes may start with an empty hook registry. Bind the
    # serving frontend before the first replay, including a cold PD sweep.
    from mindie_agent.sim.frontend import serving_iteration_lowerer

    replay = CanonicalOriginSpine.predict_pd(
        task.to_predict_wire(), lower=serving_iteration_lowerer, admit_iteration=admit, trace_limit=0, event_limit=0, first_token_boundary=task.first_token_boundary,
        rank_nodes=placement.rank_nodes, max_concurrency=task.max_concurrency,
        evaluate_isolated_prefill=_evaluate_isolated_prefill, rank_endpoints=placement.rank_endpoints,
    )
    # Project connector rank keys to the string keys used by sweep reports.
    return _decode_pd_replay(_record(project_json(replay)), task.requests)


def _case_to_pd_dict(case: CaseSpec) -> dict[str, JsonTree]:
    return {
        "machine": plain_json_object(case.machine.to_dict()),
        "model": plain_json_object(case.model.to_dict()),
        "workload": case.workload.to_dict(),
        "runtime": _software_json(case.runtime),
        "slo": plain_json_object(case.slo.to_dict()),
    }


def _run_pd_replay(task: _PDReplayTask) -> EvaluatedDeploymentCandidate:
    if task.placement is None:
        task = _prepare_pd_replay(task)
    p, d = task.prefill, task.decode
    placement = task.placement
    assert placement is not None
    pools = _PairedPools(
        placement, task.prefill_instances, task.decode_instances, task.bindings, task.first_token_boundary,
        _optional(task.max_concurrency), _optional(task.arrival_rps), _optional(task.decode_only_tps_per_decode_die),
    )
    row = EvaluatedDeploymentCandidate(
        deployment_mode="pd_disaggregated", details=pools, pd_transfer_mode=Slot.of(task.mode),
        used_dies=placement.prefill.num_devices + placement.decode.num_devices,
        allocated_dies=Slot.of(task.allocated_dies), b_vram_max=task.b_vram if task.b_vram is not None else 0,
        configured_max_num_seqs=d.runtime.max_num_seqs, goodput_cluster_tps=Metric.present(0.0),
        mtp_proposal_tokens=resolve_speculative_proposals(d.runtime, phase="decode"),
        sla_verdict="UNRESOLVED", limiting_constraint="pd_replay_incomplete",
    )
    for endpoint in (p, d):
        valid, reason = validate_dcp_codomain(endpoint.model, endpoint.runtime.parallel, runtime=Slot.of(endpoint.runtime))
        if not valid:
            return replace(row, sla_verdict="FAIL", limiting_constraint=reason.value)
    try:
        replay = _isolated_decode_evaluator(task, placement)
    except UnmodeledCapabilityError as exc:
        return replace(row, capability_gap=Slot.of(CapabilityGapEvidence.capture(exc)), limiting_constraint=exc.code)
    except ModelingError as exc:
        return replace(row, limiting_constraint=str(exc), evaluation_failed=True)
    dimensions = (
        _replay_dimension(replay.samples, "ttft_ms", task.quantile, task.ttft_ms),
        _replay_dimension(replay.samples, "tpot_ms", task.quantile, task.tpot_ms),
        _replay_dimension(replay.samples, "step_latency_ms", task.quantile, task.itl_ms),
    )
    statuses = {item.status for item in dimensions}
    verdict: Literal["FAIL", "UNRESOLVED", "PASS"] = (
        "FAIL" if _SlaVerdict.FAIL in statuses else "UNRESOLVED" if _SlaVerdict.UNRESOLVED in statuses or not replay.modeled else "PASS"
    )
    failed = next((item.metric for item in dimensions if item.status == _SlaVerdict.FAIL), None)
    limit = {"ttft_ms": "ttft_sla", "tpot_ms": "tpot_sla", "step_latency_ms": "first_itl_sla"}
    limiting = limit[failed] if failed else ("pd_replay_incomplete" if verdict == _SlaVerdict.UNRESOLVED else "")
    passing = replay.passing
    if task.decode_only_tps_per_decode_die is not None:
        passing = min(passing, placement.decode.num_devices * task.decode_only_tps_per_decode_die)
    goodput = min(replay.delivered, passing) if verdict == _SlaVerdict.PASS else 0.0
    nodes = math.ceil(task.allocated_dies / _fleet_width(task))
    tails = {dimension.tail_status for dimension in dimensions}
    tail_status: TailStatus = (
        "unresolved_tail" if _TailStatus.UNRESOLVED in tails or verdict == _SlaVerdict.UNRESOLVED
        else "certified" if _TailStatus.CERTIFIED in tails else "not_applicable"
    )
    evidence = replace(
        replay.evidence, first_itl_ms=dimensions[2].observed, goodput_per_node=goodput / nodes,
        tail_status=tail_status if task.quantile is not None else "not_applicable",
    )
    return replace(
        row, details=replace(pools, replay=Slot.of(evidence)), sla_verdict=verdict, limiting_constraint=limiting,
        sla_dimensions=dimensions, ttft_ms=dimensions[0].observed, effective_tpot_ms=dimensions[1].observed,
        serving_window_ms=Metric.present(replay.window_ms), input_tps=Metric.present(replay.input_tps),
        serving_output_tps_per_die=Metric.present(replay.delivered / task.allocated_dies),
        goodput_cluster_tps=Metric.present(goodput), b_feasible=evidence.decode_peak,
        e2e_total_tps=replay.delivered, decode_tps_per_die=pools.decode_only_tps_per_decode_die.value_or(0.0),
    )


def _pd_replay_worker(task: _PDReplayTask) -> EvaluatedDeploymentCandidate:
    try:
        return _run_pd_replay(task)
    finally:
        _reclaim_sweep_memory()


_PD_REPLAY_ARRIVAL_COUNT = 32
_PD_REPLAY_FINALISTS = 4


def _pd_requests(
    case: CaseSpec, prompt: int, output: int, arrival_rps: float | None, *,
    arrival_scv: float = 1.0, distribution: WorkloadDistributionSpec | None = None,
) -> tuple[RequestSpec, ...]:
    if distribution is not None:
        samples = sample_arrival_stream(distribution, max_model_len=case.runtime.max_model_len,
                                        page_size_tokens=case.runtime.kv_block_size)
        session_state: dict[str, tuple[int, float]] = {}
        requests: list[RequestSpec] = []
        for sample in samples:
            if sample.effective_osl_tokens <= 0:
                continue
            if sample.session_id in session_state:
                chain, previous = session_state[sample.session_id]
            else:
                chain, previous = len(session_state) + 1, sample.arrival_ms
            session_state[sample.session_id] = (chain, sample.arrival_ms)
            requests.append(RequestSpec(sample.view.request_id, sample.arrival_ms, sample.view.prompt_tokens,
                                        sample.effective_osl_tokens, chain_id=chain, gap_ms=sample.arrival_ms - previous,
                                        prefix_cache_key=sample.view.prefix_cache_key))
        if not requests:
            raise ModelingError("pd_replay_workload_has_no_admitted_requests")
        return tuple(requests)
    if arrival_rps is None and all(
        request.prompt_tokens == prompt and request.output_tokens == output for request in case.workload.requests
    ):
        return case.workload.requests
    count = len(case.workload.requests) if arrival_rps is None else _PD_REPLAY_ARRIVAL_COUNT
    interval = 0.0 if arrival_rps is None else MS_PER_S / check_pos_float("arrival_rps", arrival_rps)
    rng, arrival = random.Random(0), 0.0
    requests = []
    for index in range(count):
        requests.append(RequestSpec(f"sweep:{index}", arrival, prompt, output))
        arrival += rng.gammavariate(1.0 / arrival_scv, interval * arrival_scv) if arrival_scv and interval else interval
    return tuple(requests)


def sweep_pd_disaggregation_ratios(
    prefill_case: CaseSpec | Mapping[str, JsonTree], decode_case: CaseSpec | Mapping[str, JsonTree], *,
    total_dies: int, prompt_tokens: int | None = None, output_tokens: int | None = None,
    decode_context: int | None = None, ttft_sla_ms: float | None = None,
    tpot_sla_ms: float | None = None, kv_transfer_bw_gbps: float | None = None,
    kv_transfer_bytes_per_s: float | None = None,
    pd_transfer_mode: str = "direct_blocking_d2d", pool_dram_ratio: float | None = None,
    pool_ssd_ratio: float = 0.0, pool_prefix_hit_ratio: float = 0.0,
    ddr_bw_gbps: float | None = None, ssd_bw_gbps: float | None = None,
    max_sequences_per_dp: int | None = None, allow_unconstrained_ttft: bool = False,
    apply_target_envelope: bool = False,
    allow_unbound_formula: bool = True,
    first_token_boundary: FirstTokenCommitBoundary = "prefill_commit",
    itl_sla_ms: float | None = None, arrival_rps: float | None = None,
    arrival_scv: float = 1.0, service_scv: float = 1.0, sla_quantile: float | None = None,
    workload_distribution: WorkloadDistributionSpec | None = None,
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
) -> dict[str, _ReportValue]:
    """Replay each realizable P/D instance ratio against the same arrival stream."""
    if first_token_boundary not in tuple(_FirstTokenBoundary):
        raise ModelingError(f"invalid_first_token_boundary:{first_token_boundary}")
    if sla_quantile is not None and not 0 < sla_quantile < 1:
        raise ModelingError("invalid_queue_sla_quantile")
    if any(not math.isfinite(scv) or scv < 0 for scv in (arrival_scv, service_scv)):
        raise ModelingError("invalid_queue_squared_coefficient_of_variation")
    total = check_pos_int("total_dies", total_dies, minimum=1)
    transfer_mode, kv_transfer_bw_gbps = _validate_pd_transfer_ingress(
        "pd_disaggregated", pd_transfer_mode, bandwidth_gbps=kv_transfer_bw_gbps,
        bandwidth_bytes_per_s=kv_transfer_bytes_per_s,
        has_pool_options=bool(pool_dram_ratio or pool_ssd_ratio or pool_prefix_hit_ratio or ddr_bw_gbps or ssd_bw_gbps),
    )
    assert transfer_mode is not None
    p, d = (_bind_deployment_admission(parse_case(case), admission_mode) for case in (prefill_case, decode_case))
    prompt, output, ttft, tpot, mode, _, _, _ = _resolve_pd_sla_and_pool_args(
        p, d, prompt_tokens=prompt_tokens, output_tokens=output_tokens,
        ttft_sla_ms=ttft_sla_ms, tpot_sla_ms=tpot_sla_ms, pd_transfer_mode=transfer_mode,
        pool_dram_ratio=pool_dram_ratio, pool_ssd_ratio=pool_ssd_ratio,
        pool_prefix_hit_ratio=pool_prefix_hit_ratio, ssd_bw_gbps=ssd_bw_gbps,
        allow_unconstrained_ttft=allow_unconstrained_ttft,
    )
    if decode_context is not None and decode_context != prompt:
        raise ModelingError("coupled_replay_decode_context_must_match_prompt")
    if max_sequences_per_dp is not None:
        limit = check_pos_int("max_sequences_per_dp", max_sequences_per_dp, minimum=1)
        d = replace(d, runtime=replace(d.runtime, max_num_seqs=min(d.runtime.max_num_seqs, limit)))
    requests = _pd_requests(p, prompt, output, arrival_rps, arrival_scv=arrival_scv, distribution=workload_distribution)
    rows = [_pd_replay_worker(_PDReplayTask(
        p, d, total, n_p, n_d, mode, first_token_boundary, kv_transfer_bw_gbps,
        requests, ttft, tpot, itl_sla_ms, sla_quantile, arrival_rps=arrival_rps,
    )) for n_p, n_d in _ratio_counts(total, p.runtime.parallel.world_size, d.runtime.parallel.world_size)]
    marked = _mark_pd_pareto(rows, ratio_sweep=True)
    frontier = [row for row in marked if row.pareto_optimal]
    best = max(frontier, key=_rank_single_pool_row, default=None)
    candidates = [row.to_wire(ratio_sweep=True) for row in marked]
    return _public_report({"schema": "mindie-sim.pd-sweep/1", "total_dies": total, "prompt_tokens": prompt,
            "output_tokens": output, "decode_context": prompt, "first_token_boundary": first_token_boundary,
            "ttft_sla_ms": ttft if math.isfinite(ttft) else None, "tpot_sla_ms": tpot,
            "arrival_rps": arrival_rps, "pd_transfer_mode": mode, "candidates": candidates, "ratios": candidates,
            "pareto_frontier": [row.to_wire(ratio_sweep=True) for row in frontier],
            "best_configuration": best.to_wire(ratio_sweep=True) if best is not None else None,
            "composition": "coupled_ordered_serving_replay"})


def _parallel_width_grid(max_dies: int) -> tuple[int, ...]:
    """Return power-of-two parallel widths up to ``max_dies`` in descending order."""
    limit = max(1, int(max_dies))
    widths: list[int] = []
    width = 1
    while width <= limit:
        widths.append(width)
        width *= 2
    return tuple(reversed(widths))


def _resolve_pd_prefill_speculative_k(
    model_spec: ModelSpec,
    *,
    decode_mtp_tokens: int,
) -> int:
    """Resolve Prefill speculative proposal count strictly from structural model contracts."""
    k_decode = max(0, int(decode_mtp_tokens))
    if k_decode <= 0:
        return 0
    from mindie_agent.sim.catalog.cache_pools import LINEAR_ATTENTION_KINDS

    has_linear_attn = any(
        str(lp.attention or "").strip().lower() in LINEAR_ATTENTION_KINDS
        for lp in model_spec.layer_plans
    )
    aux = _slot_value(model_spec.auxiliary)
    has_paired_draft = aux is not None and aux.dspark.present
    if has_linear_attn or has_paired_draft:
        return k_decode
    return _PREFILL_SPECULATIVE_SEED_K


def _sync_derived_runtime_limits(
    case: CaseSpec, *, max_num_seqs: int, mtp_n: int,
) -> CaseSpec:
    """Enlarge the token budget without changing capture buckets."""
    seqs = max(1, max_num_seqs)
    batched = max(case.runtime.max_num_batched_tokens, seqs * (1 + max(0, mtp_n)))
    return replace(case, runtime=replace(case.runtime, max_num_seqs=seqs, max_num_batched_tokens=batched))


_DENSE_KV_ATTENTION_KINDS = frozenset({"gqa", "mla"})
_SOLVE_COMPOSE_CACHE_MAX = 32
_PARALLEL_ADMIT_MIN_CANDS = 4
_ANCHOR_WAVE_UB_RATIO = 0.5


class _FleetCapacity(Protocol):
    """Read-only view of the frozen fleet proof returned by the canonical spine."""

    @property
    def single_copy_required_bytes(self) -> int: ...

    @property
    def role_copies(self) -> int: ...

    @property
    def allocated_dies(self) -> int: ...

    @property
    def installed_hbm_bytes_per_die(self) -> int: ...

    @property
    def usable_hbm_bytes_per_die(self) -> int: ...

    @property
    def min_required_dies_lower_bound(self) -> int: ...

    @property
    def lower_bound_basis(self) -> str: ...

    @property
    def single_role_min_required_dies(self) -> int: ...

    @property
    def excludes_fleet(self) -> bool: ...


class _RankCapacityFailure(Protocol):
    @property
    def role(self) -> str: ...

    @property
    def rank(self) -> int: ...

    @property
    def limiting_component(self) -> str: ...

    @property
    def required_bytes(self) -> int: ...

    @property
    def usable_bytes(self) -> int: ...


def _rank_failure_wire(failure: _RankCapacityFailure) -> dict[str, JsonTree]:
    return {
        "role": failure.role, "rank": failure.rank, "limiting_component": failure.limiting_component,
        "required_bytes": failure.required_bytes, "usable_bytes": failure.usable_bytes,
    }


class _SweepMemory(Protocol):
    @property
    def capacity(self) -> Sequence[Sequence[float]]: ...

    @property
    def offload(self) -> Mapping[str, float]: ...

    @property
    def vision_accounting(self) -> str: ...

    @property
    def weights(self) -> Sequence[float]: ...

    def _resolve_vision_delta_by_stage(self, vision_accounting: str) -> tuple[list[int], list[int]]: ...

    def resident_memory_receipt(
        self, *, phase: str = "decode", sequence_tokens: int, batch_per_dp: int, query_tokens: int,
    ) -> ResidentMemoryReceipt: ...


def _provable_decode_per_seq_read_by_stage(
    parsed: CaseSpec,
    mem: _SweepMemory,
    *,
    prompt_tokens: int,
    pp_stages: int,
) -> list[float]:
    """Strictly provable minimum HBM read bytes per sequence per decode step by stage.

    Counts only mandatory per-step reads that every decode step must fetch from HBM:
      - 1x recurrent + conv state per linear-attention layer (``query_tokens=1``),
      - ``index_k`` + TopK KV rows for sparse-indexed dense layers,
      - unpadded full/window KV rows for non-sparse dense GQA/MLA layers.
    Consumer layers sharing another owner layer's KV, non-dense compressed/window
    caches, and offloaded KV tiers contribute ``0.0`` (strictly conservative).
    """
    out = [0.0] * pp_stages
    seq_ctx = int(prompt_tokens)
    if seq_ctx <= 0:
        return out
    if any(val > 0.0 for val in mem.offload.values()):
        return out
    from mindie_agent.sim.catalog.cache import layer_cache_components, layer_stage_map
    from mindie_agent.sim.catalog.cache_pools import LINEAR_ATTENTION_KINDS
    from mindie_agent.sim.catalog.context_parallel import cp_interleave

    par = parsed.runtime.parallel
    smap = layer_stage_map(parsed.model, par, parsed.runtime.pp_layer_partition.value_or(()))
    interleave = cp_interleave(Slot.of(parsed.runtime))
    pcp_div = float(par.pcp)
    for lp in parsed.model.layer_plans:
        st = smap[lp.index] if lp.index < len(smap) else pp_stages - 1
        if lp.attention in LINEAR_ATTENTION_KINDS:
            comps = layer_cache_components(
                parsed.model, lp, par, seq_ctx, capacity_padded=False,
                interleave=interleave, runtime=Slot.of(parsed.runtime), query_tokens=Slot.of(1), phase="decode",
            )
            out[st] += sum(size for kind, size in comps.items() if kind in (modes.CacheComponent.RECURRENT_STATE, modes.CacheComponent.CONV_STATE))
            continue
        if (lp.attention not in _DENSE_KV_ATTENTION_KINDS
                or lp.cache_kind != modes.CacheKind.DENSE
                or 0 <= int(lp.kv_owner_layer_id) < lp.index):
            continue
        topk = lp.index_topk
        is_sparse = bool(
            topk > 0 or lp.indexer
            or int(lp.topk_owner_layer_id) >= 0
        )
        if is_sparse:
            if lp.owns_index_k and lp.indexer:
                idx_comps = layer_cache_components(
                    parsed.model, lp, par, seq_ctx, capacity_padded=False,
                    interleave=interleave, runtime=Slot.of(parsed.runtime), query_tokens=Slot.of(1), phase="decode",
                )
                out[st] += sum(size for kind, size in idx_comps.items() if kind == modes.CacheComponent.INDEX_K) / pcp_div
            if topk > 0:
                tk_comps = layer_cache_components(
                    parsed.model, lp, par, min(seq_ctx, topk), capacity_padded=False,
                    interleave=interleave, runtime=Slot.of(parsed.runtime), query_tokens=Slot.of(1), phase="decode",
                )
                out[st] += sum(size for kind, size in tk_comps.items() if kind in (modes.CacheComponent.GQA_KV, modes.CacheComponent.MLA_KV)) / pcp_div
        else:
            comps = layer_cache_components(
                parsed.model, lp, par, seq_ctx, capacity_padded=False,
                interleave=interleave, runtime=Slot.of(parsed.runtime), query_tokens=Slot.of(1), phase="decode",
            )
            out[st] += sum(size for kind, size in comps.items() if kind in (modes.CacheComponent.GQA_KV, modes.CacheComponent.MLA_KV)) / pcp_div
    return out


def _public_routed_expert_bytes_by_stage(parsed: CaseSpec, pp_stages: int) -> list[float]:
    """Compute per-stage routed MoE weight bytes strictly via public catalog weight contracts."""
    from mindie_agent.sim.catalog.cache import layer_stage_map
    from mindie_agent.sim.catalog.weight_terms import term_bytes
    from mindie_agent.sim.catalog.weights import layer_weight_terms
    from mindie_agent.sim.schema.model_types import QuantSpec

    par = parsed.runtime.parallel
    smap = layer_stage_map(parsed.model, par, parsed.runtime.pp_layer_partition.value_or(()))
    q_spec = parsed.model.quant.value_or(QuantSpec("bf16"))
    rpn = check_pos_int("ranks_per_node", parsed.machine.ranks_per_node)
    out = [0.0] * pp_stages
    for lp in parsed.model.layer_plans:
        if lp.ffn != modes.Ffn.MOE or int(lp.num_experts) <= 0:
            continue
        st = smap[lp.index] if lp.index < len(smap) else pp_stages - 1
        for term in layer_weight_terms(lp, parsed.model):
            if "routed_expert" in term.category:
                out[st] += float(term_bytes(term, q_spec, par, rpn))
    return out


def _provable_decode_tps_upper_bound(
    parsed: CaseSpec,
    mem: _SweepMemory,
    *,
    b_limit: int,
    q_tok: int,
    emit_est: float,
    tpot_sla_ms: float,
    prompt_tokens: int = 0,
    allow_unbound_formula: bool = True,
) -> float:
    """Strictly optimistic decode throughput ceiling (tok/s/die) for sound pruning."""
    if b_limit < 1 or emit_est <= 0.0:
        return 0.0
    par = parsed.runtime.parallel
    pp_stages = max(1, int(par.pp))
    per_dp_dies = max(1, int(par.tp) * int(par.pcp) * pp_stages)

    moe_plans = [lp for lp in parsed.model.layer_plans if lp.ffn == modes.Ffn.MOE and int(lp.num_experts) > 0]
    routed_by_stage = _public_routed_expert_bytes_by_stage(parsed, pp_stages) if moe_plans else [0.0] * pp_stages
    use_routed_floor = bool(
        moe_plans
        and not parsed.runtime.routing
        and par.redundant_experts_per_rank == 0
        and mem.offload["expert_ddr_ratio"] <= 0.0
    )
    min_k = min((max(1, int(lp.top_k)) for lp in moe_plans), default=1) if use_routed_floor else 1
    max_e = max((max(1, int(lp.num_experts)) for lp in moe_plans), default=1) if use_routed_floor else 1
    tp_pcp = max(1, int(par.tp) * int(par.pcp))
    ep_dp = (
        max(1, min(int(par.dp), int(par.ep) // tp_pcp))
        if (use_routed_floor and int(par.ep) > tp_pcp)
        else 1
    )
    per_seq_read_by_stage = _provable_decode_per_seq_read_by_stage(
        parsed, mem, prompt_tokens=prompt_tokens, pp_stages=pp_stages,
    )
    vision_stage = [0.0] * pp_stages
    if mem.vision_accounting == modes.VisionAccounting.FULL_CHECKPOINT:
        _, v_delta = mem._resolve_vision_delta_by_stage("text_backbone")
        vision_stage = [max(0.0, -float(d)) for d in v_delta]
    engram_stage = [0.0] * pp_stages
    if not parsed.runtime.engram_cpu_offload and parsed.model.engram.present:
        from mindie_agent.sim.catalog.weight_terms import term_bytes
        from mindie_agent.sim.catalog.weights import engram_table_terms
        from mindie_agent.sim.schema.model_types import QuantSpec

        q_spec = parsed.model.quant.value_or(QuantSpec("bf16"))
        e_bytes = float(sum(
            term_bytes(t, q_spec, par, parsed.machine.ranks_per_node)
            for t in engram_table_terms(parsed.model)
        ))
        engram_stage = [e_bytes] * pp_stages
    vocab = parsed.model.vocab_size
    hidden = parsed.model.hidden_size
    embed_elem_bytes = float(dtype_bytes(_EMBED_FALLBACK_DTYPE))
    embed_stage0 = (float(vocab * hidden) * embed_elem_bytes) / float(max(1, int(par.tp)))
    width = max(1, int(par.tp) * int(par.pcp))
    stage_terms: list[tuple[float, float, float, float]] = []
    for st in range(pp_stages):
        skip_bytes = float(routed_by_stage[st]) + float(vision_stage[st]) + float(engram_stage[st])
        if st == 0:
            skip_bytes += embed_stage0
        non_routed = max(0.0, float(mem.weights[st]) - skip_bytes)
        stage_dies = parsed.machine.dies[st * width:(st + 1) * width] or (parsed.machine.dies[0],)
        hbm_peak_ms = max(
            (max(next((rate for name, rate in d.rates if name == "hbm"), 0.0), datapath_for_die(d).require_hbm_read_bytes_per_s())
             for d in stage_dies),
            default=0.0,
        ) / MS_PER_S
        if hbm_peak_ms <= 0.0:
            return math.inf
        r_bytes = routed_by_stage[st] if use_routed_floor else 0.0
        stage_terms.append((non_routed, r_bytes, per_seq_read_by_stage[st], hbm_peak_ms))

    pp_overlap = max(1, min(pp_stages, parsed.runtime.pp_microbatches))
    eff_q = max(1, int(q_tok))
    hit_prob = (float(min_k) / float(max_e)) if (use_routed_floor and max_e > 0) else 0.0

    def _min_step_ms(batch: int) -> float:
        r_frac = (
            inclusion_probability(float(ep_dp * batch * eff_q), hit_prob)
            if use_routed_floor else 0.0
        )
        tot_ms = 0.0
        b_f = float(batch)
        for c_eff, r_bytes, k_bytes, hbm_ms in stage_terms:
            tot_ms += (c_eff + r_bytes * r_frac + b_f * k_bytes) / hbm_ms
        return tot_ms / float(pp_overlap)

    b_eff = int(b_limit)
    if not math.isinf(tpot_sla_ms):
        sla_step_ms = (float(tpot_sla_ms) + PARETO_EPS) * max(float(emit_est), PARETO_EPS)
        if _min_step_ms(1) > sla_step_ms:
            return 0.0
        if _min_step_ms(b_eff) > sla_step_ms:
            lo, hi = 1, b_eff
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if _min_step_ms(mid) <= sla_step_ms:
                    lo = mid
                else:
                    hi = mid
            b_eff = lo
    step_at_top = _min_step_ms(b_eff)
    if step_at_top <= 0.0:
        return math.inf
    raw_ub = (float(b_eff) * float(emit_est) * MS_PER_S) / (float(per_dp_dies) * step_at_top)
    return float(math.nextafter(raw_ub, math.inf))


@dataclass(frozen=True, slots=True)
class _PinnedAxes:
    dp: Slot[int] = EMPTY_SLOT
    tp: Slot[int] = EMPTY_SLOT
    ep: Slot[int] = EMPTY_SLOT
    pp: Slot[int] = EMPTY_SLOT
    pcp: Slot[int] = EMPTY_SLOT
    dcp: Slot[int] = EMPTY_SLOT

    @classmethod
    def decode(cls, pins: Mapping[str, int] | None, label: str) -> _PinnedAxes:
        if pins is None:
            return cls()
        unknown = sorted(set(pins) - {"tp", "dp", "ep", "pp", "pcp", "dcp", "cp"})
        if unknown:
            raise ModelingError(f"unknown_pinned_parallel_axis:{label}:{','.join(unknown)}")
        for key, value in pins.items():
            if type(value) is not int or value < 1:
                raise ModelingError(f"invalid_pinned_parallel_axis:{label}:{key}")
        if "cp" in pins and "dcp" in pins and pins["cp"] != pins["dcp"]:
            raise ModelingError(f"cp_dcp_conflict:{label}")

        def width(key: str) -> Slot[int]:
            return Slot.of(pins[key]) if key in pins else EMPTY_SLOT

        return cls(width("dp"), width("tp"), width("ep"), width("pp"), width("pcp"),
                   width("dcp" if "dcp" in pins else "cp"))


def _attention_heads_compatible_with_tp(model_spec: ModelSpec, tp: int) -> bool:
    """True when every attention layer satisfies linear, Q-head, and KV-head divisibility."""
    if tp == 1:
        return True
    if tp < 1:
        raise ModelingError("invalid_attention_tp_width")
    for plan in model_spec.layer_plans:
        if plan.attention in {_PcpAttention.GDN, _PcpAttention.KDA}:
            heads = plan.linear_value_heads if plan.linear_value_heads > 0 else plan.linear_heads
            if heads <= 0 or heads % tp != 0:
                return False
        if plan.attention not in _DENSE_KV_ATTENTION_KINDS:
            continue
        q_heads = plan.num_heads if plan.num_heads > 0 else model_spec.num_heads
        if q_heads > 0 and q_heads % tp != 0:
            return False
        if plan.attention == _PcpAttention.GQA:
            kv_heads = plan.num_kv_heads if plan.num_kv_heads > 0 else model_spec.num_kv_heads
            if kv_heads > 0 and kv_heads % tp != 0 and tp % kv_heads != 0:
                return False
    return True


def _build_topologies(
    *, role: DeploymentMode, max_dies: int, is_moe: bool, layers: int, prompt_tokens: int,
    pinned: _PinnedAxes, model_spec: ModelSpec, paired_stage: bool = False,
) -> list[ParallelSpec]:
    """Enumerate each placement once, with the role-specific DP/PCP domain."""
    widths = _parallel_width_grid(max_dies)
    pp_vals = pinned.pp.entries or tuple(w for w in reversed(widths) if w <= layers)
    tp_vals = pinned.tp.entries or widths
    wide_prefill = role == Mode.PREFILL.value and prompt_tokens >= PREFILL_PCP_MIN_PROMPT_TOKENS
    pcp_vals = pinned.pcp.entries or (tuple(reversed(_PREFILL_PCP_WIDTHS)) if wide_prefill else (1,))
    candidates: list[ParallelSpec] = []

    def emit(dp: int, tp: int, pp: int, pcp: int) -> None:
        group_width = dp * tp * pcp
        if group_width * pp > max_dies or pp > layers:
            return
        if not pinned.tp.present and not _attention_heads_compatible_with_tp(model_spec, tp):
            return
        if is_moe:
            eps = pinned.ep.entries or tuple(d for d in range(group_width, 0, -1) if group_width % d == 0)
        elif pinned.ep.value_or(1) == 1:
            eps = (1,)
        else:
            return
        dcps = pinned.dcp.entries or legal_dcp_values(model_spec, tp=tp, pcp=pcp) or (1,)
        for ep in eps:
            if group_width % ep:
                continue
            for dcp in dcps:
                parallel = ParallelSpec(dp=dp, tp=tp, ep=ep, pp=pp, pcp=pcp, cp=dcp)
                if parallel.expert_placement_error().present:
                    continue
                if validate_dcp_codomain(model_spec, parallel)[0]:
                    candidates.append(parallel)

    # The paired decode screen visits DP before TP. Preserve the ordering of
    # the first admitted placement, including under a finite replay budget.
    for pp in pp_vals:
        if paired_stage and role == Mode.DECODE.value:
            for dp in pinned.dp.entries or (widths if is_moe else (1,)):
                for tp in tp_vals:
                    emit(dp, tp, pp, pinned.pcp.value_or(1))
            continue
        for pcp in pcp_vals:
            for tp in tp_vals:
                max_dp = max_dies // (tp * pp * pcp)
                if max_dp < 1:
                    continue
                choices = pinned.dp.entries or (max_dp, *(w for w in reversed(widths) if w < max_dp))
                for dp in choices:
                    emit(dp, tp, pp, pcp)
    return candidates


def _colocated_workspace_tokens(parsed: CaseSpec, prompt_tokens: int, decode_tokens: int = 1) -> int:
    return max(_prefill_workspace_tokens(parsed, prompt_tokens), decode_tokens)


def _freeze_evidence(record: JsonTree) -> FrozenJsonMapping:
    frozen = freeze_json(project_json(record))
    if not isinstance(frozen, FrozenJsonMapping):
        raise ModelingError("pd_expected_evidence_record")
    return frozen


@dataclass(frozen=True, slots=True)
class CapabilityGapEvidence:
    """Keep the actionable gap without retaining the worker's exception stack."""

    code: str
    capability: str
    entry: str
    message: str
    affected_results: tuple[str, ...]
    minimal_replay_input: FrozenJsonValue
    hints: tuple[FrozenJsonMapping, ...]
    blockers: tuple[FrozenJsonMapping, ...]

    @classmethod
    def capture(cls, error: UnmodeledCapabilityError) -> CapabilityGapEvidence:
        return cls(
            error.code, error.capability, error.entry, error.message, error.affected_results,
            freeze_json(error.minimal_replay_input),
            tuple(map(_freeze_evidence, error.unmodeled_structure_onboarding_hints)),
            tuple(map(_freeze_evidence, error.blockers)),
        )

    def to_wire(self) -> dict[str, JsonTree]:
        return {
            "schema": GAP_SCHEMA, "status": "gap", "code": self.code,
            "kind": UnmodeledCapabilityError.KIND, "fallback": UnmodeledCapabilityError.FALLBACK,
            "result_available": False, "entry": self.entry, "message": self.message, "capability": self.capability,
            "affected_results": list(self.affected_results), "minimal_replay_input": self.minimal_replay_input,
            "replayable": isinstance(self.minimal_replay_input, FrozenJsonMapping) and bool(self.minimal_replay_input),
            "onboarding_hint": self.hints[0] if self.hints else {},
            "unmodeled_structure_onboarding_hints": list(self.hints), "blockers": list(self.blockers),
        }


@dataclass(frozen=True, slots=True)
class InfeasibleWitnessRecord:
    limiting_constraint: str
    sla_dimensions: tuple[SlaDimensionReceipt, ...] = ()
    ttft_ms: Metric[float] = Metric.unobserved()
    effective_tpot_ms: Metric[float] = Metric.unobserved()
    b_vram_max: int = 0
    configured_max_num_seqs: int = 0
    capability_gap: Slot[CapabilityGapEvidence] = EMPTY_SLOT
    evaluated: bool = False

    def priority(self) -> int:
        if any(dim.status == _SlaVerdict.FAIL for dim in self.sla_dimensions):
            return 0
        if self.capability_gap.present or self.limiting_constraint in {_SolveConstraint.ABI, _SolveConstraint.UNMODELED}:
            return 1
        if self.evaluated or self.b_vram_max > 0:
            return 2
        if self.limiting_constraint in {_SolveConstraint.PREFILL_OOM, _SolveConstraint.WEIGHTS_OOM}:
            return 4
        return 3


@dataclass(frozen=True, slots=True)
class _PrefillWork:
    compute_tokens: int
    hit_tokens: int


@dataclass(frozen=True, slots=True)
class _SinglePool:
    parallel: ParallelSpec
    operating_regime: str
    dcp_rejection: Slot[str] = EMPTY_SLOT
    prefill: Slot[_PrefillWork] = EMPTY_SLOT
    sizing: Slot[_SinglePoolSizing] = EMPTY_SLOT
    prefill_ceiling_tps: Metric[float] = Metric.not_applicable()
    n_tok_per_die: float = 0.0
    us_per_tok_die: float = 0.0
    unused_sla_slack_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class _ReplayEvidence:
    prefill_basis: str
    decode_basis: str
    # Opaque artifacts owned by predict/2, never used for ranking.
    handoffs: tuple[FrozenJsonMapping, ...]
    connector: FrozenJsonMapping
    request_count: int
    completed_requests: int
    completed_output_tokens: int
    peak_active_requests: int
    prefill_peak: int
    decode_peak: int
    max_queue_wait_ms: Metric[float]
    request_rps: float
    handoff_bytes: int
    first_itl_ms: Metric[float] = Metric.unobserved()
    tail_status: TailStatus = "not_applicable"
    goodput_per_node: float = 0.0


@dataclass(frozen=True, slots=True)
class _PairedPools:
    placement: _PDPlacement
    prefill_instances: int
    decode_instances: int
    binding: tuple[ResolvedDeploymentBinding, ...]
    first_token_boundary: FirstTokenCommitBoundary
    max_concurrency: Slot[int]
    arrival_rps: Slot[float]
    decode_only_tps_per_decode_die: Slot[float]
    replay: Slot[_ReplayEvidence] = EMPTY_SLOT

    @property
    def ratio(self) -> str:
        return f"{self.prefill_instances}P:{self.decode_instances}D"

    @property
    def plan_sha256(self) -> str:
        return canonical_sha256(self.binding)

    def to_wire(self) -> dict[str, JsonTree]:
        p, d = self.placement.prefill, self.placement.decode
        return {
            "pd_ratio": self.ratio, "pd_die_split": f"{p.num_devices}P:{d.num_devices}D",
            "prefill_pool": _legacy_record(p), "decode_pool": _legacy_record(d),
            "placement_sha256": canonical_sha256((project_json(p), project_json(d), self.placement.rank_nodes)),
            "prefill_instances": self.prefill_instances, "decode_instances": self.decode_instances,
            "prefill_used_dies": p.num_devices, "decode_used_dies": d.num_devices,
            "prefill_parallel": self.placement.prefill_per_instance.to_dict(),
            "decode_parallel": self.placement.decode_per_instance.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class _NoPlacement:
    cause: Literal["fleet", "paired"]


@dataclass(frozen=True, slots=True, kw_only=True)
class EvaluatedDeploymentCandidate:
    """A single authority for each decision, including failed and censored trials."""

    deployment_mode: DeploymentMode
    details: _SinglePool | _PairedPools | _NoPlacement
    used_dies: int
    mtp_proposal_tokens: int
    limiting_constraint: str
    sla_verdict: Literal["PASS", "FAIL", "UNRESOLVED"]
    sla_dimensions: tuple[SlaDimensionReceipt, ...] = ()
    capability_gap: Slot[CapabilityGapEvidence] = EMPTY_SLOT
    evaluation_failed: bool = False
    rank_capacity_failure: Slot[_RankCapacityFailure] = EMPTY_SLOT
    candidate_receipt: Slot[SolveCandidateReceipt] = EMPTY_SLOT
    pd_transfer_mode: Slot[str] = EMPTY_SLOT
    allocated_dies: Slot[int] = EMPTY_SLOT
    b_vram_max: int = 0
    b_feasible: int = 0
    configured_max_num_seqs: int = 0
    ttft_ms: Metric[float] = Metric.unobserved()
    effective_tpot_ms: Metric[float] = Metric.unobserved()
    serving_window_ms: Metric[float] = Metric.unobserved()
    input_tps: Metric[float] = Metric.unobserved()
    serving_output_tps_per_die: Metric[float] = Metric.unobserved()
    goodput_cluster_tps: Metric[float] = Metric.unobserved()
    sustainable_rps: Metric[float] = Metric.unobserved()
    e2e_total_tps: float = 0.0
    decode_tps_per_die: float = 0.0
    free_hbm_headroom_gib: float = 0.0
    pareto_optimal: bool = False

    def __post_init__(self) -> None:
        if self.capability_gap.present and self.evaluation_failed:
            raise ModelingError("candidate_conflicting_error_dispositions")
        if (self.capability_gap.present or self.evaluation_failed) and self.sla_verdict != _SlaVerdict.UNRESOLVED:
            raise ModelingError("candidate_error_with_sla_verdict")

    @property
    def feasible(self) -> bool:
        return self.sla_verdict == _SlaVerdict.PASS

    @property
    def failed_sla_dimensions(self) -> tuple[SlaMetric, ...]:
        return tuple(dim.metric for dim in self.sla_dimensions if dim.status == _SlaVerdict.FAIL)

    @property
    def candidate_id(self) -> str:
        if self.candidate_receipt.present:
            return self.candidate_receipt.value.candidate_id
        return canonical_sha256(canonical_deployment_row_key(self))

    @property
    def plan_identity(self) -> str:
        return self.details.plan_sha256 if isinstance(self.details, _PairedPools) else self.candidate_id

    @property
    def parallel(self) -> ParallelSpec:
        if isinstance(self.details, _SinglePool):
            return self.details.parallel
        if isinstance(self.details, _PairedPools):
            return self.details.placement.decode_per_instance
        raise ModelingError("pd_candidate_without_placement")

    @property
    def bindings(self) -> tuple[ResolvedDeploymentBinding, ...]:
        return self.details.binding if isinstance(self.details, _PairedPools) else ()

    @property
    def pd_pools(self) -> Slot[tuple[PoolSpec, PoolSpec]]:
        """Physical placements in prefill and decode order, across all instances."""
        if isinstance(self.details, _PairedPools):
            placement = self.details.placement
            return Slot.of((placement.prefill, placement.decode))
        return EMPTY_SLOT

    @property
    def prefill_parallel(self) -> Slot[ParallelSpec]:
        if isinstance(self.details, _PairedPools):
            return Slot.of(self.details.placement.prefill_per_instance)
        return EMPTY_SLOT

    @property
    def prefill_work(self) -> Slot[_PrefillWork]:
        return self.details.prefill if isinstance(self.details, _SinglePool) else EMPTY_SLOT

    @property
    def certified_batch(self) -> Metric[int]:
        if isinstance(self.details, _SinglePool) and self.details.sizing.present:
            sizing = self.details.sizing.value
            if sizing.b_sla_certified_global:
                return Metric.present(sizing.b_sla)
        return Metric.unobserved()

    @property
    def b_goodput_opt(self) -> Metric[int]:
        if self.feasible and isinstance(self.details, _SinglePool) and self.details.sizing.present:
            return Metric.present(self.b_feasible)
        return Metric.unobserved()

    @property
    def goodput_tps_per_allocated_die(self) -> Metric[float]:
        if self.goodput_cluster_tps.status == Presence.PRESENT.value:
            return Metric.present(self.goodput_cluster_tps.value / self.allocated_dies.value)
        return Metric.unobserved()

    @property
    def prefill_rps_per_die(self) -> float:
        return self.sustainable_rps.value / self.used_dies

    @property
    def sustainable_tps_per_die(self) -> Metric[float]:
        if isinstance(self.details, _SinglePool):
            return Metric.present(self.e2e_total_tps / self.used_dies)
        return Metric.not_applicable()

    def witness(self) -> InfeasibleWitnessRecord:
        if self.feasible:
            raise ModelingError("feasible_candidate_cannot_witness_failure")
        return InfeasibleWitnessRecord(
            self.limiting_constraint, self.sla_dimensions, self.ttft_ms, self.effective_tpot_ms,
            self.b_vram_max, self.configured_max_num_seqs, self.capability_gap,
            self.candidate_receipt.present or isinstance(self.details, _PairedPools),
        )

    def failure_label(self) -> str | None:
        """Legacy reason wording for candidate and receipt serialization only."""
        if self.feasible:
            return None
        if isinstance(self.details, _SinglePool):
            if self.details.prefill.present:
                return "prefill_sla_or_oom"
            if self.details.sizing.present:
                if _SlaMetric.TTFT in self.failed_sla_dimensions:
                    return "prefill_ttft_sla_exceeded"
                return "decode_tpot_or_vram_exceeded"
            if self.limiting_constraint in {_SolveConstraint.WEIGHTS_OOM, _SolveConstraint.TOKEN_LIMIT}:
                return "decode_hbm_oom"
        return self.limiting_constraint

    def with_receipt(self) -> EvaluatedDeploymentCandidate:
        disposition: Literal["exact_pass", "exact_fail", "unresolved", "capability_gap"]
        if self.capability_gap.present:
            disposition = "capability_gap"
        elif self.sla_verdict == _SlaVerdict.UNRESOLVED:
            disposition = "unresolved"
        else:
            disposition = "exact_pass" if self.feasible else "exact_fail"
        receipt = SolveCandidateReceipt(self.candidate_id, disposition, "" if self.feasible else self.limiting_constraint)
        return replace(self, candidate_receipt=Slot.of(receipt))

    def receipt_for_wire(self) -> SolveCandidateReceipt:
        receipt = self.candidate_receipt.value
        label = self.failure_label()
        return receipt if label is None else replace(receipt, limiting_constraint=label)

    def diagnostic_wire(self) -> dict[str, JsonTree]:
        parallel: JsonTree
        capacity: int | None = self.b_vram_max
        match self.details:
            case _NoPlacement(cause=_PlacementFailure.FLEET):
                parallel, capacity, static = None, None, False
            case _NoPlacement():
                parallel, static = {}, True
            case _SinglePool() as single:
                parallel, static = single.parallel.to_dict(), not self.sla_dimensions
            case _PairedPools() as pair:
                parallel, static = pair.placement.decode_per_instance.to_dict(), False
        return {
            "mode": self.deployment_mode,
            "parallel": parallel,
            "reason": self.failure_label(),
            "effective_tpot_ms": 0.0 if static and self.deployment_mode != Mode.PREFILL.value else _observed_value(self.effective_tpot_ms),
            "ttft_ms": 0.0 if static and self.deployment_mode != Mode.DECODE.value else _observed_value(self.ttft_ms),
            "sla_dimensions": [_wire(item) for item in self.sla_dimensions],
            "rank_capacity_failure": _rank_failure_wire(self.rank_capacity_failure.value) if self.rank_capacity_failure.present else None,
            "b_vram_max": capacity,
        }

    def pool_summary(self) -> dict[str, JsonTree]:
        if not isinstance(self.details, _PairedPools):
            raise ModelingError("pd_pool_summary_requires_pair")
        return {
            **self.details.to_wire(), "pd_transfer_mode": self.pd_transfer_mode.value,
            "used_dies": self.used_dies, "e2e_total_tps": self.e2e_total_tps,
            "handoff_tpot_ms": 0.0, "prefill_kv_rps": 0.0,
        }

    def to_wire(self, *, ratio_sweep: bool = False) -> dict[str, JsonTree]:
        row: dict[str, JsonTree] = {
            "deployment_mode": self.deployment_mode, "used_dies": self.used_dies,
            "feasible": self.feasible, "pareto_optimal": self.pareto_optimal,
        }
        if not ratio_sweep:
            row["candidate_id"] = self.candidate_id
        if self.candidate_receipt.present:
            row["candidate_receipt"] = _wire(self.receipt_for_wire())
        if self.capability_gap.present:
            row["capability_gap"] = self.capability_gap.value.to_wire()
        if self.rank_capacity_failure.present:
            row["rank_capacity_failure"] = _rank_failure_wire(self.rank_capacity_failure.value)
        if isinstance(self.details, _NoPlacement) and self.details.cause == _PlacementFailure.FLEET.value:
            return {**row, "infeasible_reason": self.limiting_constraint}
        row.update(
            mtp_proposal_tokens=self.mtp_proposal_tokens, configured_max_num_seqs=self.configured_max_num_seqs,
            b_vram_max=None if ratio_sweep else self.b_vram_max,
        )
        if self.allocated_dies.present:
            row.update(
                allocated_dies=self.allocated_dies.value, goodput_cluster_tps=self.goodput_cluster_tps.value,
                goodput_tps_per_used_die=self.goodput_cluster_tps.value / self.used_dies,
                goodput_tps_per_allocated_die=self.goodput_tps_per_allocated_die.value,
            )
        if self.serving_output_tps_per_die.status == Presence.PRESENT.value:
            row["serving_output_tps_per_die"] = self.serving_output_tps_per_die.value
        if self.serving_window_ms.status == Presence.PRESENT.value:
            row["serving_window_ms"] = self.serving_window_ms.value
        if self.sla_dimensions:
            row["sla_dimensions"] = [_wire(item) for item in self.sla_dimensions]
            if self.deployment_mode != Mode.PREFILL.value:
                row["failed_sla_dimensions"] = self.failed_sla_dimensions
        match self.details:
            case _PairedPools() as pair:
                return {**row, **self._paired_wire(pair)}
            case _SinglePool() as single:
                metrics = self._single_wire(single)
            case _NoPlacement():
                metrics = self._unplaced_pair_wire()
        row.update(
            b_feasible=self.b_feasible, limiting_constraint=self.limiting_constraint,
            infeasible_reason=self.failure_label(), free_hbm_headroom_gib=self.free_hbm_headroom_gib,
            sustainable_tps=self.e2e_total_tps, sustainable_tps_per_die=self.e2e_total_tps / self.used_dies,
            e2e_total_tps=self.e2e_total_tps, e2e_tps_per_die=self.e2e_total_tps / self.used_dies,
            decode_tps_per_die=self.decode_tps_per_die,
        )
        return {**row, **metrics}

    def _unplaced_pair_wire(self) -> dict[str, JsonTree]:
        """Keep the v1 placeholders for a rejected PD placement."""
        return {
            "pd_transfer_mode": self.pd_transfer_mode.value,
            "prefill_parallel": {}, "decode_parallel": {}, "pd_ratio": None,
            "prefill_instances": 0, "decode_instances": 0, "prefill_used_dies": 0, "decode_used_dies": 0,
            "ttft_ms": 0.0, "decode_step_ms": 0.0, "handoff_tpot_ms": 0.0, "effective_tpot_ms": 0.0,
            "avg_accepted_tokens": 1.0, "n_tok_per_die": 0.0, "us_per_tok_die": 0.0,
            "unused_sla_slack_ms": 0.0, "operating_regime": REGIME_HBM_CAPACITY_BOUND,
            "kv_transfer_ms_per_request": 0.0, "sustainable_rps": 0.0, "prefill_kv_rps": 0.0,
            "dcp_codomain_valid": True, "dcp_codomain_reason": None,
        }

    def _single_wire(self, single: _SinglePool) -> dict[str, JsonTree]:
        # Static rejections had numeric zero placeholders in the v1 schema.
        row: dict[str, JsonTree] = {
            "parallel": single.parallel.to_dict(), "operating_regime": single.operating_regime,
            "dcp_codomain_valid": not single.dcp_rejection.present,
            "dcp_codomain_reason": _slot_value(single.dcp_rejection),
            "n_tok_per_die": single.n_tok_per_die, "us_per_tok_die": single.us_per_tok_die,
            "unused_sla_slack_ms": single.unused_sla_slack_ms,
            "ttft_ms": None if self.deployment_mode == Mode.DECODE.value else 0.0,
            "effective_tpot_ms": None if self.deployment_mode == Mode.PREFILL.value else 0.0,
            "decode_step_ms": None if self.deployment_mode == Mode.PREFILL.value else 0.0,
            "avg_accepted_tokens": 1.0, "sustainable_rps": 0.0,
        }
        if self.capability_gap.present and self.candidate_receipt.present:
            row["sla_verdict"] = self.sla_verdict
        if single.prefill.present:
            prefill = single.prefill.value
            row.update(
                ttft_ms=self.ttft_ms.value, effective_tpot_ms=None, sustainable_rps=self.sustainable_rps.value,
                effective_prefill_tokens=prefill.compute_tokens, prefix_hit_tokens=prefill.hit_tokens,
                prefill_rps_per_die=self.prefill_rps_per_die,
            )
            if self.input_tps.status == Presence.PRESENT.value:
                row["input_tps"] = self.input_tps.value
        if single.sizing.present:
            sizing = single.sizing.value
            row.update(
                ttft_ms=_observed_value(self.ttft_ms), effective_tpot_ms=_observed_value(self.effective_tpot_ms),
                decode_step_ms=sizing.decode_step_ms.value if sizing.decode_step_ms.status == Presence.PRESENT.value else 0.0,
                input_tps=_observed_value(self.input_tps), sustainable_rps=self.sustainable_rps.value,
                b_goodput_opt=_observed_value(self.b_goodput_opt), token_batch_limit=sizing.token_batch_limit,
                b_sla_max=sizing.b_sla if sizing.b_sla_certified_global else None,
                b_sla_certified_global=sizing.b_sla_certified_global, avg_accepted_tokens=sizing.emitted_tokens_per_seq,
            )
            if single.prefill_ceiling_tps.status == Presence.PRESENT.value:
                row["physical_prefill_supply_ceiling_tps"] = single.prefill_ceiling_tps.value
            if sizing.mixed.present:
                mixed = sizing.mixed.value
                row.update(
                    tpot_mean_ms=mixed.tpot_ms, itl_p95_ms=mixed.itl_ms, mixed_duty_cycle=mixed.duty_cycle,
                    prefill_chunk_tokens=mixed.chunk_tokens, prefill_mixed_step_ms=mixed.mixed_span_ms,
                )
        return row

    def _paired_wire(self, pools: _PairedPools) -> dict[str, JsonTree]:
        placement = pools.placement
        link = placement.link
        row: dict[str, JsonTree] = {
            **pools.to_wire(), "pd_transfer_mode": self.pd_transfer_mode.value,
            "n_prefill": pools.prefill_instances, "n_decode": pools.decode_instances,
            "prefill_dies": placement.prefill.num_devices, "decode_dies": placement.decode.num_devices,
            "max_concurrency": _slot_value(pools.max_concurrency),
            "idle_dies": self.allocated_dies.value - self.used_dies,
            "metrics_boundary": "coupled_ordered_serving_replay",
            "resolved_deployment_bindings": [_legacy_record(binding) for binding in pools.binding],
            "decode_only_tps_per_decode_die": _slot_value(pools.decode_only_tps_per_decode_die),
            "kv_transfer_bw_gbps": link.capacity_bytes_per_ms / BYTES_PER_MS_PER_GBPS,
            "kv_transfer_bytes_per_s": link.capacity_bytes_per_ms * MS_PER_S,
            "kv_link_source": placement.link_source, "kv_link_protocol": link.protocol,
            "plan_sha256": pools.plan_sha256, "sla_verdict": self.sla_verdict,
            "infeasible_reason": self.failure_label(), "goodput_tps_per_node": 0.0,
        }
        if not pools.replay.present:
            if self.sla_verdict == _SlaVerdict.UNRESOLVED:
                row["tail_status"] = "unresolved_tail"
            return row
        evidence = pools.replay.value
        return {
            **row, "limiting_constraint": self.failure_label(), "goodput_tps_per_node": evidence.goodput_per_node,
            "first_token_boundary": pools.first_token_boundary, "prefill_replay_basis": evidence.prefill_basis,
            "decode_replay_basis": evidence.decode_basis, "pd_handoffs": evidence.handoffs,
            "pd_connector": evidence.connector, "offered_rps": _slot_value(pools.arrival_rps),
            "input_tps": self.input_tps.value, "replay_completed_requests": evidence.completed_requests,
            "replay_completed_output_tokens": evidence.completed_output_tokens,
            "replay_peak_active_requests": evidence.peak_active_requests,
            "replay_peak_batch_per_dp": {"prefill": evidence.prefill_peak, "decode": evidence.decode_peak},
            "b_feasible": self.b_feasible, "replay_max_queue_wait_ms": _observed_value(evidence.max_queue_wait_ms),
            "observed_request_rps": evidence.request_rps, "observed_output_tps": self.e2e_total_tps,
            "tail_status": evidence.tail_status, "replay_request_count": evidence.request_count,
            "qps": evidence.request_rps, "sustainable_rps": None, "sustainable_tps": None,
            "sustainable_tps_per_die": None, "e2e_total_tps": self.e2e_total_tps,
            "e2e_tps_per_die": self.goodput_tps_per_allocated_die.value,
            "decode_tps_per_die": self.decode_tps_per_die, "ttft_ms": _observed_value(self.ttft_ms),
            "effective_ttft_ms": _observed_value(self.ttft_ms), "effective_tpot_ms": _observed_value(self.effective_tpot_ms),
            "first_decode_itl_ms": _observed_value(evidence.first_itl_ms), "handoff_bytes": evidence.handoff_bytes,
        }


def _colocated_infeasible_row(
    par: ParallelSpec, *, used_dies: int, mtp_tokens: int, reason: str,
    regime: str = REGIME_SLA_LATENCY_BOUND, dcp_rejection: Slot[str] = EMPTY_SLOT,
    deployment_mode: DeploymentMode = "colocated", configured_max_num_seqs: int = 0,
) -> EvaluatedDeploymentCandidate:
    return EvaluatedDeploymentCandidate(
        deployment_mode=deployment_mode, details=_SinglePool(par, regime, dcp_rejection),
        used_dies=used_dies, mtp_proposal_tokens=mtp_tokens, sla_verdict="FAIL",
        limiting_constraint=reason, configured_max_num_seqs=configured_max_num_seqs,
        ttft_ms=Metric.not_applicable() if deployment_mode == Mode.DECODE.value else Metric.unobserved(),
        effective_tpot_ms=Metric.not_applicable() if deployment_mode == Mode.PREFILL.value else Metric.unobserved(),
    )


def _colocated_prefill_only_row(
    par: ParallelSpec, *, used_dies: int, mtp_tokens: int, p_step: float,
    output_tokens: int, feasible: bool, deployment_mode: DeploymentMode = "colocated",
    b_vram_max: int, configured_max_num_seqs: int, effective_prefill_tokens: int, prefix_hit_tokens: int,
    ttft_limit: float, tpot_limit: float,
) -> EvaluatedDeploymentCandidate:
    rps = (par.dp * MS_PER_S) / max(p_step, PARETO_EPS) if feasible else 0.0
    return EvaluatedDeploymentCandidate(
        deployment_mode=deployment_mode, used_dies=used_dies, mtp_proposal_tokens=mtp_tokens,
        details=_SinglePool(
            par, REGIME_SLA_LATENCY_BOUND, prefill=Slot.of(_PrefillWork(effective_prefill_tokens, prefix_hit_tokens)),
        ),
        ttft_ms=Metric.present(p_step), effective_tpot_ms=Metric.not_applicable(),
        b_feasible=int(feasible), b_vram_max=b_vram_max, configured_max_num_seqs=configured_max_num_seqs,
        sustainable_rps=Metric.present(rps), e2e_total_tps=rps * output_tokens,
        limiting_constraint="ttft_sla", sla_verdict="PASS" if feasible else "FAIL",
        sla_dimensions=_single_pool_sla_dimensions(p_step, ttft_limit, None, tpot_limit),
    )


def _prefill_prefix_split(
    parsed: CaseSpec, prompt_tokens: int, pooled_hits: int = 0,
) -> tuple[int, int]:
    """Return computed and cached prefill widths for the workload probe."""
    requests = parsed.workload.requests
    declared_hits = requests[0].prefix_tokens if requests else 0
    hit_tokens, compute_tokens = resolve_prefix_split(prompt_tokens, max(pooled_hits, declared_hits))
    return compute_tokens, hit_tokens


def _capacity_rows(memory: _SweepMemory) -> Sequence[Sequence[float]]:
    rows: Sequence[Sequence[float]] = memory.capacity
    return rows


def _evaluate_pd_prefill_candidate(
    raw_case: CaseSpec,
    *,
    prompt_tokens: int,
    output_tokens: int,
    ttft_sla_ms: float,
    mtp_tokens: int,
    apply_target_envelope: bool = False,
    allow_unbound_formula: bool = True,
) -> EvaluatedDeploymentCandidate:
    """Evaluate one standalone ``pd_prefill`` pool candidate (no decode timing, ``tpot_ms=None``)."""
    parsed = parse_case(raw_case)
    par = parsed.runtime.parallel
    used_dies = par.world_size
    dcp_ok, dcp_reason = validate_dcp_codomain(
        parsed.model, par, runtime=Slot.of(parsed.runtime),
    )
    if not dcp_ok:
        return _colocated_infeasible_row(
            par, used_dies=used_dies, mtp_tokens=mtp_tokens, reason=dcp_reason.value,
            dcp_rejection=dcp_reason, deployment_mode="pd_prefill",
            configured_max_num_seqs=int(parsed.runtime.max_num_seqs),
        )
    compute_tokens, hit_tokens = _prefill_prefix_split(parsed, prompt_tokens)
    prefill_ws = _prefill_workspace_tokens(parsed, compute_tokens)
    p_mem = Memory(parsed, workspace_tokens=prefill_ws)
    p_kv = p_mem.cache_bytes(prompt_tokens + 1, padded=True)
    hbm_ok = bool(
        prompt_tokens <= parsed.runtime.max_model_len
        and (parsed.runtime.enable_chunked_prefill or compute_tokens <= parsed.runtime.max_num_batched_tokens)
        and all(cap >= 0.0 and cap >= kv for row in _capacity_rows(p_mem) for cap, kv in zip(row, p_kv, strict=True))
    )
    if not hbm_ok:
        return _colocated_infeasible_row(
            par, used_dies=used_dies, mtp_tokens=mtp_tokens, reason="prefill_hbm_oom",
            regime=REGIME_HBM_CAPACITY_BOUND, deployment_mode="pd_prefill",
            configured_max_num_seqs=int(parsed.runtime.max_num_seqs),
        )
    p_slots = min(
        [int(math.floor(max(0.0, float(cap)) / float(kv)))
         for row in _capacity_rows(p_mem) for cap, kv in zip(row, p_kv, strict=True) if kv > 0.0]
        or [int(parsed.runtime.max_num_seqs)]
    )
    p_step = _prefill_step_ms(
        parsed, compute_tokens=compute_tokens, hit_tokens=hit_tokens,
        apply_target_envelope=apply_target_envelope,
        allow_unbound_formula=allow_unbound_formula,
    )
    feasible = bool(hbm_ok and p_step <= ttft_sla_ms + PARETO_EPS)
    return _colocated_prefill_only_row(
        par, used_dies=used_dies, mtp_tokens=mtp_tokens, p_step=p_step,
        output_tokens=output_tokens, feasible=feasible, deployment_mode="pd_prefill",
        b_vram_max=max(1, p_slots), configured_max_num_seqs=int(parsed.runtime.max_num_seqs),
        effective_prefill_tokens=compute_tokens, prefix_hit_tokens=hit_tokens,
        ttft_limit=ttft_sla_ms, tpot_limit=math.inf,
    )


def _evaluate_colocated_candidate(
    raw_case: CaseSpec,
    *,
    prompt_tokens: int,
    output_tokens: int,
    ttft_sla_ms: float,
    tpot_sla_ms: float,
    mtp_tokens: int,
    max_sequences_per_dp: int | None = None,
    max_concurrency: int | None = None,
    apply_target_envelope: bool = False,
    allow_unbound_formula: bool = True,
    deployment_mode: DeploymentMode = "colocated",
    vram_info: tuple[_SweepMemory, tuple[float, ...], int] | None = None,
) -> EvaluatedDeploymentCandidate:
    parsed = parse_case(raw_case)
    par = parsed.runtime.parallel
    used_dies = par.world_size
    is_pd_decode = deployment_mode == Mode.DECODE.value
    dcp_ok, dcp_reason = validate_dcp_codomain(
        parsed.model, par, runtime=Slot.of(parsed.runtime),
    )
    if not dcp_ok:
        return _colocated_infeasible_row(
            par, used_dies=used_dies, mtp_tokens=mtp_tokens, reason=dcp_reason.value,
            dcp_rejection=dcp_reason, deployment_mode=deployment_mode,
            configured_max_num_seqs=int(parsed.runtime.max_num_seqs),
        )
    q_tok, _ = _resolve_speculative_tokens(
        parsed, output_budget=output_tokens, tokens_per_seq=None, emitted_tokens_per_seq=None,
    )
    compute_tokens, hit_tokens = _prefill_prefix_split(parsed, prompt_tokens)
    if is_pd_decode:
        base_ws = max(1, int(q_tok))
        prefill_hbm_ok = True
    else:
        base_ws = _colocated_workspace_tokens(parsed, compute_tokens)
        p_mem = Memory(parsed, workspace_tokens=base_ws)
        p_kv = p_mem.cache_bytes(prompt_tokens + 1, padded=True)
        cap = parsed.runtime.max_num_input_tokens
        prefill_hbm_ok = bool(
            prompt_tokens <= parsed.runtime.max_model_len
            and (parsed.runtime.enable_chunked_prefill
                 or compute_tokens <= _prefill_step_token_budget(
                     parsed.runtime.max_num_batched_tokens, cap))
            and all(cap >= 0.0 and cap >= kv for row in _capacity_rows(p_mem) for cap, kv in zip(row, p_kv, strict=True))
        )
        if not prefill_hbm_ok:
            return _colocated_infeasible_row(
                par, used_dies=used_dies, mtp_tokens=mtp_tokens, reason="prefill_hbm_oom",
                regime=REGIME_HBM_CAPACITY_BOUND, deployment_mode=deployment_mode,
                configured_max_num_seqs=int(parsed.runtime.max_num_seqs),
            )
    length_ok = bool(prompt_tokens + output_tokens <= parsed.runtime.max_model_len)
    if not length_ok:
        return _colocated_infeasible_row(
            par, used_dies=used_dies, mtp_tokens=mtp_tokens, reason="max_model_len_exceeded",
            regime=REGIME_HBM_CAPACITY_BOUND, deployment_mode=deployment_mode,
            configured_max_num_seqs=int(parsed.runtime.max_num_seqs),
        )
    if max_concurrency is not None:
        fleet_per_replica = max_concurrency // par.dp
        if fleet_per_replica < 1:
            return _colocated_infeasible_row(
                par, used_dies=used_dies, mtp_tokens=mtp_tokens, reason="fleet_concurrency_below_replica_count",
                deployment_mode=deployment_mode,
            )
        max_sequences_per_dp = min(fleet_per_replica, max_sequences_per_dp if max_sequences_per_dp is not None else parsed.runtime.max_num_seqs)
    resolved_vram = vram_info or _solve_b_vram_max(
        parsed, base_ws=base_ws, decode_q=max(1, int(q_tok)),
        seq_len=prompt_tokens + output_tokens, cap_bound=None,
    )
    if output_tokens == 1 and not is_pd_decode:
        p_step = _prefill_step_ms(
            parsed, compute_tokens=compute_tokens, hit_tokens=hit_tokens,
            apply_target_envelope=apply_target_envelope,
            allow_unbound_formula=allow_unbound_formula,
        )
        vram_mem, kv, b_vram = resolved_vram
        row = _colocated_prefill_only_row(
            par, used_dies=used_dies, mtp_tokens=mtp_tokens,
            p_step=p_step, output_tokens=output_tokens, feasible=dcp_ok and prefill_hbm_ok and p_step <= ttft_sla_ms,
            b_vram_max=b_vram, configured_max_num_seqs=parsed.runtime.max_num_seqs,
            effective_prefill_tokens=compute_tokens, prefix_hit_tokens=hit_tokens,
            ttft_limit=ttft_sla_ms, tpot_limit=tpot_sla_ms,
        )
        # Use the same completed-step token count and nanosecond clock as the
        # origin KPI projection, including its order of division.
        service_seconds = round(p_step * NS_PER_MS) / (NS_PER_MS * MS_PER_S)
        processed_tps = compute_tokens * par.dp / service_seconds
        goodput = processed_tps / compute_tokens if row.feasible else 0.0
        return replace(
            row, sustainable_rps=Metric.present(goodput), e2e_total_tps=goodput,
            input_tps=Metric.present(processed_tps), serving_window_ms=Metric.present(p_step),
            free_hbm_headroom_gib=_headroom_gib_at_batch(
                parsed, vram_mem, kv, b_vram=b_vram, batch=1, base_ws=base_ws,
                decode_q=q_tok, seq_len=prompt_tokens + output_tokens,
            ),
        )
    b_vram_static = int(resolved_vram[2])
    limit_static, cfg_seqs_static, _ = _resolve_decode_batch_bounds(
        parsed, q_tok=q_tok, b_vram=b_vram_static, max_sequences_per_dp=max_sequences_per_dp,
    )
    if b_vram_static < 1 or limit_static < 1:
        lim_c = "static_weights_exceed_hbm" if b_vram_static < 1 else "configured_or_token_limit_zero"
        return _colocated_infeasible_row(
            par, used_dies=used_dies, mtp_tokens=mtp_tokens, reason=lim_c,
            regime=REGIME_HBM_CAPACITY_BOUND, deployment_mode=deployment_mode,
            configured_max_num_seqs=cfg_seqs_static,
        )
    p_step = 0.0 if is_pd_decode else _prefill_step_ms(
        parsed, compute_tokens=compute_tokens, hit_tokens=hit_tokens,
        apply_target_envelope=apply_target_envelope,
        allow_unbound_formula=allow_unbound_formula,
    )
    d_sla = _solve_single_pool_sla(
        parsed, sla_ms=tpot_sla_ms, context=prompt_tokens, output_budget=output_tokens,
        max_sequences_per_dp=max_sequences_per_dp, workspace_tokens=base_ws,
        apply_target_envelope=apply_target_envelope,
        allow_unbound_formula=allow_unbound_formula, vram_info=resolved_vram,
        colocated=not is_pd_decode, compute_tokens=compute_tokens, hit_tokens=hit_tokens,
    )
    return _assemble_single_pool_row(
        par=par, used_dies=used_dies, mtp_tokens=mtp_tokens, deployment_mode=deployment_mode,
        d_sla=d_sla, p_step=p_step, output_tokens=output_tokens, prompt_tokens=prompt_tokens,
        ttft_sla_ms=ttft_sla_ms, tpot_sla_ms=tpot_sla_ms,
    )


def _single_pool_sla_dimensions(
    ttft: float | None, ttft_limit: float, tpot: float | None, tpot_limit: float,
) -> tuple[SlaDimensionReceipt, ...]:
    sample = _ReplaySample(
        2 if tpot is not None else 1,
        Metric.present(ttft) if ttft is not None else Metric.unobserved(),
        Metric.present(tpot) if tpot is not None else Metric.unobserved(),
    )
    dimensions = (
        _replay_dimension((sample,), "ttft_ms", None, ttft_limit),
        _replay_dimension((sample,), "tpot_ms", None, tpot_limit),
    )
    return tuple(replace(
        item, context_basis="prefill_service" if item.metric == _SlaMetric.TTFT.value else "decode_service_step",
        evidence_ref="canonical_step_replay", applicable=ttft is not None if item.metric == _SlaMetric.TTFT.value else item.applicable,
    ) for item in dimensions)


def _assemble_single_pool_row(
    *, par: ParallelSpec, used_dies: int, mtp_tokens: int, deployment_mode: DeploymentMode,
    d_sla: _SinglePoolSizing, p_step: float, output_tokens: int, prompt_tokens: int,
    tpot_sla_ms: float, ttft_sla_ms: float,
) -> EvaluatedDeploymentCandidate:
    is_pd_decode = deployment_mode == Mode.DECODE.value
    emitted = d_sla.emitted_tokens_per_seq
    b_feasible = d_sla.b_feasible
    decode_step = d_sla.decode_step_ms.value if d_sla.decode_step_ms.status == Presence.PRESENT.value else 0.0
    tpot_ms = decode_step / max(emitted, PARETO_EPS)
    ttft_ok = is_pd_decode or p_step <= ttft_sla_ms
    feasible = ttft_ok and b_feasible >= 1 and tpot_ms <= tpot_sla_ms + PARETO_EPS
    decode_tokens = max(1, int(output_tokens) - 1)
    per_dp_dies = max(1, int(par.tp) * int(par.pcp) * int(par.pp))
    n_tok_per_die = (float(b_feasible) * emitted) / float(per_dp_dies) if b_feasible >= 1 else 0.0
    us_per_tok_die = (decode_step * US_PER_MS) / n_tok_per_die if n_tok_per_die > 0.0 else 0.0
    decode_tps_per_die = (US_PER_SECOND / us_per_tok_die) if (feasible and us_per_tok_die > 0.0) else 0.0
    decode_total_tps = decode_tps_per_die * float(used_dies)
    if is_pd_decode:
        rps = (float(b_feasible * par.dp) * emitted * MS_PER_S) / (max(decode_step, PARETO_EPS) * float(decode_tokens)) if feasible else 0.0
        e2e_total_tps = decode_total_tps
        prefill_ceiling = None
    else:
        decode_ms_per_request = decode_tokens * decode_step / max(b_feasible * emitted, PARETO_EPS)
        if d_sla.mixed.present:
            prefill_rps = d_sla.mixed.value.prefill_supply_rps
            decode_rps = par.dp * MS_PER_S / max(decode_ms_per_request, PARETO_EPS)
            rps = min(decode_rps, prefill_rps) if feasible else 0.0
        else:
            prefill_rps = par.dp * MS_PER_S / max(p_step, PARETO_EPS)
            rps = par.dp * MS_PER_S / max(p_step + decode_ms_per_request, PARETO_EPS) if feasible else 0.0
        e2e_total_tps = rps * float(output_tokens)
        prefill_ceiling = prefill_rps * output_tokens if feasible else 0.0
    unused_slack_ms = max(0.0, float(tpot_sla_ms) - float(tpot_ms)) if feasible else 0.0
    operating_regime, limiting_constraint = _classify_decode_regime(
        feasible=feasible, b_feasible=b_feasible, b_vram=d_sla.b_vram_max,
        configured_max_seqs=d_sla.configured_max_num_seqs, token_batch_limit=d_sla.token_batch_limit,
        unused_sla_slack_ms=unused_slack_ms,
    )
    ttft_ms = None if is_pd_decode else p_step
    observed_tpot = tpot_ms if decode_step > 0 else None
    dimensions = _single_pool_sla_dimensions(ttft_ms, ttft_sla_ms, observed_tpot, tpot_sla_ms)
    failed = next((item.metric for item in dimensions if item.status == _SlaVerdict.FAIL), None)
    if failed is not None:
        limiting_constraint = failed.removesuffix("_ms") + "_sla"
    elif not feasible:
        limiting_constraint = "prefill_ttft_sla_exceeded" if not ttft_ok else "decode_tpot_or_vram_exceeded"
    return EvaluatedDeploymentCandidate(
        deployment_mode=deployment_mode, used_dies=used_dies, mtp_proposal_tokens=mtp_tokens,
        details=_SinglePool(
            par, operating_regime, sizing=Slot.of(d_sla), n_tok_per_die=n_tok_per_die,
            prefill_ceiling_tps=Metric.present(prefill_ceiling) if prefill_ceiling is not None else Metric.not_applicable(),
            us_per_tok_die=us_per_tok_die, unused_sla_slack_ms=unused_slack_ms,
        ),
        ttft_ms=Metric.not_applicable() if is_pd_decode else Metric.present(p_step),
        effective_tpot_ms=Metric.present(observed_tpot) if observed_tpot is not None else Metric.unobserved(),
        sla_dimensions=dimensions, sla_verdict="PASS" if feasible else "FAIL",
        input_tps=Metric.not_applicable() if is_pd_decode else Metric.present(rps * prompt_tokens),
        b_feasible=b_feasible, b_vram_max=d_sla.b_vram_max, configured_max_num_seqs=d_sla.configured_max_num_seqs,
        sustainable_rps=Metric.present(rps), decode_tps_per_die=decode_tps_per_die,
        e2e_total_tps=e2e_total_tps, limiting_constraint=limiting_constraint,
        free_hbm_headroom_gib=d_sla.free_hbm_headroom_gib,
    )


def _store_step_probe_cache(key: str, duration_ms: float) -> None:
    _STEP_PROBE_CACHE[key] = float(duration_ms)
    while len(_STEP_PROBE_CACHE) > _STEP_PROBE_CACHE_MAX:
        _STEP_PROBE_CACHE.popitem(last=False)


def _case_fingerprint(case: CaseSpec) -> str:
    """Include resolved runtime bindings that are absent from the public case declaration."""
    # The request wire fields preserve the original text count. The exported
    # case normalizes it to prompt minus media and drops some runtime bindings.
    return canonical_sha256((
        case.machine, case.model, case.runtime, case.workload.synthetic,
        tuple(request.wire_fields(project_json) for request in case.workload.requests),
        case.slo.ttft_ms, case.slo.tpot_ms, case.slo.itl_ms, case.slo.e2e_ms,
    ))


def _step_probe_cache_key(parsed: CaseSpec, step: StepRequest) -> str:
    """The complete step request and the active stack ledger affect replay."""
    return canonical_sha256((_case_fingerprint(parsed), step, load_five_tuple_ledger().ledger_sha256))


def _step_span_ms(
    parsed: CaseSpec, step: StepRequest, *, apply_target_envelope: bool = False,
    allow_unbound_formula: bool = True,
) -> float:
    del apply_target_envelope, allow_unbound_formula
    key = _step_probe_cache_key(parsed, step)
    if key in _STEP_PROBE_CACHE:
        _STEP_PROBE_CACHE.move_to_end(key)
        return _STEP_PROBE_CACHE[key]
    receipt = _evaluate_case_step_via_frontend(parsed, step)
    span_ns = receipt.summary.step_span_ns
    span = span_ns / NS_PER_MS if span_ns > 0 else receipt.summary.step_span_us / US_PER_MS
    _store_step_probe_cache(key, span)
    return span


def _free_hbm_gib_for_batch(
    memory: _SweepMemory,
    kv_by_stage: Sequence[float],
    batch: int,
    *,
    seq_len: int | None = None,
    decode_q: int = 1,
) -> float:
    if seq_len is not None:
        receipt = memory.resident_memory_receipt(
            sequence_tokens=int(seq_len),
            batch_per_dp=max(0, int(batch)),
            query_tokens=max(1, int(decode_q)),
        )
        min_free = min((int(d.free_hbm_headroom_bytes) for d in receipt.dies), default=0)
        return max(0.0, float(min_free)) / BYTES_PER_GIB
    remaining = min(
        (float(cap) - float(batch) * float(kv)
         for row in _capacity_rows(memory) for cap, kv in zip(row, kv_by_stage, strict=True)),
        default=0.0,
    )
    return max(0.0, remaining) / BYTES_PER_GIB


def _fits_vram_batch(
    parsed: CaseSpec,
    *,
    cand_b: int,
    base_ws: int,
    decode_q: int,
    seq_len: int,
) -> tuple[bool, _SweepMemory]:
    check_active_deadline()
    ws = max(int(base_ws), max(1, int(cand_b)) * max(1, int(decode_q)))
    mem = Memory(parsed, workspace_tokens=ws)
    if parsed.runtime.prefix_cache_mode == modes.PrefixCache.SHARED:
        window = CanonicalOriginSpine.capacity_window(
            parsed, context=max(0, seq_len - decode_q), tokens_per_seq=decode_q,
            sequences=cand_b, output_budget=decode_q, memory=mem,
        )
        return window["fits"] is True, mem
    receipt = mem.resident_memory_receipt(
        sequence_tokens=int(seq_len),
        batch_per_dp=max(0, int(cand_b)),
        query_tokens=max(1, int(decode_q)),
    )
    fits = all(int(d.free_hbm_headroom_bytes) >= 0 for d in receipt.dies)
    return fits, mem


def _vram_solve_cache_key(
    parsed: CaseSpec, *, base_ws: int, decode_q: int, seq_len: int, cap_bound: int | None,
) -> str:
    """Capacity queries distinguish a missing bound from an explicit zero."""
    return canonical_sha256((_case_fingerprint(parsed), base_ws, decode_q, seq_len, cap_bound))


def _solve_b_vram_max(
    parsed: CaseSpec,
    *,
    base_ws: int,
    decode_q: int,
    seq_len: int,
    cap_bound: int | None = None,
) -> tuple[_SweepMemory, tuple[float, ...], int]:
    """Solve physical HBM concurrency via canonical per-die ``ResidentMemoryReceipt``."""
    cache_key = _vram_solve_cache_key(
        parsed, base_ws=base_ws, decode_q=decode_q, seq_len=seq_len, cap_bound=cap_bound,
    )
    if cache_key in _VRAM_SOLVE_CACHE:
        _VRAM_SOLVE_CACHE.move_to_end(cache_key)
        cached_kv, cached_b = _VRAM_SOLVE_CACHE[cache_key]
        final_ws = (
            max(int(base_ws), max(1, int(cached_b)) * max(1, int(decode_q)))
            if cached_b > 0 else max(1, int(base_ws))
        )
        return Memory(parsed, workspace_tokens=final_ws), cached_kv, int(cached_b)

    q_step = max(1, int(decode_q))
    base_mem = Memory(parsed, workspace_tokens=max(1, int(base_ws)))
    d_kv = tuple(float(v) for v in base_mem.dp_cohort_cache_bytes(seq_len, padded=True))

    def _store(mem_obj: _SweepMemory, b_val: int) -> tuple[_SweepMemory, tuple[float, ...], int]:
        _VRAM_SOLVE_CACHE[cache_key] = (d_kv, int(b_val))
        while len(_VRAM_SOLVE_CACHE) > _VRAM_SOLVE_CACHE_MAX:
            _VRAM_SOLVE_CACHE.popitem(last=False)
        return mem_obj, d_kv, int(b_val)

    b1_mem: _SweepMemory = base_mem if q_step <= int(base_ws) else Memory(parsed, workspace_tokens=q_step)
    upper = max(0, int(cap_bound)) if cap_bound is not None else None
    if upper is not None and upper <= 0:
        return _store(base_mem, 0)
    if parsed.runtime.prefix_cache_mode == modes.PrefixCache.SHARED:
        fits, b1_mem = _fits_vram_batch(
            parsed, cand_b=1, base_ws=base_ws, decode_q=q_step, seq_len=seq_len,
        )
        if not fits:
            return _store(base_mem, 0)
    else:
        r1 = b1_mem.resident_memory_receipt(
            sequence_tokens=int(seq_len), batch_per_dp=1, query_tokens=q_step,
        )
        if any(d.free_hbm_headroom_bytes < 0 for d in r1.dies):
            return _store(base_mem, 0)
        if upper != 1:
            r2 = b1_mem.resident_memory_receipt(
                sequence_tokens=int(seq_len), batch_per_dp=2, query_tokens=q_step,
            )
            for d1, d2 in zip(r1.dies, r2.dies, strict=True):
                free1 = int(d1.free_hbm_headroom_bytes)
                delta = max(0, free1 - int(d2.free_hbm_headroom_bytes))
                if delta > 0:
                    die_lim = 1 + (free1 // delta)
                    upper = die_lim if upper is None else min(upper, die_lim)
    if upper is None:
        upper = max(0, int(parsed.runtime.max_num_seqs))
    if upper <= 0:
        return _store(base_mem, 0)
    ok_top, mem_top = _fits_vram_batch(
        parsed, cand_b=upper, base_ws=base_ws, decode_q=q_step, seq_len=seq_len,
    )
    if ok_top:
        cap_lim = max(0, int(cap_bound)) if cap_bound is not None else None
        lo, best_mem = upper, mem_top
        if cap_lim is not None and lo >= cap_lim:
            return _store(best_mem, lo)
        step = 1
        hi: int | None = None
        while True:
            probe = lo + step
            if cap_lim is not None and probe > cap_lim:
                probe = cap_lim
            ok_next, mem_next = _fits_vram_batch(
                parsed, cand_b=probe, base_ws=base_ws, decode_q=q_step, seq_len=seq_len,
            )
            if ok_next:
                lo = probe
                best_mem = mem_next
                if cap_lim is not None and lo >= cap_lim:
                    return _store(best_mem, lo)
                step *= _VRAM_BRACKET_DOUBLING_FACTOR
            else:
                hi = probe
                break
    else:
        lo, hi = 1, upper
        best_mem = b1_mem
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        ok_mid, mem_mid = _fits_vram_batch(
            parsed, cand_b=mid, base_ws=base_ws, decode_q=q_step, seq_len=seq_len,
        )
        if ok_mid:
            lo = mid
            best_mem = mem_mid
        else:
            hi = mid
    return _store(best_mem, lo)


def _headroom_gib_at_batch(
    parsed: CaseSpec,
    d_mem: _SweepMemory,
    d_kv: Sequence[float],
    *,
    b_vram: int,
    batch: int,
    base_ws: int,
    decode_q: int,
    seq_len: int | None = None,
) -> float:
    if batch == b_vram or batch <= 0:
        return _free_hbm_gib_for_batch(d_mem, d_kv, batch, seq_len=seq_len, decode_q=decode_q)
    ws = max(int(base_ws), max(1, int(batch)) * max(1, int(decode_q)))
    return _free_hbm_gib_for_batch(
        Memory(parsed, workspace_tokens=ws), d_kv, batch, seq_len=seq_len, decode_q=decode_q,
    )


def _prefill_step_ms(
    parsed: CaseSpec, *, compute_tokens: int, hit_tokens: int,
    apply_target_envelope: bool = False,
    allow_unbound_formula: bool = True,
) -> float:
    budget = _prefill_workspace_tokens(parsed, compute_tokens)
    return math.fsum(
        _step_span_ms(
            parsed, StepRequest("prefill", min(budget, compute_tokens - offset),
                                hit_tokens + offset, scope="model", admission_mode=_deployment_admission_mode(parsed)),
            apply_target_envelope=apply_target_envelope,
            allow_unbound_formula=allow_unbound_formula,
        ) for offset in range(0, compute_tokens, budget)
    )


@dataclass(frozen=True, slots=True)
class _SinglePoolSizing:
    emitted_tokens_per_seq: float
    b_vram_max: int
    configured_max_num_seqs: int
    token_batch_limit: int
    b_sla: int
    b_sla_certified_global: bool
    b_feasible: int
    decode_step_ms: Metric[float]
    free_hbm_headroom_gib: float
    mixed: Slot[_MixedStep] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class _RampSelection:
    b_feasible: int
    b_sla: int
    certified: bool
    step_ms: Metric[float]


def _decode_ramp_selection(scenarios: Sequence[Mapping[str, JsonTree]]) -> _RampSelection:
    """Exactly one baseline scenario is requested by the single-pool search."""
    if len(scenarios) != 1:
        raise ModelingError("invalid_pd_sla_sizing_scenario_count")
    match scenarios[0]:
        case {
            "b_feasible": int(best), "b_sla": int(b_sla), "b_sla_certified_global": bool(certified),
            "step_ms_feasible": selected, "step_ms_at_b1": initial,
        } if type(best) is int and type(b_sla) is int and best >= 0 and b_sla >= 0:
            step = _observed_number(selected if best else initial)
            if best and step.status != Presence.PRESENT.value:
                raise ModelingError("pd_feasible_ramp_without_step")
            return _RampSelection(best, b_sla, certified, step)
        case _:
            raise ModelingError("invalid_pd_sla_sizing_scenario")


def _require_speculative_tokens(parsed: CaseSpec, *, output_budget: int,
                                tokens_per_seq: int | None, emitted_tokens_per_seq: float | None) -> tuple[int, float]:
    tokens, emitted = _resolve_speculative_tokens(
        parsed, output_budget=output_budget, tokens_per_seq=tokens_per_seq, emitted_tokens_per_seq=emitted_tokens_per_seq,
    )
    if emitted is None:
        raise ModelingError("pd_speculative_acceptance_required")
    return tokens, emitted


_MIXED_ITL_QUANTILE = 0.95


@dataclass(frozen=True, slots=True)
class _MixedStep:
    tpot_ms: float
    itl_ms: float
    duty_cycle: float
    chunk_tokens: int
    mixed_span_ms: float
    prefill_supply_rps: float


def _mixed_chunk_range(
    runtime: Software, batch: int, q_tokens: int, prompt: int, demand: float, slots: int,
) -> tuple[int, int]:
    cap = runtime.max_num_input_tokens
    maximum = min(_prefill_step_token_budget(runtime.max_num_batched_tokens,
                                             cap)
                  - batch * q_tokens, (slots - batch) * prompt)
    # With chunking disabled the scheduler admits only complete prompts.
    minimum = math.ceil(demand)
    if not runtime.enable_chunked_prefill:
        minimum = (minimum + prompt - 1) // prompt * prompt
        maximum = maximum // prompt * prompt
    return minimum, maximum


def _mixed_step_metrics(
    evaluator: StratifiedWorkloadEvaluator, parsed: CaseSpec, batch: int, q_tokens: int,
    context: int, emit_tokens: float, compute_tokens: int, output_tokens: int, hit_tokens: int, slots: int,
) -> _MixedStep | None:
    runtime = parsed.runtime
    # Each completed request consumes one prefill and output-1 decode tokens.
    demand = batch * compute_tokens * max(1 / output_tokens, emit_tokens / (output_tokens - 1))
    low, high = _mixed_chunk_range(runtime, batch, q_tokens, compute_tokens, demand, slots)
    if low > high:
        return None
    group = tuple(CanonicalOriginSpine.resolve_cohorts(runtime.parallel, parsed.machine)[0])
    views = evaluator.uniform_decode_views(group, batch, context, q_tokens - 1)
    # Probe the smallest flow-conserving chunk and a whole-prompt ramp point.
    whole_prompt = (low // compute_tokens + 1) * compute_tokens
    ramp = whole_prompt if whole_prompt <= high else low
    pure = None if ramp > demand else 0.0
    best = None
    for budget in (low,) if low == ramp else (low, ramp):
        check_active_deadline()
        full, remainder = divmod(budget, compute_tokens)
        chunks = (compute_tokens,) * full + ((remainder,) if remainder else ())
        fits, _ = _fits_vram_batch(
            parsed, cand_b=batch + len(chunks), base_ws=budget + batch * q_tokens, decode_q=q_tokens,
            seq_len=context + output_tokens,
        )
        if not fits:
            continue
        if pure is None:
            pure = evaluator.measure(views)
        mixed_views = tuple((replica, (*items, *(RequestView.create(
            f"prefill:{replica}:{index}", chunk, hit_tokens + compute_tokens - chunk, True, "prefill",
        ) for index, chunk in enumerate(chunks)))) for replica, items in views)
        mixed = evaluator.measure(mixed_views)
        duty = demand / budget
        step = (1.0 - duty) * pure + duty * mixed
        ordered = sorted(((pure, 1.0 - duty), (mixed, duty)))
        itl = ordered[0][0] if ordered[0][1] >= _MIXED_ITL_QUANTILE else ordered[1][0]
        supply = budget * runtime.parallel.dp * MS_PER_S / (compute_tokens * mixed)
        sample = _MixedStep(step / emit_tokens, itl, duty, budget, mixed, supply)
        if best is None or sample.tpot_ms < best.tpot_ms:
            best = sample
    return best


def _solve_single_pool_sla(
    parsed: CaseSpec, *, sla_ms: float, context: int, output_budget: int,
    max_sequences_per_dp: int | None, workspace_tokens: int,
    apply_target_envelope: bool, allow_unbound_formula: bool,
    vram_info: tuple[_SweepMemory, tuple[float, ...], int], colocated: bool,
    compute_tokens: int, hit_tokens: int,
) -> _SinglePoolSizing:
    q_tok, emit_est = _require_speculative_tokens(
        parsed, output_budget=output_budget, tokens_per_seq=None, emitted_tokens_per_seq=None,
    )
    d_mem, d_kv, b_vram = vram_info
    limit, cfg_seqs, tok_lim = _resolve_decode_batch_bounds(
        parsed, q_tok=q_tok, b_vram=b_vram, max_sequences_per_dp=max_sequences_per_dp,
    )
    chosen: Slot[_MixedStep] = EMPTY_SLOT
    b_sla_certified_global = False
    slots = min(cfg_seqs, b_vram)
    turnover = max(1 / output_budget, emit_est / (output_budget - 1)) if output_budget > 1 else 1.0
    flow_limit = min(limit, math.floor(slots / (1 + turnover)), math.floor(
        parsed.runtime.max_num_batched_tokens / (q_tok + compute_tokens * turnover),
    )) if (colocated) else 0
    if colocated and flow_limit >= 1:
        mixed: dict[int, _MixedStep | None] = {}
        evaluator = StratifiedWorkloadEvaluator(parsed, admission_mode=_deployment_admission_mode(parsed))

        def probe(batch: int) -> _MixedStep | None:
            if batch not in mixed:
                check_active_deadline()
                mixed[batch] = _mixed_step_metrics(
                    evaluator, parsed, batch, q_tok, context, emit_est, compute_tokens, output_budget,
                    hit_tokens, slots,
                )
            return mixed[batch]

        lo, hi = 0, flow_limit + 1
        if (sample := probe(flow_limit)) is not None and sample.tpot_ms <= sla_ms:
            lo = flow_limit
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            sample = probe(mid)
            if sample is not None and sample.tpot_ms <= sla_ms:
                lo = mid
            else:
                hi = mid
        # Walk down the ramp while smaller feasible batches improve throughput.
        batch = lo // 2
        low_sample = probe(lo) if lo else None
        incumbent = lo / low_sample.tpot_ms if low_sample is not None else 0.0
        while batch > 1:
            sample = probe(batch)
            if sample is None or sample.tpot_ms > sla_ms or batch / sample.tpot_ms <= incumbent:
                break
            incumbent = batch / sample.tpot_ms
            batch //= 2
        first = probe(1)
        feasible = {batch: sample for batch, sample in mixed.items()
                    if sample is not None and sample.tpot_ms <= sla_ms}

        def throughput(batch: int) -> tuple[float, int]:
            return batch / feasible[batch].tpot_ms, batch

        best = max(feasible, key=throughput, default=0)
        b_sla = max(feasible, default=0)
        if best:
            chosen = Slot.of(feasible[best])
        selected_step = chosen.value if chosen.present else first
        step_ms = Metric.present(selected_step.tpot_ms * emit_est) if selected_step is not None else Metric.unobserved()
    else:
        sizing = CanonicalOriginSpine.solve_sla_sizing(
            parsed, sla_ms=sla_ms * emit_est if math.isfinite(sla_ms) else sys.float_info.max,
            context=context, output_budget=output_budget, max_sequences_per_dp=max(1, limit),
            scenarios=CanonicalOriginSpine.DEFAULT_SLA_SCENARIOS[:1], admission_mode=_deployment_admission_mode(parsed),
            evaluate_step=_evaluate_case_step_via_frontend,
            deadline_monotonic=(active_deadline.value if (active_deadline := ACTIVE_DEADLINE_MONO.get()).present else None),
        )
        selection = _decode_ramp_selection(sizing["scenarios"])
        best = selection.b_feasible
        b_sla, b_sla_certified_global = selection.b_sla, selection.certified
        step_ms = selection.step_ms
    fit_workspace = max(workspace_tokens, chosen.value.chunk_tokens + best * q_tok) if chosen.present else workspace_tokens
    headroom = _headroom_gib_at_batch(
        parsed, d_mem, d_kv, b_vram=b_vram, base_ws=fit_workspace, decode_q=q_tok,
        batch=best + (math.ceil(chosen.value.chunk_tokens / compute_tokens) if chosen.present else 0),
        seq_len=context + output_budget,
    )
    return _SinglePoolSizing(
        emit_est, b_vram, cfg_seqs, tok_lim, b_sla, b_sla_certified_global, best, step_ms, headroom,
        chosen,
    )


def _rank_single_pool_row(row: EvaluatedDeploymentCandidate) -> tuple[float, float, float, str, _RowKey]:
    """Only admitted, feasible rows participate in Iso-SLA ranking."""
    if not row.feasible:
        raise ModelingError("cannot_rank_infeasible_candidate")
    risk = row.effective_tpot_ms
    goodput = (row.sustainable_tps_per_die if row.deployment_mode == Mode.DECODE.value
               else row.goodput_tps_per_allocated_die)
    return (
        goodput.value, -risk.value if risk.status == Presence.PRESENT.value else -math.inf,
        row.free_hbm_headroom_gib, row.details.plan_sha256 if isinstance(row.details, _PairedPools) else "",
        canonical_deployment_row_key(row),
    )


def _rank_pd_prefill_row(row: EvaluatedDeploymentCandidate) -> tuple[float, int, float, _RowKey]:
    return (row.prefill_rps_per_die, -row.used_dies, -row.ttft_ms.value, canonical_deployment_row_key(row))


_CANDIDATE_TOPOLOGY_REJECTION_CODES = frozenset({
    "heads_not_divisible_by_tp", "experts_not_divisible_by_ep",
    "ep_requires_moe_model", "ep_exceeds_lane_plane", "ep_expert_factorization_invalid",
    "ep_not_divisor_of_tp", "ep_not_multiple_of_tp", "ep_not_divisor_of_tp_pcp", "ep_not_multiple_of_tp_pcp",
    "cp_exceeds_parallel_domain", "dcp_factorization_invalid", "cp_exceeds_gqa_decode_domain",
    "cp_requires_context_attention", "pcp_requires_declared_query_shard_builder",
    "v41_replicated_cache_requires_dcp_1", "pp_partition_empty_stage",
    "placement_exceeds_physical_devices",
    "invalid_ep_partition", "insufficient_num_devices", "sequence_parallel_invalid_topology",
})


def _single_pool_topology_rejection(
    topo: ParallelSpec, mtp_n: int, dep_mode: DeploymentMode, reason: str,
) -> EvaluatedDeploymentCandidate:
    return _colocated_infeasible_row(
        topo, used_dies=topo.world_size, mtp_tokens=mtp_n, reason=reason, deployment_mode=dep_mode,
    )


def _capability_gap_candidate(
    topo: ParallelSpec, mtp_n: int, dep_mode: DeploymentMode, exc: UnmodeledCapabilityError,
) -> EvaluatedDeploymentCandidate:
    return replace(
        _single_pool_topology_rejection(topo, mtp_n, dep_mode, exc.code),
        capability_gap=Slot.of(CapabilityGapEvidence.capture(exc)), sla_verdict="UNRESOLVED",
    )


@dataclass(frozen=True, slots=True)
class _PrefillCandidate:
    case: CaseSpec
    mtp_n: int


@dataclass(frozen=True, slots=True)
class _AdmittedCandidate:
    case: CaseSpec
    mtp_n: int
    b_vram: int
    b_limit: int
    ub_tps: float

    @property
    def topo(self) -> ParallelSpec:
        return self.case.runtime.parallel

    @property
    def used_dies(self) -> int:
        return self.topo.world_size


@dataclass(frozen=True, slots=True)
class _WorkerError:
    modeling: bool
    message: str

    def exception(self) -> Exception:
        return ModelingError(self.message) if self.modeling else ValueError(self.message)


_ComposeOption = JsonTree | Path | LinearShardingPlan | EfficiencyCurve | Mapping[str, JsonTree | EfficiencyCurve]


@dataclass(frozen=True, slots=True)
class _ComposeOverrides:
    role: Slot[DeploymentMode] = EMPTY_SLOT
    prefix_tokens: Slot[int] = EMPTY_SLOT
    max_num_batched_tokens: Slot[int] = EMPTY_SLOT

    @classmethod
    def decode(cls, raw: Mapping[str, _ComposeOption] | None) -> _ComposeOverrides:
        if raw is None:
            return cls()
        unknown = sorted(set(raw) - {"role", "prefix_tokens", "max_num_batched_tokens"})
        if unknown:
            raise ModelingError(f"unknown_solve_compose_overrides:{','.join(unknown)}")
        role: Slot[DeploymentMode] = EMPTY_SLOT
        match raw:
            case {"role": str(value)}:
                role = Slot.of(validate_deployment_mode(value.strip().lower()))
            case {"role": value} if value is not None:
                raise ModelingError("invalid_solve_compose_role")

        def count(key: str) -> Slot[int]:
            if key not in raw or raw[key] is None:
                return EMPTY_SLOT
            item = raw[key]
            if type(item) is not int:
                raise ModelingError(f"solve_expected_integer:{key}")
            return Slot.of(item)

        return cls(role, count("prefix_tokens"), count("max_num_batched_tokens"))


@dataclass(frozen=True, slots=True)
class _ComposeSpec:
    model: ModelSpec
    template: SimulationSpec
    machine: Slot[Hardware] = EMPTY_SLOT
    mtp_acceptance_length: Slot[float] = EMPTY_SLOT
    pinned_dcp_roles: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class _RejectedTopology:
    reason: str


class _Composer(Protocol):
    def __call__(self, topo: ParallelSpec, mtp_n: int, role: DeploymentMode) -> CaseSpec | _RejectedTopology: ...


_AdmitResult: TypeAlias = _AdmittedCandidate | EvaluatedDeploymentCandidate


@dataclass(frozen=True, slots=True, kw_only=True)
class _AdmitTask:
    spec: _ComposeSpec
    topo: ParallelSpec
    mtp_n: int
    mode: DeploymentMode
    prompt: int
    output: int
    tpot: float
    max_sequences: Slot[int]
    allow_unbound_formula: bool

    def admit(self, compose: _Composer) -> _AdmitResult:
        try:
            case = compose(self.topo, self.mtp_n, self.mode)
            if isinstance(case, _RejectedTopology):
                return _single_pool_topology_rejection(self.topo, self.mtp_n, self.mode, case.reason)
            return _static_admit_single_pool_candidate(
                case, topo=self.topo, mtp_n=self.mtp_n, dep_mode=self.mode,
                prompt=self.prompt, output=self.output, tpot=self.tpot,
                max_sequences_per_dp=_slot_value(self.max_sequences),
                allow_unbound_formula=self.allow_unbound_formula,
            )
        except UnmodeledCapabilityError as exc:
            return _capability_gap_candidate(self.topo, self.mtp_n, self.mode, exc)


@dataclass(frozen=True, slots=True, kw_only=True)
class _EvalTask:
    case: CaseSpec
    prompt: int
    output: int
    ttft: float
    tpot: float
    mtp_n: int
    max_sequences: Slot[int]
    apply_target_envelope: bool
    allow_unbound_formula: bool
    mode: DeploymentMode
    num_devices: int
    max_concurrency: Slot[int]


@dataclass(frozen=True, slots=True, kw_only=True)
class _PrefillTask:
    candidate: _PrefillCandidate
    prompt: int
    output: int
    ttft: float
    apply_target_envelope: bool
    allow_unbound_formula: bool


def _static_admit_single_pool_candidate(
    raw_case: CaseSpec,
    *,
    topo: ParallelSpec,
    mtp_n: int,
    dep_mode: DeploymentMode,
    prompt: int,
    output: int,
    tpot: float,
    max_sequences_per_dp: int | None,
    allow_unbound_formula: bool,
) -> _AdmitResult:
    """Run static HBM admission and provable throughput ceiling with zero Engine calls."""
    try:
        parsed = parse_case(raw_case)
    except ModelingError as exc:
        if str(exc).partition(":")[0] not in _CANDIDATE_TOPOLOGY_REJECTION_CODES:
            raise
        return _single_pool_topology_rejection(topo, mtp_n, dep_mode, str(exc))
    par = parsed.runtime.parallel
    used_dies = par.world_size
    dcp_ok, dcp_reason = validate_dcp_codomain(
        parsed.model, par, runtime=Slot.of(parsed.runtime),
    )
    if not dcp_ok:
        return _colocated_infeasible_row(
            par, used_dies=used_dies, mtp_tokens=mtp_n, reason=dcp_reason.value,
            dcp_rejection=dcp_reason, deployment_mode=dep_mode,
            configured_max_num_seqs=int(parsed.runtime.max_num_seqs),
        )
    if prompt + output > parsed.runtime.max_model_len:
        return _colocated_infeasible_row(
            par, used_dies=used_dies, mtp_tokens=mtp_n, reason="max_model_len_exceeded",
            regime=REGIME_HBM_CAPACITY_BOUND, deployment_mode=dep_mode,
            configured_max_num_seqs=int(parsed.runtime.max_num_seqs),
        )
    q_tok, emit_est = _require_speculative_tokens(
        parsed, output_budget=output, tokens_per_seq=None, emitted_tokens_per_seq=None,
    )
    if dep_mode == Mode.COLOCATED.value:
        base_ws = _colocated_workspace_tokens(parsed, prompt)
        p_mem = Memory(parsed, workspace_tokens=base_ws)
        prefill_receipt = p_mem.resident_memory_receipt(
            phase="prefill", sequence_tokens=prompt + 1, batch_per_dp=1, query_tokens=base_ws,
        )
        failure = Memory.rank_capacity_failure(prefill_receipt, role="colocated")
        prefill_ok = bool(
            (parsed.runtime.enable_chunked_prefill or prompt <= parsed.runtime.max_num_batched_tokens)
            and failure is None
        )
        if not prefill_ok:
            row = _colocated_infeasible_row(
                par, used_dies=used_dies, mtp_tokens=mtp_n, reason="prefill_hbm_oom",
                regime=REGIME_HBM_CAPACITY_BOUND, deployment_mode=dep_mode,
                configured_max_num_seqs=int(parsed.runtime.max_num_seqs),
            )
            if failure is not None:
                row = replace(row, rank_capacity_failure=Slot.of(failure))
            return row
    else:
        base_ws = max(1, int(q_tok))
    d_mem, _, b_vram = _solve_b_vram_max(
        parsed, base_ws=base_ws, decode_q=max(1, int(q_tok)),
        seq_len=prompt + output, cap_bound=None,
    )
    if b_vram < 1:
        row = _colocated_infeasible_row(
            par, used_dies=used_dies, mtp_tokens=mtp_n, reason="static_weights_exceed_hbm",
            regime=REGIME_HBM_CAPACITY_BOUND, deployment_mode=dep_mode,
            configured_max_num_seqs=int(max_sequences_per_dp if max_sequences_per_dp is not None else parsed.runtime.max_num_seqs),
        )
        receipt = d_mem.resident_memory_receipt(
            phase="decode", sequence_tokens=prompt + output, batch_per_dp=1, query_tokens=q_tok,
        )
        failure = Memory.rank_capacity_failure(receipt, role=dep_mode)
        if failure is not None:
            row = replace(row, rank_capacity_failure=Slot.of(failure))
        return row
    if max_sequences_per_dp is None:
        b_limit = b_vram
    else:
        b_limit, cfg_seqs, _ = _resolve_decode_batch_bounds(
            parsed, q_tok=q_tok, b_vram=b_vram, max_sequences_per_dp=max_sequences_per_dp,
        )
        if b_limit < 1:
            return _colocated_infeasible_row(
                par, used_dies=used_dies, mtp_tokens=mtp_n, reason="configured_or_token_limit_zero",
                regime=REGIME_CONFIGURED_SEQ_CAP_BOUND, deployment_mode=dep_mode,
                configured_max_num_seqs=cfg_seqs,
            )
    ub_tps = (
        math.inf if (dep_mode == Mode.COLOCATED.value and output <= 1)
        else _provable_decode_tps_upper_bound(
            parsed, d_mem, b_limit=b_limit, q_tok=max(1, int(q_tok)),
            emit_est=float(emit_est), tpot_sla_ms=tpot,
            prompt_tokens=prompt,
            allow_unbound_formula=allow_unbound_formula,
        )
    )
    return _AdmittedCandidate(raw_case, mtp_n, b_vram, b_limit, ub_tps)


def _static_admit_single_pool_worker(task: _AdmitTask) -> _AdmitResult | _WorkerError:
    """Top-level pickle-safe Map worker running compose + static HBM admission."""
    try:
        return task.admit(_make_solve_compose_fn(task.spec))
    except (ModelingError, ValueError) as exc:
        return _WorkerError(isinstance(exc, ModelingError), str(exc))
    finally:
        _reclaim_sweep_memory()


def _eval_single_pool_worker(task: _EvalTask) -> EvaluatedDeploymentCandidate:
    """Evaluate one independent topology, preserving errors separately from SLA failures."""
    try:
        row = _evaluate_colocated_candidate(
            task.case, prompt_tokens=task.prompt, output_tokens=task.output,
            ttft_sla_ms=task.ttft, tpot_sla_ms=task.tpot, mtp_tokens=task.mtp_n,
            max_sequences_per_dp=_slot_value(task.max_sequences),
            apply_target_envelope=task.apply_target_envelope,
            allow_unbound_formula=task.allow_unbound_formula,
            deployment_mode=task.mode, max_concurrency=_slot_value(task.max_concurrency),
        )
        if task.mode == Mode.COLOCATED.value:
            goodput = row.e2e_total_tps
            row = replace(
                row, allocated_dies=Slot.of(task.num_devices), goodput_cluster_tps=Metric.present(goodput),
                serving_output_tps_per_die=Metric.present(goodput / task.num_devices),
            )
        return row
    except UnmodeledCapabilityError as exc:
        return _capability_gap_candidate(task.case.runtime.parallel, task.mtp_n, task.mode, exc)
    except (ModelingError, ValueError) as exc:
        return replace(
            _single_pool_topology_rejection(task.case.runtime.parallel, task.mtp_n, task.mode, str(exc)),
            evaluation_failed=True, sla_verdict="UNRESOLVED",
        )
    finally:
        _reclaim_sweep_memory()


def _eval_pd_prefill_worker(task: _PrefillTask) -> EvaluatedDeploymentCandidate:
    """Evaluate one standalone prefill candidate."""
    candidate = task.candidate
    try:
        return _evaluate_pd_prefill_candidate(
            candidate.case, prompt_tokens=task.prompt, output_tokens=task.output, ttft_sla_ms=task.ttft,
            mtp_tokens=candidate.mtp_n, apply_target_envelope=task.apply_target_envelope,
            allow_unbound_formula=task.allow_unbound_formula,
        )
    except UnmodeledCapabilityError as exc:
        return _capability_gap_candidate(candidate.case.runtime.parallel, candidate.mtp_n, "pd_prefill", exc)
    except (ModelingError, ValueError) as exc:
        return replace(
            _single_pool_topology_rejection(candidate.case.runtime.parallel, candidate.mtp_n, "pd_prefill", str(exc)),
            evaluation_failed=True, sla_verdict="UNRESOLVED",
        )
    finally:
        _reclaim_sweep_memory()


def _collect_admitted_single_pool_candidates(
    pool: BoundedMapPool,
    *,
    compose_for: _Composer,
    cand_pairs: Sequence[tuple[int, ParallelSpec]],
    eff_workers: int,
    dep_mode: DeploymentMode,
    compose_spec: _ComposeSpec,
    prompt: int,
    output: int,
    tpot: float,
    max_sequences_per_dp: int | None,
    allow_unbound_formula: bool,
    coverage: SearchCoverageSummary,
    budget: _SweepBudget,
) -> tuple[list[EvaluatedDeploymentCandidate], list[_AdmittedCandidate], SearchCoverageSummary]:
    """Run static HBM admission across ``cand_pairs`` using ``pool`` when beneficial."""
    rows: list[EvaluatedDeploymentCandidate] = []
    viable: list[_AdmittedCandidate] = []
    tasks = tuple(
        _AdmitTask(
            spec=compose_spec, topo=topo, mtp_n=mtp_n, mode=dep_mode, prompt=prompt, output=output,
            tpot=tpot, max_sequences=_optional(max_sequences_per_dp), allow_unbound_formula=allow_unbound_formula,
        )
        for mtp_n, topo in cand_pairs
    )

    def admitted() -> Iterator[_AdmitResult]:
        if eff_workers > 1 and len(tasks) >= _PARALLEL_ADMIT_MIN_CANDS:
            for result in budget.map(pool, _static_admit_single_pool_worker, tasks, coverage, exact=False):
                if result.present:
                    item = result.value
                    if isinstance(item, _WorkerError):
                        raise item.exception()
                    yield item
            return
        for index, task in enumerate(tasks, start=1):
            if budget.expired:
                return
            try:
                yield task.admit(compose_for)
            except SimulationDeadlineExceeded as exc:
                record_degraded("SIM_BUDGET_EXHAUSTED", str(exc), component="sim.sweep.pd")
                break
            if index % STATIC_ADMIT_RECLAIM_STRIDE == 0:
                _reclaim_sweep_memory()

    for item in admitted():
        if isinstance(item, _AdmittedCandidate):
            viable.append(item)
            coverage = replace(coverage, static_admitted=coverage.static_admitted + 1)
        else:
            rows.append(item)
            if item.capability_gap.present:
                coverage = replace(coverage, capability_gaps=coverage.capability_gaps + 1)
            else:
                coverage = replace(coverage, static_rejected=coverage.static_rejected + 1)
    return rows, viable, coverage


def _search_single_pool_deployments(
    compose_for: _Composer,
    *,
    dep_mode: DeploymentMode,
    compose_spec: _ComposeSpec,
    num_devices: int,
    is_moe: bool,
    layers: int,
    model_spec: ModelSpec,
    pinned: _PinnedAxes,
    mtp_grid: tuple[int, ...],
    prompt: int,
    output: int,
    ttft: float,
    tpot: float,
    max_sequences_per_dp: int | None,
    max_concurrency: int | None,
    apply_target_envelope: bool = False,
    allow_unbound_formula: bool = True,
    granted_workers: int | None = None,
    budget: _SweepBudget,
) -> tuple[list[EvaluatedDeploymentCandidate], list[tuple[EvaluatedDeploymentCandidate, CaseSpec]], SearchCoverageSummary]:
    """Full-grid single-pool MapReduce search for ``colocated`` or ``pd_decode``."""
    topos = _build_topologies(
        max_dies=num_devices, is_moe=is_moe, layers=layers,
        pinned=pinned,
        model_spec=model_spec, prompt_tokens=prompt, role=dep_mode,
    )
    coverage = SearchCoverageSummary(total_candidates=len(mtp_grid) * len(topos))
    cand_pairs = [(mtp_n, topo) for mtp_n in mtp_grid for topo in topos]
    eff_workers = resolve_granted_workers(
        granted_workers,
        task_count=(None if dep_mode == Mode.DECODE.value else max(len(cand_pairs), 1)),
    )
    budget.heartbeat.update(0, len(cand_pairs), min(eff_workers, len(cand_pairs)))

    with BoundedMapPool(granted_workers=eff_workers, max_tasks=len(cand_pairs), deadline=budget.deadline) as pool:
        rows, viable, coverage = _collect_admitted_single_pool_candidates(
            pool, compose_for=compose_for, cand_pairs=cand_pairs, eff_workers=eff_workers,
            dep_mode=dep_mode, compose_spec=compose_spec, prompt=prompt, output=output, tpot=tpot,
            max_sequences_per_dp=max_sequences_per_dp,
            allow_unbound_formula=allow_unbound_formula, coverage=coverage, budget=budget,
        )
        if not viable:
            return rows, [], coverage

        viable.sort(
            key=lambda c: (c.used_dies == num_devices, -c.topo.pp, c.ub_tps, c.b_vram),
            reverse=True,
        )
        best_entry: tuple[EvaluatedDeploymentCandidate, CaseSpec] | None = None
        incumbent_tps = 0.0
        incumbent_dies = num_devices + 1

        def _is_prunable(desc: _AdmittedCandidate) -> bool:
            if best_entry is None:
                return False
            if dep_mode == Mode.COLOCATED.value:
                upper = desc.ub_tps * desc.used_dies * output / max(1, output - 1)
                return upper < best_entry[0].goodput_cluster_tps.value - PARETO_EPS
            return bool(
                desc.used_dies >= incumbent_dies
                and desc.ub_tps < incumbent_tps - PARETO_EPS
            )

        wave_workers = min(eff_workers, len(viable))
        # Pop each evaluated or pruned case so the pool releases it promptly.
        viable.reverse()
        while viable and not budget.expired:
            while viable and _is_prunable(viable[-1]):
                viable.pop()
                coverage = replace(coverage, pruned_by_upper_bound=coverage.pruned_by_upper_bound + 1)
            if not viable:
                break
            wave_tasks: list[_EvalTask] = []
            is_anchor_wave = (
                best_entry is None
                and viable[-1].used_dies == num_devices
                and viable[-1].topo.pp == 1
            )
            anchor_ub_floor = viable[-1].ub_tps * _ANCHOR_WAVE_UB_RATIO if is_anchor_wave else 0.0
            while viable and len(wave_tasks) < wave_workers:
                desc = viable[-1]
                if is_anchor_wave and wave_tasks and (
                    desc.used_dies != num_devices
                    or desc.topo.pp != 1
                    or desc.ub_tps < anchor_ub_floor
                ):
                    break
                viable.pop()
                if _is_prunable(desc):
                    coverage = replace(coverage, pruned_by_upper_bound=coverage.pruned_by_upper_bound + 1)
                    continue
                raw_c = desc.case
                eval_case = (
                    _sync_derived_runtime_limits(
                        raw_c, max_num_seqs=desc.b_limit, mtp_n=desc.mtp_n,
                    )
                    if (max_sequences_per_dp is None and not (dep_mode == Mode.COLOCATED.value and output <= 1))
                    else raw_c
                )
                wave_tasks.append(_EvalTask(
                    case=eval_case, prompt=prompt, output=output, ttft=ttft, tpot=tpot, mtp_n=desc.mtp_n,
                    max_sequences=_optional(max_sequences_per_dp), apply_target_envelope=apply_target_envelope,
                    allow_unbound_formula=allow_unbound_formula, mode=dep_mode, num_devices=num_devices,
                    max_concurrency=_optional(max_concurrency),
                ))

            def record(
                index: int, result: EvaluatedDeploymentCandidate, tasks: Sequence[_EvalTask] = wave_tasks,
            ) -> None:
                nonlocal best_entry, incumbent_tps, incumbent_dies, coverage
                row = result if result.evaluation_failed else result.with_receipt()
                rows.append(row)
                coverage = coverage.record_evaluation(row)
                if row.feasible and (
                    best_entry is None or _rank_single_pool_row(row) > _rank_single_pool_row(best_entry[0])
                ):
                    best_entry = (row, tasks[index].case)
                    incumbent_tps = _single_die_decode_tps(row)
                    incumbent_dies = row.used_dies

            budget.map(pool, _eval_single_pool_worker, wave_tasks, coverage, on_result=record)

    return rows, ([best_entry] if best_entry is not None else []), coverage


def _search_pd_prefill_deployments(
    compose_for: _Composer,
    *,
    num_devices: int,
    is_moe: bool,
    layers: int,
    model_spec: ModelSpec,
    pinned: _PinnedAxes,
    mtp_grid: tuple[int, ...],
    prompt: int,
    output: int,
    ttft: float,
    apply_target_envelope: bool = False,
    allow_unbound_formula: bool = True,
    granted_workers: int | None = None,
    budget: _SweepBudget,
) -> tuple[list[EvaluatedDeploymentCandidate], list[tuple[EvaluatedDeploymentCandidate, CaseSpec]], SearchCoverageSummary]:
    """Full-grid standalone ``pd_prefill`` MapReduce search over the full device budget."""
    topos = _build_topologies(
        role="pd_prefill", max_dies=num_devices, is_moe=is_moe,
        layers=layers, prompt_tokens=prompt,
        pinned=pinned, model_spec=model_spec,
    )
    coverage = SearchCoverageSummary(total_candidates=len(mtp_grid) * len(topos))
    budget.heartbeat.update(0, coverage.evaluation_total, 1)
    rows: list[EvaluatedDeploymentCandidate] = []
    viable: list[_PrefillCandidate] = []
    for mtp_n in mtp_grid:
        for topo in topos:
            if budget.expired:
                break
            try:
                raw_p = compose_for(topo, mtp_n, "pd_prefill")
                if isinstance(raw_p, _RejectedTopology):
                    coverage = replace(coverage, static_rejected=coverage.static_rejected + 1)
                    rows.append(_single_pool_topology_rejection(topo, mtp_n, "pd_prefill", raw_p.reason))
                    continue
                parsed = parse_case(raw_p)
            except SimulationDeadlineExceeded as exc:
                record_degraded("SIM_BUDGET_EXHAUSTED", str(exc), component="sim.sweep.pd")
                break
            except UnmodeledCapabilityError as exc:
                rows.append(_capability_gap_candidate(topo, mtp_n, "pd_prefill", exc))
                coverage = replace(coverage, capability_gaps=coverage.capability_gaps + 1)
                continue
            par = parsed.runtime.parallel
            compute_tokens, _ = _prefill_prefix_split(parsed, prompt)
            prefill_ws = _prefill_workspace_tokens(parsed, compute_tokens)
            p_mem = Memory(parsed, workspace_tokens=prefill_ws)
            p_kv = p_mem.cache_bytes(prompt + 1, padded=True)
            hbm_ok = bool(
                prompt <= parsed.runtime.max_model_len
                and (parsed.runtime.enable_chunked_prefill or compute_tokens <= parsed.runtime.max_num_batched_tokens)
                and all(cap >= 0.0 and cap >= kv for row in _capacity_rows(p_mem) for cap, kv in zip(row, p_kv, strict=True))
            )
            if not hbm_ok:
                coverage = replace(coverage, static_rejected=coverage.static_rejected + 1)
                rows.append(_colocated_infeasible_row(
                    par, used_dies=par.world_size, mtp_tokens=mtp_n, reason="prefill_hbm_oom",
                    regime=REGIME_HBM_CAPACITY_BOUND, deployment_mode="pd_prefill",
                    configured_max_num_seqs=int(parsed.runtime.max_num_seqs),
                ))
                continue
            coverage = replace(coverage, static_admitted=coverage.static_admitted + 1)
            viable.append(_PrefillCandidate(raw_p, mtp_n))
    if not viable:
        return rows, [], coverage
    def prefill_rank(candidate: _PrefillCandidate) -> tuple[bool, bool, int]:
        topo = candidate.case.runtime.parallel
        return topo.world_size == num_devices, topo.pp == 1, topo.world_size

    viable.sort(key=prefill_rank, reverse=True)
    tasks = [
        _PrefillTask(
            candidate=candidate, prompt=prompt, output=output, ttft=ttft,
            apply_target_envelope=apply_target_envelope, allow_unbound_formula=allow_unbound_formula,
        )
        for candidate in viable
    ]
    with BoundedMapPool(granted_workers=granted_workers, max_tasks=len(tasks), deadline=budget.deadline) as pool:
        results = budget.map(pool, _eval_pd_prefill_worker, tasks, coverage)
    best_entry: tuple[EvaluatedDeploymentCandidate, CaseSpec] | None = None
    for candidate, result in zip(viable, results, strict=True):
        if not result.present:
            continue
        row = result.value
        coverage = coverage.record_evaluation(row)
        rows.append(row)
        if row.feasible and (
            best_entry is None or _rank_pd_prefill_row(row) > _rank_pd_prefill_row(best_entry[0])
        ):
            best_entry = (row, candidate.case)
    return rows, ([best_entry] if best_entry is not None else []), coverage


def _pd_static_infeasible_row(
    *, num_devices: int, reason: str, mtp_n: int, pd_mode: str,
) -> EvaluatedDeploymentCandidate:
    return EvaluatedDeploymentCandidate(
        deployment_mode="pd_disaggregated", details=_NoPlacement("paired"),
        pd_transfer_mode=Slot.of(pd_mode), mtp_proposal_tokens=mtp_n, used_dies=num_devices,
        limiting_constraint=reason, sla_verdict="FAIL",
    )


@dataclass(frozen=True, slots=True)
class _StageCandidate:
    world: int
    case: CaseSpec
    b_vram: int | None = None
    ub_tps: float = 0.0


_StageGrid = Mapping[int, list[_StageCandidate]]
_PlacementScore = tuple[float, int, int]
_ScoredPlacement = tuple[_PlacementScore, _StageCandidate, _StageCandidate, int, int]


def _placement_score(item: _ScoredPlacement) -> _PlacementScore:
    return item[0]


def _static_admit_pd_stages(
    compose_for: _Composer,
    *,
    p_topos: Sequence[ParallelSpec],
    d_topos: Sequence[ParallelSpec],
    mtp_grid: tuple[int, ...],
    p_mtp_by_d_mtp: Mapping[int, int],
    prompt: int,
    output: int,
    tpot: float,
    max_sequences_per_dp: int | None,
    allow_unbound_formula: bool,
    budget: _SweepBudget,
    on_pair: Callable[[_StageGrid, _StageGrid], None],
    min_role_dies: int,
) -> tuple[
    _StageGrid,
    list[tuple[int, list[_StageCandidate]]],
    SearchCoverageSummary,
]:
    """Stream static HBM admission across all P and D candidates with ZERO Engine calls."""
    p_mtp_grid = tuple({mtp: None for mtp in p_mtp_by_d_mtp.values()})
    coverage = SearchCoverageSummary(total_candidates=len(p_mtp_grid) * len(p_topos) + len(mtp_grid) * len(d_topos))
    p_by_pmtp: dict[int, list[_StageCandidate]] = {mtp: [] for mtp in p_mtp_grid}
    d_by_mtp: dict[int, list[_StageCandidate]] = {mtp: [] for mtp in mtp_grid}

    def admit_prefill(topo: ParallelSpec, mtp: int) -> _StageCandidate | None:
        raw = compose_for(topo, mtp, "pd_prefill")
        if isinstance(raw, _RejectedTopology):
            return None
        case = parse_case(raw)
        parallel = case.runtime.parallel
        if not validate_dcp_codomain(case.model, parallel, runtime=Slot.of(case.runtime))[0]:
            return None
        query = _prefill_workspace_tokens(case, prompt)
        if prompt + output > case.runtime.max_model_len:
            return None
        if not case.runtime.enable_chunked_prefill and prompt > case.runtime.max_num_batched_tokens:
            return None
        ledger = Memory(case, workspace_tokens=query).resident_memory_receipt(
            phase="prefill", sequence_tokens=prompt + 1, batch_per_dp=1, query_tokens=query,
        )
        if any(die.free_hbm_headroom_bytes < 0 for die in ledger.dies):
            return None
        return _StageCandidate(parallel.world_size, case)

    def admit_decode(topo: ParallelSpec, mtp: int) -> _StageCandidate | None:
        raw = compose_for(topo, mtp, "pd_decode")
        if isinstance(raw, _RejectedTopology):
            return None
        desc = _static_admit_single_pool_candidate(
            raw, topo=topo, mtp_n=mtp, dep_mode="pd_decode",
            prompt=prompt, output=output, tpot=tpot, max_sequences_per_dp=max_sequences_per_dp,
            allow_unbound_formula=allow_unbound_formula,
        )
        if not isinstance(desc, _AdmittedCandidate):
            return None
        if max_sequences_per_dp is None:
            raw = _sync_derived_runtime_limits(raw, max_num_seqs=desc.b_limit, mtp_n=mtp)
        return _StageCandidate(desc.used_dies, parse_case(raw), desc.b_vram, desc.ub_tps)

    def stage_items(topologies: Sequence[ParallelSpec], mtps: Sequence[int]) -> Iterator[tuple[ParallelSpec, int]]:
        for mtp in mtps:
            for topo in topologies:
                yield topo, mtp

    for p_item, d_item in zip_longest(stage_items(p_topos, p_mtp_grid), stage_items(d_topos, mtp_grid), fillvalue=None):
        for item, admit, admitted in (
            (p_item, admit_prefill, p_by_pmtp), (d_item, admit_decode, d_by_mtp),
        ):
            if item is None or budget.expired:
                continue
            topo, mtp = item
            if topo.world_size < min_role_dies:
                coverage = replace(coverage, static_rejected=coverage.static_rejected + 1)
                continue
            try:
                desc = admit(topo, mtp)
            except SimulationDeadlineExceeded as exc:
                record_degraded("SIM_BUDGET_EXHAUSTED", str(exc), component="sim.sweep.pd")
                break
            except UnmodeledCapabilityError as exc:
                coverage = replace(coverage, capability_gaps=coverage.capability_gaps + 1)
                record_degraded(exc.code, str(exc), component="sim.sweep.pd")
                continue
            except ModelingError as exc:
                if str(exc).partition(":")[0] not in _CANDIDATE_TOPOLOGY_REJECTION_CODES:
                    raise
                coverage = replace(coverage, static_rejected=coverage.static_rejected + 1)
                continue
            if desc is None:
                coverage = replace(coverage, static_rejected=coverage.static_rejected + 1)
                continue
            admitted[mtp].append(desc)
            coverage = replace(coverage, static_admitted=coverage.static_admitted + 1)
            on_pair(p_by_pmtp, d_by_mtp)
        if budget.expired:
            break
    return p_by_pmtp, list(d_by_mtp.items()), coverage


def _pd_finalists(challengers: Iterable[_ScoredPlacement], num_devices: int) -> list[_ScoredPlacement]:
    """Retain the decode leaders and full-fleet balanced and prefill-heavy alternatives."""
    full_fleet: dict[int, _ScoredPlacement] = {}

    def scored() -> Iterator[_ScoredPlacement]:
        for item in challengers:
            score, prefill, _decode, n_p, _n_d = item
            if score[1] == num_devices:
                p_dies = n_p * prefill.world
                if p_dies not in full_fleet or score > full_fleet[p_dies][0]:
                    full_fleet[p_dies] = item
            yield item

    strongest = nlargest(_PD_REPLAY_FINALISTS, scored(), key=_placement_score)
    finalists: list[_ScoredPlacement] = []
    if full_fleet:
        def imbalance(p_dies: int) -> tuple[int, int]:
            return abs(num_devices - 2 * p_dies), -p_dies

        balanced = min(full_fleet, key=imbalance)
        finalists.extend(full_fleet[p_dies] for p_dies in {width: None for width in (balanced, max(full_fleet))})
    finalists.extend(item for item in strongest if item not in finalists)
    return finalists[:_PD_REPLAY_FINALISTS]


def _search_pd_deployments(
    compose_for: _Composer,
    *,
    num_devices: int,
    ranks_per_node: int | None,
    is_moe: bool,
    layers: int,
    model_spec: ModelSpec,
    p_pin: _PinnedAxes,
    d_pin: _PinnedAxes,
    mtp_grid: tuple[int, ...],
    prompt: int,
    output: int,
    ttft: float,
    tpot: float,
    pd_transfer_mode: str,
    kv_transfer_bw_gbps: float | None,
    max_sequences_per_dp: int | None,
    apply_target_envelope: bool = False,
    allow_unbound_formula: bool = True,
    granted_workers: int | None = None,
    budget: _SweepBudget,
    arrival_rps: float | None,
    max_concurrency: int | None,
    min_role_dies: int,
    first_token_boundary: FirstTokenCommitBoundary,
    itl_sla_ms: float | None,
    binding_resolver: _DeploymentBindingResolver | None,
    workload_distribution: WorkloadDistributionSpec | None,
) -> tuple[list[EvaluatedDeploymentCandidate], list[tuple[EvaluatedDeploymentCandidate, CaseSpec, CaseSpec]], SearchCoverageSummary]:
    """Screen independently admitted stages, then score complete placements by replay."""
    p_topos = _build_topologies(paired_stage=True,
        role="pd_prefill", max_dies=num_devices - 1, is_moe=is_moe,
        layers=layers, prompt_tokens=prompt, pinned=p_pin, model_spec=model_spec,
    )
    d_topos = _build_topologies(paired_stage=True,
        role="pd_decode", max_dies=num_devices - 1, is_moe=is_moe,
        layers=layers, prompt_tokens=prompt, pinned=d_pin, model_spec=model_spec,
    )
    p_mtp_by_d_mtp = {
        mtp: _resolve_pd_prefill_speculative_k(model_spec, decode_mtp_tokens=mtp) for mtp in mtp_grid
    }
    prefill_widths = Counter(topo.world_size for topo in p_topos)
    decode_widths = Counter(topo.world_size for topo in d_topos)
    total_replays = len(mtp_grid) * sum(
        p_count * d_count * sum((num_devices - p_width * count) // d_width
                                for count in range(1, (num_devices - d_width) // p_width + 1))
        for p_width, p_count in prefill_widths.items() for d_width, d_count in decode_widths.items()
    )
    budget.heartbeat.update(0, total_replays, 1)
    rows: list[EvaluatedDeploymentCandidate] = []
    entries: list[tuple[EvaluatedDeploymentCandidate, CaseSpec, CaseSpec]] = []
    coverage = SearchCoverageSummary(total_candidates=total_replays, total_replay_candidates=Slot.of(total_replays))
    baseline: _ScoredPlacement | None = None
    admitted_placements = 0

    def replay_placements(
        prefills: _StageGrid, decodes: Iterable[tuple[int, list[_StageCandidate]]],
    ) -> Iterator[_ScoredPlacement]:
        for mtp, decode_items in decodes:
            for prefill in prefills[p_mtp_by_d_mtp[mtp]]:
                for decode in decode_items:
                    for n_p, n_d in _ratio_counts(num_devices, prefill.world, decode.world):
                        if budget.expired:
                            return
                        score = (n_d * decode.world * decode.ub_tps,
                                 n_p * prefill.world + n_d * decode.world, n_p)
                        yield score, prefill, decode, n_p, n_d

    def replay(items: Iterable[_ScoredPlacement], pool: BoundedMapPool) -> None:
        tasks = []
        for _, prefill, decode, n_p, n_d in items:
            if budget.expired:
                break
            p, d = prefill.case, decode.case
            requests = _pd_requests(p, prompt, output, arrival_rps, distribution=workload_distribution)
            tasks.append(_prepare_pd_replay(_PDReplayTask(
                p, d, num_devices, n_p, n_d, pd_transfer_mode, first_token_boundary, kv_transfer_bw_gbps, requests,
                ttft, tpot, itl_sla_ms, max_concurrency=max_concurrency, arrival_rps=arrival_rps,
                fleet_ranks_per_node=ranks_per_node,
            ), binding_resolver, b_vram=decode.b_vram))

        def record(index: int, row: EvaluatedDeploymentCandidate) -> None:
            nonlocal coverage
            row = row.with_receipt()
            rows.append(row)
            coverage = coverage.record_evaluation(row)
            if row.feasible:
                task = tasks[index]
                entries.append((row, task.prefill, task.decode))

        budget.map(pool, _pd_replay_worker, tasks, coverage, on_result=record)

    with BoundedMapPool(granted_workers=granted_workers, max_tasks=_PD_REPLAY_FINALISTS, deadline=budget.deadline) as pool:
        def replay_first(prefills: _StageGrid, decodes: _StageGrid) -> None:
            nonlocal baseline
            if baseline is None and (item := next(replay_placements(prefills, decodes.items()), None)) is not None:
                baseline = item
                replay((item,), pool)

        p_by_mtp, d_by_mtp, stages = _static_admit_pd_stages(
            compose_for, p_topos=p_topos, d_topos=d_topos, mtp_grid=mtp_grid, p_mtp_by_d_mtp=p_mtp_by_d_mtp,
            prompt=prompt, output=output, tpot=tpot, max_sequences_per_dp=max_sequences_per_dp,
            allow_unbound_formula=allow_unbound_formula, budget=budget,
            on_pair=replay_first, min_role_dies=min_role_dies,
        )

        def challengers() -> Iterator[_ScoredPlacement]:
            nonlocal admitted_placements
            for item in replay_placements(p_by_mtp, d_by_mtp):
                admitted_placements += 1
                if item != baseline:
                    yield item

        if not budget.expired:
            replay(_pd_finalists(challengers(), num_devices), pool)

    stage_scan_complete = stages.static_admitted + stages.static_rejected + stages.capability_gaps == stages.total_candidates
    rejected = total_replays - admitted_placements if stage_scan_complete and not budget.expired else 0
    # An expired replay can still be the only admitted placement.
    if stage_scan_complete and total_replays == 1 and baseline is not None:
        rejected = 0
    coverage = replace(
        coverage, role_screens_total=stages.total_candidates, role_screens_admitted=stages.static_admitted,
        role_screens_rejected=stages.static_rejected, role_capability_gaps=stages.capability_gaps,
        static_rejected=rejected, beam_pruned_frontier=max(0, admitted_placements - len(rows)),
    )
    if not rows and not coverage.unresolved_candidates:
        rows.append(_pd_static_infeasible_row(num_devices=num_devices, reason="pd_no_admitted_placement",
                                              mtp_n=mtp_grid[0], pd_mode=pd_transfer_mode))
    return rows, entries, coverage


def _validate_optimal_deployment_inputs(
    *,
    num_devices: int | None,
    prompt_tokens: int | None,
    output_tokens: int | None,
    ttft_sla_ms: float | None,
    tpot_sla_ms: float | None,
    deployment: str | None,
    pool_ssd_ratio: float,
    ssd_bw_gbps: float | None,
    allow_unconstrained_ttft: bool,
    override_role_promoted: bool = False,
) -> tuple[int, int, int, float, float, DeploymentMode]:
    """Validate explicit deployment mode and Domain-1 scenario, SLA, and SSD parameters."""
    dep_norm = validate_deployment_mode(deployment if deployment is not None else JsonNull.NULL)
    if dep_norm == Mode.DECODE.value and ttft_sla_ms is not None:
        raise ModelingError(
            "pd_decode_ttft_unavailable:ttft_sla_ms must be None when deployment_mode='pd_decode'"
        )
    if dep_norm == Mode.PREFILL.value and tpot_sla_ms is not None and not override_role_promoted:
        raise ModelingError(
            "pd_prefill_rejects_decode_sla:tpot_sla_ms must be None when deployment_mode='pd_prefill'"
        )
    ttft_required = (dep_norm != Mode.DECODE.value) and not allow_unconstrained_ttft
    tpot_required = dep_norm != Mode.PREFILL.value and output_tokens != 1
    missing = [
        name for name, val in (
            ("num_devices", num_devices),
            ("prompt_tokens", prompt_tokens),
            ("output_tokens", output_tokens),
            *([] if not ttft_required else [("ttft_sla_ms", ttft_sla_ms)]),
            *([] if not tpot_required else [("tpot_sla_ms", tpot_sla_ms)]),
        ) if val is None
    ]
    if float(pool_ssd_ratio) > 0.0 and ssd_bw_gbps is None:
        missing.append("ssd_bw_gbps")
    if missing:
        raise missing_scenario_error(missing)
    n_dev = check_pos_int("num_devices", num_devices, minimum=1)
    if dep_norm == Mode.PD.value and n_dev < MIN_DISAGGREGATED_DEVICES:
        raise ModelingError(f"pd_disaggregated_requires_at_least_two_devices:{n_dev}")
    prompt = check_pos_int("prompt_tokens", prompt_tokens, minimum=1)
    output = check_pos_int("output_tokens", output_tokens, minimum=1)
    ttft = (
        math.inf if (dep_norm == Mode.DECODE.value or (ttft_sla_ms is None and allow_unconstrained_ttft))
        else check_pos_float("ttft_sla_ms", ttft_sla_ms)
    )
    tpot = (
        math.inf if dep_norm == Mode.PREFILL.value or tpot_sla_ms is None
        else check_pos_float("tpot_sla_ms", tpot_sla_ms)
    )
    return n_dev, prompt, output, ttft, tpot, dep_norm


def _build_deployment_outcome(
    *, dep_norm: DeploymentMode, winner_row: EvaluatedDeploymentCandidate | None,
    witnesses: Sequence[InfeasibleWitnessRecord], recommended_case: CaseSpec | None,
    prefill_case: CaseSpec | None, decode_case: CaseSpec | None, ttft: float, tpot: float,
    requested_concurrency: Slot[int] = EMPTY_SLOT,
) -> tuple[DeploymentOutcome, tuple[SlaDimensionReceipt, ...]]:
    ttft_avail: Literal["unavailable", "unconstrained", "measured"] = (
        "unavailable" if dep_norm == Mode.DECODE.value else "unconstrained" if math.isinf(ttft) else "measured"
    )
    tpot_avail: Literal["unavailable", "unconstrained", "measured"] = (
        "unavailable" if dep_norm == Mode.PREFILL.value else "unconstrained" if math.isinf(tpot) else "measured"
    )
    if winner_row is None:
        # min is stable, so equal-priority witnesses retain the search order.
        witness = min(witnesses, key=InfeasibleWitnessRecord.priority, default=InfeasibleWitnessRecord("infeasible"))
        return DeploymentOutcome(
            status="infeasible", deployment_mode=dep_norm, limiting_constraint=witness.limiting_constraint,
            physical_b_vram_max=max((item.b_vram_max for item in witnesses), default=0),
            configured_max_num_seqs=max((item.configured_max_num_seqs for item in witnesses), default=0),
            verified_ttft_ms=witness.ttft_ms, verified_tpot_ms=witness.effective_tpot_ms,
            ttft_availability=ttft_avail, tpot_availability=tpot_avail, requested_concurrency=requested_concurrency,
        ), witness.sla_dimensions
    return DeploymentOutcome(
        status="feasible", deployment_mode=dep_norm,
        actual_transfer_mode=winner_row.pd_transfer_mode.value_or("none"),
        limiting_constraint=winner_row.limiting_constraint, physical_b_vram_max=winner_row.b_vram_max,
        configured_max_num_seqs=winner_row.configured_max_num_seqs, feasible_b_per_dp=winner_row.b_feasible,
        verified_ttft_ms=winner_row.ttft_ms, verified_tpot_ms=winner_row.effective_tpot_ms,
        ttft_availability=ttft_avail, tpot_availability=tpot_avail, requested_concurrency=requested_concurrency,
        winner_case=_optional(recommended_case), prefill_case=_optional(prefill_case), decode_case=_optional(decode_case),
    ), winner_row.sla_dimensions


_AxesKey = tuple[tuple[str, int], ...]
_RowKey = tuple[str, str, int, int, _AxesKey, _AxesKey, str]


def _axes_key(parallel: ParallelSpec) -> _AxesKey:
    """Numeric axes participating in the v1 candidate digest, in lexical order."""
    axes = [
        ("cp", parallel.cp), ("dp", parallel.dp), ("ep", parallel.ep),
        ("pcp", parallel.pcp), ("pp", parallel.pp),
        ("redundant_experts_per_rank", parallel.redundant_experts_per_rank), ("tp", parallel.tp),
    ]
    if parallel.expert_dp.present:
        axes.append(("expert_dp", parallel.expert_dp.value))
    if parallel.expert_tp.present:
        axes.append(("expert_tp", parallel.expert_tp.value))
    if parallel.external_dp != 1:
        axes.append(("external_dp", parallel.external_dp))
    return tuple(sorted(axes))


def canonical_deployment_row_key(row: EvaluatedDeploymentCandidate) -> _RowKey:
    """Deterministic total-order tie-break key across workers (W=1 == W=N)."""
    paired = row.details if isinstance(row.details, _PairedPools) else None
    return (
        row.deployment_mode, row.pd_transfer_mode.text_or(), row.used_dies, row.mtp_proposal_tokens,
        () if isinstance(row.details, _NoPlacement) else _axes_key(row.parallel),
        _axes_key(paired.placement.prefill_per_instance) if paired else (),
        paired.ratio if paired else "",
    )


def _evaluate_winner_macro_wall(
    winner_row: EvaluatedDeploymentCandidate | None,
    recommended_case: CaseSpec | None,
    tpot_sla_ms: float,
) -> MacroWallTrigger | None:
    """Classify the winning deployment from its latency and usable HBM."""
    if winner_row is None or recommended_case is None or math.isinf(tpot_sla_ms):
        return None
    if winner_row.effective_tpot_ms.status != Presence.PRESENT.value or winner_row.effective_tpot_ms.value <= 0.0:
        return None
    parsed = recommended_case
    headroom_bytes = max(0.0, winner_row.free_hbm_headroom_gib) * BYTES_PER_GIB
    dies = tuple(parsed.machine.dies or ())
    if not dies:
        return None
    usable_bytes = min(float(d.memory_bytes) for d in dies) * float(parsed.runtime.gpu_memory_utilization)
    used_bytes = max(0.0, usable_bytes - headroom_bytes)
    return evaluate_macro_wall_trigger(
        tpot_ms=winner_row.effective_tpot_ms.value,
        tpot_slo_ms=float(tpot_sla_ms),
        hbm_used_bytes=used_bytes,
        hbm_usable_bytes=usable_bytes,
        hbm_headroom_bytes=headroom_bytes,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class OptimalDeploymentReport:
    """Typed sweep result. Preserve the winning Case objects through origin evaluation."""

    model: str
    hardware: str
    num_devices: int
    prompt_tokens: int
    output_tokens: int
    ttft_sla_ms: Slot[float]
    tpot_sla_ms: Slot[float]
    deployment_outcome: DeploymentOutcome
    sla_dimensions: tuple[SlaDimensionReceipt, ...]
    search_coverage: SearchCoverageSummary
    best_configuration: Slot[EvaluatedDeploymentCandidate]
    candidates: tuple[EvaluatedDeploymentCandidate, ...]
    pareto_frontier: tuple[EvaluatedDeploymentCandidate, ...]
    macro_wall: Slot[MacroWallTrigger]
    fleet_weight_capacity: Slot[_FleetCapacity]
    elapsed_s: float
    budget_s: Slot[float]
    c11_active: bool

    @property
    def feasible(self) -> bool:
        return self.best_configuration.present

    @property
    def winner_mode(self) -> Slot[DeploymentMode]:
        return self.best_configuration.map(lambda row: row.deployment_mode)

    @property
    def best_pd(self) -> Slot[EvaluatedDeploymentCandidate]:
        return self.best_configuration if self.deployment_outcome.deployment_mode == Mode.PD.value else EMPTY_SLOT

    @property
    def best_colocated(self) -> Slot[EvaluatedDeploymentCandidate]:
        return self.best_configuration if self.deployment_outcome.deployment_mode == Mode.COLOCATED.value else EMPTY_SLOT

    @property
    def candidate_results(self) -> tuple[SolveCandidateReceipt, ...]:
        return tuple(row.candidate_receipt.value for row in self.candidates if row.candidate_receipt.present)

    def fleet_capacity_wire(self) -> dict[str, JsonTree] | None:
        if not self.fleet_weight_capacity.present:
            return None
        proof = self.fleet_weight_capacity.value
        return {
            "single_copy_required_bytes": proof.single_copy_required_bytes, "role_copies": proof.role_copies,
            "installed_hbm_bytes_per_die": proof.installed_hbm_bytes_per_die,
            "usable_hbm_bytes_per_die": proof.usable_hbm_bytes_per_die,
            "min_required_dies_lower_bound": proof.min_required_dies_lower_bound,
            "lower_bound_basis": proof.lower_bound_basis, "allocated_dies": proof.allocated_dies,
        }

    def _export_case(self, case: CaseSpec) -> dict[str, JsonTree]:
        if self.best_pd.present:
            # optimal-deployment/1 exposes the original PD declarations, before
            # resolving stack defaults. Keep the actual settings on the typed case.
            runtime = case.runtime
            case = replace(case, runtime=replace(
                runtime, stack_context=replace(runtime.stack_context, model_runner_v2=EMPTY_SLOT),
                sharding_overrides=replace(runtime.sharding_overrides, moe_comm_mode=""),
            ))
        return _case_to_pd_dict(case)

    def outcome_wire(self, outcome: DeploymentOutcome) -> dict[str, JsonTree]:
        """Project either the search decision or a subsequent replay veto."""
        status: str = outcome.status
        if self.feasible and outcome.status == _DeploymentStatus.INCOMPLETE.value:
            # deployment-solution/1 labels a veto during an incomplete run as partial.
            status = "partial"
        elif self.search_coverage.unresolved_candidates:
            status = "budget_incomplete"
        return {
            "status": status,
            "deployment_mode": outcome.deployment_mode, "actual_transfer_mode": outcome.actual_transfer_mode,
            "limiting_constraint": outcome.limiting_constraint,
            "physical_b_vram_max": outcome.physical_b_vram_max,
            "configured_max_num_seqs": outcome.configured_max_num_seqs,
            "feasible_b_per_dp": outcome.feasible_b_per_dp,
            "requested_concurrency": _slot_value(outcome.requested_concurrency),
            "verified_ttft_ms": _observed_value(outcome.verified_ttft_ms),
            "verified_tpot_ms": _observed_value(outcome.verified_tpot_ms),
            "ttft_availability": outcome.ttft_availability, "tpot_availability": outcome.tpot_availability,
            "has_winner_case": outcome.winner_case.present, "search_coverage": self.search_coverage.to_wire(),
            "sla_dimensions": [_wire(item) for item in self.sla_dimensions],
        }

    def to_wire(self) -> dict[str, _ReportValue]:
        outcome = self.deployment_outcome
        best = self.best_configuration.value.to_wire() if self.feasible else None
        coverage = self.search_coverage
        report: dict[str, JsonTree] = {
            "schema": "mindie-sim.optimal-deployment/1",
            "model": self.model, "hardware": self.hardware, "num_devices": self.num_devices,
            "prompt_tokens": self.prompt_tokens, "output_tokens": self.output_tokens,
            "ttft_sla_ms": _slot_value(self.ttft_sla_ms), "tpot_sla_ms": _slot_value(self.tpot_sla_ms),
            "deployment_mode": outcome.deployment_mode, "deployment_constraint": outcome.deployment_mode,
            "winner_mode": _slot_value(self.winner_mode), "feasible": self.feasible,
            "deployment_outcome": self.outcome_wire(outcome),
            "macro_wall": dict(self.macro_wall.value.to_dict()) if self.macro_wall.present else None,
            "search_coverage": coverage.to_wire(), "best_configuration": best,
            "best_pd": best if self.best_pd.present else None,
            "best_colocated": best if self.best_colocated.present else None,
            "pareto_frontier": [row.to_wire() for row in self.pareto_frontier],
            "candidates": [row.to_wire() for row in self.candidates],
            "candidate_results": [_wire(row.receipt_for_wire()) for row in self.candidates if row.candidate_receipt.present],
            "recommended_case": _slot_value(outcome.winner_case.map(self._export_case)),
            "prefill_case": _slot_value(outcome.prefill_case.map(self._export_case)),
            "decode_case": _slot_value(outcome.decode_case.map(self._export_case)),
            "pd_pool_summary": self.best_pd.value.pool_summary() if self.best_pd.present else None,
            "completed_candidates": coverage.exact_evaluated, "unresolved_candidates": coverage.unresolved_candidates,
            "total_candidates": coverage.evaluation_total, "best_feasible_so_far": best, "elapsed_s": self.elapsed_s,
        }
        if self.fleet_weight_capacity.present:
            report["fleet_weight_capacity"] = self.fleet_capacity_wire()
        if coverage.unresolved_candidates:
            report.update(
                status="partial_budget_exceeded", budget_exceeded=True, error_code="SIM_BUDGET_EXHAUSTED",
                budget_s=_slot_value(self.budget_s), c11_active=self.c11_active,
            )
        return _public_report(report)


def _finalize_optimal_deployment(
    *, model_id: str, sku: str, n_dev: int, prompt: int, output: int, ttft: float, tpot: float,
    dep_norm: DeploymentMode, all_candidates: Sequence[EvaluatedDeploymentCandidate],
    coloc_entries: Sequence[tuple[EvaluatedDeploymentCandidate, CaseSpec]],
    pd_entries: Sequence[tuple[EvaluatedDeploymentCandidate, CaseSpec, CaseSpec]],
    prefill_entries: Sequence[tuple[EvaluatedDeploymentCandidate, CaseSpec]],
    search_coverage: SearchCoverageSummary, fleet_capacity: _FleetCapacity | None,
    max_concurrency: int | None, started: float, deadline: Deadline | None, c11_active: bool,
) -> OptimalDeploymentReport:
    def frontier_rank(row: EvaluatedDeploymentCandidate) -> tuple[int, float, _RowKey]:
        return row.used_dies, -_pareto_metric(row), canonical_deployment_row_key(row)

    def serving_rank(
        entry: tuple[EvaluatedDeploymentCandidate, CaseSpec] | tuple[EvaluatedDeploymentCandidate, CaseSpec, CaseSpec],
    ) -> tuple[float, float, float, str, _RowKey]:
        return _rank_single_pool_row(entry[0])

    def prefill_rank(entry: tuple[EvaluatedDeploymentCandidate, CaseSpec]) -> tuple[float, int, float, _RowKey]:
        return _rank_pd_prefill_row(entry[0])

    candidates = _mark_pd_pareto(all_candidates)
    frontier = tuple(sorted((row for row in candidates if row.pareto_optimal), key=frontier_rank))
    winner = recommended = prefill = decode = None
    if pd_entries:
        winner, prefill, decode = max(pd_entries, key=serving_rank)
        recommended = prefill if output <= 1 else decode
    elif prefill_entries:
        winner, prefill = max(prefill_entries, key=prefill_rank)
        recommended = prefill
    elif coloc_entries:
        winner, recommended = max(coloc_entries, key=serving_rank)
        if dep_norm == Mode.DECODE.value:
            decode = recommended
    if winner is not None:
        winner = candidates[all_candidates.index(winner)]
    outcome, dimensions = _build_deployment_outcome(
        dep_norm=dep_norm, winner_row=winner,
        witnesses=() if winner else tuple(row.witness() for row in candidates),
        recommended_case=recommended, prefill_case=prefill, decode_case=decode,
        ttft=ttft, tpot=tpot, requested_concurrency=_optional(max_concurrency),
    )
    return OptimalDeploymentReport(
        model=model_id, hardware=sku, num_devices=n_dev, prompt_tokens=prompt, output_tokens=output,
        ttft_sla_ms=Slot.of(ttft) if math.isfinite(ttft) else EMPTY_SLOT,
        tpot_sla_ms=Slot.of(tpot) if math.isfinite(tpot) else EMPTY_SLOT,
        deployment_outcome=outcome, sla_dimensions=dimensions, search_coverage=search_coverage,
        best_configuration=_optional(winner), candidates=candidates, pareto_frontier=frontier,
        macro_wall=_optional(_evaluate_winner_macro_wall(winner, recommended, tpot)),
        fleet_weight_capacity=_optional(fleet_capacity), elapsed_s=time.monotonic() - started,
        budget_s=Slot.of(deadline.remaining_s(now=started)) if deadline is not None else EMPTY_SLOT,
        c11_active=c11_active,
    )


_SIM_RESOLVE_TOPOLOGY_REJECTION_CODES = frozenset({
    "SIM_RESOLVE_HEADS_INDIVISIBLE",
    "SIM_RESOLVE_KV_HEADS_INDIVISIBLE",
    "SIM_RESOLVE_KV_REPLICATION_INVALID",
    "SIM_RESOLVE_EP_INVALID",
    "SIM_RESOLVE_PP_EXCEEDS_LAYERS",
    "SIM_RESOLVE_DCP_INVALID",
    "SIM_RESOLVE_PP_PARTITION_MISMATCH",
    "SIM_RESOLVE_WORLD_SIZE_MISMATCH",
})


def _solve_hardware_label(hardware: str | Mapping[str, JsonTree]) -> str:
    """Use the declared SKU, or the hardware name for name-only declarations."""
    match hardware:
        case str(label) | {"sku": label}:
            pass
        case {"name": label}:
            pass
        case _:
            raise ModelingError("solve_hardware_sku_required")
    if not isinstance(label, str) or not label.strip():
        raise ModelingError("solve_hardware_sku_required")
    return label.strip()


def _stack_label(stack: str | Mapping[str, JsonTree] | None) -> Maybe[str]:
    if stack is None:
        return UNSET
    if isinstance(stack, str):
        return stack
    values = tuple(stack[key] for key in ("stack_id", "id") if key in stack)
    if not values or any(not isinstance(value, str) or not value.strip() for value in values):
        raise ModelingError("solve_expected_nonempty_string:runtime_stack")
    first = values[0]
    if not isinstance(first, str) or any(label != first for label in values):
        raise ModelingError("conflicting_runtime_stack")
    return first


def _solve_candidate_optimization(
    *, graph_capture_mode: str | None = None, feature_track: str | None = None,
    quant: str | Mapping[str, JsonTree] | None = None, kv_cache_dtype: str | None = None,
    indexer_kv_dtype: str | None = None, va_recommended: bool | None = None,
    raw_eager: bool = False, multistream_overlap_shared_expert: bool | None = None,
    engram_cpu_offload: bool | None = None,
) -> OptimizationSpec:
    """Validate the public optimization inputs once for the entire sweep."""
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.spec.override_codec import parse_feature_track, parse_graph_mode
    from mindie_agent.sim.spec.types import GraphCaptureMode
    from mindie_agent.sim.spec.validation import coerce_quant_spec

    for name, value in (
        ("va_recommended", va_recommended), ("raw_eager", raw_eager),
        ("multistream_overlap_shared_expert", multistream_overlap_shared_expert),
        ("engram_cpu_offload", engram_cpu_offload),
    ):
        if value is not None and not isinstance(value, bool):
            raise ModelingError(f"solve_expected_boolean:{name}")
    cap_mode: Maybe[GraphCaptureMode] = (
        parse_graph_mode(graph_capture_mode, "opt.graph_capture") if graph_capture_mode is not None else UNSET
    )
    if raw_eager or (graph_capture_mode is None and va_recommended is False):
        cap_mode = "eager"
    preset: Maybe[str]
    structured: Maybe[QuantSpec]
    if quant is None or isinstance(quant, str):
        preset, structured = quant if quant is not None else UNSET, UNSET
    else:
        fields = normalize_json_object(quant)
        recipe = coerce_quant_spec(fields)
        if set(fields) == {"name"}:
            preset, structured = recipe.name, UNSET
        else:
            preset, structured = UNSET, recipe
    return OptimizationSpec(
        quant=preset, quant_spec=structured,
        kv_cache_dtype=kv_cache_dtype if kv_cache_dtype is not None else UNSET,
        indexer_kv_dtype=indexer_kv_dtype if indexer_kv_dtype is not None else UNSET,
        graph_capture=cap_mode,
        multistream_shared_expert=multistream_overlap_shared_expert if multistream_overlap_shared_expert is not None else UNSET,
        engram_cpu_offload=engram_cpu_offload if engram_cpu_offload is not None else UNSET,
        feature_track=parse_feature_track(feature_track, "opt.feature_track") if feature_track is not None else UNSET,
    )


def _resolve_solve_candidate(
    spec: _ComposeSpec, topo: ParallelSpec, mtp_n: int, role: DeploymentMode,
) -> CaseSpec:
    """Bind one topology to the frozen intent without a case JSON round trip."""
    from mindie_agent.sim.resolve.deployment import resolve_deployment
    from mindie_agent.sim.resolve.scenario import resolve_bound_scenario

    base = spec.template
    workload = base.workload
    seqs = workload.max_num_seqs
    prompt = workload.prompt_tokens
    if seqs is UNSET or prompt is UNSET:
        raise ModelingError("solve_candidate_workload_required")
    verify_width = 1 + max(0, mtp_n)
    batched = workload.max_num_batched_tokens
    if role == Mode.DECODE.value:
        batched = max(batched if batched is not UNSET else 0, seqs * verify_width)
    else:
        seq_floor = max(seqs, DEFAULT_CHUNKED_BATCH_SEQ_FLOOR)
        chunk_cap = max(DEFAULT_CHUNKED_PREFILL_TOKENS, seq_floor * verify_width)
        if prompt > chunk_cap:
            batched = chunk_cap
        elif role != Mode.PREFILL.value and batched is not UNSET:
            batched = max(batched, seqs * verify_width)
    intent = replace(
        base, hardware=replace(base.hardware, num_devices=topo.world_size),
        parallel=replace(base.parallel, tp=topo.tp, dp=topo.dp, ep=topo.ep, pp=topo.pp, pcp=topo.pcp, dcp=topo.cp),
        speculation=SpeculationSpec(
            # Zero is a selected search point. Leaving the width unset
            # would let the scheduler infer MTP from auxiliary weights.
            method=modes.Speculator.MTP.value if mtp_n > 0 else modes.Speculator.NONE.value,
            proposal_tokens=mtp_n,
            acceptance_length=spec.mtp_acceptance_length.value if mtp_n > 0 and spec.mtp_acceptance_length.present else UNSET,
        ),
        workload=replace(
            workload, max_num_batched_tokens=batched, role=role,
            ttft_slo_ms=UNSET if role == Mode.DECODE.value else workload.ttft_slo_ms,
            tpot_slo_ms=UNSET if role == Mode.PREFILL.value else workload.tpot_slo_ms,
        ),
    )
    model = spec.model
    if intent.opt.quant_spec is not UNSET:
        from mindie_agent.sim.catalog.model_facts import with_weight_facts
        from mindie_agent.sim.catalog.serialization import apply_model_overrides

        model = with_weight_facts(apply_model_overrides(model, {"quant": project_json(intent.opt.quant_spec)}))
    case = resolve_deployment(resolve_bound_scenario(intent, model)).as_case()
    if spec.machine.present:
        fleet = replace(case, machine=spec.machine.value)
        case = replace(case, machine=materialize_machine_for_devices(fleet, fleet, topo.world_size))
    ttft, tpot = intent.workload.ttft_slo_ms, intent.workload.tpot_slo_ms
    return replace(case, slo=replace(
        case.slo, ttft_ms=Slot.of(ttft) if ttft is not UNSET else case.slo.ttft_ms,
        tpot_ms=Slot.of(tpot) if tpot is not UNSET else case.slo.tpot_ms,
    ))


def _make_solve_compose_fn(spec: _ComposeSpec) -> _Composer:
    from mindie_agent.sim.spec.diagnostics import SimDiagnosticError

    # The cache is scoped to a single immutable intent.
    composed_cases: OrderedDict[tuple[ParallelSpec, int, DeploymentMode], CaseSpec] = OrderedDict()

    def compose_for(topo: ParallelSpec, mtp_n: int, role: DeploymentMode) -> CaseSpec | _RejectedTopology:
        cache_key = (topo, mtp_n, role)
        if cache_key in composed_cases:
            composed_cases.move_to_end(cache_key)
            return composed_cases[cache_key]
        try:
            composed = _resolve_solve_candidate(spec, topo, mtp_n, role)
            composed_cases[cache_key] = composed
            if len(composed_cases) > _SOLVE_COMPOSE_CACHE_MAX:
                composed_cases.popitem(last=False)
            return composed
        except UnsupportedDcpError as exc:
            if role in spec.pinned_dcp_roles:
                raise
            return _RejectedTopology(str(exc))
        except UnmodeledCapabilityError:
            raise
        except SimDiagnosticError as exc:
            if exc.code not in _SIM_RESOLVE_TOPOLOGY_REJECTION_CODES:
                raise
            return _RejectedTopology(exc.code)
        except ModelingError as exc:
            if str(exc).partition(":")[0] not in _CANDIDATE_TOPOLOGY_REJECTION_CODES:
                raise
            return _RejectedTopology(str(exc))

    return compose_for


_DeploymentBindingResolver = Callable[
    [CaseSpec, CaseSpec, int, int, str], tuple[ResolvedDeploymentBinding, ...],
]


def solve_optimal_deployment(
    model: str | Mapping[str, JsonTree], hardware: str | Mapping[str, JsonTree] = "a3", *,
    num_devices: int | None = None, prompt_tokens: int | None = None, output_tokens: int | None = None,
    ttft_sla_ms: float | None = None, tpot_sla_ms: float | None = None,
    deployment: str | None = None, deployment_mode: str | None = None,
    pd_transfer_mode: str | None = None, kv_transfer_bw_gbps: float | None = None,
    kv_transfer_bytes_per_s: float | None = None,
    pool_dram_ratio: float | None = None, pool_ssd_ratio: float = 0.0, pool_prefix_hit_ratio: float = 0.0,
    ddr_bw_gbps: float | None = None, ssd_bw_gbps: float | None = None,
    pinned_parallel: Mapping[str, int] | None = None, pinned_prefill_parallel: Mapping[str, int] | None = None,
    pinned_decode_parallel: Mapping[str, int] | None = None, mtp_proposal_tokens: int | None = None,
    mtp_acceptance_length: float | None = None, max_sequences_per_dp: int | None = None,
    quant: str | Mapping[str, JsonTree] | None = None, layers: int | None = None,
    ranks_per_node: int | None = None, topology_preset: str | None = None,
    va_recommended: bool | None = None, raw_eager: bool = False, feature_track: str = "shipping",
    runtime_stack: str | Mapping[str, JsonTree] | None = None, optimizations: Sequence[str] = (),
    exclude_optimizations: Sequence[str] = (), engram_cpu_offload: bool | None = None,
    multistream_overlap_shared_expert: bool | None = None, enable_shared_expert_dp: bool | None = None,
    sp: bool | None = None, graph_capture_mode: str | None = None,
    kv_cache_dtype: str | None = None, indexer_kv_dtype: str | None = None,
    allow_unconstrained_ttft: bool = False, apply_target_envelope: bool = False,
    allow_unbound_formula: bool = True,
    compose_overrides: Mapping[str, _ComposeOption] | None = None,
    granted_workers: int | None = None,
    budget_s: float | None = None,
    deadline_monotonic: Deadline | float | None = None,
    quiet: bool = False,
    max_concurrency: int | None = None,
    first_token_boundary: FirstTokenCommitBoundary = "prefill_commit",
    itl_sla_ms: float | None = None,
    arrival_rps: float | None = None,
    binding_resolver: _DeploymentBindingResolver | None = None,
    workload_distribution: WorkloadDistributionSpec | None = None,
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
) -> dict[str, _ReportValue]:
    """Solve and project the public optimal-deployment/1 schema."""
    return solve_optimal_deployment_typed(
        model=model, hardware=hardware, num_devices=num_devices, prompt_tokens=prompt_tokens,
        output_tokens=output_tokens, ttft_sla_ms=ttft_sla_ms, tpot_sla_ms=tpot_sla_ms, deployment=deployment,
        deployment_mode=deployment_mode, pd_transfer_mode=pd_transfer_mode,
        kv_transfer_bw_gbps=kv_transfer_bw_gbps, kv_transfer_bytes_per_s=kv_transfer_bytes_per_s,
        pool_dram_ratio=pool_dram_ratio, pool_ssd_ratio=pool_ssd_ratio,
        pool_prefix_hit_ratio=pool_prefix_hit_ratio, ddr_bw_gbps=ddr_bw_gbps, ssd_bw_gbps=ssd_bw_gbps,
        pinned_parallel=pinned_parallel, pinned_prefill_parallel=pinned_prefill_parallel,
        pinned_decode_parallel=pinned_decode_parallel, mtp_proposal_tokens=mtp_proposal_tokens,
        mtp_acceptance_length=mtp_acceptance_length, max_sequences_per_dp=max_sequences_per_dp, quant=quant,
        layers=layers, ranks_per_node=ranks_per_node, topology_preset=topology_preset,
        va_recommended=va_recommended, raw_eager=raw_eager, feature_track=feature_track,
        runtime_stack=runtime_stack, optimizations=optimizations, exclude_optimizations=exclude_optimizations,
        engram_cpu_offload=engram_cpu_offload,
        multistream_overlap_shared_expert=multistream_overlap_shared_expert,
        enable_shared_expert_dp=enable_shared_expert_dp, sp=sp, graph_capture_mode=graph_capture_mode,
        kv_cache_dtype=kv_cache_dtype, indexer_kv_dtype=indexer_kv_dtype,
        allow_unconstrained_ttft=allow_unconstrained_ttft, apply_target_envelope=apply_target_envelope,
        allow_unbound_formula=allow_unbound_formula, compose_overrides=compose_overrides,
        granted_workers=granted_workers, budget_s=budget_s, deadline_monotonic=deadline_monotonic,
        quiet=quiet, max_concurrency=max_concurrency, first_token_boundary=first_token_boundary,
        itl_sla_ms=itl_sla_ms, arrival_rps=arrival_rps, binding_resolver=binding_resolver,
        workload_distribution=workload_distribution, admission_mode=admission_mode,
    ).to_wire()


def solve_optimal_deployment_typed(
    model: str | Mapping[str, JsonTree], hardware: str | Mapping[str, JsonTree] = "a3", *,
    num_devices: int | None = None, prompt_tokens: int | None = None, output_tokens: int | None = None,
    ttft_sla_ms: float | None = None, tpot_sla_ms: float | None = None,
    deployment: str | None = None, deployment_mode: str | None = None,
    pd_transfer_mode: str | None = None, kv_transfer_bw_gbps: float | None = None,
    kv_transfer_bytes_per_s: float | None = None,
    pool_dram_ratio: float | None = None, pool_ssd_ratio: float = 0.0, pool_prefix_hit_ratio: float = 0.0,
    ddr_bw_gbps: float | None = None, ssd_bw_gbps: float | None = None,
    pinned_parallel: Mapping[str, int] | None = None, pinned_prefill_parallel: Mapping[str, int] | None = None,
    pinned_decode_parallel: Mapping[str, int] | None = None, mtp_proposal_tokens: int | None = None,
    mtp_acceptance_length: float | None = None, max_sequences_per_dp: int | None = None,
    quant: str | Mapping[str, JsonTree] | None = None, layers: int | None = None,
    ranks_per_node: int | None = None, topology_preset: str | None = None,
    va_recommended: bool | None = None, raw_eager: bool = False, feature_track: str = "shipping",
    runtime_stack: str | Mapping[str, JsonTree] | None = None, optimizations: Sequence[str] = (),
    exclude_optimizations: Sequence[str] = (), engram_cpu_offload: bool | None = None,
    multistream_overlap_shared_expert: bool | None = None, enable_shared_expert_dp: bool | None = None,
    sp: bool | None = None, graph_capture_mode: str | None = None,
    kv_cache_dtype: str | None = None, indexer_kv_dtype: str | None = None,
    allow_unconstrained_ttft: bool = False, apply_target_envelope: bool = False,
    allow_unbound_formula: bool = True,
    compose_overrides: Mapping[str, _ComposeOption] | None = None,
    granted_workers: int | None = None,
    budget_s: float | None = None,
    deadline_monotonic: Deadline | float | None = None,
    quiet: bool = False,
    max_concurrency: int | None = None,
    first_token_boundary: FirstTokenCommitBoundary = "prefill_commit",
    itl_sla_ms: float | None = None,
    arrival_rps: float | None = None,
    binding_resolver: _DeploymentBindingResolver | None = None,
    workload_distribution: WorkloadDistributionSpec | None = None,
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
) -> OptimalDeploymentReport:
    """[Cohesive-Pipeline] Solve the optimal colocated or disaggregated P/D deployment under SLA bounds.

    Validates scenario inputs, sweeps admissible parallel placements and HBM budgets,
    screens variable-length workloads, and returns the highest-goodput feasible plan.
    """
    started = time.monotonic()
    active_slot = ACTIVE_DEADLINE_MONO.get()
    active = active_slot.value if active_slot.present else None
    deadline = Deadline.from_monotonic(deadline_monotonic) if deadline_monotonic is not None else None
    if active is not None and (deadline is None or active < deadline.deadline_monotonic):
        active_deadline = Deadline.from_monotonic(active)
        deadline = active_deadline if deadline is None else deadline.tighter(active_deadline)
    if budget_s is None and deadline is None:
        budget_s = check_pos_float("budget_s", float(env_budget)) if (env_budget := os.getenv("MINDIE_SIM_BUDGET_S")) is not None else None
    if budget_s is not None:
        wall_deadline = Deadline.from_timeout(check_pos_float("budget_s", budget_s), cleanup_grace_s=0)
        deadline = wall_deadline if deadline is None else deadline.tighter(wall_deadline)
    eff_workers = resolve_granted_workers(granted_workers)
    if (
        deployment_mode is not None and deployment is not None
        and str(deployment_mode).strip().lower() != str(deployment).strip().lower()
    ):
        raise ModelingError(f"conflicting_deployment_mode:{deployment_mode}!={deployment}")
    overrides = _ComposeOverrides.decode(compose_overrides)
    prefix = _slot_value(overrides.prefix_tokens)
    batched = _slot_value(overrides.max_num_batched_tokens)
    raw_dep = deployment_mode if deployment_mode is not None else deployment
    override_role_promoted = False
    if overrides.role.present:
        role = overrides.role.value
        if raw_dep is not None and validate_deployment_mode(raw_dep) == Mode.COLOCATED.value and role in {Mode.DECODE, Mode.PREFILL}:
            override_role_promoted = True
        elif raw_dep is not None and validate_deployment_mode(raw_dep) != role:
            raise ModelingError("conflicting_solve_compose_role")
        raw_dep = role
    n_dev, prompt, output, ttft, tpot, dep_norm = _validate_optimal_deployment_inputs(
        num_devices=num_devices, prompt_tokens=prompt_tokens, output_tokens=output_tokens,
        ttft_sla_ms=ttft_sla_ms, tpot_sla_ms=tpot_sla_ms, deployment=raw_dep,
        pool_ssd_ratio=pool_ssd_ratio,
        ssd_bw_gbps=ssd_bw_gbps, allow_unconstrained_ttft=allow_unconstrained_ttft,
        override_role_promoted=override_role_promoted,
    )
    pd_transfer_mode, kv_transfer_bw_gbps = _validate_pd_transfer_ingress(
        dep_norm, pd_transfer_mode, bandwidth_gbps=kv_transfer_bw_gbps,
        bandwidth_bytes_per_s=kv_transfer_bytes_per_s,
        has_pool_options=bool(
            pool_dram_ratio is not None or pool_ssd_ratio or ddr_bw_gbps is not None or ssd_bw_gbps is not None
            or (pool_prefix_hit_ratio and dep_norm != Mode.PREFILL.value)
        ),
    )
    if first_token_boundary not in tuple(_FirstTokenBoundary):
        raise ModelingError(f"invalid_first_token_boundary:{first_token_boundary}")
    if dep_norm != Mode.PD.value and (
        arrival_rps is not None or itl_sla_ms is not None or first_token_boundary != _FirstTokenBoundary.PREFILL.value
    ):
        raise ModelingError("pd_replay_options_require_disaggregated_deployment")
    if arrival_rps is not None:
        arrival_rps = check_pos_float("arrival_rps", arrival_rps)
    if itl_sla_ms is not None:
        itl_sla_ms = check_pos_float("itl_sla_ms", itl_sla_ms)
    if max_concurrency is not None:
        max_concurrency = check_pos_int("max_concurrency", max_concurrency, minimum=1)
    if max_sequences_per_dp is not None:
        max_sequences_per_dp = check_pos_int("max_sequences_per_dp", max_sequences_per_dp, minimum=1)
    coloc_pin = _PinnedAxes.decode(pinned_parallel, "pinned_parallel")
    p_pin = coloc_pin if pinned_prefill_parallel is None else _PinnedAxes.decode(pinned_prefill_parallel, "pinned_prefill_parallel")
    d_pin = coloc_pin if pinned_decode_parallel is None else _PinnedAxes.decode(pinned_decode_parallel, "pinned_decode_parallel")

    from mindie_agent.sim.backends import resolve_ascend_sku
    from mindie_agent.sim.resolve.scenario import resolve_model_declaration
    from mindie_agent.sim.spec.types import AdmissionTier, InlineModelConfig

    sku, _ = resolve_ascend_sku(_solve_hardware_label(hardware))
    config: Maybe[InlineModelConfig]
    if isinstance(model, str):
        config, selector = UNSET, model
    else:
        config = InlineModelConfig.from_mapping(normalize_json_object(model))
        selector = config.name
    opt = _solve_candidate_optimization(
        graph_capture_mode=graph_capture_mode, feature_track=feature_track, quant=quant,
        kv_cache_dtype=kv_cache_dtype, indexer_kv_dtype=indexer_kv_dtype,
        va_recommended=va_recommended, raw_eager=raw_eager,
        multistream_overlap_shared_expert=multistream_overlap_shared_expert, engram_cpu_offload=engram_cpu_offload,
    )
    model_input = SimulationSpec(
        model=selector, opt=opt,
        model_config=config, hardware=HardwareTarget(sku=sku, num_devices=n_dev),
        expert=ExpertOverrides(layers=layers if layers is not None else UNSET),
        admission_tier="structural_probe" if layers is not None else "certified_shipping",
    )
    model_spec, opt = resolve_model_declaration(model_input)
    model_id = model if isinstance(model, str) else model_spec.name
    is_moe = any(plan.ffn == modes.Ffn.MOE for plan in model_spec.layer_plans)
    eff_layers = int(layers) if layers is not None else int(model_spec.layers)
    mtp_grid: tuple[int, ...] = (
        (0,) if (raw_eager or mtp_proposal_tokens == 0)
        else (int(mtp_proposal_tokens),) if mtp_proposal_tokens is not None
        else (0,)
    )
    if dep_norm == Mode.PREFILL.value and pool_prefix_hit_ratio > 0.0 and prefix is None:
        if pool_prefix_hit_ratio > 1.0:
            raise ModelingError(f"invalid_pool_prefix_hit_ratio:{pool_prefix_hit_ratio}")
        prefix = min(math.floor(prompt * pool_prefix_hit_ratio), prompt - 1)
    pinned_dcp_roles = frozenset(
        role for role, pins in (("colocated", coloc_pin), ("pd_prefill", p_pin), ("pd_decode", d_pin))
        if pins.dcp.present
    )
    certified = SimulationAdmissionMode(admission_mode) == SimulationAdmissionMode.CERTIFIED_SHIPPING
    tier: AdmissionTier = "certified_shipping" if certified and not model_input.expert.has_structural_mutation else (
        "counterfactual_hypothesis" if opt.feature_track == modes.FeatureTrack.TARGET.value else "structural_probe"
    )
    hw_label = _solve_hardware_label(hardware)
    machine: Slot[Hardware] = EMPTY_SLOT
    if not isinstance(hardware, str):
        from mindie_agent.sim.backends import parse_hardware

        declaration = normalize_json_object(hardware)
        declaration.update(backend="ascend", num_devices=n_dev, sku=hw_label)
        if ranks_per_node is not None:
            declaration.update(ranks_per_node=min(n_dev, ranks_per_node), ranks_per_node_explicit=True)
        machine = Slot.of(parse_hardware(declaration))
    template = SimulationSpec(
        model=model_spec.name,
        hardware=HardwareTarget(
            sku=hw_label, num_devices=n_dev, ranks_per_node=ranks_per_node if ranks_per_node is not None else UNSET,
            topology_preset=topology_preset if topology_preset is not None else UNSET,
        ),
        parallel=SpecParallelSpec(
            sp=sp if sp is not None else UNSET,
            shared_expert_dp=enable_shared_expert_dp if enable_shared_expert_dp is not None else UNSET,
        ),
        env=RuntimeEnv(stack=_stack_label(runtime_stack)), opt=opt, admission_tier=tier,
        workload=WorkloadSpec(
            prompt_tokens=prompt, output_tokens=output, prefix_tokens=prefix if prefix is not None else UNSET,
            max_num_seqs=max_sequences_per_dp if max_sequences_per_dp is not None else MIN_ADMISSION_PROBE_SEQS,
            max_num_batched_tokens=batched if batched is not None else UNSET,
            ttft_slo_ms=ttft if math.isfinite(ttft) else UNSET, tpot_slo_ms=tpot if math.isfinite(tpot) else UNSET,
        ),
    )
    compose_spec = _ComposeSpec(
        model_spec, template, machine, Slot.of(mtp_acceptance_length) if mtp_acceptance_length is not None else EMPTY_SLOT,
        pinned_dcp_roles,
    )
    compose_for = _make_solve_compose_fn(compose_spec)
    probe_role = "pd_prefill" if dep_norm == Mode.PD.value else dep_norm
    fleet_capacity = None
    if deadline is None or not deadline.is_expired():
        probe = compose_for(ParallelSpec(), 0, probe_role)
        if not isinstance(probe, _RejectedTopology):
            fleet_capacity = Memory.fleet_weight_capacity(
                parse_case(probe), allocated_dies=n_dev,
                role_copies=2 if dep_norm == Mode.PD.value else 1,
            )

    all_candidates: list[EvaluatedDeploymentCandidate] = []
    coloc_entries: list[tuple[EvaluatedDeploymentCandidate, CaseSpec]] = []
    prefill_entries: list[tuple[EvaluatedDeploymentCandidate, CaseSpec]] = []
    pd_entries: list[tuple[EvaluatedDeploymentCandidate, CaseSpec, CaseSpec]] = []
    coverage: SearchCoverageSummary

    c11_active = c11_backend_active()
    with (
        _active_sweep_deadline(deadline),
        SimHeartbeatEmitter("deployment_sweep", active_workers=eff_workers, quiet=quiet,
                            c11_active=c11_active) as heartbeat,
    ):
        budget = _SweepBudget(deadline, heartbeat)
        if fleet_capacity is not None and fleet_capacity.excludes_fleet:
            coverage = SearchCoverageSummary(total_candidates=0, fleet_excluded=True)
            all_candidates.append(EvaluatedDeploymentCandidate(
                deployment_mode=dep_norm, details=_NoPlacement("fleet"), used_dies=0, mtp_proposal_tokens=0,
                limiting_constraint="fleet_checkpoint_hbm_oom", sla_verdict="FAIL",
            ))
        elif dep_norm in {Mode.COLOCATED, Mode.DECODE}:
            c_rows, coloc_entries, coverage = _search_single_pool_deployments(
                compose_for, dep_mode=dep_norm, compose_spec=compose_spec, num_devices=n_dev, is_moe=is_moe, layers=eff_layers,
                model_spec=model_spec, pinned=(d_pin if dep_norm == Mode.DECODE.value else coloc_pin),
                mtp_grid=mtp_grid, prompt=prompt, output=output, ttft=ttft, tpot=tpot,
                max_sequences_per_dp=max_sequences_per_dp, max_concurrency=max_concurrency,
                apply_target_envelope=apply_target_envelope,
                allow_unbound_formula=allow_unbound_formula,
                granted_workers=eff_workers, budget=budget,
            )
            all_candidates.extend(c_rows)
        elif dep_norm == Mode.PREFILL.value:
            pf_rows, prefill_entries, coverage = _search_pd_prefill_deployments(
                compose_for, num_devices=n_dev, is_moe=is_moe, layers=eff_layers,
                model_spec=model_spec, pinned=p_pin, mtp_grid=mtp_grid,
                prompt=prompt, output=output, ttft=ttft, apply_target_envelope=apply_target_envelope,
                allow_unbound_formula=allow_unbound_formula,
                granted_workers=eff_workers, budget=budget,
            )
            all_candidates.extend(pf_rows)
        elif dep_norm == Mode.PD.value:
            assert pd_transfer_mode is not None
            p_rows, pd_entries, coverage = _search_pd_deployments(
                compose_for,
                num_devices=n_dev, ranks_per_node=ranks_per_node, is_moe=is_moe, layers=eff_layers,
                model_spec=model_spec, p_pin=p_pin, d_pin=d_pin, mtp_grid=mtp_grid,
                prompt=prompt, output=output, ttft=ttft, tpot=tpot, pd_transfer_mode=pd_transfer_mode,
                kv_transfer_bw_gbps=kv_transfer_bw_gbps,
                max_sequences_per_dp=max_sequences_per_dp, apply_target_envelope=apply_target_envelope,
                allow_unbound_formula=allow_unbound_formula,
                granted_workers=eff_workers, budget=budget, arrival_rps=arrival_rps,
                max_concurrency=max_concurrency, first_token_boundary=first_token_boundary, itl_sla_ms=itl_sla_ms,
                min_role_dies=fleet_capacity.single_role_min_required_dies if fleet_capacity is not None else 1,
                binding_resolver=binding_resolver, workload_distribution=workload_distribution,
            )
            all_candidates.extend(p_rows)

    return _finalize_optimal_deployment(
        model_id=model_id, sku=sku, n_dev=n_dev, prompt=prompt, output=output,
        ttft=ttft, tpot=tpot, dep_norm=dep_norm, all_candidates=all_candidates,
        coloc_entries=coloc_entries, pd_entries=pd_entries,
        prefill_entries=prefill_entries, search_coverage=coverage, fleet_capacity=fleet_capacity,
        max_concurrency=max_concurrency, started=started, deadline=deadline, c11_active=c11_active,
    )


_AutoValue = JsonTree | Path | EfficiencyCurve | Mapping[str, "_AutoValue"]


def _dispatch_auto_deployment_solver(**kwargs: _AutoValue) -> dict[str, JsonTree]:
    solve: partial[dict[str, PlainJsonValue]] = partial(solve_optimal_deployment)
    return dict(solve(**kwargs))


# Clean-slate: auto-deployment registration is owned by sim/resolve.


__all__ = [
    "AUTO_PD_TRANSFER_MODES",
    "EvaluatedDeploymentCandidate",
    "InfeasibleWitnessRecord",
    "OptimalDeploymentReport",
    "SearchCoverageSummary",
    "VALID_PD_TRANSFER_MODES",
    "solve_optimal_deployment",
    "solve_optimal_deployment_typed",
    "sweep_pd_disaggregation_ratios",
]
