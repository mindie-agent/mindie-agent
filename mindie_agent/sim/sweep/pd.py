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
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from functools import partial
from heapq import nlargest
from itertools import zip_longest
from pathlib import Path
from platform import libc_ver
from typing import Generic, Literal, Protocol, TypedDict, TypeVar

from mindie_agent.contracts.ir.capability import (
    ResolvedCaptureDomainBinding,
    ResolvedDeploymentBinding,
)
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
from mindie_agent.sim.schema.common import (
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
from mindie_agent.sim.schema.json_wire import (
    JsonNull,
    JsonTree,
    PlainJsonValue,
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
from mindie_agent.sim.schema.stack_contracts import load_five_tuple_ledger
from mindie_agent.sim.schema.step import Phase, Scope, StepRequest
from mindie_agent.sim.schema.workload import (
    IterationPlan,
    RequestView,
    _prefill_step_token_budget,
    resolve_prefix_split,
)
from mindie_agent.sim.sweep.engine import _software_json, c11_backend_active
from mindie_agent.sim.sweep.mapreduce import (
    BoundedMapPool,
    resolve_granted_workers,
)
from mindie_agent.sim.sweep.resize import (
    check_pos_float as check_pos_float,
)
from mindie_agent.sim.sweep.resize import (
    check_pos_int,
    materialize_machine_for_devices,
)
from mindie_agent.sim.sweep.workload_eval import StratifiedWorkloadEvaluator
from mindie_agent.sim.workload.sampler import sample_arrival_stream

Memory = CanonicalOriginSpine.Memory
_resolve_speculative_tokens = CanonicalOriginSpine.resolve_speculative_tokens
clear_evaluation_memos = CanonicalOriginSpine.clear_evaluation_memos
parse_case = CanonicalOriginSpine.parse_case

_TaskT = TypeVar("_TaskT")
_ResultT = TypeVar("_ResultT")
_T = TypeVar("_T")
# Each caller gets a fresh dictionary whose values satisfy both wire types.
_ReportValue = TypeVar("_ReportValue", PlainJsonValue, JsonTree)
_WireInput = bool | int | float | str | Sequence["_WireInput"] | Mapping[str, "_WireInput"] | None


def _record(value: JsonTree) -> Mapping[str, JsonTree]:
    if isinstance(value, Mapping):
        return value
    raise ModelingError("pd_expected_wire_record")


def _mutable_record(value: JsonTree) -> dict[str, JsonTree]:
    return dict(_record(value))


def _record_or_empty(value: JsonTree) -> Mapping[str, JsonTree]:
    return {} if value is None or value is JsonNull.NULL else _record(value)


def _array(value: JsonTree) -> Sequence[JsonTree]:
    if isinstance(value, Sequence) and not isinstance(value, str):
        return value
    raise ModelingError("pd_expected_wire_array")


def _number(value: JsonTree) -> float:
    if isinstance(value, (int, float, str)):
        return float(value)
    if value is None or value is JsonNull.NULL:
        return 0.0
    raise ModelingError("pd_expected_wire_number")


def _integer(value: JsonTree) -> int:
    if isinstance(value, (int, float, str)):
        return int(value)
    if value is None or value is JsonNull.NULL:
        return 0
    raise ModelingError("pd_expected_wire_integer")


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
_SINGLE_TOKEN_ACCEPTANCE = 1.0
_PREFILL_SPECULATIVE_SEED_K = 1
_TRACK_TO_LEGACY_COMPOSE: Mapping[str, str] = {
    "eager": "eager",
    "shipping": "merged",
    "proposed": "unmerged_pr",
    "target": "ideal",
}
_VRAM_SOLVE_CACHE: OrderedDict[str, tuple[tuple[float, ...], int]] = OrderedDict()
_STEP_PROBE_CACHE: OrderedDict[str, float] = OrderedDict()
VALID_PD_TRANSFER_MODES = frozenset({
    "direct_blocking_d2d",
    "layerwise_overlap_d2d",
    "pooled_dram_ssd",
})
AUTO_PD_TRANSFER_MODES = (
    "layerwise_overlap_d2d",
    "pooled_dram_ssd",
    "direct_blocking_d2d",
)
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


def _compose_track_arg(track: str) -> str:
    """Resolve canonical StackTrack names cleanly against active ``feature_mechanisms`` aliases."""
    from mindie_agent.sim.feature_mechanisms import TRACK_ALIASES

    key = str(track or "shipping").strip().lower()
    if key in TRACK_ALIASES:
        return key
    mapped = _TRACK_TO_LEGACY_COMPOSE.get(key)
    if mapped is not None and mapped in TRACK_ALIASES:
        return mapped
    return key


def _link_rate(link: Link) -> float:
    return link.capacity_bytes_per_ms


_LinkTier = tuple[float, float, str, str, float | None, Link | None]


def _tier_rate(tier: _LinkTier) -> float:
    return tier[0]


def _extract_machine_link_tier(
    machine: Hardware, preferred: str,
) -> _LinkTier | None:
    """Return ``(bytes_per_ms, latency_us, semantics, tier_name, switch_bpms, link)``."""
    matched = [link for link in machine.links if link.name.startswith(preferred) or link.channel == preferred]
    if matched:
        chosen = min(matched, key=_link_rate)
        if chosen.capacity_bytes_per_ms > 0:
            switch = min((link.switch_capacity_bytes_per_ms.value for link in matched
                          if link.switch_capacity_bytes_per_ms.present), default=None)
            return (chosen.capacity_bytes_per_ms, max(link.propagation_us for link in matched),
                    chosen.semantics or "per_port", preferred, switch, chosen)
    channel = next((dict(values) for name, values in machine.transfer_channels if name == preferred), {})
    for key in (
        "calibrated_uni_bw_gbps", "effective_uni_bw_gbps", "derived_uni_bw_gbps", "uni_peak_bw_gbps",
    ):
        value = channel.get(key)
        if not isinstance(value, bool) and _number(value) > 0:
            switch_capacity = _number(channel.get("switch_capacity_bytes_per_ms"))
            semantics = channel.get("semantics")
            return (_number(value) * BYTES_PER_MS_PER_GBPS, _number(channel.get("alpha_us")),
                    str(semantics or "per_port") if semantics is not JsonNull.NULL else "per_port", preferred,
                    switch_capacity if switch_capacity > 0 else None, None)
    return None


def _ranks_per_node_explicit(machine: Hardware) -> bool | None:
    return next((value for key, value in machine.topology_options
                 if key == "ranks_per_node_explicit" and isinstance(value, bool)), None)


class _LinkBandwidth(TypedDict):
    bw_gbps: float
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
    p_rpn = p_parsed.machine.ranks_per_node or 1
    d_rpn = d_parsed.machine.ranks_per_node or 1
    p_phys_rpn = p_parsed.machine.physical_ranks_per_node or p_rpn
    d_phys_rpn = d_parsed.machine.physical_ranks_per_node or d_rpn
    p_explicit = _ranks_per_node_explicit(p_parsed.machine)
    d_explicit = _ranks_per_node_explicit(d_parsed.machine)
    p_eff = p_phys_rpn if p_explicit is False else min(p_rpn, p_phys_rpn)
    d_eff = d_phys_rpn if d_explicit is False else min(d_rpn, d_phys_rpn)
    if same_domain is None:
        same_domain = total_dies <= min(p_eff, d_eff)
    preferred = "d2d_intra_node" if same_domain else "d2d_inter_node"
    p_tier = _extract_machine_link_tier(p_parsed.machine, preferred)
    d_tier = _extract_machine_link_tier(d_parsed.machine, preferred)
    tiers = [item for item in (p_tier, d_tier) if item is not None]
    if not tiers:
        raise ModelingError("missing_required_hardware_pd_link_bandwidth")
    chosen_tier = min(tiers, key=_tier_rate)
    cap_bpms = chosen_tier[0]
    lat_us = max(item[1] for item in tiers)
    semantics = chosen_tier[2]
    source_tier = chosen_tier[3]
    sw_vals = [item[4] for item in tiers if item[4] is not None and item[4] > 0.0]
    if kv_transfer_bw_gbps is not None:
        cap_bpms = check_pos_float("kv_transfer_bw_gbps", kv_transfer_bw_gbps) * BYTES_PER_MS_PER_GBPS
    return {
        "bw_gbps": cap_bpms / BYTES_PER_MS_PER_GBPS,
        "bw_bytes_per_ms": cap_bpms,
        "latency_us": lat_us,
        "semantics": semantics,
        "source": f"sku_link:{source_tier}" + ("+explicit_rate" if kv_transfer_bw_gbps is not None else ""),
        "tier": source_tier,
        "same_domain": same_domain,
        "switch_capacity_bytes_per_ms": min(sw_vals) if sw_vals else None,
        "link": chosen_tier[5],
        "p_link": p_tier[5] if p_tier is not None else chosen_tier[5],
        "d_link": d_tier[5] if d_tier is not None else chosen_tier[5],
    }


def _validate_pd_transfer_ingress(
    deployment: str, mode: str | None, *, bandwidth_gbps: float | None,
    bandwidth_bytes_per_s: float | None, has_pool_options: bool,
) -> tuple[str | None, float | None]:
    if bandwidth_gbps is not None and bandwidth_bytes_per_s is not None:
        raise ModelingError("conflicting_kv_transfer_bandwidth_overrides")
    mode = str(mode or "auto").strip().lower()
    if mode in {"off", "direct_hbm"}:
        mode = "direct_blocking_d2d"
    if mode not in VALID_PD_TRANSFER_MODES | {"auto"}:
        raise ModelingError(f"invalid_pd_transfer_mode:{mode}")
    if deployment != "pd_disaggregated":
        if mode != "auto" or bandwidth_gbps is not None or bandwidth_bytes_per_s is not None or has_pool_options:
            raise ModelingError(f"pd_transfer_options_require_disaggregated_deployment:{deployment}")
        return None, None
    if mode == "auto":
        mode = "pooled_dram_ssd" if has_pool_options else "direct_blocking_d2d"
    if mode != "direct_blocking_d2d":
        raise UnmodeledCapabilityError(
            capability=mode, entry="solve", code="SIM_CAPABILITY_GAP_V021",
            message=f"coupled_transfer_mode_unavailable:{mode}", affected_results=("pd_handoff",),
        )
    if has_pool_options:
        raise ModelingError("direct_d2d_rejects_pool_options")
    rate = bandwidth_gbps
    if bandwidth_bytes_per_s is not None:
        rate = check_pos_float("kv_transfer_bytes_per_s", bandwidth_bytes_per_s) / BYTES_PER_S_PER_GBPS
    if rate is not None:
        rate = check_pos_float("kv_transfer_bw_gbps", rate)
    return mode, rate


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
    mode = str(pd_transfer_mode).strip().lower()
    if mode not in VALID_PD_TRANSFER_MODES:
        raise ModelingError(f"invalid_pd_transfer_mode:{pd_transfer_mode}")
    ssd_r = float(pool_ssd_ratio)
    hit_r = float(pool_prefix_hit_ratio)
    if not (0.0 <= ssd_r <= 1.0) or not (0.0 <= hit_r <= 1.0):
        raise ModelingError(f"invalid_pool_ratios:ssd={ssd_r},prefix_hit={hit_r}")
    if mode != "pooled_dram_ssd" and (ssd_r > 0.0 or hit_r > 0.0):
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
    return prompt, output, ttft, tpot, mode, dram_r, ssd_r, hit_r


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
    budget = int(parsed.runtime.max_num_batched_tokens or 0)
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


def _single_die_decode_tps(row: Mapping[str, JsonTree]) -> float:
    """Return decode-step single-die throughput (``1e6 / us_per_tok_die``) for Iso-SLA ranking."""
    if not row.get("feasible"):
        return 0.0
    dec_tps = _number(row.get("decode_tps_per_die", 0.0) or 0.0)
    if dec_tps > 0.0:
        return dec_tps
    us_per_tok = _number(row.get("us_per_tok_die", 0.0) or 0.0)
    if us_per_tok > 0.0:
        return US_PER_SECOND / us_per_tok
    if _number(row.get("decode_step_ms", 0.0) or 0.0) > 0.0:
        return 0.0
    return _number(row.get("e2e_tps_per_die", 0.0) or 0.0)


def _mark_pd_pareto(
    rows: list[dict[str, JsonTree]],
    *,
    metric_fn: Callable[[Mapping[str, JsonTree]], float] | None = None,
) -> list[dict[str, JsonTree]]:
    from itertools import groupby

    val_fn = metric_fn or (lambda row: _number(row["sustainable_tps"]))

    def used(row: Mapping[str, JsonTree]) -> int:
        return _integer(row["used_dies"])
    feasible = sorted((row for row in rows if row["feasible"]), key=used)
    for row in rows:
        row["pareto_optimal"] = False
    prior_best = -math.inf
    for _, group in groupby(feasible, used):
        peers = [(row, float(val_fn(row))) for row in group]
        local_best = max(value for _, value in peers)
        for row, value in peers:
            row["pareto_optimal"] = prior_best < value - PARETO_EPS and local_best <= value + PARETO_EPS
        prior_best = max(prior_best, local_best)
    return [row for row in rows if row["pareto_optimal"]]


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
class _SweepBudget:
    deadline: Deadline | None
    heartbeat: SimHeartbeatEmitter

    def map(
        self, pool: BoundedMapPool, worker: Callable[[_TaskT], _ResultT], tasks: Sequence[_TaskT],
        coverage: Mapping[str, int], *, exact: bool = True, on_result: Callable[[int, _ResultT], None] | None = None,
    ) -> tuple[_ResultT | None, ...]:
        completed: dict[int, _ResultT] = {}
        total = coverage.get("total_replay_candidates") or coverage["total_candidates"]
        workers = min(pool.effective_workers, len(tasks))
        previous = coverage["exact_evaluated"]
        self.heartbeat.update(previous, total, workers)

        def record(index: int, result: _ResultT | _DeadlineResult) -> None:
            if not isinstance(result, _DeadlineResult):
                completed[index] = result
                if on_result is not None:
                    on_result(index, result)
                if exact:
                    self.heartbeat.update(previous + len(completed), total, workers)

        run: Callable[[_TaskT], _ResultT | _DeadlineResult] = worker
        if self.deadline is not None:
            run = partial(_run_with_sweep_deadline, worker=worker, deadline_monotonic=self.deadline.deadline_monotonic)
        pool.map_ordered(run, tasks, deadline=self.deadline,
                         allow_partial_on_deadline=self.deadline is not None, on_item_complete=record)
        return tuple(completed.get(index) for index in range(len(tasks)))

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


def _replicate_endpoint(case: CaseSpec, instances: int) -> CaseSpec:
    if instances == 1:
        return case
    parallel = case.runtime.parallel
    if parallel.rank_table.present or not case.machine.homogeneous:
        raise ModelingError("pd_replay_explicit_fleet_placement_required")
    parallel = ParallelSpec.from_mapping({**parallel.to_dict(), "dp": parallel.dp * instances})
    machine = materialize_machine_for_devices(case, case, parallel.world_size)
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


def _tail_blocks(rows: Sequence[Mapping[str, JsonTree]]) -> Sequence[Sequence[Mapping[str, JsonTree]]]:
    """Keep overlapping requests and dependent sessions in the same busy block."""
    if not all("arrival_ms" in row for row in rows):
        return tuple((row,) for row in rows)
    chain_ends: dict[int, float] = {}
    for row in rows:
        if chain := _integer(row.get("chain_id")):
            finish = row.get("finish_ms")
            chain_ends[chain] = max(chain_ends.get(chain, -math.inf), math.inf if finish is None else _number(finish))
    blocks: list[list[Mapping[str, JsonTree]]] = []
    end = -math.inf
    def arrival(row: Mapping[str, JsonTree]) -> float:
        return _number(row["arrival_ms"])

    for row in sorted(rows, key=arrival):
        if _number(row["arrival_ms"]) >= end:
            blocks.append([])
        blocks[-1].append(row)
        finish = row.get("finish_ms")
        end = max(end, math.inf if finish is None else _number(finish), chain_ends.get(_integer(row.get("chain_id")), -math.inf))
    return blocks


def _replay_dimension(
    rows: Sequence[Mapping[str, JsonTree]], key: str, metric: SlaMetric,
    quantile: float | None, limit: float | None,
) -> SlaDimensionReceipt:
    def value(row: Mapping[str, JsonTree]) -> float | None:
        sample = row.get(key)
        return _number(sample) if sample is not None and math.isfinite(_number(sample)) else None

    verdict: SlaVerdict
    tail: TailStatus
    applicable_rows = [row for row in rows if key == "ttft_ms" or _integer(row["output_tokens"]) > 1]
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
                                  if key == "ttft_ms" or _integer(row["output_tokens"]) > 1) for block in blocks]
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
        "sojourn" if key == "ttft_ms" else "step_latency", EMPTY_SLOT if target is None else Slot.of(target), Metric.unobserved() if observed is None else Metric.present(observed), verdict,
        sample_count, float(effective_count), Metric.unobserved(), tail, "coupled_ordered_serving_replay",
        applicable=bool(sample_count),
        proof_status="certified" if tail == "certified" else "observed" if verdict in {"PASS", "FAIL"} else "unresolved",
    )


def _prepare_pd_replay(
    task: _PDReplayTask, binding_resolver: _DeploymentBindingResolver | None = None, *, b_vram: int | None = None,
) -> _PDReplayTask:
    p, d = _replicate_endpoint(task.prefill, task.prefill_instances), _replicate_endpoint(task.decode, task.decode_instances)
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
        rpn = min(
            machine.ranks_per_node if _ranks_per_node_explicit(machine)
            else machine.physical_ranks_per_node
            for machine in (p.machine, d.machine)
        )
        nodes = tuple((rank, index // rpn) for index, rank in enumerate((*p_ranks, *d_ranks)))
    else:
        nodes = tuple((rank, die.node) for ranks, case in ((p_ranks, p), (d_ranks, d))
                      for rank, die in zip(ranks, case.machine.dies, strict=True))
    fabric = _resolve_pd_link_bandwidth(p, d, total_dies=len(p_ranks) + len(d_ranks),
                                        kv_transfer_bw_gbps=task.bandwidth_gbps,
                                        same_domain=len({node for _, node in nodes}) == 1)
    rank_endpoints = []
    for case, shift, selected in ((p, 0, fabric["p_link"]), (d, offset, fabric["d_link"])):
        if selected is None:
            continue
        endpoint_ids = dict(selected.endpoint_ids)
        for die in case.machine.dies:
            rate = selected.endpoint_capacity_bytes_per_ms(die.rank)
            endpoint = endpoint_ids.get(die.rank)
            if rate.present or endpoint is not None:
                rank_endpoints.append((die.rank + shift, _slot_value(rate), endpoint))
    link = fabric["link"]
    raw_switch_capacity = fabric["switch_capacity_bytes_per_ms"]
    switch_capacity = Slot.of(raw_switch_capacity) if raw_switch_capacity is not None else Slot()
    if link is None:
        channel = dict(dict(p.machine.transfer_channels)[fabric["tier"]])
        link = Link(
            fabric["tier"], fabric["bw_bytes_per_ms"], (0, 1), fabric["latency_us"],
            channel=fabric["tier"], semantics=fabric["semantics"],
            switch_capacity_bytes_per_ms=switch_capacity,
            protocol=str(channel["protocol"]),
        )
    else:
        link = link.for_pd_connector(
            capacity_bytes_per_ms=fabric["bw_bytes_per_ms"],
            latency_us=max(link.latency_us, fabric["latency_us"] - link.additional_switch_propagation_us),
            switch_capacity_bytes_per_ms=switch_capacity,
        )
    protocol = (
        KvTransferProtocol.UB_DIRECT if link.protocol.upper().startswith("UB")
        else KvTransferProtocol.HCCS_DIRECT if fabric["same_domain"] else KvTransferProtocol.ROCE_RDMA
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
                             nodes, tuple(rank_endpoints), link, fabric["source"])
    return replace(task, prefill=p, decode=d, bindings=tuple(resolved), placement=placement, b_vram=b_vram)


def _evaluate_case_step_via_frontend(case: CaseSpec, step: StepRequest) -> EvaluatedOriginReceipt:
    """Compile and evaluate a ``(CaseSpec, StepRequest)`` via clean-sheet ``sim.resolve`` + ``sim.frontend``."""
    from mindie_agent.sim.frontend import admit_and_compile_step
    from mindie_agent.sim.resolve import resolve_scenario, resolve_step
    from mindie_agent.sim.spec import (
        UNSET,
        DecodeRequest,
        DenoiseRequest,
        ExpertOverrides,
        HardwareTarget,
        OptimizationSpec,
        ParallelSpec,
        PrefillRequest,
        RuntimeEnv,
        SimulationSpec,
        StepWorkloadRequest,
        WorkloadSpec,
    )
    from mindie_agent.sim.spec.types import AdmissionTier, GraphCaptureMode

    par = case.runtime.parallel
    dcp = par.dcp if par.dcp > 1 else par.cp
    sku = case.machine.sku or case.machine.name
    num_devices = max(1, len(case.machine.dies))
    quant_val = case.model.quant.value.name if case.model.quant.present and case.model.quant.value.name else UNSET
    kv_dt = case.model.quant.value.kv_dtype if case.model.quant.present and case.model.quant.value.kv_dtype else UNSET
    raw_cap = case.runtime.graph_capture_mode
    cap_mode: GraphCaptureMode | None = (
        "eager" if case.runtime.stack_context.raw_eager or raw_cap == "none"
        else "piecewise" if raw_cap == "piecewise"
        else "full_and_piecewise" if raw_cap == "full_and_piecewise"
        else "full" if raw_cap == "full"
        else None
    )
    from mindie_agent.sim.catalog.loading import load_model as _load_catalog_model

    cat_model = _load_catalog_model(case.model.name)
    layers_override = case.model.layers if case.model.layers != cat_model.layers else UNSET
    experts_override = (
        case.model.num_experts
        if case.model.num_experts > 0 and case.model.num_experts != cat_model.num_experts else UNSET
    )
    topk_override = (
        case.model.top_k
        if case.model.top_k > 0 and case.model.top_k != cat_model.top_k else UNSET
    )
    has_expert_override = any(v is not UNSET for v in (layers_override, experts_override, topk_override))
    is_cert = (
        not has_expert_override
        and step.admission_mode is SimulationAdmissionMode.CERTIFIED_SHIPPING
        and case.runtime.admission.stage_e_admission_mode == SimulationAdmissionMode.CERTIFIED_SHIPPING.value
    )
    tier: AdmissionTier = "certified_shipping" if is_cert else "structural_probe"
    seqs = (
        len(step.requests) if step.requests
        else (step.sequences if isinstance(step.sequences, int) else sum(step.sequences))
    )
    bs = max(1, seqs)
    req_tokens = max((v.q_len for v in step.requests), default=step.tokens)
    req_ctx = max((v.context for v in step.requests), default=step.context)
    prompt_len = max(1, req_tokens if step.phase == "prefill" else req_ctx)
    spec = SimulationSpec(
        model=case.model.name,
        hardware=HardwareTarget(sku=sku, num_devices=num_devices),
        parallel=ParallelSpec(
            tp=par.tp, dp=par.dp, ep=par.ep, pp=par.pp, pcp=par.pcp, dcp=dcp,
            sp=True if "sequence_parallel" in case.runtime.kernels else UNSET,
            pp_layer_partition=case.runtime.pp_layer_partition.value if case.runtime.pp_layer_partition.present else UNSET,
        ),
        env=RuntimeEnv(stack=case.runtime.stack_impl if case.runtime.stack_impl else UNSET),
        opt=OptimizationSpec(
            quant=quant_val,
            kv_cache_dtype=kv_dt,
            graph_capture=cap_mode if cap_mode is not None else UNSET,
            multistream_shared_expert=case.runtime.multistream_overlap_shared_expert,
        ),
        workload=WorkloadSpec(
            prompt_tokens=prompt_len,
            concurrency=bs,
            max_num_seqs=max(bs, case.runtime.max_num_seqs),
            max_num_batched_tokens=max(prompt_len * bs, case.runtime.max_num_batched_tokens),
            max_model_len=max(prompt_len + req_tokens + 64, case.runtime.max_model_len),
        ),
        expert=ExpertOverrides(
            layers=layers_override,
            n_routed_experts=experts_override,
            num_experts_per_tok=topk_override,
        ),
        admission_tier=tier,
    )
    scenario = resolve_scenario(spec, enforce_production_admission=is_cert)
    workload_req: StepWorkloadRequest
    if step.phase == "prefill":
        workload_req = PrefillRequest(bs=bs, prompt_len=max(1, req_tokens), prefix_len=max(0, req_ctx))
    elif step.phase == "denoise_step":
        workload_req = DenoiseRequest(bs=bs, latent_tokens=max(1, req_tokens))
    else:
        workload_req = DecodeRequest(bs=bs, ctx=max(1, req_ctx))
    resolved = resolve_step(scenario, workload_req)
    compiled = admit_and_compile_step(resolved, evaluate=True)
    return compiled.evaluated_origin.value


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
    work: dict[ResourceKey, Fraction] = {}
    for block in blocks:
        if block.states[0] != state:
            raise ModelingError("pd_decode_block_entry_mismatch")
        steps = min(count, block.count)
        prefix = block.prefix(steps)
        state = prefix.state
        elapsed += prefix.elapsed
        for resource, amount in prefix.work:
            work[resource] = work.get(resource, Fraction(0)) + amount
        count -= steps
        if count == 0:
            return state, tuple(work.items()), elapsed
    raise ModelingError("pd_decode_prefix_out_of_range")


def _isolated_decode_evaluator(
    declaration: Mapping[str, JsonTree], task: _PDReplayTask, placement: _PDPlacement,
) -> dict[str, JsonTree]:
    """Replay INV-PD-DECODE-SUM and INV-PD-DECODE-SUM-STATEFUL on the shared clock.

    Each decode step observes the scheduler's current context and the engine's
    resident state. Commit and release advance that state before the next step.
    """
    def admit(case: CaseSpec, plans: Mapping[int, IterationPlan]) -> None:
        views = tuple(view for plan in plans.values() for view in plan.requests if not view.padding)
        if not views:
            return
        phase = views[0].phase
        req_phase: Literal["prefill", "decode"] = "prefill" if phase == "prefill" else "decode"
        step_req = StepRequest(
            req_phase,
            max(1, max(v.q_len for v in views)),
            max(0, max(v.context for v in views)),
            sequences=len(views),
            scope="model",
            requests=views,
            admission_mode=_deployment_admission_mode(case),
        )
        _evaluate_case_step_via_frontend(case, step_req)

    replay = CanonicalOriginSpine.predict_pd(
        declaration, admit_iteration=admit, trace_limit=0, event_limit=0, first_token_boundary=task.first_token_boundary,
        rank_nodes=placement.rank_nodes, max_concurrency=task.max_concurrency,
        evaluate_isolated_prefill=_evaluate_isolated_prefill, rank_endpoints=placement.rank_endpoints,
    )
    # Project connector rank keys to the string keys used by sweep reports.
    return {key: _wire(value) for key, value in replay.items()}


def _case_to_pd_dict(case: CaseSpec) -> dict[str, JsonTree]:
    return {
        "machine": plain_json_object(case.machine.to_dict()),
        "model": plain_json_object(case.model.to_dict()),
        "workload": case.workload.to_dict(),
        "runtime": _software_json(case.runtime),
        "slo": plain_json_object(case.slo.to_dict()),
    }


def _run_pd_replay(task: _PDReplayTask) -> dict[str, JsonTree]:
    if task.placement is None:
        task = _prepare_pd_replay(task)
    p, d = task.prefill, task.decode
    placement = task.placement
    assert placement is not None
    p_used, d_used = placement.prefill.num_devices, placement.decode.num_devices
    used = p_used + d_used
    row: dict[str, JsonTree] = {
        "deployment_mode": "pd_disaggregated", "pd_transfer_mode": task.mode,
        "pd_ratio": f"{task.prefill_instances}P:{task.decode_instances}D",
        "n_prefill": task.prefill_instances, "n_decode": task.decode_instances,
        "prefill_instances": task.prefill_instances, "decode_instances": task.decode_instances,
        "prefill_parallel": placement.prefill_per_instance.to_dict(),
        "decode_parallel": placement.decode_per_instance.to_dict(),
        "pd_die_split": f"{p_used}P:{d_used}D",
        "prefill_pool": _legacy_record(placement.prefill), "decode_pool": _legacy_record(placement.decode),
        "placement_sha256": canonical_sha256((
            project_json(placement.prefill), project_json(placement.decode), placement.rank_nodes,
        )),
        "max_concurrency": task.max_concurrency, "b_vram_max": task.b_vram,
        "prefill_dies": p_used, "decode_dies": d_used,
        "prefill_used_dies": p_used, "decode_used_dies": d_used,
        "used_dies": used, "allocated_dies": task.allocated_dies, "idle_dies": task.allocated_dies - used,
        "configured_max_num_seqs": d.runtime.max_num_seqs,

        "mtp_proposal_tokens": resolve_speculative_proposals(d.runtime, phase="decode"),
        "metrics_boundary": "coupled_ordered_serving_replay",
        "resolved_deployment_bindings": [_legacy_record(binding) for binding in task.bindings],
        "decode_only_tps_per_decode_die": task.decode_only_tps_per_decode_die,
        "goodput_cluster_tps": 0.0, "goodput_tps_per_allocated_die": 0.0,
        "goodput_tps_per_used_die": 0.0, "goodput_tps_per_node": 0.0,
        "feasible": False,
    }
    link = placement.link
    row.update(kv_transfer_bw_gbps=link.capacity_bytes_per_ms / BYTES_PER_MS_PER_GBPS,
               kv_transfer_bytes_per_s=link.capacity_bytes_per_ms * MS_PER_S,
               kv_link_source=placement.link_source, kv_link_protocol=link.protocol,
               plan_sha256=canonical_sha256(task.bindings))
    for endpoint in (p, d):
        valid, reason = validate_dcp_codomain(endpoint.model, endpoint.runtime.parallel, runtime=Slot.of(endpoint.runtime))
        if not valid:
            return {**row, "sla_verdict": "FAIL", "infeasible_reason": reason.value}
    try:
        p_raw, d_raw = _case_to_pd_dict(p), _case_to_pd_dict(d)
        connector = {"link": _wire(link.to_dict())}
        workload = {"requests": [request.to_dict() for request in task.requests]}
        replay = _isolated_decode_evaluator({
            **p_raw, "workload": workload, "connector": connector,
            "pools": {
                "prefill": {"machine": p_raw["machine"], "runtime": p_raw["runtime"], "slo": {
                    "ttft_ms": task.ttft_ms if math.isfinite(task.ttft_ms) else None,
                }},
                "decode": {"machine": d_raw["machine"], "runtime": d_raw["runtime"], "slo": {
                    "tpot_ms": task.tpot_ms if math.isfinite(task.tpot_ms) else None,
                }},
            },
        }, task, placement)
    except UnmodeledCapabilityError as exc:
        return {**row, "sla_verdict": "UNRESOLVED", "capability_gap": _wire(exc.gap),
                "infeasible_reason": exc.code, "tail_status": "unresolved_tail"}
    except ModelingError as exc:
        return {**row, "sla_verdict": "UNRESOLVED", "tail_status": "unresolved_tail", "infeasible_reason": str(exc)}
    metrics = _record(replay["metrics"])
    requests = tuple(_record(request) for request in _array(replay["requests"]))
    execution = _record(replay["execution"])
    slo_metrics = _record(metrics["slo"])
    chains = {request.request_id: request.chain_id for request in task.requests if request.chain_id}
    evidence: list[dict[str, JsonTree]] = [dict(row) | {"chain_id": chains.get(str(row["request_id"]))} for row in requests]
    dimensions = (
        _replay_dimension(evidence, "ttft_ms", "ttft_ms", task.quantile, task.ttft_ms),
        _replay_dimension(evidence, "tpot_ms", "tpot_ms", task.quantile, task.tpot_ms),
        _replay_dimension(evidence, "first_decode_itl_ms", "step_latency_ms", task.quantile, task.itl_ms),
    )
    ttft, tpot, itl = (
        item.observed.value if item.observed.status == "present" else None for item in dimensions
    )
    decode_basis = execution["decode_replay_basis"]
    statuses = {item.status for item in dimensions}
    verdict = "FAIL" if "FAIL" in statuses else "UNRESOLVED" if "UNRESOLVED" in statuses else "PASS"
    if replay["status"] != "modeled" and verdict != "FAIL":
        verdict = "UNRESOLVED"
    service_window_ms = _number(metrics["makespan_ms"])
    service_window_s = service_window_ms / MS_PER_S
    if service_window_s <= 0:
        return {**row, "sla_verdict": "UNRESOLVED", "tail_status": "unresolved_tail",
                "infeasible_reason": "pd_no_completed_service_window"}
    completed_tokens = sum(_integer(row["generated_tokens"]) for row in requests if row["status"] == "served")
    delivered = completed_tokens / service_window_s
    failed = tuple(item.metric for item in dimensions if item.status == "FAIL")
    limit = {"ttft_ms": "ttft_sla", "tpot_ms": "tpot_sla", "step_latency_ms": "first_itl_sla"}
    limiting = limit[failed[0]] if failed else ("pd_replay_incomplete" if verdict == "UNRESOLVED" else None)
    passing = _number(slo_metrics["goodput_tps"] or 0.0) if slo_metrics["limits"] else delivered
    if task.decode_only_tps_per_decode_die is not None:
        passing = min(passing, d_used * task.decode_only_tps_per_decode_die)
    goodput = min(delivered, passing) if verdict == "PASS" else 0.0
    nodes = max(1, math.ceil(task.allocated_dies / max(p.machine.ranks_per_node, d.machine.ranks_per_node)))
    tails = {dimension.tail_status for dimension in dimensions}
    tail_status = ("unresolved_tail" if "unresolved_tail" in tails or verdict == "UNRESOLVED"
                   else "certified" if "certified" in tails else "not_applicable")
    return {**row, "sla_verdict": verdict, "limiting_constraint": limiting,
            "failed_sla_dimensions": failed,
            "first_token_boundary": task.first_token_boundary,
            "prefill_replay_basis": execution["prefill_replay_basis"],
            "decode_replay_basis": decode_basis,
            "pd_handoffs": execution["pd_handoffs"], "pd_connector": execution["connector"],
            "serving_window_ms": service_window_ms, "offered_rps": task.arrival_rps,
            "input_tps": sum(_integer(row["prompt_tokens"]) for row in requests if row["status"] == "served") / service_window_s,
            "serving_output_tps_per_die": delivered / task.allocated_dies,
            "replay_completed_requests": metrics["served_requests"],
            "replay_completed_output_tokens": completed_tokens,
            "replay_peak_active_requests": execution["peak_active_requests"],
            "replay_peak_batch_per_dp": execution["peak_batch_per_dp"],
            "b_feasible": _record(execution["peak_batch_per_dp"])["decode"],
            "replay_max_queue_wait_ms": max((_number(row["admission_ms"]) - _number(row["arrival_ms"])
                                             for row in requests if row["admission_ms"] is not None), default=None),
            "observed_request_rps": metrics["request_tps"], "observed_output_tps": delivered, "sla_dimensions": [_wire(item) for item in dimensions],
            "tail_status": tail_status if task.quantile is not None else "not_applicable",
            "replay_request_count": len(requests), "qps": _number(metrics["request_tps"] or 0.0),
            "sustainable_rps": None, "sustainable_tps": None, "sustainable_tps_per_die": None,
            "e2e_total_tps": delivered, "e2e_tps_per_die": goodput / task.allocated_dies,
            "goodput_cluster_tps": goodput, "goodput_tps_per_allocated_die": goodput / task.allocated_dies,
            "goodput_tps_per_used_die": goodput / used, "goodput_tps_per_node": goodput / nodes,
            "decode_tps_per_die": task.decode_only_tps_per_decode_die or 0.0,
            "ttft_ms": ttft, "effective_ttft_ms": ttft, "effective_tpot_ms": tpot,
            "first_decode_itl_ms": itl, "handoff_bytes": execution["handoff_bytes"],
            "feasible": verdict == "PASS", "infeasible_reason": limiting}


def _pd_replay_worker(task: _PDReplayTask) -> dict[str, JsonTree]:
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
            chain, previous = session_state.get(sample.session_id, (len(session_state) + 1, sample.arrival_ms))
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
    if first_token_boundary not in ("prefill_commit", "post_handoff_commit"):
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
    frontier = _mark_pd_pareto(rows, metric_fn=lambda row: _number(row["goodput_tps_per_allocated_die"]))
    best = max(frontier, key=_rank_single_pool_row, default=None)
    return _public_report({"schema": "mindie-sim.pd-sweep/1", "total_dies": total, "prompt_tokens": prompt,
            "output_tokens": output, "decode_context": prompt, "first_token_boundary": first_token_boundary,
            "ttft_sla_ms": ttft if math.isfinite(ttft) else None, "tpot_sla_ms": tpot,
            "arrival_rps": arrival_rps, "pd_transfer_mode": mode, "candidates": rows, "ratios": rows,
            "pareto_frontier": frontier, "best_configuration": best,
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


def _candidate_dedup_key(cand: Mapping[str, int]) -> tuple[int, ...]:
    """Deduplication key preserving every global and local projection axis."""
    return (
        int(cand["dp"]), int(cand["tp"]), int(cand["ep"]),
        int(cand["pp"]), int(cand["pcp"]), int(cand["dcp"]),
    )


def _resolve_pd_prefill_speculative_k(
    model_id: str,
    model_spec: ModelSpec | None,
    *,
    decode_mtp_tokens: int,
    hw_family: str,
) -> int:
    """Resolve Prefill speculative proposal count strictly from structural model contracts."""
    del model_id, hw_family
    k_decode = max(0, int(decode_mtp_tokens))
    if k_decode <= 0:
        return 0
    from mindie_agent.sim.catalog.cache_pools import LINEAR_ATTENTION_KINDS

    layer_plans = model_spec.layer_plans if model_spec is not None else ()
    has_linear_attn = any(
        str(lp.attention or "").strip().lower() in LINEAR_ATTENTION_KINDS
        for lp in layer_plans
    )
    aux = _slot_value(model_spec.auxiliary) if model_spec is not None else None
    has_paired_draft = aux is not None and aux.dspark.present
    if has_linear_attn or has_paired_draft:
        return k_decode
    return _PREFILL_SPECULATIVE_SEED_K


def _sync_derived_runtime_limits(
    raw_case: Mapping[str, JsonTree],
    *,
    max_num_seqs: int,
    mtp_n: int,
    role: str,
) -> dict[str, JsonTree]:
    """Update sequence ceiling, token budget, and capture buckets from physical admission."""
    updated = dict(raw_case)
    rt = dict(_record_or_empty(updated.get("runtime")))
    eff_seqs = max(1, int(max_num_seqs))
    verify_width = 1 + max(0, int(mtp_n))
    rt["max_num_seqs"] = eff_seqs
    min_tokens = eff_seqs * verify_width
    cur_batched = _integer(rt.get("max_num_batched_tokens") or 0)
    if role == "pd_decode":
        rt["max_num_batched_tokens"] = max(cur_batched, min_tokens) if cur_batched > 0 else min_tokens
    elif cur_batched > 0:
        rt["max_num_batched_tokens"] = max(cur_batched, min_tokens)
    # Capture domains are already declared by composition. Resizing the admission
    # limit leaves those deployment policy buckets intact.
    updated["runtime"] = rt
    return updated


_DENSE_KV_ATTENTION_KINDS = frozenset({"gqa", "mla"})
_SOLVE_COMPOSE_CACHE_MAX = 32
_PARALLEL_ADMIT_MIN_CANDS = 4
_ANCHOR_WAVE_UB_RATIO = 0.5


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
    if any(float(val or 0.0) > 0.0 for val in (mem.offload or {}).values()):
        return out
    from mindie_agent.sim.catalog.cache import layer_cache_components, layer_stage_map
    from mindie_agent.sim.catalog.cache_pools import LINEAR_ATTENTION_KINDS
    from mindie_agent.sim.catalog.context_parallel import cp_interleave

    par = parsed.runtime.parallel
    smap = layer_stage_map(parsed.model, par, parsed.runtime.pp_layer_partition.value_or(()))
    interleave = cp_interleave(Slot.of(parsed.runtime))
    pcp_div = float(max(1, int(par.pcp or 1)))
    for lp in parsed.model.layer_plans:
        st = smap[lp.index] if lp.index < len(smap) else pp_stages - 1
        if lp.attention in LINEAR_ATTENTION_KINDS:
            comps = layer_cache_components(
                parsed.model, lp, par, seq_ctx, capacity_padded=False,
                interleave=interleave, runtime=Slot.of(parsed.runtime), query_tokens=Slot.of(1), phase="decode",
            )
            out[st] += float(comps.get("recurrent_state", 0.0)) + float(comps.get("conv_state", 0.0))
            continue
        if (lp.attention not in _DENSE_KV_ATTENTION_KINDS
                or lp.cache_kind != "dense"
                or 0 <= int(lp.kv_owner_layer_id) < lp.index):
            continue
        topk = int(lp.index_topk or 0)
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
                out[st] += float(idx_comps.get("index_k", 0.0)) / pcp_div
            if topk > 0:
                tk_comps = layer_cache_components(
                    parsed.model, lp, par, min(seq_ctx, topk), capacity_padded=False,
                    interleave=interleave, runtime=Slot.of(parsed.runtime), query_tokens=Slot.of(1), phase="decode",
                )
                out[st] += (float(tk_comps.get("gqa_kv", 0.0)) + float(tk_comps.get("mla_kv", 0.0))) / pcp_div
        else:
            comps = layer_cache_components(
                parsed.model, lp, par, seq_ctx, capacity_padded=False,
                interleave=interleave, runtime=Slot.of(parsed.runtime), query_tokens=Slot.of(1), phase="decode",
            )
            out[st] += (float(comps.get("gqa_kv", 0.0)) + float(comps.get("mla_kv", 0.0))) / pcp_div
    return out


def _public_routed_expert_bytes_by_stage(parsed: CaseSpec, pp_stages: int) -> list[float]:
    """Compute per-stage routed MoE weight bytes strictly via public catalog weight contracts."""
    from mindie_agent.sim.catalog.cache import layer_stage_map
    from mindie_agent.sim.catalog.weight_terms import term_bytes
    from mindie_agent.sim.catalog.weights import layer_weight_terms
    from mindie_agent.sim.schema.model_types import QuantSpec

    par = parsed.runtime.parallel
    smap = layer_stage_map(parsed.model, par, parsed.runtime.pp_layer_partition.value_or(()))
    q_spec = _slot_value(parsed.model.quant) or QuantSpec("bf16")
    rpn = int(parsed.machine.ranks_per_node or 1)
    out = [0.0] * pp_stages
    for lp in parsed.model.layer_plans:
        if lp.ffn != "moe" or int(lp.num_experts) <= 0:
            continue
        st = smap[lp.index] if lp.index < len(smap) else pp_stages - 1
        for term in layer_weight_terms(lp, parsed.model):
            if "routed_expert" in str(term.category or ""):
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

    moe_plans = [lp for lp in parsed.model.layer_plans if lp.ffn == "moe" and int(lp.num_experts) > 0]
    routed_by_stage = _public_routed_expert_bytes_by_stage(parsed, pp_stages) if moe_plans else [0.0] * pp_stages
    use_routed_floor = bool(
        moe_plans
        and not parsed.runtime.routing
        and int(par.redundant_experts_per_rank or 0) == 0
        and not (mem.offload.get("expert_ddr_ratio") or 0.0) > 0.0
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
    if mem.vision_accounting == "full_checkpoint":
        _, v_delta = mem._resolve_vision_delta_by_stage("text_backbone")
        vision_stage = [max(0.0, -float(d)) for d in v_delta]
    engram_stage = [0.0] * pp_stages
    if not parsed.runtime.engram_cpu_offload and parsed.model.engram.present:
        from mindie_agent.sim.catalog.weight_terms import term_bytes
        from mindie_agent.sim.catalog.weights import engram_table_terms
        from mindie_agent.sim.schema.model_types import QuantSpec

        q_spec = _slot_value(parsed.model.quant) or QuantSpec("bf16")
        e_bytes = float(sum(
            term_bytes(t, q_spec, par, parsed.machine.ranks_per_node)
            for t in engram_table_terms(parsed.model)
        ))
        engram_stage = [e_bytes] * pp_stages
    vocab = int(parsed.model.vocab_size or 0)
    hidden = int(parsed.model.hidden_size or 0)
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


def _matches_pinned(cand: Mapping[str, int], pinned: Mapping[str, int]) -> bool:
    for axis, val in pinned.items():
        key = "dcp" if axis == "cp" else axis
        if int(cand.get(key, 1)) != int(val):
            return False
    return True


def _seed_from_profile_topo(
    rec_topo: Mapping[str, JsonTree] | None,
    role: str,
    *,
    max_dies: int,
    pinned: Mapping[str, int],
) -> dict[str, int] | None:
    if not isinstance(rec_topo, Mapping) or role not in rec_topo:
        return None
    raw = rec_topo[role]
    if not isinstance(raw, Mapping):
        return None
    cand = {
        "dp": _integer(raw.get("dp", 1)), "tp": _integer(raw.get("tp", 1)),
        "ep": _integer(raw.get("ep", 1)), "pp": _integer(raw.get("pp", 1)),
        "pcp": _integer(raw.get("pcp", 1)), "dcp": _integer(raw.get("dcp", raw.get("cp", 1))),
    }
    world = cand["dp"] * cand["tp"] * cand["pp"] * cand["pcp"]
    if world <= max_dies and _matches_pinned(cand, pinned):
        return cand
    return None


def _dcp_choices_for_candidate(
    model_spec: ModelSpec | None,
    *,
    tp: int,
    pcp: int,
    prompt_tokens: int,
    pinned: Mapping[str, int],
) -> tuple[int, ...]:
    """Derive legal DCP widths strictly from physical model/parallel contracts (zero heuristics)."""
    del prompt_tokens
    if "dcp" in pinned:
        return (int(pinned["dcp"]),)
    if "cp" in pinned:
        return (int(pinned["cp"]),)
    if model_spec is None:
        return (1,)
    legal = legal_dcp_values(model_spec, tp=int(tp), pcp=int(pcp))
    return legal if legal else (1,)


def _linear_state_heads_divisible_by_tp(model_spec: ModelSpec | None, tp: int) -> bool:
    """True when every GDN/KDA linear-attention layer has ``linear_state_heads % tp == 0``."""
    tp_i = max(1, int(tp))
    for plan in model_spec.layer_plans if model_spec is not None else ():
        if plan.attention in {"gdn", "kda"}:
            linear_heads = int(
                plan.linear_value_heads
                or plan.linear_heads
                or 1
            )
            if linear_heads % tp_i != 0:
                return False
    return True


def _attention_heads_compatible_with_tp(model_spec: ModelSpec | None, tp: int) -> bool:
    """True when every attention layer satisfies linear, Q-head, and KV-head divisibility."""
    tp_i = max(1, int(tp))
    if tp_i <= 1 or model_spec is None:
        return True
    if not _linear_state_heads_divisible_by_tp(model_spec, tp_i):
        return False
    for plan in model_spec.layer_plans if model_spec is not None else ():
        attn = str(plan.attention or "")
        if attn not in _DENSE_KV_ATTENTION_KINDS:
            continue
        q_heads = int(plan.num_heads or model_spec.num_heads or 0)
        if q_heads > 0 and q_heads % tp_i != 0:
            return False
        if attn == "gqa":
            kv_heads = int(plan.num_kv_heads or model_spec.num_kv_heads or 0)
            if kv_heads > 0 and kv_heads % tp_i != 0 and tp_i % kv_heads != 0:
                return False
    return True


def _dp_choices_for_candidate(max_dies: int, unit: int, *, widths: Sequence[int], pinned: Mapping[str, int]) -> tuple[int, ...]:
    if "dp" in pinned:
        return (int(pinned["dp"]),)
    max_dp = max_dies // unit
    return tuple({width: None for width in (max_dp, *(w for w in reversed(widths) if w <= max_dp), 1)}) if max_dp >= 1 else ()


def _ep_choices_for_candidate(group_width: int, *, is_moe: bool, pinned: Mapping[str, int]) -> tuple[int, ...]:
    if not is_moe:
        return (1,)
    if "ep" in pinned:
        return (int(pinned["ep"]),)
    width = max(1, int(group_width))
    return tuple(d for d in range(width, 0, -1) if width % d == 0)


def _append_legal_topology_candidate(
    out: list[dict[str, int]], seen: set[tuple[int, ...]], cand: dict[str, int], *,
    max_dies: int, is_moe: bool, layers: int, pinned: Mapping[str, int], model_spec: ModelSpec | None,
) -> None:
    dp, tp, pp, pcp, ep, dcp = cand["dp"], cand["tp"], cand["pp"], cand["pcp"], cand["ep"], cand["dcp"]
    world = dp * tp * pp * pcp
    if world <= 0 or world > max_dies or pp > layers or not _matches_pinned(cand, pinned):
        return
    if (not is_moe and ep != 1) or (is_moe and not (ep == 1 or (dp * tp * pcp) % ep == 0)):
        return
    if model_spec is not None and (
        ("tp" not in pinned and not _attention_heads_compatible_with_tp(model_spec, tp))
        or not validate_dcp_codomain(model_spec, ParallelSpec(dp=dp, tp=tp, ep=ep, pp=pp, pcp=pcp, cp=Slot.of(dcp)))[0]
    ):
        return
    key = _candidate_dedup_key(cand)
    if key not in seen:
        seen.add(key)
        out.append(cand)


def _emit_ep_dcp_for_candidate(
    add: Callable[[dict[str, int]], None], *, dp: int, tp: int, pp: int, pcp: int, is_moe: bool,
    dcp_choices: Sequence[int], pinned: Mapping[str, int],
) -> None:
    for ep in _ep_choices_for_candidate(dp * tp * pcp, is_moe=is_moe, pinned=pinned):
        for dcp in dcp_choices:
            add({"dp": dp, "tp": tp, "ep": ep, "pp": pp, "pcp": pcp, "dcp": dcp})


def _emit_grid_candidates(
    add: Callable[[dict[str, int]], None], *, max_dies: int, widths: Sequence[int], pp_vals: Sequence[int], pcp_vals: Sequence[int],
    tp_vals: Sequence[int], is_moe: bool, model_spec: ModelSpec | None, prompt_tokens: int,
    pinned: Mapping[str, int],
) -> None:
    for pp in pp_vals:
        for pcp in pcp_vals:
            for tp in tp_vals:
                unit = tp * pp * pcp
                if unit > max_dies:
                    continue
                dcp_choices = _dcp_choices_for_candidate(model_spec, tp=tp, pcp=pcp, prompt_tokens=prompt_tokens, pinned=pinned)
                for dp in _dp_choices_for_candidate(max_dies, unit, widths=widths, pinned=pinned):
                    if dp >= 1 and dp * unit <= max_dies:
                        _emit_ep_dcp_for_candidate(add, dp=dp, tp=tp, pp=pp, pcp=pcp, is_moe=is_moe, dcp_choices=dcp_choices, pinned=pinned)


def _build_colocated_candidates(
    *, num_devices: int, is_moe: bool, layers: int, rec_topo: Mapping[str, JsonTree] | None,
    pinned: Mapping[str, int], model_spec: ModelSpec | None = None, prompt_tokens: int = 0, role: str = "colocated",
) -> list[dict[str, int]]:
    out: list[dict[str, int]] = []
    seen: set[tuple[int, ...]] = set()
    def add(cand: dict[str, int]) -> None:
        return _append_legal_topology_candidate(out, seen, cand, max_dies=num_devices, is_moe=is_moe, layers=layers, pinned=pinned, model_spec=model_spec)
    if (seeded := _seed_from_profile_topo(rec_topo, role, max_dies=num_devices, pinned=pinned)):
        add(seeded)
    widths = _parallel_width_grid(num_devices)
    _emit_grid_candidates(
        add, max_dies=num_devices, widths=widths,
        pp_vals=(pinned["pp"],) if "pp" in pinned else (tuple(w for w in reversed(widths) if w <= layers) or (1,)),
        pcp_vals=(pinned["pcp"],) if "pcp" in pinned else (1,),
        tp_vals=(pinned["tp"],) if "tp" in pinned else widths,
        is_moe=is_moe, model_spec=model_spec, prompt_tokens=prompt_tokens,
        pinned=pinned,
    )
    return out


def _build_pd_stage_candidates(
    *, role: str, max_dies: int, is_moe: bool, layers: int, prompt_tokens: int,
    rec_topo: Mapping[str, JsonTree] | None, pinned: Mapping[str, int], model_spec: ModelSpec | None = None,
) -> list[dict[str, int]]:
    out: list[dict[str, int]] = []
    seen: set[tuple[int, ...]] = set()
    def add(cand: dict[str, int]) -> None:
        return _append_legal_topology_candidate(out, seen, cand, max_dies=max_dies, is_moe=is_moe, layers=layers, pinned=pinned, model_spec=model_spec)
    if (seeded := _seed_from_profile_topo(rec_topo, role, max_dies=max_dies, pinned=pinned)):
        add(seeded)
    widths = _parallel_width_grid(max_dies)
    pp_vals = (pinned["pp"],) if "pp" in pinned else (tuple(w for w in reversed(widths) if w <= layers) or (1,))
    tp_vals = (pinned["tp"],) if "tp" in pinned else widths
    if role == "pd_prefill":
        pcp_vals = (pinned["pcp"],) if "pcp" in pinned else (tuple(reversed(_PREFILL_PCP_WIDTHS)) if prompt_tokens >= PREFILL_PCP_MIN_PROMPT_TOKENS else (1,))
        _emit_grid_candidates(add, max_dies=max_dies, widths=widths, pp_vals=pp_vals, pcp_vals=pcp_vals, tp_vals=tp_vals, is_moe=is_moe, model_spec=model_spec, prompt_tokens=prompt_tokens, pinned=pinned)
        return out
    dp_widths, pcp = ((pinned["dp"],) if "dp" in pinned else (widths if is_moe else (1,))), int(pinned.get("pcp", 1))
    for pp in pp_vals:
        for dp in dp_widths:
            for tp in tp_vals:
                if dp * tp * pp * pcp <= max_dies:
                    dcp_choices = _dcp_choices_for_candidate(model_spec, tp=tp, pcp=pcp, prompt_tokens=prompt_tokens, pinned=pinned)
                    _emit_ep_dcp_for_candidate(add, dp=dp, tp=tp, pp=pp, pcp=pcp, is_moe=is_moe, dcp_choices=dcp_choices, pinned=pinned)
    return out


def _colocated_workspace_tokens(parsed: CaseSpec, prompt_tokens: int, decode_tokens: int = 1) -> int:
    return max(_prefill_workspace_tokens(parsed, prompt_tokens), decode_tokens)


def _colocated_infeasible_row(
    par: ParallelSpec,
    *,
    used_dies: int,
    mtp_tokens: int,
    reason: str | None,
    regime: str = REGIME_SLA_LATENCY_BOUND,
    dcp_ok: bool = True,
    dcp_reason: str | None = None,
    deployment_mode: str = "colocated",
    configured_max_num_seqs: int = 0,
    limiting_constraint: str = "",
) -> dict[str, JsonTree]:
    return {
        "deployment_mode": deployment_mode, "used_dies": used_dies, "parallel": par.to_dict(),
        "mtp_proposal_tokens": mtp_tokens,
        "ttft_ms": (None if deployment_mode == "pd_decode" else 0.0),
        "decode_step_ms": (None if deployment_mode == "pd_prefill" else 0.0),
        "effective_tpot_ms": (None if deployment_mode == "pd_prefill" else 0.0),
        "b_feasible": 0, "b_vram_max": 0,
        "configured_max_num_seqs": int(configured_max_num_seqs),
        "sustainable_rps": 0.0, "sustainable_tps": 0.0,
        "sustainable_tps_per_die": 0.0, "decode_tps_per_die": 0.0,
        "e2e_total_tps": 0.0, "e2e_tps_per_die": 0.0,
        "avg_accepted_tokens": 1.0, "n_tok_per_die": 0.0, "us_per_tok_die": 0.0,
        "unused_sla_slack_ms": 0.0, "operating_regime": regime,
        "limiting_constraint": str(limiting_constraint or reason or ""),
        "free_hbm_headroom_gib": 0.0,
        "dcp_codomain_valid": bool(dcp_ok), "dcp_codomain_reason": dcp_reason,
        "feasible": False, "infeasible_reason": reason,
    }


def _colocated_prefill_only_row(
    par: ParallelSpec, *, used_dies: int, mtp_tokens: int, p_step: float,
    output_tokens: int, feasible: bool, deployment_mode: str = "colocated",
    b_vram_max: int = 1, configured_max_num_seqs: int = 1,
    effective_prefill_tokens: int | None = None, prefix_hit_tokens: int = 0,
) -> dict[str, JsonTree]:
    rps = (par.dp * MS_PER_S) / max(p_step, PARETO_EPS) if feasible else 0.0
    e2e_tps = rps * float(output_tokens)
    e2e_per_die = e2e_tps / float(used_dies)
    is_pd_prefill = deployment_mode == "pd_prefill"
    row: dict[str, JsonTree] = {
        "deployment_mode": deployment_mode, "used_dies": used_dies, "parallel": par.to_dict(),
        "mtp_proposal_tokens": mtp_tokens, "ttft_ms": p_step,
        "decode_step_ms": (None if is_pd_prefill else 0.0),
        "effective_tpot_ms": None,
        "b_feasible": 1 if feasible else 0,
        "b_vram_max": int(b_vram_max),
        "configured_max_num_seqs": int(configured_max_num_seqs),
        "sustainable_rps": rps,
        "prefill_rps_per_die": (rps / float(used_dies)) if feasible else 0.0,
        "sustainable_tps": e2e_tps, "sustainable_tps_per_die": e2e_per_die,
        "decode_tps_per_die": 0.0, "e2e_total_tps": e2e_tps, "e2e_tps_per_die": e2e_per_die,
        "avg_accepted_tokens": 1.0, "n_tok_per_die": 0.0, "us_per_tok_die": 0.0,
        "unused_sla_slack_ms": 0.0, "operating_regime": REGIME_SLA_LATENCY_BOUND,
        "limiting_constraint": "ttft_sla",
        "free_hbm_headroom_gib": 0.0, "dcp_codomain_valid": True, "dcp_codomain_reason": None,
        "feasible": feasible, "infeasible_reason": None if feasible else "prefill_sla_or_oom",
    }
    if effective_prefill_tokens is not None:
        row["effective_prefill_tokens"] = int(effective_prefill_tokens)
        row["prefix_hit_tokens"] = max(0, int(prefix_hit_tokens))
    return row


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
    raw_case: Mapping[str, JsonTree],
    *,
    prompt_tokens: int,
    output_tokens: int,
    ttft_sla_ms: float,
    mtp_tokens: int,
    apply_target_envelope: bool = False,
    allow_unbound_formula: bool = True,
) -> dict[str, JsonTree]:
    """Evaluate one standalone ``pd_prefill`` pool candidate (no decode timing, ``tpot_ms=None``)."""
    parsed = parse_case(raw_case)
    par = parsed.runtime.parallel
    used_dies = par.world_size
    dcp_ok, dcp_reason = validate_dcp_codomain(
        parsed.model, par, runtime=Slot.of(parsed.runtime),
    )
    if not dcp_ok:
        return _colocated_infeasible_row(
            par, used_dies=used_dies, mtp_tokens=mtp_tokens, reason=_slot_value(dcp_reason),
            dcp_ok=False, dcp_reason=_slot_value(dcp_reason), deployment_mode="pd_prefill",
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
            limiting_constraint="prefill_hbm_oom",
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
    row = _colocated_prefill_only_row(
        par, used_dies=used_dies, mtp_tokens=mtp_tokens, p_step=p_step,
        output_tokens=output_tokens, feasible=feasible, deployment_mode="pd_prefill",
        b_vram_max=max(1, p_slots), configured_max_num_seqs=int(parsed.runtime.max_num_seqs),
        effective_prefill_tokens=compute_tokens, prefix_hit_tokens=hit_tokens,
    )
    row["sla_dimensions"] = _single_pool_sla_dimensions(p_step, ttft_sla_ms, None, math.inf)
    return row


def _evaluate_colocated_candidate(
    raw_case: Mapping[str, JsonTree],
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
    deployment_mode: str = "colocated",
    vram_info: tuple[_SweepMemory, tuple[float, ...], int] | None = None,
) -> dict[str, JsonTree]:
    parsed = parse_case(raw_case)
    par = parsed.runtime.parallel
    used_dies = par.world_size
    is_pd_decode = deployment_mode == "pd_decode"
    dcp_ok, dcp_reason = validate_dcp_codomain(
        parsed.model, par, runtime=Slot.of(parsed.runtime),
    )
    if not dcp_ok:
        return _colocated_infeasible_row(
            par, used_dies=used_dies, mtp_tokens=mtp_tokens, reason=_slot_value(dcp_reason),
            dcp_ok=False, dcp_reason=_slot_value(dcp_reason), deployment_mode=deployment_mode,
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
                limiting_constraint="prefill_hbm_oom",
            )
    length_ok = bool(prompt_tokens + output_tokens <= parsed.runtime.max_model_len)
    if not length_ok:
        return _colocated_infeasible_row(
            par, used_dies=used_dies, mtp_tokens=mtp_tokens, reason="max_model_len_exceeded",
            regime=REGIME_HBM_CAPACITY_BOUND, deployment_mode=deployment_mode,
            configured_max_num_seqs=int(parsed.runtime.max_num_seqs),
            limiting_constraint="max_model_len_exceeded",
        )
    if max_concurrency is not None:
        fleet_per_replica = max_concurrency // par.dp
        if fleet_per_replica < 1:
            return _colocated_infeasible_row(
                par, used_dies=used_dies, mtp_tokens=mtp_tokens, reason="fleet_concurrency_below_replica_count",
                deployment_mode=deployment_mode,
            )
        max_sequences_per_dp = min(fleet_per_replica, max_sequences_per_dp or parsed.runtime.max_num_seqs)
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
        )
        # Use the same completed-step token count and nanosecond clock as the
        # origin KPI projection, including its order of division.
        service_seconds = round(p_step * NS_PER_MS) / (NS_PER_MS * MS_PER_S)
        processed_tps = compute_tokens * par.dp / service_seconds
        if row["feasible"]:
            goodput = processed_tps / compute_tokens
            row.update(
                sustainable_rps=goodput, prefill_rps_per_die=goodput / used_dies,
                sustainable_tps=goodput, sustainable_tps_per_die=goodput / used_dies,
                e2e_total_tps=goodput, e2e_tps_per_die=goodput / used_dies,
            )
        row.update(
            input_tps=processed_tps,
            serving_window_ms=p_step,
            free_hbm_headroom_gib=_headroom_gib_at_batch(
                parsed, vram_mem, kv, b_vram=b_vram, batch=1, base_ws=base_ws,
                decode_q=q_tok, seq_len=prompt_tokens + output_tokens,
            ),
            sla_dimensions=_single_pool_sla_dimensions(p_step, ttft_sla_ms, None, tpot_sla_ms),
            failed_sla_dimensions=("ttft_ms",) if p_step > ttft_sla_ms else (),
        )
        return row
    b_vram_static = int(resolved_vram[2])
    limit_static, cfg_seqs_static, _ = _resolve_decode_batch_bounds(
        parsed, q_tok=q_tok, b_vram=b_vram_static, max_sequences_per_dp=max_sequences_per_dp,
    )
    if b_vram_static < 1 or limit_static < 1:
        lim_c = "static_weights_exceed_hbm" if b_vram_static < 1 else "configured_or_token_limit_zero"
        return _colocated_infeasible_row(
            par, used_dies=used_dies, mtp_tokens=mtp_tokens, reason="decode_hbm_oom",
            regime=REGIME_HBM_CAPACITY_BOUND, deployment_mode=deployment_mode,
            configured_max_num_seqs=cfg_seqs_static, limiting_constraint=lim_c,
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
    scen = d_sla["scenarios"][0]
    row = _assemble_single_pool_row(
        par=par, used_dies=used_dies, mtp_tokens=mtp_tokens, deployment_mode=deployment_mode,
        d_sla=d_sla, scen=scen, p_step=p_step, output_tokens=output_tokens,
        prompt_tokens=prompt_tokens, ttft_sla_ms=ttft_sla_ms,
        tpot_sla_ms=tpot_sla_ms, prefill_hbm_ok=prefill_hbm_ok, ttft_ok=is_pd_decode or p_step <= ttft_sla_ms,
        length_ok=length_ok, runtime_max_seqs=int(parsed.runtime.max_num_seqs),
    )
    row.update({key: scen[key] for key in (
        "tpot_mean_ms", "itl_p95_ms", "mixed_duty_cycle", "prefill_chunk_tokens", "prefill_mixed_step_ms",
    ) if key in scen})
    return row


def _single_pool_sla_dimensions(
    ttft: float | None, ttft_limit: float, tpot: float | None, tpot_limit: float,
) -> list[dict[str, JsonTree]]:
    dimensions = (
        _replay_dimension([{"ttft_ms": ttft, "output_tokens": 1}], "ttft_ms", "ttft_ms", None, ttft_limit),
        _replay_dimension([{"tpot_ms": tpot, "output_tokens": 2 if tpot is not None else 1}],
                          "tpot_ms", "tpot_ms", None, tpot_limit),
    )
    return [_mutable_record(_wire(replace(
        item, context_basis="prefill_service" if item.metric == "ttft_ms" else "decode_service_step",
        evidence_ref="canonical_step_replay", applicable=ttft is not None if item.metric == "ttft_ms" else item.applicable,
    ))) for item in dimensions]


def _assemble_single_pool_row(
    *,
    par: ParallelSpec,
    used_dies: int,
    mtp_tokens: int,
    deployment_mode: str,
    d_sla: _SinglePoolSizing,
    scen: dict[str, JsonTree],
    p_step: float,
    output_tokens: int,
    prompt_tokens: int,
    tpot_sla_ms: float,
    ttft_sla_ms: float,
    prefill_hbm_ok: bool,
    ttft_ok: bool,
    length_ok: bool,
    runtime_max_seqs: int,
) -> dict[str, JsonTree]:
    is_pd_decode = deployment_mode == "pd_decode"
    emitted = _number(d_sla["emitted_tokens_per_seq"])
    b_feasible = _integer(scen["b_feasible"])
    b_vram = _integer(scen.get("b_vram_max", b_feasible) or 0)
    cfg_seqs = _integer(scen.get("configured_max_num_seqs", runtime_max_seqs))
    tok_lim = _integer(scen.get("token_batch_limit", b_vram))
    decode_step = _number(
        scen["step_ms_feasible"]
        if b_feasible >= 1 and scen.get("step_ms_feasible") is not None
        else scen.get("step_ms_at_b1", 0.0) or 0.0
    )
    tpot_ms = (decode_step / max(emitted, PARETO_EPS)) if decode_step > 0.0 else 0.0
    feasible = bool(prefill_hbm_ok and ttft_ok and length_ok and b_feasible >= 1 and tpot_ms <= tpot_sla_ms + PARETO_EPS)
    decode_tokens = max(1, int(output_tokens) - 1)
    per_dp_dies = max(1, int(par.tp) * int(par.pcp) * int(par.pp))
    n_tok_per_die = (float(b_feasible) * emitted) / float(per_dp_dies) if b_feasible >= 1 else 0.0
    us_per_tok_die = (decode_step * US_PER_MS) / n_tok_per_die if n_tok_per_die > 0.0 else 0.0
    decode_tps_per_die = (US_PER_SECOND / us_per_tok_die) if (feasible and us_per_tok_die > 0.0) else 0.0
    decode_total_tps = decode_tps_per_die * float(used_dies)
    if is_pd_decode:
        rps = (float(b_feasible * par.dp) * emitted * MS_PER_S) / (max(decode_step, PARETO_EPS) * float(decode_tokens)) if feasible else 0.0
        e2e_total_tps = decode_total_tps
        e2e_tps_per_die = decode_tps_per_die
        sustainable_tps = decode_total_tps
        prefill_ceiling = None
    else:
        decode_ms_per_request = decode_tokens * decode_step / max(b_feasible * emitted, PARETO_EPS)
        if "prefill_supply_rps" in scen:
            prefill_rps = _number(scen["prefill_supply_rps"])
            decode_rps = par.dp * MS_PER_S / max(decode_ms_per_request, PARETO_EPS)
            rps = min(decode_rps, prefill_rps) if feasible else 0.0
        else:
            prefill_rps = par.dp * MS_PER_S / max(p_step, PARETO_EPS)
            rps = par.dp * MS_PER_S / max(p_step + decode_ms_per_request, PARETO_EPS) if feasible else 0.0
        e2e_total_tps = rps * float(output_tokens)
        e2e_tps_per_die = e2e_total_tps / float(used_dies)
        sustainable_tps = e2e_total_tps
        prefill_ceiling = prefill_rps * output_tokens if feasible else 0.0
    unused_slack_ms = max(0.0, float(tpot_sla_ms) - float(tpot_ms)) if feasible else 0.0
    operating_regime, limiting_constraint = _classify_decode_regime(
        feasible=feasible, b_feasible=b_feasible, b_vram=b_vram,
        configured_max_seqs=cfg_seqs, token_batch_limit=tok_lim,
        unused_sla_slack_ms=unused_slack_ms,
    )
    reason = (
        None if feasible else
        "prefill_hbm_oom" if not prefill_hbm_ok else
        "prefill_ttft_sla_exceeded" if not ttft_ok else
        "max_model_len_exceeded" if not length_ok else
        "decode_tpot_or_vram_exceeded"
    )
    ttft_ms = None if is_pd_decode else p_step
    observed_tpot = tpot_ms if decode_step > 0 else None
    dimensions = _single_pool_sla_dimensions(ttft_ms, ttft_sla_ms, observed_tpot, tpot_sla_ms)
    failed = tuple(str(item["metric"]) for item in dimensions if item["status"] == "FAIL")
    if failed:
        limiting_constraint = failed[0].removesuffix("_ms") + "_sla"
    elif not feasible:
        limiting_constraint = reason or ""
    return {
        "deployment_mode": deployment_mode, "used_dies": used_dies, "parallel": par.to_dict(),
        "mtp_proposal_tokens": mtp_tokens, "ttft_ms": (None if is_pd_decode else p_step),
        "decode_step_ms": decode_step, "effective_tpot_ms": observed_tpot,
        "sla_dimensions": dimensions, "failed_sla_dimensions": failed,
        "input_tps": (rps * prompt_tokens) if not is_pd_decode else None,
        "b_feasible": b_feasible, "b_vram_max": b_vram,
        "b_goodput_opt": b_feasible if feasible else None,
        "b_sla_max": scen["b_sla"] if scen["b_sla_certified_global"] else None,
        "b_sla_certified_global": scen["b_sla_certified_global"],
        "configured_max_num_seqs": cfg_seqs, "token_batch_limit": tok_lim,
        "sustainable_rps": rps, "sustainable_tps": sustainable_tps,
        "sustainable_tps_per_die": sustainable_tps / used_dies, "decode_tps_per_die": decode_tps_per_die,
        "e2e_total_tps": e2e_total_tps, "e2e_tps_per_die": e2e_tps_per_die,
        **({"physical_prefill_supply_ceiling_tps": prefill_ceiling} if prefill_ceiling is not None else {}),
        "avg_accepted_tokens": emitted, "n_tok_per_die": n_tok_per_die,
        "us_per_tok_die": us_per_tok_die, "unused_sla_slack_ms": unused_slack_ms,
        "operating_regime": operating_regime, "limiting_constraint": limiting_constraint,
        "free_hbm_headroom_gib": _number(scen.get("free_hbm_headroom_gib", 0.0) or 0.0),
        "dcp_codomain_valid": True, "dcp_codomain_reason": None,
        "feasible": feasible, "infeasible_reason": reason,
    }


def _store_step_probe_cache(key: str, duration_ms: float) -> None:
    _STEP_PROBE_CACHE[key] = float(duration_ms)
    while len(_STEP_PROBE_CACHE) > _STEP_PROBE_CACHE_MAX:
        _STEP_PROBE_CACHE.popitem(last=False)


def _step_probe_cache_key(
    parsed: CaseSpec,
    *,
    phase: str,
    tokens: int,
    context: int,
    sequences: int | tuple[int, ...],
    scope: Scope,
    admission_mode: SimulationAdmissionMode,
) -> str:
    """Lossless SHA-256 fingerprint for one canonical baseline step evaluation."""
    payload = {
        "case": canonical_sha256(_case_to_pd_dict(parsed)),
        "phase": str(phase),
        "tokens": int(tokens),
        "context": int(context),
        "sequences": sequences,
        "scope": str(scope),
        "admission_mode": admission_mode.value,
        "ledger_sha256": load_five_tuple_ledger().ledger_sha256,
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=repr).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _step_span_ms(
    parsed: CaseSpec, step: StepRequest, *, apply_target_envelope: bool = False,
    allow_unbound_formula: bool = True,
) -> float:
    del apply_target_envelope, allow_unbound_formula
    key = _step_probe_cache_key(parsed, phase=step.phase, tokens=step.tokens,
                                context=step.context, sequences=step.sequences, scope=step.scope, admission_mode=step.admission_mode)
    if key in _STEP_PROBE_CACHE:
        return _STEP_PROBE_CACHE[key]
    receipt = _evaluate_case_step_via_frontend(parsed, step)
    span_ns = receipt.summary.step_span_ns
    span = (span_ns / 1_000_000.0) if span_ns > 0 else (receipt.summary.step_span_us / 1_000.0)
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
    if parsed.runtime.prefix_cache_mode == "shared":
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
    """Lossless SHA-256 fingerprint over full immutable CaseSpec + capacity query inputs."""
    payload = {
        "case": canonical_sha256(_case_to_pd_dict(parsed)),
        "base_ws": int(base_ws),
        "decode_q": int(decode_q),
        "seq_len": int(seq_len),
        "cap_bound": None if cap_bound is None else int(cap_bound),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=repr).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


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
    if cache_key is not None and cache_key in _VRAM_SOLVE_CACHE:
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
        if cache_key is not None:
            _VRAM_SOLVE_CACHE[cache_key] = (d_kv, int(b_val))
            while len(_VRAM_SOLVE_CACHE) > _VRAM_SOLVE_CACHE_MAX:
                _VRAM_SOLVE_CACHE.popitem(last=False)
        return mem_obj, d_kv, int(b_val)

    b1_mem: _SweepMemory = base_mem if q_step <= int(base_ws) else Memory(parsed, workspace_tokens=q_step)
    upper = max(0, int(cap_bound)) if cap_bound is not None else None
    if upper is not None and upper <= 0:
        return _store(base_mem, 0)
    if parsed.runtime.prefix_cache_mode == "shared":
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


class _SinglePoolSizing(TypedDict):
    emitted_tokens_per_seq: float
    scenarios: list[dict[str, JsonTree]]


def _require_speculative_tokens(parsed: CaseSpec, *, output_budget: int,
                                tokens_per_seq: int | None, emitted_tokens_per_seq: float | None) -> tuple[int, float]:
    tokens, emitted = _resolve_speculative_tokens(
        parsed, output_budget=output_budget, tokens_per_seq=tokens_per_seq, emitted_tokens_per_seq=emitted_tokens_per_seq,
    )
    if emitted is None:
        raise ModelingError("pd_speculative_acceptance_required")
    return tokens, emitted


def _build_sla_scenario_result(
    parsed: CaseSpec,
    d_mem: _SweepMemory,
    d_kv: Sequence[float],
    *,
    emit_est: float,
    b_vram: int,
    cfg_seqs: int,
    tok_lim: int,
    base_ws: int,
    decode_q: int,
    b_sla: int,
    b_sla_certified_global: bool,
    b_feas: int,
    t1_val: float,
    t_feas: float | None,
    headroom_b: int,
    seq_len: int | None = None,
) -> _SinglePoolSizing:
    return {
        "emitted_tokens_per_seq": float(emit_est),
        "scenarios": [{
            "b_vram_max": b_vram,
            "configured_max_num_seqs": cfg_seqs,
            "token_batch_limit": tok_lim,
            "b_sla": b_sla, "b_sla_certified_global": b_sla_certified_global, "b_feasible": b_feas,
            "step_ms_at_b1": t1_val, "step_ms_feasible": t_feas,
            "free_hbm_headroom_gib": _headroom_gib_at_batch(
                parsed, d_mem, d_kv, b_vram=b_vram, batch=headroom_b,
                base_ws=base_ws, decode_q=decode_q, seq_len=seq_len,
            ),
        }],
    }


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
    mixed: dict[int, _MixedStep | None] = {}
    b_sla_certified_global = False
    slots = min(cfg_seqs, b_vram)
    turnover = max(1 / output_budget, emit_est / (output_budget - 1)) if output_budget > 1 else 1.0
    flow_limit = min(limit, math.floor(slots / (1 + turnover)), math.floor(
        parsed.runtime.max_num_batched_tokens / (q_tok + compute_tokens * turnover),
    )) if (colocated) else 0
    if colocated and flow_limit >= 1:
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
        if flow_limit and (sample := probe(flow_limit)) is not None and sample.tpot_ms <= sla_ms:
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
        low_sample = mixed.get(lo)
        incumbent = lo / low_sample.tpot_ms if low_sample is not None else 0.0
        while batch > 1:
            sample = probe(batch)
            if sample is None or sample.tpot_ms > sla_ms or batch / sample.tpot_ms <= incumbent:
                break
            incumbent = batch / sample.tpot_ms
            batch //= 2
        first = probe(1) if flow_limit else None
        feasible = {batch: sample for batch, sample in mixed.items()
                    if sample is not None and sample.tpot_ms <= sla_ms}
        def throughput(batch: int) -> tuple[float, int]:
            return batch / feasible[batch].tpot_ms, batch

        best = max(feasible, key=throughput, default=0)
        b_sla = max(feasible, default=0)
        step_at_one = first.tpot_ms * emit_est if first is not None else 0.0
        step_feasible = feasible[best].tpot_ms * emit_est if best else None
    else:
        sizing = CanonicalOriginSpine.solve_sla_sizing(
            parsed, sla_ms=sla_ms * emit_est if math.isfinite(sla_ms) else sys.float_info.max,
            context=context, output_budget=output_budget, max_sequences_per_dp=max(1, limit),
            scenarios=CanonicalOriginSpine.DEFAULT_SLA_SCENARIOS[:1], admission_mode=_deployment_admission_mode(parsed),
            deadline_monotonic=(active_deadline.value if (active_deadline := ACTIVE_DEADLINE_MONO.get()).present else None),
        )["scenarios"][0]
        candidate = _record_or_empty(sizing.get("feasible_candidate"))
        best = _integer(candidate.get("b", 0))
        b_sla = _integer(sizing["b_sla"])
        b_sla_certified_global = sizing["b_sla_certified_global"] is True
        step_at_one = _number(sizing["step_ms_at_b1"])
        raw_step = candidate.get("step_ms")
        step_feasible = _number(raw_step) if raw_step is not None else None
    sample = mixed.get(best)
    fit_workspace = max(workspace_tokens, sample.chunk_tokens + best * q_tok) if sample else workspace_tokens
    result = _build_sla_scenario_result(
        parsed, d_mem, d_kv, emit_est=emit_est, b_vram=b_vram,
        cfg_seqs=cfg_seqs, tok_lim=tok_lim,
        base_ws=fit_workspace,
        decode_q=q_tok, b_sla=b_sla, b_sla_certified_global=b_sla_certified_global,
        b_feas=best, t1_val=step_at_one, t_feas=step_feasible,
        headroom_b=best + (math.ceil(sample.chunk_tokens / compute_tokens) if sample else 0),
        seq_len=context + output_budget,
    )
    if sample is not None:
        result["scenarios"][0].update(tpot_mean_ms=sample.tpot_ms, itl_p95_ms=sample.itl_ms,
                                      mixed_duty_cycle=sample.duty_cycle, prefill_chunk_tokens=sample.chunk_tokens,
                                      prefill_mixed_step_ms=sample.mixed_span_ms,
                                      prefill_supply_rps=sample.prefill_supply_rps)
    return result


def _rank_single_pool_row(row: Mapping[str, JsonTree]) -> tuple[int, float, float, float, int, str, _RowKey]:
    """Iso-SLA ranking key for colocated, pd_decode, and pd_disaggregated rows."""
    verdict = row.get("sla_verdict", "PASS" if row.get("feasible") else "FAIL")
    eligibility = {"PASS": 2, "UNRESOLVED": 1, "FAIL": 0}[str(verdict)]
    goodput = row.get("goodput_tps_per_allocated_die", row.get("e2e_tps_per_die", 0.0))
    risk = row.get("risk_adjusted_step_ms", row.get("effective_tpot_ms"))
    return (
        eligibility, _number(goodput or 0.0), -(_number(risk) if risk is not None else math.inf),
        _number(row.get("free_hbm_headroom_gib")), -_integer(row.get("edit_count") or 0),
        str(row.get("plan_sha256") or ""), canonical_deployment_row_key(row),
    )


def _rank_pd_prefill_row(row: Mapping[str, JsonTree]) -> tuple[float, int, float, _RowKey]:
    """Iso-SLA ranking key for standalone ``pd_prefill`` rows."""
    rps_per_die = _number(row.get("prefill_rps_per_die", 0.0) or 0.0)
    if rps_per_die <= 0.0 and row.get("feasible"):
        rps_per_die = _number(row.get("sustainable_rps", 0.0)) / max(1, _integer(row["used_dies"]))
    ttft_val = _number(row.get("ttft_ms", 0.0) or 0.0)
    return (rps_per_die, -_integer(row["used_dies"]), -ttft_val, canonical_deployment_row_key(row))


_CANDIDATE_TOPOLOGY_REJECTION_CODES = frozenset({
    "heads_not_divisible_by_tp", "experts_not_divisible_by_ep",
    "ep_requires_moe_model", "ep_exceeds_lane_plane", "ep_not_divisor_of_tp",
    "ep_not_multiple_of_tp", "ep_not_divisor_of_tp_pcp", "ep_not_multiple_of_tp_pcp",
    "cp_exceeds_parallel_domain", "dcp_factorization_invalid", "cp_exceeds_gqa_decode_domain",
    "cp_requires_context_attention", "pcp_requires_declared_query_shard_builder",
    "v41_replicated_cache_requires_dcp_1", "pp_partition_empty_stage",
    "placement_exceeds_physical_devices",
    "invalid_ep_partition", "insufficient_num_devices", "sequence_parallel_invalid_topology",
})


def _single_pool_topology_rejection(
    topo: Mapping[str, int], mtp_n: int, dep_mode: str, reason: str,
) -> dict[str, JsonTree]:
    candidate = ParallelSpec.from_mapping(topo)
    return _colocated_infeasible_row(
        candidate, used_dies=candidate.world_size, mtp_tokens=mtp_n,
        reason=reason, deployment_mode=dep_mode,
    )


class _PrefillCandidate(TypedDict):
    mtp_n: int
    used_dies: int
    pp: int
    raw_case: dict[str, JsonTree] | None


class _AdmittedCandidate(_PrefillCandidate):
    topo: dict[str, int]
    b_vram: int
    b_limit: int
    ub_tps: float


@dataclass(frozen=True, slots=True)
class _WorkerError:
    modeling: bool
    message: str

    def exception(self) -> Exception:
        return ModelingError(self.message) if self.modeling else ValueError(self.message)


_ComposeOption = JsonTree | Path | LinearShardingPlan | EfficiencyCurve | Mapping[str, JsonTree | EfficiencyCurve]


@dataclass(frozen=True, slots=True)
class _ComposeSpec:
    options: Mapping[str, _ComposeOption]
    prompt: int
    max_sequences_per_dp: int | None
    mtp_acceptance_length: float | None
    pinned_dcp_roles: frozenset[str]


@dataclass(frozen=True, slots=True)
class _RejectedTopology:
    reason: str


class _Composer(Protocol):
    def __call__(self, topo: Mapping[str, int], mtp_n: int, role: str = "colocated",
                 *, max_num_seqs_override: int | None = None) -> dict[str, JsonTree] | _RejectedTopology: ...


_AdmitTask = tuple[_ComposeSpec, dict[str, int], int, str, int, int, float, int | None, bool]
_AdmitResult = tuple[_AdmittedCandidate | None, dict[str, JsonTree] | None]
_EvalTask = tuple[dict[str, JsonTree], int, int, float, float, int, int | None,
                  bool, bool, str, int, int | None]
_PrefillTask = tuple[dict[str, JsonTree], int, int, float, int, bool, bool]

def _static_admit_single_pool_candidate(
    raw_case: dict[str, JsonTree],
    *,
    topo: Mapping[str, int],
    mtp_n: int,
    dep_mode: str,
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
        return None, _single_pool_topology_rejection(topo, mtp_n, dep_mode, str(exc))
    par = parsed.runtime.parallel
    used_dies = par.world_size
    dcp_ok, dcp_reason = validate_dcp_codomain(
        parsed.model, par, runtime=Slot.of(parsed.runtime),
    )
    if not dcp_ok:
        return None, _colocated_infeasible_row(
            par, used_dies=used_dies, mtp_tokens=mtp_n, reason=_slot_value(dcp_reason),
            dcp_ok=False, dcp_reason=_slot_value(dcp_reason), deployment_mode=dep_mode,
            configured_max_num_seqs=int(parsed.runtime.max_num_seqs),
        )
    if prompt + output > parsed.runtime.max_model_len:
        return None, _colocated_infeasible_row(
            par, used_dies=used_dies, mtp_tokens=mtp_n, reason="max_model_len_exceeded",
            regime=REGIME_HBM_CAPACITY_BOUND, deployment_mode=dep_mode,
            configured_max_num_seqs=int(parsed.runtime.max_num_seqs),
            limiting_constraint="max_model_len_exceeded",
        )
    q_tok, emit_est = _require_speculative_tokens(
        parsed, output_budget=output, tokens_per_seq=None, emitted_tokens_per_seq=None,
    )
    if dep_mode == "colocated":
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
                limiting_constraint="prefill_hbm_oom",
            )
            if failure is not None:
                failure_record: dict[str, JsonTree] = asdict(failure)
                row["rank_capacity_failure"] = failure_record
            return None, row
    else:
        base_ws = max(1, int(q_tok))
    d_mem, _, b_vram = _solve_b_vram_max(
        parsed, base_ws=base_ws, decode_q=max(1, int(q_tok)),
        seq_len=prompt + output, cap_bound=None,
    )
    if b_vram < 1:
        row = _colocated_infeasible_row(
            par, used_dies=used_dies, mtp_tokens=mtp_n, reason="decode_hbm_oom",
            regime=REGIME_HBM_CAPACITY_BOUND, deployment_mode=dep_mode,
            configured_max_num_seqs=int(max_sequences_per_dp or parsed.runtime.max_num_seqs),
            limiting_constraint="static_weights_exceed_hbm",
        )
        receipt = d_mem.resident_memory_receipt(
            phase="decode", sequence_tokens=prompt + output, batch_per_dp=1, query_tokens=q_tok,
        )
        failure = Memory.rank_capacity_failure(receipt, role=dep_mode)
        if failure is not None:
            failure_record = asdict(failure)
            row["rank_capacity_failure"] = failure_record
        return None, row
    if max_sequences_per_dp is None:
        b_limit = b_vram
    else:
        b_limit, cfg_seqs, _ = _resolve_decode_batch_bounds(
            parsed, q_tok=q_tok, b_vram=b_vram, max_sequences_per_dp=max_sequences_per_dp,
        )
        if b_limit < 1:
            return None, _colocated_infeasible_row(
                par, used_dies=used_dies, mtp_tokens=mtp_n, reason="decode_hbm_oom",
                regime=REGIME_CONFIGURED_SEQ_CAP_BOUND, deployment_mode=dep_mode,
                configured_max_num_seqs=cfg_seqs, limiting_constraint="configured_or_token_limit_zero",
            )
    ub_tps = (
        math.inf if (dep_mode == "colocated" and output <= 1)
        else _provable_decode_tps_upper_bound(
            parsed, d_mem, b_limit=b_limit, q_tok=max(1, int(q_tok)),
            emit_est=float(emit_est), tpot_sla_ms=tpot,
            prompt_tokens=prompt,
            allow_unbound_formula=allow_unbound_formula,
        )
    )
    return {
        "topo": dict(topo), "mtp_n": int(mtp_n), "used_dies": int(used_dies),
        "pp": int(par.pp), "b_vram": int(b_vram), "b_limit": int(b_limit),
        "ub_tps": float(ub_tps), "raw_case": raw_case,
    }, None


def _static_admit_single_pool_worker(task: _AdmitTask) -> _AdmitResult | _WorkerError:
    """Top-level pickle-safe Map worker running compose + static HBM admission."""
    (
        compose_spec, topo, mtp_n, dep_mode, prompt, output, tpot,
        max_sequences_per_dp, allow_unbound_formula,
    ) = task
    try:
        compose_fn = _make_solve_compose_fn(compose_spec)
        raw_c = compose_fn(topo, mtp_n, dep_mode)
        if isinstance(raw_c, _RejectedTopology):
            return None, _single_pool_topology_rejection(topo, mtp_n, dep_mode, raw_c.reason)
        desc, fail_row = _static_admit_single_pool_candidate(
            raw_c, topo=topo, mtp_n=mtp_n, dep_mode=dep_mode,
            prompt=prompt, output=output, tpot=tpot,
            max_sequences_per_dp=max_sequences_per_dp,
            allow_unbound_formula=allow_unbound_formula,
        )
        return desc, fail_row
    except UnmodeledCapabilityError:
        raise
    except (ModelingError, ValueError) as exc:
        return _WorkerError(isinstance(exc, ModelingError), str(exc))
    finally:
        _reclaim_sweep_memory()


def _eval_single_pool_worker(task: _EvalTask) -> dict[str, JsonTree] | _WorkerError:
    """Top-level pickle-safe Map worker evaluating one single-pool candidate."""
    (
        eval_case, prompt, output, ttft, tpot, mtp_n, max_sequences_per_dp,
        apply_target_envelope, allow_unbound_formula, dep_mode, num_devices, max_concurrency,
    ) = task
    try:
        row = _evaluate_colocated_candidate(
            eval_case, prompt_tokens=prompt, output_tokens=output,
            ttft_sla_ms=ttft, tpot_sla_ms=tpot, mtp_tokens=mtp_n,
            max_sequences_per_dp=max_sequences_per_dp,
            apply_target_envelope=apply_target_envelope,
            allow_unbound_formula=allow_unbound_formula,
            deployment_mode=dep_mode, max_concurrency=max_concurrency,
        )
        if dep_mode == "colocated":
            goodput = _number(row["sustainable_tps"])
            row.update(allocated_dies=num_devices, goodput_cluster_tps=goodput,
                       goodput_tps_per_allocated_die=goodput / num_devices,
                       goodput_tps_per_used_die=goodput / _integer(row["used_dies"]),
                       serving_output_tps_per_die=goodput / num_devices)
        return row
    except UnmodeledCapabilityError as exc:
        topology = parse_case(eval_case).runtime.parallel
        return {**_colocated_infeasible_row(topology, used_dies=topology.world_size, mtp_tokens=mtp_n, reason=exc.code, deployment_mode=dep_mode),
                      "capability_gap": _wire(exc.gap), "sla_verdict": "UNRESOLVED"}
    except (ModelingError, ValueError) as exc:
        return _WorkerError(isinstance(exc, ModelingError), str(exc))
    finally:
        _reclaim_sweep_memory()


def _eval_pd_prefill_worker(task: _PrefillTask) -> dict[str, JsonTree] | _WorkerError:
    """Top-level pickle-safe Map worker evaluating one standalone ``pd_prefill`` candidate."""
    (
        raw_p, prompt, output, ttft, mtp_n,
        apply_target_envelope, allow_unbound_formula,
    ) = task
    try:
        row = _evaluate_pd_prefill_candidate(
            raw_p, prompt_tokens=prompt, output_tokens=output, ttft_sla_ms=ttft,
            mtp_tokens=mtp_n, apply_target_envelope=apply_target_envelope,
            allow_unbound_formula=allow_unbound_formula,
        )
        return row
    except UnmodeledCapabilityError:
        raise
    except (ModelingError, ValueError) as exc:
        return _WorkerError(isinstance(exc, ModelingError), str(exc))
    finally:
        _reclaim_sweep_memory()


def _collect_admitted_single_pool_candidates(
    pool: BoundedMapPool,
    *,
    compose_for: _Composer,
    cand_pairs: Sequence[tuple[int, Mapping[str, int]]],
    eff_workers: int,
    dep_mode: str,
    compose_spec: _ComposeSpec,
    prompt: int,
    output: int,
    tpot: float,
    max_sequences_per_dp: int | None,
    allow_unbound_formula: bool,
    coverage: dict[str, int],
    budget: _SweepBudget,
) -> tuple[list[dict[str, JsonTree]], list[_AdmittedCandidate]]:
    """Run static HBM admission across ``cand_pairs`` using ``pool`` when beneficial."""
    rows: list[dict[str, JsonTree]] = []
    viable: list[_AdmittedCandidate] = []
    use_parallel = (
        eff_workers > 1
        and len(cand_pairs) >= _PARALLEL_ADMIT_MIN_CANDS
    )
    if use_parallel:
        admit_tasks = [
            (
                compose_spec, dict(topo), int(mtp_n), dep_mode, prompt, output, tpot,
                max_sequences_per_dp, allow_unbound_formula,
            )
            for mtp_n, topo in cand_pairs
        ]
        for result in budget.map(pool, _static_admit_single_pool_worker, admit_tasks, coverage, exact=False):
            if result is None:
                continue
            if isinstance(result, _WorkerError):
                raise result.exception()
            desc, fail_row = result
            if desc is not None:
                coverage["static_admitted"] += 1
                viable.append(desc)
            else:
                coverage["static_rejected"] += 1
                if fail_row is not None:
                    rows.append(fail_row)
        return rows, viable

    for index, (mtp_n, topo) in enumerate(cand_pairs, start=1):
        if budget.expired:
            break
        raw_c = compose_for(topo, mtp_n, dep_mode)
        if isinstance(raw_c, _RejectedTopology):
            desc = None
            fail_row = _single_pool_topology_rejection(topo, mtp_n, dep_mode, raw_c.reason)
        else:
            try:
                desc, fail_row = _static_admit_single_pool_candidate(
                    raw_c, topo=topo, mtp_n=mtp_n, dep_mode=dep_mode,
                    prompt=prompt, output=output, tpot=tpot,
                    max_sequences_per_dp=max_sequences_per_dp,
                    allow_unbound_formula=allow_unbound_formula,
                )
            except SimulationDeadlineExceeded:
                break
            except UnmodeledCapabilityError as exc:
                rows.append({**_single_pool_topology_rejection(topo, mtp_n, dep_mode, exc.code),
                             "capability_gap": _wire(exc.gap)})
                coverage["capability_gaps"] = coverage.get("capability_gaps", 0) + 1
                continue
        if desc is not None:
            coverage["static_admitted"] += 1
            viable.append(desc)
        else:
            coverage["static_rejected"] += 1
            if fail_row is not None:
                rows.append(fail_row)
        if index % STATIC_ADMIT_RECLAIM_STRIDE == 0:
            _reclaim_sweep_memory()
    return rows, viable


def _search_single_pool_deployments(
    compose_for: _Composer,
    *,
    dep_mode: str,
    compose_spec: _ComposeSpec,
    num_devices: int,
    is_moe: bool,
    layers: int,
    model_spec: ModelSpec | None,
    rec_topo: Mapping[str, JsonTree] | None,
    pinned: Mapping[str, int],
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
) -> tuple[list[dict[str, JsonTree]], list[tuple[dict[str, JsonTree], dict[str, JsonTree]]], dict[str, int]]:
    """Full-grid single-pool MapReduce search for ``colocated`` or ``pd_decode``."""
    topos = _build_colocated_candidates(
        num_devices=num_devices, is_moe=is_moe, layers=layers,
        rec_topo=rec_topo, pinned=pinned,
        model_spec=model_spec, prompt_tokens=prompt, role=dep_mode,
    )
    coverage = {
        "total_candidates": len(mtp_grid) * len(topos), "static_admitted": 0, "static_rejected": 0,
        "pruned_by_upper_bound": 0, "exact_evaluated": 0,
    }
    cand_pairs = [(mtp_n, topo) for mtp_n in mtp_grid for topo in topos]
    eff_workers = resolve_granted_workers(
        granted_workers,
        task_count=(None if dep_mode == "pd_decode" else max(len(cand_pairs), 1)),
    )
    budget.heartbeat.update(0, len(cand_pairs), min(eff_workers, len(cand_pairs)))

    with BoundedMapPool(granted_workers=eff_workers, max_tasks=len(cand_pairs), deadline=budget.deadline) as pool:
        rows, viable = _collect_admitted_single_pool_candidates(
            pool, compose_for=compose_for, cand_pairs=cand_pairs, eff_workers=eff_workers,
            dep_mode=dep_mode, compose_spec=compose_spec, prompt=prompt, output=output, tpot=tpot,
            max_sequences_per_dp=max_sequences_per_dp,
            allow_unbound_formula=allow_unbound_formula, coverage=coverage, budget=budget,
        )
        if not viable:
            return rows, [], coverage

        viable.sort(
            key=lambda c: (_integer(c["used_dies"] == num_devices), -_integer(c["pp"]), c["ub_tps"], c["b_vram"]),
            reverse=True,
        )
        best_entry: tuple[dict[str, JsonTree], dict[str, JsonTree]] | None = None
        incumbent_tps = 0.0
        incumbent_dies = num_devices + 1

        def _is_prunable(desc: _AdmittedCandidate) -> bool:
            if best_entry is None:
                return False
            if dep_mode == "colocated":
                upper = desc["ub_tps"] * desc["used_dies"] * output / max(1, output - 1)
                return upper < _number(best_entry[0]["goodput_cluster_tps"]) - PARETO_EPS
            return bool(
                desc["used_dies"] >= incumbent_dies
                and desc["ub_tps"] < incumbent_tps - PARETO_EPS
            )

        wave_workers = min(eff_workers, len(viable))
        cursor = 0
        while cursor < len(viable) and not budget.expired:
            while cursor < len(viable) and _is_prunable(viable[cursor]):
                viable[cursor]["raw_case"] = None
                coverage["pruned_by_upper_bound"] += 1
                cursor += 1
            if cursor >= len(viable):
                break
            wave_items: list[tuple[_AdmittedCandidate, dict[str, JsonTree]]] = []
            wave_tasks: list[_EvalTask] = []
            is_anchor_wave = (
                best_entry is None
                and viable[cursor]["used_dies"] == num_devices
                and _integer(viable[cursor]["pp"]) == 1
            )
            anchor_ub_floor = viable[cursor]["ub_tps"] * _ANCHOR_WAVE_UB_RATIO if is_anchor_wave else 0.0
            while cursor < len(viable) and len(wave_items) < wave_workers:
                desc = viable[cursor]
                if is_anchor_wave and wave_items and (
                    desc["used_dies"] != num_devices
                    or _integer(desc["pp"]) != 1
                    or desc["ub_tps"] < anchor_ub_floor
                ):
                    break
                cursor += 1
                if _is_prunable(desc):
                    desc["raw_case"] = None
                    coverage["pruned_by_upper_bound"] += 1
                    continue
                raw_c = desc["raw_case"]
                assert raw_c is not None
                desc["raw_case"] = None
                eval_case = (
                    _sync_derived_runtime_limits(
                        raw_c, max_num_seqs=desc["b_limit"], mtp_n=desc["mtp_n"], role=dep_mode,
                    )
                    if (max_sequences_per_dp is None and not (dep_mode == "colocated" and output <= 1))
                    else raw_c
                )
                wave_items.append((desc, eval_case))
                wave_tasks.append((
                    eval_case, prompt, output, ttft, tpot, desc["mtp_n"],
                    max_sequences_per_dp, apply_target_envelope,
                    allow_unbound_formula, dep_mode, num_devices, max_concurrency,
                ))
            def record(
                index: int, result: dict[str, JsonTree] | _WorkerError,
                items: Sequence[tuple[_AdmittedCandidate, dict[str, JsonTree]]] = wave_items,
            ) -> None:
                nonlocal best_entry, incumbent_tps, incumbent_dies
                desc, eval_case = items[index]
                if isinstance(result, _WorkerError):
                    exc = result.exception()
                    rows.append(_single_pool_topology_rejection(desc["topo"], desc["mtp_n"], dep_mode, str(exc)))
                    coverage["evaluation_errors"] = coverage.get("evaluation_errors", 0) + 1
                    return
                row = result
                disposition: Literal["capability_gap", "exact_pass", "exact_fail"] = "capability_gap" if row.get("capability_gap") else "exact_pass" if row["feasible"] else "exact_fail"
                row["candidate_receipt"] = _wire(SolveCandidateReceipt(
                    canonical_sha256(canonical_deployment_row_key(row)), disposition, str(row.get("infeasible_reason") or ""),
                ))
                rows.append(row)
                if row.get("capability_gap"):
                    coverage["capability_gaps"] = coverage.get("capability_gaps", 0) + 1
                    return
                coverage["exact_evaluated"] += 1
                if row["feasible"] and (
                    best_entry is None or _rank_single_pool_row(row) > _rank_single_pool_row(best_entry[0])
                ):
                    best_entry = (row, eval_case)
                    incumbent_tps = _single_die_decode_tps(row)
                    incumbent_dies = _integer(row["used_dies"])

            budget.map(pool, _eval_single_pool_worker, wave_tasks, coverage, on_result=record)

    return rows, ([best_entry] if best_entry is not None else []), coverage


def _search_pd_prefill_deployments(
    compose_for: _Composer,
    *,
    num_devices: int,
    is_moe: bool,
    layers: int,
    model_spec: ModelSpec | None,
    rec_topo: Mapping[str, JsonTree] | None,
    pinned: Mapping[str, int],
    mtp_grid: tuple[int, ...],
    prompt: int,
    output: int,
    ttft: float,
    apply_target_envelope: bool = False,
    allow_unbound_formula: bool = True,
    granted_workers: int | None = None,
    budget: _SweepBudget,
) -> tuple[list[dict[str, JsonTree]], list[tuple[dict[str, JsonTree], dict[str, JsonTree]]], dict[str, int]]:
    """Full-grid standalone ``pd_prefill`` MapReduce search over the full device budget."""
    topos = _build_pd_stage_candidates(
        role="pd_prefill", max_dies=num_devices, is_moe=is_moe,
        layers=layers, prompt_tokens=prompt, rec_topo=rec_topo,
        pinned=pinned, model_spec=model_spec,
    )
    coverage = {
        "total_candidates": len(mtp_grid) * len(topos), "static_admitted": 0, "static_rejected": 0,
        "pruned_by_upper_bound": 0, "exact_evaluated": 0,
    }
    budget.heartbeat.update(0, coverage["total_candidates"], 1)
    rows: list[dict[str, JsonTree]] = []
    viable: list[_PrefillCandidate] = []
    for mtp_n in mtp_grid:
        for topo in topos:
            if budget.expired:
                break
            raw_p = compose_for(topo, mtp_n, "pd_prefill")
            if isinstance(raw_p, _RejectedTopology):
                coverage["static_rejected"] += 1
                continue
            try:
                parsed = parse_case(raw_p)
            except UnmodeledCapabilityError:
                raise
            except (ModelingError, ValueError):
                coverage["static_rejected"] += 1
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
                coverage["static_rejected"] += 1
                rows.append(_colocated_infeasible_row(
                    par, used_dies=par.world_size, mtp_tokens=mtp_n, reason="prefill_hbm_oom",
                    regime=REGIME_HBM_CAPACITY_BOUND, deployment_mode="pd_prefill",
                    configured_max_num_seqs=int(parsed.runtime.max_num_seqs),
                    limiting_constraint="prefill_hbm_oom",
                ))
                continue
            coverage["static_admitted"] += 1
            viable.append({"mtp_n": mtp_n, "used_dies": par.world_size, "pp": int(par.pp), "raw_case": raw_p})
    if not viable:
        return rows, [], coverage
    def prefill_rank(candidate: _PrefillCandidate) -> tuple[bool, bool, int]:
        return candidate["used_dies"] == num_devices, candidate["pp"] == 1, candidate["used_dies"]

    viable.sort(key=prefill_rank, reverse=True)
    raw_cases = [raw for desc in viable if (raw := desc["raw_case"]) is not None]
    for desc in viable:
        desc["raw_case"] = None
    tasks: list[_PrefillTask] = [
        (
            raw_p, prompt, output, ttft, desc["mtp_n"],
            apply_target_envelope, allow_unbound_formula,
        )
        for desc, raw_p in zip(viable, raw_cases, strict=True)
    ]
    with BoundedMapPool(granted_workers=granted_workers, max_tasks=len(tasks), deadline=budget.deadline) as pool:
        results = budget.map(pool, _eval_pd_prefill_worker, tasks, coverage)
    best_entry: tuple[dict[str, JsonTree], dict[str, JsonTree]] | None = None
    for raw_p, result in zip(raw_cases, results, strict=True):
        if result is None:
            continue
        if isinstance(result, _WorkerError):
            coverage["evaluation_errors"] = coverage.get("evaluation_errors", 0) + 1
            rows.append(_single_pool_topology_rejection(topo, mtp_n, "pd_prefill", str(result.exception())))
            continue
        row = result
        coverage["exact_evaluated"] += 1
        rows.append(row)
        if row["feasible"] and (
            best_entry is None or _rank_pd_prefill_row(row) > _rank_pd_prefill_row(best_entry[0])
        ):
            best_entry = (row, raw_p)
    return rows, ([best_entry] if best_entry is not None else []), coverage


def _pd_static_infeasible_row(
    *,
    num_devices: int,
    reason: str,
    p_par: Mapping[str, JsonTree] | None = None,
    d_par: Mapping[str, JsonTree] | None = None,
    mtp_n: int = 0,
    pd_mode: str = "layerwise_overlap_d2d",
) -> dict[str, JsonTree]:
    return {
        "deployment_mode": "pd_disaggregated",
        "pd_transfer_mode": pd_mode,
        "mtp_proposal_tokens": int(mtp_n),
        "prefill_parallel": dict(p_par or {}),
        "decode_parallel": dict(d_par or {}),
        "pd_ratio": None,
        "prefill_instances": 0, "decode_instances": 0,
        "prefill_used_dies": 0, "decode_used_dies": 0,
        "used_dies": int(num_devices),
        "b_feasible": 0, "b_vram_max": 0, "configured_max_num_seqs": 0,
        "ttft_ms": 0.0, "decode_step_ms": 0.0, "handoff_tpot_ms": 0.0,
        "effective_tpot_ms": 0.0, "avg_accepted_tokens": 1.0,
        "n_tok_per_die": 0.0, "us_per_tok_die": 0.0,
        "unused_sla_slack_ms": 0.0, "operating_regime": REGIME_HBM_CAPACITY_BOUND,
        "limiting_constraint": reason, "free_hbm_headroom_gib": 0.0,
        "kv_transfer_ms_per_request": 0.0, "sustainable_rps": 0.0,
        "prefill_kv_rps": 0.0, "sustainable_tps": 0.0,
        "sustainable_tps_per_die": 0.0, "decode_tps_per_die": 0.0,
        "e2e_total_tps": 0.0, "e2e_tps_per_die": 0.0,
        "dcp_codomain_valid": True, "dcp_codomain_reason": None,
        "feasible": False, "infeasible_reason": reason,
    }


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
    p_topos: Sequence[Mapping[str, int]],
    d_topos: Sequence[Mapping[str, int]],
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
    dict[str, int],
]:
    """Stream static HBM admission across all P and D candidates with ZERO Engine calls."""
    p_mtp_grid = tuple({mtp: None for mtp in p_mtp_by_d_mtp.values()})
    coverage = {
        "total_candidates": len(p_mtp_grid) * len(p_topos) + len(mtp_grid) * len(d_topos),
        "static_admitted": 0, "static_rejected": 0,
        "pruned_by_upper_bound": 0, "exact_evaluated": 0,
    }
    p_by_pmtp: dict[int, list[_StageCandidate]] = {mtp: [] for mtp in p_mtp_grid}
    d_by_mtp: dict[int, list[_StageCandidate]] = {mtp: [] for mtp in mtp_grid}

    def admit_prefill(topo: Mapping[str, int], mtp: int) -> _StageCandidate | None:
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

    def admit_decode(topo: Mapping[str, int], mtp: int) -> _StageCandidate | None:
        raw = compose_for(topo, mtp, "pd_decode")
        if isinstance(raw, _RejectedTopology):
            return None
        desc, _ = _static_admit_single_pool_candidate(
            raw, topo=topo, mtp_n=mtp, dep_mode="pd_decode",
            prompt=prompt, output=output, tpot=tpot, max_sequences_per_dp=max_sequences_per_dp,
            allow_unbound_formula=allow_unbound_formula,
        )
        if desc is None:
            return None
        if max_sequences_per_dp is None:
            raw = _sync_derived_runtime_limits(raw, max_num_seqs=desc["b_limit"], mtp_n=mtp, role="pd_decode")
        return _StageCandidate(desc["used_dies"], parse_case(raw), desc["b_vram"], desc["ub_tps"])

    def stage_items(topologies: Sequence[Mapping[str, int]], mtps: Sequence[int]) -> Iterator[tuple[Mapping[str, int], int]]:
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
            if _stage_width(topo) < min_role_dies:
                coverage["static_rejected"] += 1
                continue
            try:
                desc = admit(topo, mtp)
            except SimulationDeadlineExceeded:
                break
            except UnmodeledCapabilityError as exc:
                coverage["role_capability_gaps"] = coverage.get("role_capability_gaps", 0) + 1
                record_degraded(exc.code, str(exc), component="sim.sweep.pd")
                continue
            except ModelingError as exc:
                if str(exc).partition(":")[0] not in _CANDIDATE_TOPOLOGY_REJECTION_CODES:
                    raise
                coverage["static_rejected"] += 1
                continue
            if desc is None:
                coverage["static_rejected"] += 1
                continue
            admitted[mtp].append(desc)
            coverage["static_admitted"] += 1
            on_pair(p_by_pmtp, d_by_mtp)
        if budget.expired:
            break
    return p_by_pmtp, list(d_by_mtp.items()), coverage


def _stage_width(topo: Mapping[str, int]) -> int:
    return math.prod(topo.get(axis, 1) for axis in ("dp", "pp", "tp", "pcp"))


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
    model_id: str,
    hw_family: str,
    num_devices: int,
    is_moe: bool,
    layers: int,
    model_spec: ModelSpec | None,
    rec_topo: Mapping[str, JsonTree] | None,
    p_pin: Mapping[str, int],
    d_pin: Mapping[str, int],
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
) -> tuple[list[dict[str, JsonTree]], list[tuple[dict[str, JsonTree], dict[str, JsonTree], dict[str, JsonTree]]], dict[str, int]]:
    """Screen independently admitted stages, then score complete placements by replay."""
    p_topos = _build_pd_stage_candidates(
        role="pd_prefill", max_dies=num_devices - 1, is_moe=is_moe,
        layers=layers, prompt_tokens=prompt, rec_topo=rec_topo, pinned=p_pin, model_spec=model_spec,
    )
    d_topos = _build_pd_stage_candidates(
        role="pd_decode", max_dies=num_devices - 1, is_moe=is_moe,
        layers=layers, prompt_tokens=prompt, rec_topo=rec_topo, pinned=d_pin, model_spec=model_spec,
    )
    p_mtp_by_d_mtp = {mtp: _resolve_pd_prefill_speculative_k(
        model_id, model_spec, decode_mtp_tokens=mtp, hw_family=hw_family,
    ) for mtp in mtp_grid}
    prefill_widths = Counter(map(_stage_width, p_topos))
    decode_widths = Counter(map(_stage_width, d_topos))
    total_replays = len(mtp_grid) * sum(
        p_count * d_count * sum((num_devices - p_width * count) // d_width
                                for count in range(1, (num_devices - d_width) // p_width + 1))
        for p_width, p_count in prefill_widths.items() for d_width, d_count in decode_widths.items()
    )
    budget.heartbeat.update(0, total_replays, 1)
    rows: list[dict[str, JsonTree]] = []
    entries: list[tuple[dict[str, JsonTree], dict[str, JsonTree], dict[str, JsonTree]]] = []
    coverage = {"total_candidates": total_replays, "exact_evaluated": 0}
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
            ), binding_resolver, b_vram=decode.b_vram))

        def record(index: int, row: dict[str, JsonTree]) -> None:
            disposition: Literal["exact_pass", "exact_fail", "unresolved", "capability_gap"] = "unresolved"
            if row["sla_verdict"] != "UNRESOLVED":
                disposition = "exact_pass" if row["feasible"] else "exact_fail"
            elif row.get("capability_gap"):
                disposition = "capability_gap"
            row["candidate_receipt"] = _wire(SolveCandidateReceipt(
                canonical_sha256(canonical_deployment_row_key(row)), disposition, str(row.get("infeasible_reason") or ""),
            ))
            rows.append(row)
            if row["sla_verdict"] != "UNRESOLVED":
                coverage["exact_evaluated"] += 1
            if row.get("capability_gap"):
                coverage["capability_gaps"] = coverage.get("capability_gaps", 0) + 1
            if row["feasible"]:
                task = tasks[index]
                entries.append((row, _case_to_pd_dict(task.prefill), _case_to_pd_dict(task.decode)))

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

    stage_scan_complete = stages["static_admitted"] + stages["static_rejected"] == stages["total_candidates"]
    rejected = total_replays - admitted_placements if stage_scan_complete and not budget.expired else 0
    # An expired replay can still be the only admitted placement.
    if stage_scan_complete and total_replays == 1 and baseline is not None:
        rejected = 0
    coverage.update(
        total_replay_candidates=total_replays, role_screens_total=stages["total_candidates"],
        role_screens_admitted=stages["static_admitted"], role_screens_rejected=stages["static_rejected"],
        role_capability_gaps=stages.get("role_capability_gaps", 0), static_rejected=rejected,
        unresolved_candidates=total_replays - coverage["exact_evaluated"] - rejected,
        beam_pruned_frontier=max(0, admitted_placements - len(rows)),
    )
    if not rows and not coverage["unresolved_candidates"]:
        rows.append(_pd_static_infeasible_row(num_devices=num_devices, reason="pd_no_admitted_placement",
                                              mtp_n=mtp_grid[0], pd_mode=pd_transfer_mode))
    return rows, entries, coverage


_ALLOWED_PINNED_AXES = frozenset({
    "dp", "tp", "ep", "pp", "pcp", "dcp", "cp",
})


def _validate_pinned_axes(pinned: Mapping[str, int] | None, label: str) -> dict[str, int]:
    if not pinned:
        return {}
    unknown = sorted(str(k) for k in pinned if str(k) not in _ALLOWED_PINNED_AXES)
    if unknown:
        raise ModelingError(f"unknown_pinned_parallel_axis:{label}:{','.join(unknown)}")
    return {str(k): int(v) for k, v in pinned.items()}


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
    if dep_norm == "pd_decode" and ttft_sla_ms is not None:
        raise ModelingError(
            "pd_decode_ttft_unavailable:ttft_sla_ms must be None when deployment_mode='pd_decode'"
        )
    if dep_norm == "pd_prefill" and tpot_sla_ms is not None and not override_role_promoted:
        raise ModelingError(
            "pd_prefill_rejects_decode_sla:tpot_sla_ms must be None when deployment_mode='pd_prefill'"
        )
    ttft_required = (dep_norm != "pd_decode") and not allow_unconstrained_ttft
    tpot_required = dep_norm != "pd_prefill" and output_tokens != 1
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
    if dep_norm == "pd_disaggregated" and n_dev < MIN_DISAGGREGATED_DEVICES:
        raise ModelingError(f"pd_disaggregated_requires_at_least_two_devices:{n_dev}")
    prompt = check_pos_int("prompt_tokens", prompt_tokens, minimum=1)
    output = check_pos_int("output_tokens", output_tokens, minimum=1)
    ttft = (
        math.inf if (dep_norm == "pd_decode" or (ttft_sla_ms is None and allow_unconstrained_ttft))
        else check_pos_float("ttft_sla_ms", ttft_sla_ms)
    )
    tpot = (
        math.inf if dep_norm == "pd_prefill" or tpot_sla_ms is None
        else check_pos_float("tpot_sla_ms", tpot_sla_ms)
    )
    return n_dev, prompt, output, ttft, tpot, dep_norm


def _build_deployment_outcome(
    *,
    dep_norm: DeploymentMode,
    winner_row: Mapping[str, JsonTree] | None,
    all_candidates: Sequence[Mapping[str, JsonTree]],
    recommended_case: dict[str, JsonTree] | None,
    prefill_case: dict[str, JsonTree] | None,
    decode_case: dict[str, JsonTree] | None,
    ttft: float,
    tpot: float,
    search_coverage: Mapping[str, int] | None,
) -> DeploymentOutcome:
    cov_items = tuple((str(k), max(0, int(v))) for k, v in (search_coverage or {}).items())
    ttft_avail: Literal["unavailable", "unconstrained", "measured"] = (
        "unavailable" if dep_norm == "pd_decode"
        else ("unconstrained" if math.isinf(ttft) else "measured")
    )
    tpot_avail: Literal["unavailable", "unconstrained", "measured"] = (
        "unavailable" if dep_norm == "pd_prefill"
        else ("unconstrained" if math.isinf(tpot) else "measured")
    )
    if winner_row is None:
        witness = next((row for row in all_candidates if row.get("failed_sla_dimensions")), None)
        if witness is None:
            witness = next((row for row in all_candidates if row.get("limiting_constraint") or row.get("infeasible_reason")), {})
        first_reason = witness.get("limiting_constraint") or witness.get("infeasible_reason") or "infeasible"
        max_b_vram = max((_integer(r.get("b_vram_max", 0) or 0) for r in all_candidates), default=0)
        cfg_seqs = max((_integer(r.get("configured_max_num_seqs", 0) or 0) for r in all_candidates), default=0)
        return DeploymentOutcome(
            status="infeasible", deployment_mode=dep_norm,
            actual_transfer_mode="none", limiting_constraint=str(first_reason),
            physical_b_vram_max=max_b_vram, configured_max_num_seqs=cfg_seqs,
            feasible_b_per_dp=0, verified_ttft_ms=Metric.present(_number(witness.get("ttft_ms"))) if witness.get("ttft_ms") else Metric.unobserved(),
            verified_tpot_ms=Metric.present(_number(witness.get("effective_tpot_ms"))) if witness.get("effective_tpot_ms") else Metric.unobserved(),
            ttft_availability=ttft_avail, tpot_availability=tpot_avail,
            winner_case=EMPTY_SLOT, prefill_case=EMPTY_SLOT, decode_case=EMPTY_SLOT,
            search_coverage=cov_items,
        )
    raw_ttft = winner_row.get("ttft_ms")
    raw_tpot = winner_row.get("effective_tpot_ms")
    v_ttft = (
        None if (dep_norm == "pd_decode" or raw_ttft is None or _number(raw_ttft) <= 0.0)
        else _number(raw_ttft)
    )
    v_tpot = (
        None if (dep_norm == "pd_prefill" or raw_tpot is None or _number(raw_tpot) <= 0.0)
        else _number(raw_tpot)
    )
    return DeploymentOutcome(
        status="feasible",
        deployment_mode=dep_norm,
        actual_transfer_mode=str(winner_row.get("pd_transfer_mode") or "none"),
        limiting_constraint=str(winner_row.get("limiting_constraint") or winner_row.get("operating_regime") or ""),
        physical_b_vram_max=max(0, _integer(winner_row.get("b_vram_max", 0) or 0)),
        configured_max_num_seqs=max(0, _integer(winner_row.get("configured_max_num_seqs", 0) or 0)),
        feasible_b_per_dp=max(0, _integer(winner_row.get("b_feasible", 0) or 0)),
        verified_ttft_ms=Metric.present(v_ttft) if v_ttft is not None else (
            Metric.not_applicable() if dep_norm == "pd_decode" else Metric.unobserved()
        ),
        verified_tpot_ms=Metric.present(v_tpot) if v_tpot is not None else (
            Metric.not_applicable() if dep_norm == "pd_prefill" else Metric.unobserved()
        ),
        ttft_availability=ttft_avail,
        tpot_availability=tpot_avail,
        winner_case=EMPTY_SLOT if recommended_case is None else Slot.of(parse_case(recommended_case)),
        prefill_case=EMPTY_SLOT if prefill_case is None else Slot.of(parse_case(prefill_case)),
        decode_case=EMPTY_SLOT if decode_case is None else Slot.of(parse_case(decode_case)),
        search_coverage=cov_items,
    )


def _outcome_to_dict(outcome: DeploymentOutcome) -> dict[str, JsonTree]:
    """Serialize a validated ``DeploymentOutcome`` to JSON-safe primitives."""
    return {
        "status": str(outcome.status),
        "deployment_mode": str(outcome.deployment_mode),
        "actual_transfer_mode": str(outcome.actual_transfer_mode),
        "limiting_constraint": str(outcome.limiting_constraint),
        "physical_b_vram_max": int(outcome.physical_b_vram_max),
        "configured_max_num_seqs": int(outcome.configured_max_num_seqs),
        "feasible_b_per_dp": int(outcome.feasible_b_per_dp),
        "requested_concurrency": _slot_value(outcome.requested_concurrency),
        "verified_ttft_ms": outcome.verified_ttft_ms.value if outcome.verified_ttft_ms.status == "present" else None,
        "verified_tpot_ms": outcome.verified_tpot_ms.value if outcome.verified_tpot_ms.status == "present" else None,
        "ttft_availability": str(outcome.ttft_availability),
        "tpot_availability": str(outcome.tpot_availability),
        "has_winner_case": outcome.winner_case.present,
        "search_coverage": dict(outcome.search_coverage),
    }


_AxesKey = tuple[tuple[str, int], ...]
_RowKey = tuple[str, str, int, int, _AxesKey, _AxesKey, str]


def canonical_deployment_row_key(row: Mapping[str, JsonTree]) -> _RowKey:
    """Deterministic total-order tie-break key across workers (``W=1 == W=N``)."""
    par = _record_or_empty(row.get("parallel") or row.get("decode_parallel"))
    p_par = _record_or_empty(row.get("prefill_parallel"))
    return (
        str(row.get("deployment_mode") or ""),
        str(row.get("pd_transfer_mode") or ""),
        _integer(row.get("used_dies", 0) or 0),
        _integer(row.get("mtp_proposal_tokens", 0) or 0),
        tuple(sorted((str(k), int(v)) for k, v in par.items() if isinstance(v, (int, float)) and not isinstance(v, bool))),
        tuple(sorted((str(k), int(v)) for k, v in p_par.items() if isinstance(v, (int, float)) and not isinstance(v, bool))),
        str(row.get("pd_ratio") or ""),
    )


def _evaluate_winner_macro_wall(
    winner_row: Mapping[str, JsonTree] | None,
    recommended_case: Mapping[str, JsonTree] | None,
    tpot_sla_ms: float,
) -> dict[str, JsonTree] | None:
    """Classify the winning deployment from its latency and usable HBM."""
    if winner_row is None or recommended_case is None or math.isinf(tpot_sla_ms):
        return None
    raw_tpot = winner_row.get("effective_tpot_ms")
    if raw_tpot is None or _number(raw_tpot) <= 0.0:
        return None
    parsed = parse_case(recommended_case)
    headroom_bytes = max(0.0, _number(winner_row.get("free_hbm_headroom_gib", 0.0) or 0.0)) * BYTES_PER_GIB
    dies = tuple(parsed.machine.dies or ())
    if not dies:
        return None
    usable_bytes = min(float(d.memory_bytes) for d in dies) * float(parsed.runtime.gpu_memory_utilization)
    used_bytes = max(0.0, usable_bytes - headroom_bytes)
    trigger = evaluate_macro_wall_trigger(
        tpot_ms=_number(raw_tpot),
        tpot_slo_ms=float(tpot_sla_ms),
        hbm_used_bytes=used_bytes,
        hbm_usable_bytes=usable_bytes,
        hbm_headroom_bytes=headroom_bytes,
    )
    return dict(trigger.to_dict())


def _finalize_optimal_deployment(
    *,
    model_id: str,
    sku: str,
    n_dev: int,
    prompt: int,
    output: int,
    ttft: float,
    tpot: float,
    dep_norm: DeploymentMode,
    all_candidates: list[dict[str, JsonTree]],
    coloc_entries: list[tuple[dict[str, JsonTree], dict[str, JsonTree]]],
    pd_entries: list[tuple[dict[str, JsonTree], dict[str, JsonTree], dict[str, JsonTree]]],
    prefill_entries: list[tuple[dict[str, JsonTree], dict[str, JsonTree]]] | None = None,
    search_coverage: Mapping[str, int] | None = None,
) -> dict[str, JsonTree]:
    dep_mode = validate_deployment_mode(dep_norm)
    def deployment_rank(entry: Sequence[Mapping[str, JsonTree]]) -> tuple[int, float, float, float, int, str, _RowKey]:
        return _rank_single_pool_row(entry[0])

    def prefill_rank(entry: Sequence[Mapping[str, JsonTree]]) -> tuple[float, int, float, _RowKey]:
        return _rank_pd_prefill_row(entry[0])

    best_coloc_entry = max(coloc_entries, key=deployment_rank, default=None)
    best_pd_entry = max(pd_entries, key=deployment_rank, default=None)
    best_prefill_entry = max(prefill_entries or (), key=prefill_rank, default=None)
    winner_row = recommended_case = prefill_case_out = decode_case_out = None
    pd_pool_summary: dict[str, JsonTree] | None = None
    if dep_mode == "pd_prefill" and best_prefill_entry is not None:
        winner_row, prefill_case_out = best_prefill_entry[0], deepcopy(best_prefill_entry[1])
        recommended_case = deepcopy(prefill_case_out)
    elif best_pd_entry and (best_coloc_entry is None or _rank_single_pool_row(best_pd_entry[0]) >= _rank_single_pool_row(best_coloc_entry[0])):
        winner_row, prefill_case_out, decode_case_out = (
            best_pd_entry[0], deepcopy(best_pd_entry[1]), deepcopy(best_pd_entry[2]),
        )
        recommended_case = deepcopy(prefill_case_out if output <= 1 else decode_case_out)
        pd_pool_summary = {
            "pd_ratio": winner_row["pd_ratio"], "pd_die_split": winner_row["pd_die_split"],
            "prefill_pool": winner_row["prefill_pool"], "decode_pool": winner_row["decode_pool"],
            "placement_sha256": winner_row["placement_sha256"],
            "pd_transfer_mode": winner_row.get("pd_transfer_mode"),
            "prefill_instances": _integer(winner_row.get("prefill_instances", 1) or 1),
            "decode_instances": _integer(winner_row.get("decode_instances", 1) or 1),
            "prefill_used_dies": _integer(winner_row.get("prefill_used_dies", 0) or 0),
            "decode_used_dies": _integer(winner_row.get("decode_used_dies", 0) or 0),
            "used_dies": _integer(winner_row.get("used_dies", 0) or 0),
            "prefill_parallel": dict(_record_or_empty(winner_row.get("prefill_parallel"))),
            "decode_parallel": dict(_record_or_empty(winner_row.get("decode_parallel"))),
            "handoff_tpot_ms": _number(winner_row.get("handoff_tpot_ms", 0.0) or 0.0),
            "prefill_kv_rps": _number(winner_row.get("prefill_kv_rps", 0.0) or 0.0),
            "e2e_total_tps": _number(winner_row.get("e2e_total_tps", 0.0) or 0.0),
            **(
                {
                    "effective_prefill_tokens": _integer(winner_row["effective_prefill_tokens"]),
                    "prefix_hit_tokens": max(0, _integer(winner_row.get("prefix_hit_tokens", 0) or 0)),
                }
                if winner_row.get("effective_prefill_tokens") is not None else {}
            ),
        }
    elif best_coloc_entry:
        winner_row, recommended_case = best_coloc_entry[0], deepcopy(best_coloc_entry[1])
        if dep_mode == "pd_decode":
            decode_case_out = deepcopy(recommended_case)

    for row in all_candidates:
        row["candidate_id"] = canonical_sha256(canonical_deployment_row_key(row))
    outcome = _build_deployment_outcome(
        dep_norm=dep_mode, winner_row=winner_row, all_candidates=all_candidates,
        recommended_case=recommended_case, prefill_case=prefill_case_out,
        decode_case=decode_case_out, ttft=ttft, tpot=tpot, search_coverage=search_coverage,
    )
    def pareto_metric(row: Mapping[str, JsonTree]) -> float:
        if dep_mode == "pd_prefill":
            return _number(row.get("prefill_rps_per_die"))
        if dep_mode == "pd_disaggregated":
            return _number(row["goodput_cluster_tps"])
        if dep_mode == "colocated":
            return _number(row.get("goodput_tps_per_allocated_die"))
        return _single_die_decode_tps(row)

    def frontier_rank(row: Mapping[str, JsonTree]) -> tuple[int, float, _RowKey]:
        return _integer(row["used_dies"]), -pareto_metric(row), canonical_deployment_row_key(row)

    pareto_rows = sorted(_mark_pd_pareto(all_candidates, metric_fn=pareto_metric), key=frontier_rank)
    macro_wall = _evaluate_winner_macro_wall(winner_row, recommended_case, tpot)
    return {
        "schema": "mindie-sim.optimal-deployment/1",
        "model": model_id, "hardware": sku, "num_devices": n_dev,
        "prompt_tokens": prompt, "output_tokens": output,
        "ttft_sla_ms": (None if math.isinf(ttft) else ttft),
        "tpot_sla_ms": (None if math.isinf(tpot) else tpot),
        "deployment_mode": dep_mode,
        "deployment_constraint": dep_mode,
        "winner_mode": winner_row["deployment_mode"] if winner_row else None,
        "feasible": winner_row is not None,
        "deployment_outcome": {**_outcome_to_dict(outcome), "sla_dimensions": (
            winner_row.get("sla_dimensions", []) if winner_row is not None else next(
                (row["sla_dimensions"] for row in all_candidates
                 if row.get("sla_dimensions") and row.get("limiting_constraint") == outcome.limiting_constraint), []
            )
        )},
        "macro_wall": macro_wall,
        "search_coverage": dict(search_coverage or {}),
        "best_configuration": winner_row,
        "best_pd": best_pd_entry[0] if best_pd_entry else None,
        "best_colocated": best_coloc_entry[0] if (best_coloc_entry and dep_mode == "colocated") else None,
        "pareto_frontier": pareto_rows,
        "candidates": all_candidates,
        "candidate_results": [row["candidate_receipt"] for row in all_candidates if "candidate_receipt" in row],
        "recommended_case": recommended_case,
        "prefill_case": prefill_case_out,
        "decode_case": decode_case_out,
        "pd_pool_summary": pd_pool_summary,
    }


def _compose_integer(value: _ComposeOption) -> int:
    if isinstance(value, (int, float, str)) or value is None:
        return _integer(value)
    raise ModelingError("pd_expected_integer_compose_option")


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


def _compose_opt_str(opts: Mapping[str, _ComposeOption], key: str) -> str | None:
    val = opts.get(key)
    return val if isinstance(val, str) and val else None


def _compose_opt_int(opts: Mapping[str, _ComposeOption], key: str) -> int | None:
    val = opts.get(key)
    return val if isinstance(val, int) and not isinstance(val, bool) else None


def _compose_opt_float(opts: Mapping[str, _ComposeOption], key: str) -> float | None:
    val = opts.get(key)
    return float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else None


def _compose_opt_bool(opts: Mapping[str, _ComposeOption], key: str) -> bool | None:
    val = opts.get(key)
    return val if isinstance(val, bool) else None


def _topo_dim(topo: Mapping[str, int], key: str) -> int:
    val = topo.get(key)
    return val if val is not None else 1


def _resolve_solve_candidate_dict(
    call_kw: Mapping[str, _ComposeOption],
    topo_int: Mapping[str, int],
    *,
    mtp_n: int,
    accept: float | None,
    seqs: int,
    role: str,
) -> dict[str, JsonTree]:
    """Resolve one candidate topology via clean-sheet ``sim.resolve`` into a PD wire dict."""
    from mindie_agent.sim.resolve import resolve_scenario
    from mindie_agent.sim.resolve.runtime_bridge import bridge_scenario_to_contracts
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
    from mindie_agent.sim.spec.override_codec import GRAPH_MODE_ALIASES
    from mindie_agent.sim.spec.overrides import Maybe
    from mindie_agent.sim.spec.types import (
        AdmissionTier,
        FeatureTrackKind,
        GraphCaptureMode,
        WorkloadRole,
    )

    role_map: dict[str, WorkloadRole] = {
        "colocated": "colocated", "unified": "unified", "prefill": "prefill", "decode": "decode",
        "pd_prefill": "pd_prefill", "pd_decode": "pd_decode", "pd_disaggregated": "pd_disaggregated",
        "diffusion": "diffusion",
    }
    track_map: dict[str, FeatureTrackKind] = {
        "eager": "eager", "shipping": "shipping", "proposed": "proposed", "target": "target",
    }
    raw_model, raw_hw = call_kw.get("model"), call_kw.get("hardware")
    model_name = (
        raw_model if isinstance(raw_model, str)
        else str(raw_model.get("name") or "") if isinstance(raw_model, Mapping)
        else str(raw_model or "")
    )
    hw_sku = (
        raw_hw if isinstance(raw_hw, str)
        else str(raw_hw.get("sku") or raw_hw.get("name") or "a3") if isinstance(raw_hw, Mapping)
        else "a3"
    )
    tp, dp = _topo_dim(topo_int, "tp"), _topo_dim(topo_int, "dp")
    ep, pp, pcp = _topo_dim(topo_int, "ep"), _topo_dim(topo_int, "pp"), _topo_dim(topo_int, "pcp")
    dcp_raw = topo_int.get("dcp")
    dcp = dcp_raw if dcp_raw is not None else _topo_dim(topo_int, "cp")
    world_size = max(1, tp * dp * pp * pcp)
    cap_raw = call_kw.get("graph_capture_mode")
    cap_mode: Maybe[GraphCaptureMode] = (
        "eager" if call_kw.get("raw_eager") is True
        else GRAPH_MODE_ALIASES[cap_raw] if isinstance(cap_raw, str) and cap_raw in GRAPH_MODE_ALIASES
        else "eager" if call_kw.get("va_recommended") is False
        else UNSET
    )
    track_raw = call_kw.get("feature_track")
    track_val: Maybe[FeatureTrackKind] = (
        track_map[track_raw] if isinstance(track_raw, str) and track_raw in track_map else UNSET
    )
    raw_stack = call_kw.get("runtime_stack")
    stack_str: Maybe[str] = (
        raw_stack if isinstance(raw_stack, str) and raw_stack
        else str(raw_stack.get("stack_id") or raw_stack.get("id") or "")
        if isinstance(raw_stack, Mapping) and (raw_stack.get("stack_id") or raw_stack.get("id"))
        else UNSET
    )
    raw_quant = call_kw.get("quant")
    quant_str: Maybe[str] = (
        raw_quant if isinstance(raw_quant, str) and raw_quant
        else str(raw_quant["name"]) if isinstance(raw_quant, Mapping) and raw_quant.get("name")
        else UNSET
    )
    layers_opt = _compose_opt_int(call_kw, "layers")
    expert_spec = ExpertOverrides(layers=layers_opt if layers_opt is not None else UNSET)
    is_cert = (
        call_kw.get("admission_mode") == SimulationAdmissionMode.CERTIFIED_SHIPPING.value
        and not expert_spec.has_structural_mutation
    )
    tier: AdmissionTier = "certified_shipping" if is_cert else "structural_probe"
    mapped_role = role_map.get(role)
    wl_role: Maybe[WorkloadRole] = mapped_role if mapped_role is not None else UNSET
    rpn_opt = _compose_opt_int(call_kw, "ranks_per_node")
    topo_preset = _compose_opt_str(call_kw, "topology_preset")
    sp_opt = _compose_opt_bool(call_kw, "sp")
    sh_dp_opt = _compose_opt_bool(call_kw, "enable_shared_expert_dp")
    kv_dt = _compose_opt_str(call_kw, "kv_cache_dtype")
    idx_dt = _compose_opt_str(call_kw, "indexer_kv_dtype")
    mso_opt = _compose_opt_bool(call_kw, "multistream_overlap_shared_expert")
    engram_opt = _compose_opt_bool(call_kw, "engram_cpu_offload")
    prompt_opt = _compose_opt_int(call_kw, "prompt_tokens")
    output_opt = _compose_opt_int(call_kw, "output_tokens")
    prefix_opt = _compose_opt_int(call_kw, "prefix_tokens")
    batched_opt = _compose_opt_int(call_kw, "max_num_batched_tokens")
    ttft_opt = _compose_opt_float(call_kw, "ttft_slo_ms")
    tpot_opt = _compose_opt_float(call_kw, "tpot_slo_ms")
    sim_spec = SimulationSpec(
        model=model_name,
        hardware=HardwareTarget(
            sku=hw_sku, num_devices=world_size,
            ranks_per_node=rpn_opt if rpn_opt is not None else UNSET,
            topology_preset=topo_preset if topo_preset is not None else UNSET,
        ),
        parallel=SpecParallelSpec(
            tp=tp, dp=dp, ep=ep, pp=pp, pcp=pcp, dcp=dcp,
            sp=sp_opt if sp_opt is not None else UNSET,
            shared_expert_dp=sh_dp_opt if sh_dp_opt is not None else UNSET,
        ),
        env=RuntimeEnv(stack=stack_str),
        opt=OptimizationSpec(
            quant=quant_str,
            kv_cache_dtype=kv_dt if kv_dt is not None else UNSET,
            indexer_kv_dtype=idx_dt if idx_dt is not None else UNSET,
            graph_capture=cap_mode,
            multistream_shared_expert=mso_opt if mso_opt is not None else UNSET,
            engram_cpu_offload=engram_opt if engram_opt is not None else UNSET,
            feature_track=track_val,
        ),
        speculation=SpeculationSpec(
            method="mtp" if int(mtp_n) > 0 else UNSET,
            proposal_tokens=int(mtp_n) if int(mtp_n) > 0 else UNSET,
            acceptance_length=accept if (int(mtp_n) > 0 and accept is not None) else UNSET,
        ),
        workload=WorkloadSpec(
            prompt_tokens=prompt_opt if prompt_opt is not None else UNSET,
            output_tokens=output_opt if output_opt is not None else UNSET,
            prefix_tokens=prefix_opt if prefix_opt is not None else UNSET,
            max_num_seqs=seqs,
            max_num_batched_tokens=batched_opt if batched_opt is not None else UNSET,
            role=wl_role,
            ttft_slo_ms=ttft_opt if ttft_opt is not None else UNSET,
            tpot_slo_ms=tpot_opt if tpot_opt is not None else UNSET,
        ),
        expert=expert_spec,
        admission_tier=tier,
    )
    scenario = resolve_scenario(sim_spec, enforce_production_admission=is_cert)
    case, _, _, _ = bridge_scenario_to_contracts(scenario)
    composed = _case_to_pd_dict(case)
    if ttft_opt is not None or tpot_opt is not None:
        slo_raw = composed.get("slo")
        slo_map: dict[str, JsonTree] = dict(slo_raw) if isinstance(slo_raw, Mapping) else {}
        if ttft_opt is not None:
            slo_map["ttft_ms"] = ttft_opt
        if tpot_opt is not None:
            slo_map["tpot_ms"] = tpot_opt
        composed["slo"] = slo_map
    return composed


def _make_solve_compose_fn(spec: _ComposeSpec) -> _Composer:
    from mindie_agent.sim.spec.diagnostics import SimDiagnosticError

    base_kw = {k: v for k, v in spec.options.items() if k != "role"}
    composed_cases: OrderedDict[str, dict[str, JsonTree]] = OrderedDict()

    def compose_for(
        topo: Mapping[str, int],
        mtp_n: int,
        role: str = "colocated",
        *,
        max_num_seqs_override: int | None = None,
    ) -> dict[str, JsonTree] | _RejectedTopology:
        if int(mtp_n) <= 0:
            accept: float | None = _SINGLE_TOKEN_ACCEPTANCE
        elif spec.mtp_acceptance_length is not None:
            accept = spec.mtp_acceptance_length
        else:
            accept = None
        eff_seqs = (
            int(max_num_seqs_override) if max_num_seqs_override is not None
            else (spec.max_sequences_per_dp if spec.max_sequences_per_dp is not None else MIN_ADMISSION_PROBE_SEQS)
        )
        verify_width = 1 + max(0, int(mtp_n))
        call_kw = dict(base_kw)
        if "feature_track" in call_kw and call_kw["feature_track"] is not None:
            call_kw["feature_track"] = _compose_track_arg(str(call_kw["feature_track"]))
        seqs = max(1, eff_seqs)
        call_kw["max_num_seqs"] = seqs
        if role == "pd_decode":
            call_kw["ttft_slo_ms"] = None
            cur_batched = _compose_integer(call_kw.get("max_num_batched_tokens"))
            call_kw["max_num_batched_tokens"] = max(cur_batched, seqs * verify_width)
        elif role == "pd_prefill":
            call_kw["tpot_slo_ms"] = None
            seq_floor = max(seqs, DEFAULT_CHUNKED_BATCH_SEQ_FLOOR)
            chunk_cap = max(DEFAULT_CHUNKED_PREFILL_TOKENS, seq_floor * verify_width)
            if spec.prompt > chunk_cap:
                call_kw["max_num_batched_tokens"] = chunk_cap
        else:
            seq_floor = max(seqs, DEFAULT_CHUNKED_BATCH_SEQ_FLOOR)
            chunk_cap = max(DEFAULT_CHUNKED_PREFILL_TOKENS, seq_floor * verify_width)
            if spec.prompt > chunk_cap:
                call_kw["max_num_batched_tokens"] = chunk_cap
            elif call_kw.get("max_num_batched_tokens") is not None:
                call_kw["max_num_batched_tokens"] = max(
                    _compose_integer(call_kw["max_num_batched_tokens"]), seqs * verify_width,
                )
        topo_int = {k: int(v) for k, v in topo.items()}
        cache_key: str | None = None
        if (isinstance(call_kw.get("model"), (str, Mapping))
                and isinstance(call_kw.get("hardware"), (str, Mapping))):
            cache_key = json.dumps(
                (call_kw, role, topo_int, mtp_n, accept),
                sort_keys=True, separators=(",", ":"), default=repr,
            )
        if cache_key is not None and cache_key in composed_cases:
            composed_cases.move_to_end(cache_key)
            return composed_cases[cache_key].copy()
        try:
            composed = _resolve_solve_candidate_dict(
                call_kw, topo_int, mtp_n=mtp_n, accept=accept, seqs=seqs, role=role,
            )
            if cache_key is not None:
                composed_cases[cache_key] = composed.copy()
                while len(composed_cases) > _SOLVE_COMPOSE_CACHE_MAX:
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
    overrides_clean = {k: v for k, v in (compose_overrides or {}).items() if v is not None}
    overrides_clean["admission_mode"] = SimulationAdmissionMode(admission_mode).value
    override_role = overrides_clean.pop("role", None)
    raw_dep = deployment_mode if deployment_mode is not None else deployment
    override_role_promoted = False
    if (raw_dep is not None and str(raw_dep).strip().lower() == "colocated"
            and isinstance(override_role, str)
            and override_role.strip().lower() in {"pd_decode", "pd_prefill"}):
        raw_dep = override_role.strip().lower()
        override_role_promoted = True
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
            or (pool_prefix_hit_ratio and dep_norm != "pd_prefill")
        ),
    )
    if first_token_boundary not in ("prefill_commit", "post_handoff_commit"):
        raise ModelingError(f"invalid_first_token_boundary:{first_token_boundary}")
    if dep_norm != "pd_disaggregated" and (
        arrival_rps is not None or itl_sla_ms is not None or first_token_boundary != "prefill_commit"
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
    coloc_pin = _validate_pinned_axes(pinned_parallel, "pinned_parallel")
    p_pin = _validate_pinned_axes(
        pinned_prefill_parallel if pinned_prefill_parallel is not None else coloc_pin,
        "pinned_prefill_parallel",
    )
    d_pin = _validate_pinned_axes(
        pinned_decode_parallel if pinned_decode_parallel is not None else coloc_pin,
        "pinned_decode_parallel",
    )

    from mindie_agent.sim.backends import ascend_profiles, resolve_ascend_sku
    from mindie_agent.sim.backends.ascend import DERIVED_ASCEND_SKUS
    from mindie_agent.sim.catalog.loading import load_model as _load_catalog_model

    hw_input = (
        str(hardware.get("sku") or hardware.get("name") or "a3")
        if isinstance(hardware, Mapping)
        else str(hardware)
    )
    sku, _ = resolve_ascend_sku(hw_input)
    profiles = ascend_profiles()
    profile = profiles.get(sku)
    if profile is None and sku in DERIVED_ASCEND_SKUS:
        profile = profiles.get(DERIVED_ASCEND_SKUS[sku]["base"])
    arch_raw = profile.get("architecture") if profile is not None else None
    hw_family = (arch_raw if isinstance(arch_raw, str) and arch_raw else "A3").lower()
    model_key = (
        str(model.get("name") or "") if isinstance(model, Mapping) else str(model)
    )
    model_spec = _load_catalog_model(model_key)
    model_id = str(model) if isinstance(model, str) else str(model_spec.name)
    rec_topo: Mapping[str, JsonTree] | None = None
    is_moe = any(plan.ffn == "moe" for plan in model_spec.layer_plans)
    eff_layers = int(layers) if layers is not None else int(model_spec.layers)
    mtp_grid: tuple[int, ...] = (
        (0,) if (raw_eager or mtp_proposal_tokens == 0)
        else (int(mtp_proposal_tokens),) if mtp_proposal_tokens is not None
        else (0,)
    )
    common_kw: dict[str, _ComposeOption] = dict(
        model=model, hardware=hardware, prompt_tokens=prompt, output_tokens=output,
        ttft_slo_ms=(None if math.isinf(ttft) else ttft),
        tpot_slo_ms=(None if math.isinf(tpot) else tpot),
        quant=quant, layers=layers, ranks_per_node=ranks_per_node, topology_preset=topology_preset,
        va_recommended=va_recommended, raw_eager=raw_eager, feature_track=feature_track,
        runtime_stack=runtime_stack, optimizations=optimizations,
        exclude_optimizations=exclude_optimizations, engram_cpu_offload=engram_cpu_offload,
        multistream_overlap_shared_expert=multistream_overlap_shared_expert,
        enable_shared_expert_dp=enable_shared_expert_dp, sp=sp,
        graph_capture_mode=graph_capture_mode, kv_cache_dtype=kv_cache_dtype,
        indexer_kv_dtype=indexer_kv_dtype, parallel="fixed", homogeneous_graph_reuse="auto",
        **overrides_clean,
    )
    if dep_norm == "pd_prefill" and float(pool_prefix_hit_ratio) > 0.0 and "prefix_tokens" not in common_kw:
        hit_r = float(pool_prefix_hit_ratio)
        if hit_r < 0.0 or hit_r > 1.0:
            raise ModelingError(f"invalid_pool_prefix_hit_ratio:{pool_prefix_hit_ratio}")
        common_kw["prefix_tokens"] = min(int(math.floor(prompt * hit_r)), max(0, prompt - 1))
    pinned_dcp_roles = frozenset(
        role for role, pins in (("colocated", coloc_pin), ("pd_prefill", p_pin), ("pd_decode", d_pin))
        if "dcp" in pins or "cp" in pins
    )
    compose_spec = _ComposeSpec(common_kw, prompt, max_sequences_per_dp, mtp_acceptance_length, pinned_dcp_roles)
    compose_for = _make_solve_compose_fn(compose_spec)
    probe_role = "pd_prefill" if dep_norm == "pd_disaggregated" else dep_norm
    fleet_capacity = None
    if deadline is None or not deadline.is_expired():
        probe = compose_for({"dp": 1, "tp": 1, "ep": 1, "pp": 1, "pcp": 1, "dcp": 1}, 0, probe_role)
        if not isinstance(probe, _RejectedTopology):
            fleet_capacity = Memory.fleet_weight_capacity(
                parse_case(probe), allocated_dies=n_dev,
                role_copies=2 if dep_norm == "pd_disaggregated" else 1,
            )

    all_candidates: list[dict[str, JsonTree]] = []
    coloc_entries: list[tuple[dict[str, JsonTree], dict[str, JsonTree]]] = []
    prefill_entries: list[tuple[dict[str, JsonTree], dict[str, JsonTree]]] = []
    pd_entries: list[tuple[dict[str, JsonTree], dict[str, JsonTree], dict[str, JsonTree]]] = []
    coverage: dict[str, int] = {}

    c11_active = c11_backend_active()
    with (
        _active_sweep_deadline(deadline),
        SimHeartbeatEmitter("deployment_sweep", active_workers=eff_workers, quiet=quiet,
                            c11_active=c11_active) as heartbeat,
    ):
        budget = _SweepBudget(deadline, heartbeat)
        if fleet_capacity is not None and fleet_capacity.excludes_fleet:
            coverage = dict(total_candidates=0, exact_evaluated=0, static_rejected=0)
            all_candidates.append(dict(
                deployment_mode=dep_norm, used_dies=0, feasible=False,
                infeasible_reason="fleet_checkpoint_hbm_oom",
            ))
        elif dep_norm in {"colocated", "pd_decode"}:
            c_rows, coloc_entries, coverage = _search_single_pool_deployments(
                compose_for, dep_mode=dep_norm, compose_spec=compose_spec, num_devices=n_dev, is_moe=is_moe, layers=eff_layers,
                model_spec=model_spec, rec_topo=rec_topo, pinned=(d_pin if dep_norm == "pd_decode" else coloc_pin),
                mtp_grid=mtp_grid, prompt=prompt, output=output, ttft=ttft, tpot=tpot,
                max_sequences_per_dp=max_sequences_per_dp, max_concurrency=max_concurrency,
                apply_target_envelope=apply_target_envelope,
                allow_unbound_formula=allow_unbound_formula,
                granted_workers=eff_workers, budget=budget,
            )
            all_candidates.extend(c_rows)
        elif dep_norm == "pd_prefill":
            pf_rows, prefill_entries, coverage = _search_pd_prefill_deployments(
                compose_for, num_devices=n_dev, is_moe=is_moe, layers=eff_layers,
                model_spec=model_spec, rec_topo=rec_topo, pinned=p_pin, mtp_grid=mtp_grid,
                prompt=prompt, output=output, ttft=ttft, apply_target_envelope=apply_target_envelope,
                allow_unbound_formula=allow_unbound_formula,
                granted_workers=eff_workers, budget=budget,
            )
            all_candidates.extend(pf_rows)
        elif dep_norm == "pd_disaggregated":
            assert pd_transfer_mode is not None
            p_rows, pd_entries, coverage = _search_pd_deployments(
                compose_for, model_id=model_id, hw_family=hw_family,
                num_devices=n_dev, is_moe=is_moe, layers=eff_layers,
                model_spec=model_spec, rec_topo=rec_topo, p_pin=p_pin, d_pin=d_pin, mtp_grid=mtp_grid,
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

    report = _finalize_optimal_deployment(
        model_id=model_id, sku=sku, n_dev=n_dev, prompt=prompt, output=output,
        ttft=ttft, tpot=tpot, dep_norm=dep_norm, all_candidates=all_candidates,
        coloc_entries=coloc_entries, pd_entries=pd_entries,
        prefill_entries=prefill_entries,
        search_coverage=coverage,
    )
    if fleet_capacity is not None:
        fleet_record: dict[str, JsonTree] = asdict(fleet_capacity)
        report["fleet_weight_capacity"] = fleet_record
    completed = coverage.get("exact_evaluated", 0)
    total = coverage.get("total_replay_candidates") or coverage.get("total_candidates", completed)
    unresolved = coverage.get("unresolved_candidates", total - completed
                              - coverage.get("static_rejected", 0) - coverage.get("pruned_by_upper_bound", 0))
    final_coverage: dict[str, JsonTree] = dict(coverage)
    final_coverage.update(completed_candidates=completed, unresolved_candidates=unresolved)
    report["search_coverage"] = final_coverage
    outcome = _mutable_record(report["deployment_outcome"])
    outcome["search_coverage"] = final_coverage.copy()
    outcome["requested_concurrency"] = max_concurrency
    report["deployment_outcome"] = outcome
    report.update(
        completed_candidates=completed, unresolved_candidates=unresolved,
        total_candidates=total, best_feasible_so_far=report["best_configuration"],
        elapsed_s=time.monotonic() - started,
    )
    if unresolved:
        outcome["status"] = "budget_incomplete"
        report.update(status="partial_budget_exceeded", budget_exceeded=True,
                      error_code="SIM_BUDGET_EXHAUSTED",
                      budget_s=deadline.remaining_s(now=started) if deadline is not None else None,
                      c11_active=c11_active)
    return _public_report(report)


_AutoValue = JsonTree | Path | EfficiencyCurve | Mapping[str, "_AutoValue"]


def _dispatch_auto_deployment_solver(**kwargs: _AutoValue) -> dict[str, JsonTree]:
    solve: partial[dict[str, PlainJsonValue]] = partial(solve_optimal_deployment)
    return dict(solve(**kwargs))


# Clean-slate: auto-deployment registration is owned by sim/resolve.


__all__ = [
    "AUTO_PD_TRANSFER_MODES",
    "VALID_PD_TRANSFER_MODES",
    "solve_optimal_deployment",
    "sweep_pd_disaggregation_ratios",
]
