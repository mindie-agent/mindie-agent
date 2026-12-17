#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compare four ordered-oracle exports on the same TS cases, offline.

The first axis is structure and the second is the primitive table. For example,
--new-old takes new structure and old parameters. Inputs are JSON or JSON.gz
with an entries array. This command never runs Sim or reads the primitive tables.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from statistics import median
from types import MappingProxyType
from typing import Final, TypedDict

CELLS = ("old_old", "new_old", "old_new", "new_new")
# Coefficients in CELLS order. A positive APE difference is a regression.
EFFECTS = {
    "structure_at_old_params": (-1, 1, 0, 0),
    "structure_at_new_params": (0, 0, -1, 1),
    "params_at_old_structure": (-1, 0, 1, 0),
    "params_at_new_structure": (0, -1, 0, 1),
    "net": (-1, 0, 0, 1),
    "interaction": (1, -1, -1, 1),
}
DIMENSIONS = ("hw_sku", "quant_group", "model_key", "topology")


class Field(StrEnum):
    """The report consumes only these declared export fields."""

    TIER = "tier"
    HW_SKU = "hw_sku"
    MODEL_KEY = "model_key"
    CASE_ID = "case_id"
    IMAGE_TRACK = "image_track"
    COUPLING_ID = "coupling_id"
    RANK = "rank"
    STACK_PIN = "stack_pin"
    CANN_VERSION = "cann_version"
    VLLM_ASCEND_GIT_SHA = "vllm_ascend_git_sha"
    EFFECTIVE_BS_PER_DP = "effective_bs_per_dp"
    DECODE_CONTEXT = "decode_context"
    IS_MTP = "is_mtp"
    QUANT_REQUESTED = "quant_requested"
    KV_DTYPE_REQUESTED = "kv_dtype_requested"
    RELEASE_TRACK = "release_track"
    TP = "tp"
    PP = "pp"
    DP = "dp"
    EP = "ep"
    PCP = "pcp"
    DCP = "dcp"
    SP = "sp"
    QUANT = "quant"
    KV_CACHE_DTYPE = "kv_cache_dtype"
    PROMPT_TOKENS = "prompt_tokens"
    OUTPUT_TOKENS = "output_tokens"
    CONCURRENCY = "concurrency"
    LAYERS = "layers"
    N_ROUTED_EXPERTS = "n_routed_experts"
    NUM_EXPERTS_PER_TOK = "num_experts_per_tok"
    ROLE = "role"
    STACK_VERSION = "stack_version"
    SPEC_METHOD = "spec_method"
    OBS_TARGET_SPAN_MS = "obs_target_span_ms"
    OBS_FWD_MS = "obs_fwd_ms"
    OBS_FWD_RANK0_MS = "obs_fwd_rank0_ms"
    OBS_FWD_MAX_RANK_MS = "obs_fwd_max_rank_ms"
    OBS_STEP_WALL_MS = "obs_step_wall_ms"
    DEV_SUM_MS = "dev_sum_ms"
    TARGET_DEV_SUM_MS = "target_dev_sum_ms"
    HCCL_OP_EXPANSION_MODE = "hccl_op_expansion_mode"
    HCCL_OP_EXPANSION_FORCED_ONLY = "hccl_op_expansion_forced_only"
    GRAPH_CAPTURE_MODE = "graph_capture_mode"
    ENABLE_FLASHCOMM1 = "enable_flashcomm1"
    ENABLE_FUSED_MC2 = "enable_fused_mc2"
    ENABLE_NPUGRAPH_EX = "enable_npugraph_ex"
    ENABLE_SHARED_EXPERT_DP = "enable_shared_expert_dp"
    MULTISTREAM_OVERLAP_SHARED_EXPERT = "multistream_overlap_shared_expert"
    ENABLE_FORCE_EPLB = "enable_force_eplb"
    SCOPED_TP_CONFIG = "scoped_tp_config"
    INDEXER_KV_DTYPE = "indexer_kv_dtype"
    MECHANISM = "mechanism"
    MECHANISMS = "mechanisms"
    INCOMPARABLE_MECHANISMS = "incomparable_mechanisms"
    INCOMPARABLE_REASON = "incomparable_reason"
    NON_COMPARABLE_REASON = "non_comparable_reason"
    POOL_ENTRY_ID = "pool_entry_id"
    STATUS = "status"
    QUANT_GROUP = "quant_group"
    OPTIONS = "options"
    TIMING = "timing"
    COMPARISON = "comparison"
    TOPOLOGY = "topology"
    PARALLEL_STRATEGY = "parallel_strategy"
    MECHANISM_COMPARABLE = "mechanism_comparable"
    COMPARABLE = "comparable"
    NUM_SILICON_LAUNCHES = "num_silicon_launches"
    EXACT_ORDERED_MATCH = "exact_ordered_match"
    OBSERVED_LAUNCHES = "observed_launches"
    PREDICTED_LAUNCHES = "predicted_launches"
    OBSERVED_WORK_US = "observed_work_us"
    ABSOLUTE_WORK_ERROR_US = "absolute_work_error_us"
    FIRST_DIVERGENCE = "first_divergence"
    STREAM_TOPOLOGY_MATCHES = "stream_topology_matches"
    MISSING = "missing"
    UNEXPECTED = "unexpected"
    ENTRIES = "entries"
    IS_PP = "is_pp"
    SIL_OP = "sil_op"
    SIM_OP = "sim_op"
    TARGET_SIGNED_PCT = "target_signed_pct"
    TARGET_APE_PCT = "target_ape_pct"
    FWD_SIGNED_PCT = "fwd_signed_pct"
    FWD_APE_PCT = "fwd_ape_pct"
    STEP_SIGNED_PCT = "step_signed_pct"
    STEP_APE_PCT = "step_ape_pct"


IDENTITY = (
    Field.TIER, Field.HW_SKU, Field.MODEL_KEY, Field.CASE_ID, Field.IMAGE_TRACK, Field.COUPLING_ID, Field.RANK,
    Field.STACK_PIN, Field.CANN_VERSION, Field.VLLM_ASCEND_GIT_SHA, Field.EFFECTIVE_BS_PER_DP, Field.DECODE_CONTEXT,
    Field.IS_MTP, Field.QUANT_REQUESTED, Field.KV_DTYPE_REQUESTED, Field.RELEASE_TRACK,
)
TOPOLOGY = (Field.TP, Field.PP, Field.DP, Field.EP, Field.PCP, Field.DCP, Field.SP)
WORKLOAD = (
    *TOPOLOGY, Field.QUANT, Field.KV_CACHE_DTYPE, Field.PROMPT_TOKENS, Field.OUTPUT_TOKENS, Field.CONCURRENCY,
    Field.LAYERS, Field.N_ROUTED_EXPERTS, Field.NUM_EXPERTS_PER_TOK, Field.ROLE, Field.STACK_VERSION, Field.SPEC_METHOD,
)
OBSERVED = (
    Field.OBS_TARGET_SPAN_MS, Field.OBS_FWD_MS, Field.OBS_FWD_RANK0_MS, Field.OBS_FWD_MAX_RANK_MS,
    Field.OBS_STEP_WALL_MS, Field.DEV_SUM_MS, Field.TARGET_DEV_SUM_MS,
)
MECHANISMS = (
    Field.HCCL_OP_EXPANSION_MODE, Field.HCCL_OP_EXPANSION_FORCED_ONLY, Field.GRAPH_CAPTURE_MODE,
    Field.ENABLE_FLASHCOMM1, Field.ENABLE_FUSED_MC2, Field.ENABLE_NPUGRAPH_EX, Field.ENABLE_SHARED_EXPERT_DP,
    Field.MULTISTREAM_OVERLAP_SHARED_EXPERT, Field.ENABLE_FORCE_EPLB, Field.SCOPED_TP_CONFIG,
    Field.INDEXER_KV_DTYPE, Field.MECHANISM, Field.MECHANISMS,
)
ANNOTATIONS = (Field.INCOMPARABLE_MECHANISMS, Field.INCOMPARABLE_REASON, Field.NON_COMPARABLE_REASON)
ROW_FIELDS = frozenset((
    *IDENTITY, *TOPOLOGY, *MECHANISMS, *ANNOTATIONS, Field.POOL_ENTRY_ID, Field.STATUS, Field.QUANT_GROUP,
    Field.OPTIONS, Field.TIMING, Field.COMPARISON, Field.TOPOLOGY, Field.PARALLEL_STRATEGY, Field.MECHANISM_COMPARABLE,
    Field.COMPARABLE, Field.NUM_SILICON_LAUNCHES,
))
COMPARISON_FIELDS = frozenset((
    Field.EXACT_ORDERED_MATCH, Field.OBSERVED_LAUNCHES, Field.PREDICTED_LAUNCHES, Field.OBSERVED_WORK_US,
    Field.ABSOLUTE_WORK_ERROR_US, Field.FIRST_DIVERGENCE, Field.STREAM_TOPOLOGY_MATCHES, Field.MISSING, Field.UNEXPECTED,
))

IDENTITY_FIELDS = ROW_FIELDS.difference({Field.OPTIONS, Field.TIMING, Field.COMPARISON})
_OPTION_KEYS = frozenset((*MECHANISMS, *WORKLOAD))


class Tier(StrEnum):
    TIMING = "TS"
    STRUCTURAL = "STR"
    NEGATIVE = "NGP"


class Order(StrEnum):
    EXACT = "exact"
    DIFFERENT = "different"
    UNKNOWN = "unknown"


class Clock(StrEnum):
    PRIMARY = "primary"
    TARGET = "target"
    FORWARD = "fwd"
    STEP = "step"
    MISSING = "missing"


class Outcome(StrEnum):
    PASS = "PASS"
    MISSING = "missing"


CLOCK_FIELDS = {
    Clock.TARGET: (Field.TARGET_SIGNED_PCT, Field.TARGET_APE_PCT),
    Clock.FORWARD: (Field.FWD_SIGNED_PCT, Field.FWD_APE_PCT),
    Clock.STEP: (Field.STEP_SIGNED_PCT, Field.STEP_APE_PCT),
}
CLOCKS = tuple(CLOCK_FIELDS)
METRICS = ("med", "p90", "p95", "signed_med")


@dataclass(frozen=True, slots=True)
class _Object:
    """Preserve JSON object boundaries and arbitrary nested option values."""

    pairs: tuple[tuple[str, object], ...]

    @classmethod
    def decode(cls, pairs: list[tuple[str, object]]) -> _Object:
        # Object order is not a mechanism change. Preserve JSON's last-key semantics.
        return cls(tuple(sorted(dict(pairs).items())))


def _encode_object(value: object) -> dict[str, object]:
    if isinstance(value, _Object):
        return dict(value.pairs)
    raise TypeError(f"unexpected export value {type(value).__name__}")


@dataclass(frozen=True, slots=True)
class _Fields:
    """One enum-indexed projection. Only options retain extension names for drift checks."""

    values: Mapping[Field, object]
    extra_options: tuple[tuple[str, object], ...] = ()

    def __getitem__(self, field: Field) -> object:
        if field not in self.values:
            return None
        return self.values[field]

    def child(self, field: Field, *, retain: frozenset[Field] | None = None) -> _Fields:
        if field not in self.values:
            return _EMPTY
        return _fields(self[field], field.value, retain=retain, options=field is Field.OPTIONS)

    def annotations(self) -> list[str]:
        flags = [name.value + "=" + _text(self[name]) for name in ANNOTATIONS if self[name]]
        if self[Field.MECHANISM_COMPARABLE] is False or self[Field.COMPARABLE] is False:
            flags.append("explicitly_incomparable")
        return flags


_EMPTY = _Fields(MappingProxyType({}))


def _fields(value: object, label: str, *, retain: frozenset[Field] | None = None, options: bool = False) -> _Fields:
    if not isinstance(value, _Object):
        raise ValueError(f"{label} requires an object")
    data: dict[Field, object] = {}
    extra = []
    for name, item in value.pairs:
        try:
            field = Field(name)
        except ValueError:
            if options:
                extra.append((name, item))
            continue
        if retain is None or field in retain:
            data[field] = item
        if options and field not in _OPTION_KEYS:
            extra.append((name, item))
    return _Fields(MappingProxyType(data), tuple(extra))


@dataclass(frozen=True, slots=True)
class Entry:
    tier: Tier
    status: str
    identity: _Fields
    options: _Fields
    timing: _Fields
    comparison: _Fields

    @property
    def outcome(self) -> str:
        return f"{self.tier}/{self.status}"

    @property
    def eligible(self) -> bool:
        return self.tier is Tier.TIMING and self.status == Outcome.PASS

    @property
    def exact(self) -> bool:
        return self.comparison[Field.EXACT_ORDERED_MATCH] is True

    @property
    def topology(self) -> str:
        levels = [
            f"{key}={_text(self.options[key] if key in self.options.values else self.identity[key])}"
            for key in TOPOLOGY if key in self.options.values or key in self.identity.values
        ]
        if Field.TOPOLOGY in self.identity.values:
            explicit = self.identity[Field.TOPOLOGY]
        elif Field.TOPOLOGY in self.options.values:
            explicit = self.options[Field.TOPOLOGY]
        else:
            explicit = self.identity[Field.PARALLEL_STRATEGY]
        if explicit is not None:
            levels.insert(0, _text(explicit))
        return " ".join(levels) or "unknown"

    def dimensions(self) -> dict[str, str]:
        return {
            "hw_sku": _label(self.identity[Field.HW_SKU], "hw_sku"),
            "model_key": _label(self.identity[Field.MODEL_KEY], "model_key"),
            "quant_group": _label(self.timing[Field.QUANT_GROUP] or self.identity[Field.QUANT_GROUP] or "unknown", "quant_group"),
            "topology": self.topology,
        }


Pool = dict[str, Entry]


class Regression(TypedDict):
    pool_entry_id: str
    hw_sku: str
    quant_group: str
    model_key: str
    topology: str
    clock: Clock
    delta_pp: float
    signed_pct: dict[str, float]
    flags: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class OperatorWork:
    observed_us: float
    absolute_error_us: float


@dataclass(frozen=True, slots=True)
class Sample:
    clock: Clock
    errors: dict[Clock, float]
    order: Order
    work: OperatorWork | None
    divergence: str


@dataclass(frozen=True, slots=True)
class Case:
    pool_entry_id: str
    dimensions: dict[str, str]
    samples: tuple[Sample, ...]
    flags: tuple[str, ...]

    def signed(self, clock: Clock) -> list[float]:
        return [s.errors[s.clock if clock is Clock.PRIMARY else clock] for s in self.samples]


@dataclass(frozen=True, slots=True)
class Matrix:
    n: int
    cells: dict[str, dict[str, float]]
    deltas_pp: dict[str, dict[str, float]]
    paired: dict[str, dict[str, float]]


def _label(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing or invalid {label}")
    return value


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"invalid number for {label}")
    return float(value)


def _text(value: object) -> str:
    return value if isinstance(value, str) else json.dumps(value, default=_encode_object, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _read(path: Path) -> tuple[Pool, str]:
    data = path.read_bytes()
    raw = gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data
    payload: object = json.loads(raw, object_pairs_hook=_Object.decode)
    rows = _fields(payload, str(path))[Field.ENTRIES]
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path} requires a nonempty entries array")
    pool: Pool = {}
    for item in rows:
        row = _fields(item, "entry", retain=ROW_FIELDS)
        key = _label(row[Field.POOL_ENTRY_ID], "pool_entry_id")
        if key in pool:
            raise ValueError(f"duplicate pool_entry_id {key} in {path}")
        try:
            tier = Tier(_label(row[Field.TIER], "tier"))
        except ValueError as exc:
            raise ValueError(f"unknown tier for {key}") from exc
        status = _label(row[Field.STATUS], f"status of {key}")
        # Failed or negative entries contribute coverage without timing requirements.
        complete = tier is Tier.TIMING and status == Outcome.PASS
        comparison = row.child(Field.COMPARISON, retain=COMPARISON_FIELDS) if row[Field.COMPARISON] is not None else _EMPTY
        identity = _Fields(MappingProxyType({k: v for k, v in row.values.items() if k in IDENTITY_FIELDS}))
        pool[key] = Entry(
            tier, status, identity, row.child(Field.OPTIONS) if complete else _EMPTY,
            row.child(Field.TIMING) if complete else _EMPTY, comparison,
        )
    return pool, hashlib.sha256(data).hexdigest()


def _error(timing: _Fields, key: str, clock: Clock) -> float | None:
    signed_key, absolute_key = CLOCK_FIELDS[clock]
    signed, ape = timing[signed_key], timing[absolute_key]
    if signed is None and ape is None:
        return None
    value = _number(signed, f"{key}.{signed_key}")
    absolute = _number(ape, f"{key}.{absolute_key}")
    if absolute < 0 or not math.isclose(abs(value), absolute, abs_tol=1e-9):
        raise ValueError(f"APE disagrees with signed error for {key} on {clock}")
    return value


def _sample(row: Entry, key: str) -> Sample:
    errors = {k: v for k in CLOCKS if (v := _error(row.timing, key, k)) is not None}
    comp = row.comparison
    exact = comp[Field.EXACT_ORDERED_MATCH]
    if exact is not None and type(exact) is not bool:
        raise ValueError(f"invalid exact_ordered_match for {key}")
    if exact and (Field.OBSERVED_LAUNCHES in comp.values or Field.PREDICTED_LAUNCHES in comp.values) and (
        not comp[Field.OBSERVED_LAUNCHES] or comp[Field.OBSERVED_LAUNCHES] != comp[Field.PREDICTED_LAUNCHES]
    ):
        raise ValueError(f"inconsistent exact launch counts for {key}")
    work = None
    if comp[Field.OBSERVED_WORK_US] is not None or comp[Field.ABSOLUTE_WORK_ERROR_US] is not None:
        observed = _number(comp[Field.OBSERVED_WORK_US], key + ".observed_work_us")
        error = _number(comp[Field.ABSOLUTE_WORK_ERROR_US], key + ".absolute_work_error_us")
        if observed <= 0 or error < 0:
            raise ValueError(f"invalid operator work for {key}")
        work = OperatorWork(observed, error)
    divergence = ""
    if exact is False and comp[Field.FIRST_DIVERGENCE] is not None:
        first = comp.child(Field.FIRST_DIVERGENCE)
        actual = first[Field.SIL_OP] if Field.SIL_OP in first.values else "?"
        simulated = first[Field.SIM_OP] if Field.SIM_OP in first.values else "?"
        divergence = f"{actual} → {simulated}"
    return Sample(
        Clock.TARGET if Clock.TARGET in errors else Clock.FORWARD if Clock.FORWARD in errors else Clock.MISSING,
        errors, Order.EXACT if exact is True else Order.DIFFERENT if exact is False else Order.UNKNOWN,
        work, divergence,
    )


def _changed(rows: Sequence[_Fields], keys: Sequence[Field], prefix: str) -> list[str]:
    return [prefix + k.value for k in keys if any(r[k] != rows[0][k] for r in rows[1:])]


def _option_drift(opts: Sequence[_Fields]) -> list[str]:
    # Exporters may add arbitrary options. Compare their opaque JSON values
    # without treating extension keys as inputs to any model selector.
    values: dict[str, list[object]] = defaultdict(list)
    for opt in opts:
        for name, value in opt.extra_options:
            if value is not None:
                values[name].append(value)
    return [
        "options." + name for name, group in sorted(values.items())
        if len(group) != len(opts) or any(v != group[0] for v in group[1:])
    ]


def _align(key: str, rows: Sequence[Entry], rejected: dict[str, list[str]]) -> Case | None:
    samples = tuple(_sample(r, f"{key}/{c}") for c, r in zip(CELLS, rows, strict=True))
    timings = [r.timing for r in rows]
    opts = [r.options for r in rows]
    comps = [r.comparison for r in rows]
    identities = [r.identity for r in rows]
    dimensions = [r.dimensions() for r in rows]
    reasons = _changed(identities, IDENTITY, "identity.") + _changed(opts, WORKLOAD, "workload.")
    reasons += [
        "bucket." + name.value for name in (Field.TOPOLOGY, Field.QUANT_GROUP)
        if any(d[name] != dimensions[0][name] for d in dimensions[1:])
    ]
    reasons += _changed(timings, (*OBSERVED, Field.IS_PP, Field.IS_MTP, Field.RELEASE_TRACK), "timing.")
    reasons += _changed(identities, (Field.NUM_SILICON_LAUNCHES,), "identity.")
    reasons += _changed(comps, (Field.OBSERVED_LAUNCHES,), "comparison.")
    if any(s.clock is Clock.MISSING for s in samples):
        reasons.append("missing_primary_clock")
    elif len({s.clock for s in samples}) > 1:
        reasons.append("primary_clock_changed")
    for obs in OBSERVED:
        for t in timings:
            if t[obs] is not None and _number(t[obs], f"{key}.{obs}") < 0:
                raise ValueError(f"negative observation for {key}.{obs}")
    if reasons:
        rejected[key] = reasons
        return None
    # A mechanism change is a legitimate structural diagnostic. Keep it visible in
    # the same-success cohort and leave it out of the controlled sensitivity check.
    flags = _changed(identities, MECHANISMS, "mechanism.") + _changed(opts, MECHANISMS, "options.")
    flags.extend(_option_drift(opts))
    for record in (*identities, *opts, *timings):
        flags.extend(record.annotations())
    if any(s.order is not Order.EXACT for s in samples):
        flags.append("order_unverified" if all(s.order is not Order.DIFFERENT for s in samples) else "order_mismatch")
    if any(comp[Field.STREAM_TOPOLOGY_MATCHES] is False for comp in comps):
        flags.append("stream_topology_mismatch")
    for i, structure in enumerate(("old", "new")):
        differences = _changed(
            (comps[i], comps[i + 2]), (Field.PREDICTED_LAUNCHES, Field.MISSING, Field.UNEXPECTED),
            f"params_changed_launches.{structure}.",
        )
        flags.extend(differences)
    if len({s.work.observed_us if s.work else None for s in samples}) > 1:
        flags.append("work_reference_changed")
    primary = samples[0].clock
    reference = (Field.OBS_TARGET_SPAN_MS,) if primary is Clock.TARGET else (
        (Field.OBS_FWD_RANK0_MS, Field.OBS_FWD_MAX_RANK_MS, Field.OBS_FWD_MS) if timings[0][Field.IS_PP] else (Field.OBS_FWD_MS,)
    )
    if not any(timings[0][name] for name in reference):
        flags.append("observation_unverified")
    if len({Clock.STEP in s.errors for s in samples}) > 1:
        flags.append("step_coverage_changed")
    return Case(key, dimensions[0], samples, tuple(sorted(set(flags))))


def _percentile(ordered: Sequence[float], q: float) -> float:
    pos = (len(ordered) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def _contrast(values: Sequence[float], effect: str) -> float:
    return math.fsum(c * v for c, v in zip(EFFECTS[effect], values, strict=True))


def _matrix(cases: Sequence[Case], clock: Clock = Clock.PRIMARY) -> Matrix:
    if not cases:
        return Matrix(0, {}, {}, {})
    signed = [case.signed(clock) for case in cases]
    cells = {}
    for cell, errors in zip(CELLS, zip(*signed, strict=True), strict=True):
        ape = sorted(map(abs, errors))
        cells[cell] = dict(med=median(ape), p90=_percentile(ape, .90), p95=_percentile(ape, .95), signed_med=median(errors))
    deltas = {}
    paired = {}
    for effect in EFFECTS:
        deltas[effect] = {k: _contrast([cells[c][k] for c in CELLS], effect) for k in METRICS}
        diff = sorted(_contrast(list(map(abs, row)), effect) for row in signed)
        paired[effect] = dict(
            med_pp=median(diff), p90_pp=_percentile(diff, .90), p95_pp=_percentile(diff, .95),
            worse=sum(d > 0 for d in diff), better=sum(d < 0 for d in diff), unchanged=diff.count(0.0),
        )
    return Matrix(len(cases), cells, deltas, paired)


def _buckets(cases: Sequence[Case]) -> dict[str, dict[str, Matrix]]:
    result = {}
    for dim in DIMENSIONS:
        groups: dict[str, list[Case]] = defaultdict(list)
        for case in cases:
            groups[case.dimensions[dim]].append(case)
        result[dim] = {key: _matrix(groups[key]) for key in sorted(groups)}
    return result


def _regressions(cases: Sequence[Case], effect: str, top: int) -> list[Regression]:
    ranked = []
    for case in cases:
        signed = case.signed(Clock.PRIMARY)
        delta = _contrast(list(map(abs, signed)), effect)
        if delta > 0:
            ranked.append((delta, case.pool_entry_id, case, signed))
    return [
        Regression(
            pool_entry_id=key, hw_sku=case.dimensions[Field.HW_SKU], quant_group=case.dimensions[Field.QUANT_GROUP],
            model_key=case.dimensions[Field.MODEL_KEY], topology=case.dimensions[Field.TOPOLOGY],
            clock=case.samples[0].clock, delta_pp=delta, signed_pct=dict(zip(CELLS, signed, strict=True)), flags=case.flags,
        )
        for delta, key, case, signed in sorted(ranked, key=lambda x: (-x[0], x[1]))[:top]
    ]


@dataclass(frozen=True, slots=True)
class Report:
    schema: str
    cell_order: tuple[str, ...]
    input_sha256: dict[str, str]
    union: int
    common_ts_pass: int
    coverage: dict[str, dict[str, int]]
    status_changes: dict[str, dict[str, str]]
    lost_order: dict[str, list[str]]
    exclusions: dict[str, list[str]]
    flags: dict[str, tuple[str, ...]]
    primary_clocks: dict[str, int]
    matrix: Matrix
    controlled: Matrix
    by_clock: dict[str, Matrix]
    by_bucket: dict[str, dict[str, Matrix]]
    work_rows: int
    work_l1_pct: dict[str, float]
    order: dict[str, dict[str, int]]
    first_divergences: dict[str, dict[str, int]]
    top_regressions: dict[str, list[Regression]]
    cases: list[Case]


def build_report(paths: Sequence[Path], top: int) -> Report:
    """Reject inconsistent inputs and account for the entire union, including failures."""
    if top < 1 or len(paths) != len(CELLS):
        raise ValueError("four input files and a positive --top are required")
    pools, hashes = zip(*(_read(path) for path in paths), strict=True)
    keys = sorted(set().union(*pools))
    coverage = {}
    for cell, pool in zip(CELLS, pools, strict=True):
        counts = Counter(r.outcome for r in pool.values())
        coverage[cell] = dict(sorted(counts.items()), missing=len(keys) - len(pool))
    status_changes = {}
    lost_order = {}
    rejected: dict[str, list[str]] = {}
    common = 0
    cases = []
    for key in keys:
        present = {cell: pool[key] for cell, pool in zip(CELLS, pools, strict=True) if key in pool}
        status = {c: present[c].outcome if c in present else Outcome.MISSING.value for c in CELLS}
        if len(set(status.values())) > 1:
            status_changes[key] = status
        exact = [c in present and present[c].exact for c in CELLS]
        if exact[0] and not all(exact):
            lost_order[key] = [c for c, ok in zip(CELLS, exact, strict=True) if not ok]
        if not any(entry.tier is Tier.TIMING for entry in present.values()):
            continue
        failures = [f"{c}={status[c]}" for c in CELLS if c not in present or not present[c].eligible]
        if failures:
            rejected[key] = failures
            continue
        common += 1
        aligned = _align(key, tuple(present[c] for c in CELLS), rejected)
        if aligned is not None:
            cases.append(aligned)
    work = []
    for case in cases:
        aligned_work = tuple(s.work for s in case.samples if s.work is not None)
        if len(aligned_work) == len(CELLS) and len({w.observed_us for w in aligned_work}) == 1:
            work.append(aligned_work)
    l1 = {}
    orders = {}
    divergences = {}
    for i, cell in enumerate(CELLS):
        if work:
            l1[cell] = 100 * math.fsum(c[i].absolute_error_us for c in work) / math.fsum(c[i].observed_us for c in work)
        orders[cell] = dict(Counter(str(c.samples[i].order) for c in cases))
        freq = Counter(c.samples[i].divergence for c in cases if c.samples[i].divergence)
        divergences[cell] = dict(freq.most_common(top))
    return Report(
        schema="phase1a-2x2/1", cell_order=CELLS, input_sha256=dict(zip(CELLS, hashes, strict=True)),
        union=len(keys), coverage=coverage, common_ts_pass=common, status_changes=status_changes,
        lost_order=lost_order, exclusions=rejected,
        flags={c.pool_entry_id: c.flags for c in cases if c.flags},
        primary_clocks=dict(Counter(c.samples[0].clock.value for c in cases)),
        matrix=_matrix(cases), controlled=_matrix([c for c in cases if not c.flags]),
        by_clock={k.value: _matrix([c for c in cases if all(k in s.errors for s in c.samples)], k) for k in CLOCKS},
        by_bucket=_buckets(cases), work_rows=len(work), work_l1_pct=l1, order=orders,
        first_divergences=divergences, top_regressions={e: _regressions(cases, e, top) for e in EFFECTS},
        cases=cases,
    )


def _show(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    if value is None:
        return "—"
    return str(value).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def _row(*values: object) -> str:
    return "| " + " | ".join(map(_show, values)) + " |"


def _header(*values: str) -> list[str]:
    return [_row(*values), _row(*["---"] * len(values))]


def _metrics(values: Mapping[str, float]) -> str:
    return " / ".join(_show(values[k]) for k in METRICS)


def _table(title: str, matrix: Matrix) -> list[str]:
    lines = ["", f"### {title} · n={matrix.n}", ""]
    if not matrix.n:
        return [*lines, "无共同可评测样本。"]
    lines += _header("结构 × 参数", "旧参数", "新参数")
    for label, left, right in (("旧结构", "old_old", "old_new"), ("新结构", "new_old", "new_new")):
        lines.append(_row(label, _metrics(matrix.cells[left]), _metrics(matrix.cells[right])))
    lines += ["", *_header("变化 (pp)", *METRICS, "逐例 Δ 中位数", "逐例 Δ p95", "改善 / 持平 / 退化")]
    for name, changes in matrix.deltas_pp.items():
        pairs = matrix.paired[name]
        counts = " / ".join(str(pairs[k]) for k in ("better", "unchanged", "worse"))
        lines.append(_row(name, *(changes[k] for k in METRICS), pairs["med_pp"], pairs["p95_pp"], counts))
    return lines


def markdown(report: Report) -> str:
    lines = [
        "# Phase 1A 结构 × 参数对照", "",
        f"四组并集 {report.union} 条，TS 共同 PASS {report.common_ts_pass} 条，可对齐 {report.matrix.n} 条，"
        f"其中 {report.controlled.n} 条通过机制与顺序核对。排除 {len(report.exclusions)} 条 TS 记录。",
        "", "按 pool_entry_id 配对，首轴为结构，次轴为参数。主时钟优先 target，缺失时使用 fwd，"
        "四组时钟必须相同。step 沿用导出值。每格依次为 APE med / p90 / p95 / signed_med，单位为 %。"
        "分位数用 (n−1)q 线性插值。各差值以 pp 计，APE 增大表示退化。", "",
        "结构效应和参数效应分别固定另一因素。net = NN − OO，interaction = NN − NO − ON + OO。"
        "交互项反映两因素的非加性。逐例统计先对每个样本计算 ΔAPE，再取分位数。", "",
        "## 执行覆盖与顺序", "", *_header("组", "分层状态", "共同集顺序", "算子 L1 %", "输入 SHA-256"),
    ]
    for name in CELLS:
        lines.append(_row(name, _text(report.coverage[name]), _text(report.order[name]),
                          report.work_l1_pct[name] if report.work_rows else None, report.input_sha256[name]))
    lines += [
        "", f"主时钟 {_text(report.primary_clocks)}。算子 L1 覆盖 {report.work_rows} 条，用绝对误差总和除以实测算子时间总和。"
        f"状态变化 {len(report.status_changes)} 条，丢失旧基线顺序一致性 {len(report.lost_order)} 条。",
        "", "## 同集 2×2 矩阵", *_table("主时钟", report.matrix),
        *_table("机制相同、顺序精确且有观测依据", report.controlled),
    ]
    for clock, matrix in report.by_clock.items():
        lines += _table(clock, matrix)
    lines += ["", "## 分桶增量", "", "每行使用同一桶内的四方交集。各单元格沿用 med / p90 / p95 / signed_med 的顺序。"]
    for dim, buckets in report.by_bucket.items():
        lines += ["", f"### {dim}", "", *_header("桶", "n", *CELLS, *(f"{e} (pp)" for e in EFFECTS))]
        for key, m in buckets.items():
            lines.append(_row(key, m.n, *(_metrics(m.cells[c]) for c in CELLS), *(_metrics(m.deltas_pp[e]) for e in EFFECTS)))
    lines += ["", "## 退化 Top 与正向交互项", "", "仅列正 ΔAPE。交互项按正值排序，不单独判定为退化。四组列为带符号误差 %。"]
    for effect, entries in report.top_regressions.items():
        if not entries:
            continue
        lines += ["", f"### {effect}", "", *_header("ID", "Δ pp", *CELLS, "时钟", *DIMENSIONS, "标注")]
        for entry in entries:
            signed = entry["signed_pct"]
            lines.append(_row(entry["pool_entry_id"], entry["delta_pp"], *(signed[c] for c in CELLS), entry["clock"],
                              entry["hw_sku"], entry["quant_group"], entry["model_key"], entry["topology"], _text(entry["flags"])))
    lines += [
        "", "## 不可比机制与覆盖明细", "",
        "主矩阵保留同真值、同时钟下的结构差异。机制、顺序或观测证据存在疑点的条目单独标注，"
        "从受控矩阵剔除。状态变化覆盖 TS、STR 和 NGP。",
    ]
    for title, items in (
        ("TS 排除原因", report.exclusions), ("机制与证据标注", report.flags),
        ("四组状态变化", report.status_changes), ("相对 OO 丢失顺序一致性的组", report.lost_order),
        ("首次分歧及频次", report.first_divergences),
    ):
        lines += ["", f"### {title}", "", *_header("ID 或组", "详情")]
        lines += [_row(key, _text(value)) for key, value in items.items()]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in CELLS:
        parser.add_argument("--" + name.replace("_", "-"), required=True, type=Path, metavar="FILE")
    parser.add_argument("--top", type=int, default=20, help="positive case deltas per contrast")
    parser.add_argument("--json-out", type=Path, help="write numerical results and case-level evidence")
    parser.add_argument("--md-out", type=Path, help="write review tables, default stdout if no outputs")
    parser.add_argument("--strict", action="store_true", help="exit 1 on exclusions, drift, unverified order or status changes")
    args = parser.parse_args(argv)
    inputs = [args.old_old, args.new_old, args.old_new, args.new_new]
    outputs = [p for p in (args.json_out, args.md_out) if p]
    try:
        if any(p.resolve() == q.resolve() or (p.exists() and p.samefile(q)) for i, p in enumerate(outputs)
               for q in inputs + outputs[:i]):
            raise ValueError("outputs must be distinct from each other and from the four inputs")
        report = build_report(inputs, args.top)
        if args.json_out:
            args.json_out.write_text(json.dumps(asdict(report), ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        if args.md_out:
            args.md_out.write_text(markdown(report), encoding="utf-8")
        if not outputs:
            print(markdown(report), end="")
    except (ValueError, OSError, EOFError, OverflowError) as exc:
        print(f"phase1a-2x2 error: {exc}", file=sys.stderr)
        return 2
    issues = report.exclusions or report.flags or report.status_changes or report.lost_order
    return 1 if not report.matrix.n or (args.strict and issues) else 0


_CLI_MODULE: Final = "__main__"
if __name__ == _CLI_MODULE:
    raise SystemExit(main())
