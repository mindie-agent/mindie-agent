# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Audit comparable ordered-silicon cohorts. Business timing is opt-in.

By default only structural counts and launch symbols leave the coordinator.
Use the full ordered-silicon structural diff alongside this coverage and timing
audit. A successful harness invocation alone does not establish parity.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from statistics import median
from typing import NotRequired, TypedDict

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mindie_agent.contracts.stage_e_admission import STAGE_E_ACTIVE_SKUS

_FAMILIES = {
    "swa_csa2": ("deepseek-v4*",),
    "mla_dsa": ("deepseek-v3*", "deepseek-r1", "deepseek-v2-lite", "glm-5", "glm-5.1", "glm-5.2", "glm-5.3"),
    "kda_mla": ("glm-5.3-flash", "kimi-k3*", "kimi-linear*"),
    "qwen4": ("qwen4*", "qwen3.8-flash-next"),
    "stock_gdn": ("qwen3.6*", "qwen3.5*", "qwen3.8-2.4t*", "qwen3.8-24t", "qwen3.8-27b", "qwen3-next*"),
    "minimax": ("minimax-m3*", "minimax-m2*"),
    "stepfun": ("step-*",),
    "gemma4": ("gemma-4*",),
    "gqa_dense": ("qwen3-30b*", "qwen3-32b", "qwen3-0.6b*", "qwen3-vl*", "qwen2.5-vl*", "glm-4.*",
                  "llama2*", "mixtral*", "lfm2*"),
}
_HARDWARE = {"Ascend910_9362": "A3", "Ascend910_9382": "A3", "Ascend950DT_9582": "A5"}
_IDENTITY = ("tier", "hw_sku", "model_key", "case_id", "image_track", "coupling_id")
_SCOPE = ("rank", "stack_pin", "cann_version", "effective_bs_per_dp", "decode_context", "is_mtp",
          "quant_requested", "kv_dtype_requested")
_OBSERVED = ("obs_target_span_ms", "obs_fwd_ms", "obs_fwd_rank0_ms", "obs_fwd_max_rank_ms", "obs_step_wall_ms")
_FULL_POOL = 2964
_FULL_TS = 2024
Row = Mapping[str, object]


class AuditResult(TypedDict):
    entries: int
    status: dict[str, int]
    ts: int
    exact_ordered: int
    first_divergences: list[dict[str, str | int]]
    issues: list[str]
    timing: NotRequired[dict[str, dict[str, float | int]]]
    clocks: NotRequired[dict[str, int]]
    step: NotRequired[dict[str, float | int]]
    operator_work: NotRequired[dict[str, float | int | None]]


class _Arguments(argparse.Namespace):
    oracle: str
    baseline: str | None
    timing: bool
    require_full: bool


def _mapping(value: object, where: str) -> Row:
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be an object")
    return value


def _label(row: Row, key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing {key}")
    return value


def read_pool(path: Path) -> dict[str, Row]:
    with (gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open(encoding="utf-8")) as stream:
        payload: object = json.load(stream)
        rows = _mapping(payload, str(path)).get("entries")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path} does not contain a nonempty entries array")
    pool = {}
    for item in rows:
        row = _mapping(item, "entry")
        key = _label(row, "pool_entry_id")
        if key in pool:
            raise ValueError(f"duplicate pool_entry_id {key}")
        if _label(row, "tier") not in {"TS", "STR", "NGP"}:
            raise ValueError(f"unknown tier for {key}")
        _label(row, "status")
        pool[key] = row
    return pool


def _number(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"invalid number in {where}")
    return float(value)


def _error(timing: Row, clock: str, key: str) -> float | None:
    ape, signed = timing.get(clock + "_ape_pct"), timing.get(clock + "_signed_pct")
    if ape is None and signed is None:
        return None
    value = _number(signed, key)
    if not math.isclose(abs(value), _number(ape, key), abs_tol=1e-9):
        raise ValueError(f"APE disagrees with signed error in {key} for {clock}")
    return value


def _family(model: str) -> str:
    matches = [name for name, globs in _FAMILIES.items() if any(fnmatchcase(model, glob) for glob in globs)]
    if len(matches) != 1:
        raise ValueError(f"ambiguous or unassigned TS family for {model}")
    return matches[0]


@dataclass(frozen=True, slots=True)
class Measurement:
    clock: str
    signed: float
    step: float | None
    hardware: str
    family: str
    work_us: float | None
    error_us: float | None


def measure(key: str, row: Row) -> Measurement:
    timing = _mapping(row.get("timing"), key)
    target = _error(timing, "target", key)
    clock = "target" if target is not None else "fwd"
    value = target if target is not None else _error(timing, "fwd", key)
    if value is None:
        raise ValueError(f"successful TS row has no clock in {key}")
    sku = _label(row, "hw_sku")
    if sku not in STAGE_E_ACTIVE_SKUS or sku not in _HARDWARE:
        raise ValueError(f"unknown TS hardware {sku}")
    comp = _mapping(row.get("comparison"), key)
    work, error = comp.get("observed_work_us"), comp.get("absolute_work_error_us")
    if work is not None or error is not None:
        work, error = _number(work, key), _number(error, key)
        if work <= 0 or error < 0:
            raise ValueError(f"invalid operator work in {key}")
    return Measurement(clock, value, _error(timing, "step", key), _HARDWARE[sku],
                       _family(_label(row, "model_key")), work, error)


def _metrics(values: Sequence[float]) -> dict[str, float | int]:
    if not values:
        return {"count": 0}
    absolute = sorted(map(abs, values))
    q = (len(absolute) - 1) * 0.90
    p90 = absolute[int(q)] + (absolute[math.ceil(q)] - absolute[int(q)]) * (q - int(q))
    return {"count": len(values), "median_ape_pct": median(absolute), "p90_ape_pct": p90,
            "median_signed_pct": median(values), "at_most_10_pct": sum(v <= 10 for v in absolute)}


def _check_cohort(pool: Mapping[str, Row], baseline: Mapping[str, Row]) -> list[str]:
    missing = sorted(baseline.keys() - pool.keys())
    additional = sorted(pool.keys() - baseline.keys())
    if missing or additional:
        raise ValueError(f"pool ID mismatch, {len(missing)} missing and {len(additional)} extra")
    issues = []
    for key, old in baseline.items():
        new = pool[key]
        if any(old.get(k) != new.get(k) for k in _IDENTITY):
            raise ValueError(f"case identity changed for {key}")
        if old["status"] in {"PASS", "NGP_EXPECTED_REJECTION"} and old["status"] != new["status"]:
            issues.append(f"lost execution {key}")
            continue
        if old["status"] != "PASS":
            continue
        if any(old.get(k) != new.get(k) for k in _SCOPE):
            raise ValueError(f"workload or stack pin changed for {key}")
        prev = _mapping(old.get("comparison"), key)
        curr = _mapping(new.get("comparison"), key)
        if prev.get("exact_ordered_match") is True and curr.get("exact_ordered_match") is not True:
            issues.append(f"lost ordered parity {key}")
        if old["tier"] != "TS":
            continue
        before, after = measure(key, old), measure(key, new)
        if before.clock != after.clock or (before.step is None) != (after.step is None):
            raise ValueError(f"timing clock changed for {key}")
        obs = _mapping(old.get("timing"), key)
        new_obs = _mapping(new.get("timing"), key)
        if any(obs.get(k) != new_obs.get(k) for k in _OBSERVED):
            raise ValueError(f"observations changed for {key}")
    return issues


def audit(
    pool: Mapping[str, Row], *, baseline: Mapping[str, Row] | None = None,
    timing: bool = False, require_full: bool = False,
) -> AuditResult:
    if require_full and (baseline is None or not timing):
        raise ValueError("full review needs --baseline and --timing")
    issues = _check_cohort(pool, baseline) if baseline is not None else []
    counts = Counter(f"{row['tier']}/{row['status']}" for row in pool.values())
    rows = {key: row for key, row in pool.items() if row["tier"] == "TS" and row["status"] == "PASS"}
    if require_full and (len(pool) != _FULL_POOL or len(rows) != _FULL_TS):
        issues.append("incomplete full-pool or successful TS coverage")
    divergences: Counter[tuple[str, str]] = Counter()
    exact = 0
    for key, row in rows.items():
        comp = _mapping(row.get("comparison"), key)
        if comp.get("exact_ordered_match") is True:
            if not comp.get("observed_launches") or comp.get("observed_launches") != comp.get("predicted_launches"):
                raise ValueError(f"inconsistent exact launch counts for {key}")
            exact += 1
        else:
            first = _mapping(comp.get("first_divergence"), key)
            divergences[str(first.get("sil_op")), str(first.get("sim_op"))] += 1
    if require_full and exact != len(rows):
        issues.append("unresolved ordered launches")
    result: AuditResult = {
        "entries": len(pool), "status": dict(sorted(counts.items())), "ts": len(rows), "exact_ordered": exact,
        "first_divergences": [{"observed": pair[0], "predicted": pair[1], "count": n}
                              for pair, n in divergences.most_common(20)],
        "issues": issues,
    }
    if not timing:
        return result
    measured = [measure(key, row) for key, row in rows.items()]
    groups: dict[str, list[float]] = defaultdict(list)
    for sample in measured:
        for label in ("global", sample.hardware, sample.family):
            groups[label].append(sample.signed)
    metrics = {label: _metrics(values) for label, values in sorted(groups.items())}
    result["timing"] = metrics
    result["clocks"] = dict(Counter(sample.clock for sample in measured))
    result["step"] = _metrics([sample.step for sample in measured if sample.step is not None])
    work = math.fsum(sample.work_us for sample in measured if sample.work_us is not None)
    error = math.fsum(sample.error_us for sample in measured if sample.error_us is not None)
    available = sum(sample.work_us is not None for sample in measured)
    result["operator_work"] = {"measured": available, "unavailable": len(measured) - available,
                               "l1_pct": 100 * error / work if work else None}
    if require_full:
        if available != len(rows):
            issues.append("missing operator timing coverage")
        for name in ("global", "A3", "A5", *_FAMILIES):
            if name not in metrics:
                issues.append(f"missing group {name}")
            elif metrics[name]["median_ape_pct"] >= (10 if name in {"global", "A5"} else 12):
                issues.append(f"median APE did not meet target for {name}")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oracle")
    parser.add_argument("--baseline")
    parser.add_argument("--timing", action="store_true", help="coordinator-only APE, clock and per-operator metrics")
    parser.add_argument("--require-full", action="store_true", help="enforce the full campaign acceptance thresholds")
    args = parser.parse_args(argv, namespace=_Arguments())
    try:
        baseline = read_pool(Path(args.baseline)) if args.baseline else None
        report = audit(read_pool(Path(args.oracle)), baseline=baseline, timing=args.timing, require_full=args.require_full)
    except (OSError, ValueError, EOFError) as exc:
        print(f"invalid truth pool: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    return 1 if report["issues"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
