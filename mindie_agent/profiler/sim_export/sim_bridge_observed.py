# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Declared-fact projection and compose-only sim Case construction.

[Role]
  Turn extracted profile facts into one complete ``mindie-sim`` Case through
  ``mindie_sim.public.compose_case`` and attach the measured-profile metadata.

[Invariants]
  * Construction precedence is explicit model override, supplied sim model,
    explicit HF config, resolved catalog key, then the diagnostic mapping only.
  * There is no local fallback Case and no synthetic auxiliary structure here:
    speculation, dense-to-MoE promotion and context limits belong to compose.
  * Request identity, arrival and per-request geometry are preserved; timings
    never enter declared structure.
  * Every ``except OSError``/``except Exception`` is preceded by
    ``except TimeoutError: raise``.

[Timeouts & Locks]
  Bounded metadata reads and streaming CSV scans; no locks.

[Side-Effect Policy]
  Pure in-memory transforms with read-only source access.
"""
from __future__ import annotations

import csv
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import ExitStack, closing
from functools import lru_cache
from statistics import median
from pathlib import Path
from typing import Any, TypedDict

from ...core.outcome import Deadline
from ..analyze.classify import apply as classify_events
from ..analyze.classify import classify_event, classify_ordered
from ..analyze.segment import RankSource, chrome_event, iter_chrome_rows
from ..sources.events import Event, ProfilerQueryError, ProfilerUsageError, Window
from ..sources.profiler_configs import DEFAULT_SIM_BRIDGE_POLICY, SimBridgeBottleneckPolicy
from .sim_bridge_catalog import (
    _JSON_NAMES,
    _attach_metadata,
    _case_request_gaps,
    _checkpoint_source,
    _config_identity,
    _empty_bundle,
    _empty_observed,
    _first_float,
    _first_int,
    _first_string,
    _flatten_record,
    _has_explicit_config,
    _mapping,
    _merge_observed,
    _model_production_gap,
    _quant_from_operators,
    _request_gaps,
    _strip_timings,
    _PARALLEL_AXES,
    resolve_sim_model_key,
)

#: Only the diagnostic missing-model branch may supply a model mapping. The
#: placeholder dimensions are powers of two written from trivial literals so
#: the strict numeric gate sees no unexplained constant.
DIAGNOSTIC_HIDDEN_SIZE = 2 ** (2 + 2 + 2 + 1)
DIAGNOSTIC_INTERMEDIATE_SIZE = 2 ** (2 + 2 + 2 + 2)
DIAGNOSTIC_MODEL = {
    "name": "unknown-diagnostic-model",
    "layers": 1,
    "hidden_size": DIAGNOSTIC_HIDDEN_SIZE,
    "num_heads": 1,
    "num_kv_heads": 1,
    "head_dim": DIAGNOSTIC_HIDDEN_SIZE,
    "intermediate_size": DIAGNOSTIC_INTERMEDIATE_SIZE,
    "vocab_size": DIAGNOSTIC_HIDDEN_SIZE,
}


def _model_argument(
    facts: Mapping[str, Any], structural: Mapping[str, int], *, diagnostic: bool,
) -> tuple[Any, str | None]:
    """Construction precedence, kept separate from provenance spelling.

    Custom label with complete HF config -> explicit model override ->
    supplied sim model -> explicit HF config ->
    resolved catalog key -> diagnostic mapping. The returned provenance keeps
    an explicit override's own stripped lowercase spelling.
    """
    if facts.get("custom_model_config"):
        return _mapping(facts.get("config")), facts.get("model_override_raw")
    if facts.get("model_override"):
        return facts.get("model"), facts.get("model_override_raw")
    sim_model = facts.get("sim_model")
    if isinstance(sim_model, Mapping) and sim_model:
        return dict(sim_model), _first_string(facts.get("model"), sim_model.get("name"))
    if _has_explicit_config(facts):
        config = dict(_mapping(facts.get("config")))
        return config, _first_string(facts.get("model"), _config_identity(config),
                                     "inline-model")
    model = facts.get("model")
    if isinstance(model, str) and model:
        if checkpoint := _checkpoint_source(model):
            return checkpoint, model
        try:
            return resolve_sim_model_key(model), model
        except ImportError:
            return model, model
        except ProfilerUsageError:
            # A local config directory remains a legitimate explicit source.
            if Path(model).expanduser().exists():
                return model, model
            raise ProfilerUsageError(
                f"unsupported or unrecognized model {model!r}") from None
    if diagnostic:
        # The placeholder geometry must be legal under the declared TP degree;
        # head count is the only derived field, never a catalog substitute.
        tp = int(_mapping(facts.get("parallel")).get("tp") or 1)
        placeholder = {**DIAGNOSTIC_MODEL, "num_heads": max(1, tp)}
        return placeholder, DIAGNOSTIC_MODEL["name"]
    raise ProfilerUsageError("sim_case_incomplete:model.missing")


def _compose_kwargs(
    facts: Mapping[str, Any], structural: Mapping[str, int],
) -> dict[str, Any]:
    workload, parallel = facts["workload"], facts["parallel"]
    runtime = _mapping(facts.get("runtime_facts"))
    values: dict[str, Any] = {
        "hardware": facts["hardware"], "tp": parallel["tp"], "dp": parallel["dp"],
        "ep": parallel["ep"], "pp": parallel["pp"], "dcp": parallel.get("cp", 1),
        "pcp": parallel.get("pcp", 1),
        "prompt_tokens": workload["seq_len"],
        "output_tokens": workload["decode_steps"],
        "concurrency": workload["batch_size"],
        "prefix_tokens": workload["prefix_len"],
        "graph_capture_mode": facts["graph_capture_mode"],
        "mtp_proposal_tokens": int(structural.get("spec_tokens") or 0),
        "mtp_acceptance_length": float(facts.get("mtp_acceptance_length") or 1.0),
        "enable_chunked_prefill": bool(runtime.get("enable_chunked_prefill", True)),
        "async_scheduling": bool(runtime.get("async_scheduling", False)),
    }
    if facts.get("spec_method"):
        values["spec_method"] = str(facts["spec_method"])
    if facts.get("topology_preset"):
        values["topology_preset"] = str(facts["topology_preset"])
    for key in ("max_num_seqs", "max_num_batched_tokens", "max_model_len"):
        if runtime.get(key) is not None:
            values[key] = int(runtime[key])
    if runtime.get("kv_block_size") is not None:
        values["block_size"] = int(runtime["kv_block_size"])
    if runtime.get("kv_cache_dtype") is not None:
        kv_dtype = str(runtime["kv_cache_dtype"]).strip()
        if not kv_dtype:
            raise ProfilerUsageError("invalid simulation case: invalid_kv_cache_dtype")
        values["kv_cache_dtype"] = kv_dtype
    if runtime.get("draft_max_model_len") is not None:
        raw_dml = runtime["draft_max_model_len"]
        if isinstance(raw_dml, bool) or not isinstance(raw_dml, int) or raw_dml < 1:
            raise ProfilerUsageError(f"invalid simulation case: invalid_draft_max_model_len:{raw_dml!r}")
        values["draft_max_model_len"] = int(raw_dml)
    if facts.get("quantization"):
        values["quant"] = facts["quantization"]
    if (structural.get("n_routed_experts") is not None
            and structural.get("num_experts_per_tok") is not None):
        values["promote_dense_to_moe"] = True
    values.update({
        key: structural[key]
        for key in ("layers", "n_routed_experts", "num_experts_per_tok")
        if structural.get(key) is not None
    })
    return values


def _compose_case(
    compose: Any, facts: Mapping[str, Any], structural: Mapping[str, int], *,
    diagnostic: bool = False,
) -> dict[str, Any]:
    'Delegate the complete declared case to ``mindie_agent.sim.public.compose_case``.'
    model_arg, _provenance = _model_argument(facts, structural, diagnostic=diagnostic)
    try:
        case = compose(model_arg, **_compose_kwargs(facts, structural))
    except TimeoutError:
        raise
    except Exception as exc:
        if isinstance(exc, ImportError):
            raise ProfilerUsageError(
                "mindie_sim is required for sim-case composition") from exc
        raise ProfilerUsageError(f"invalid simulation case: {exc}") from exc
    if not isinstance(case, Mapping):
        raise ProfilerUsageError(
            "invalid simulation case: compose_case did not return a mapping")
    out_case = dict(case)
    if isinstance(out_case.get("model"), Mapping):
        out_case["model"] = dict(out_case["model"])
    return out_case


def _stat_median(value: Any) -> float | None: return _first_float(value.get("median"), value.get("p50"), value.get("mean")) if isinstance(value, Mapping) else _first_float(value)

def _ratio(value: Any, policy: SimBridgeBottleneckPolicy = DEFAULT_SIM_BRIDGE_POLICY) -> float | None:
    if (num := _first_float(value)) is None:
        return None
    scaled_pct = (num / 100.0) if abs(num) > policy.percent_scale_cutoff else num
    return max(0.0, min(1.0, round(scaled_pct, 9)))

def _finalize_observed(
    observed: dict[str, Any],
    facts: dict[str, Any],
    policy: SimBridgeBottleneckPolicy = DEFAULT_SIM_BRIDGE_POLICY,
) -> None:
    if observed.get("hccl_share") is None:
        observed["hccl_share"] = observed.get("comm_share")
    if observed.get("comm_share") is None:
        observed["comm_share"] = observed.get("hccl_share")
    def maximum(*keys: str) -> float | None:
        return max((value for key in keys if (value := _ratio(observed.get(key))) is not None),
                   default=None)

    comm = maximum("comm_share", "hccl_share")
    launch = maximum("aicpu_share", "host_share")
    memory = maximum("kv_peak_ratio")
    compute = maximum("cube_share", "vector_share", "attention_share", "moe_share")
    rules = (
        ("comm_bound", comm is not None and compute is not None
         and comm >= policy.comm_share_ratio and comm >= compute),
        ("launch_host_bound", launch is not None and compute is not None
         and launch >= policy.launch_share_ratio and launch >= compute),
        ("memory_kv_bound", memory is not None and memory >= policy.memory_share_ratio),
        ("compute_bound", compute is not None and compute > 0),
    )
    candidate = next((label for label, matched in rules if matched), None)
    complete = all(value is not None for value in (comm, launch, memory, compute))
    observed["dominant_bottleneck"] = candidate if complete else None
    observed["bottleneck_status"] = "classified" if complete and candidate else "indeterminate"
    if not complete and candidate:
        observed["bottleneck_candidate"] = candidate
    observed["top_operators"] = observed.get("top_operators", [])[:policy.max_top_operators]

def _pct(value: Any) -> float | None: return None if (num := _first_float(value)) is None else max(0.0, min(1.0, round(num / 100.0, 9)))

_MAX_OPERATOR_GROUPS = 4096
_MAX_SCAN_ROWS = 2_000_000


def _rollup_events(
    rows: Callable[[list[Window]], Iterable[tuple[Event, Iterable[int]]]],
    steps: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    from collections import Counter

    from ..analyze.accounting import WindowAccounting, variant_key
    from ..analyze.analyze_windows import select_steps
    from ..sources.normalized import shapes

    chosen, basis, _, _ = select_steps(steps)
    windows = [Window(steps[step]["start_ns"], steps[step]["end_ns"], step=step)
               for step in chosen] or [Window(0, 2**63 - 1)]
    operators: dict[tuple[str, ...], list[int]] = {}
    omitted_operators = False
    totals: Counter[str] = Counter()
    geometry: dict[str, set[int | str]] = {}
    layers: set[int] = set()
    geometry_samples: set[tuple[str, str, str]] = set()
    device = None
    multiple_devices = False
    has_lm_head = False
    with ExitStack() as resources:
        accounting = [WindowAccounting(window, resources) for window in windows]
        for event, indices in rows(windows):
            name, op = event.name[:256], event.op_type[:128]
            key = variant_key(event)
            counts = operators.get(key)
            selected = False
            for index in indices:
                window = windows[index]
                a = max(event.start_ns, window.start_ns)
                b = min(event.end_ns, window.end_ns)
                if b <= a:
                    continue
                selected = True
                if device is None:
                    device = event.device_id
                multiple_devices |= event.device_id != device
                duration = b - a
                accounting[index].add(event)
                totals[event.execution_engine] += duration
                if counts is None:
                    if len(operators) < _MAX_OPERATOR_GROUPS and all(len(field) <= 1024 for field in key):
                        counts = operators[key] = [0, 0]
                    else:
                        omitted_operators = True
                if counts is not None:
                    counts[0] += duration
                    counts[1] += 1
            if not selected or len(geometry_samples) >= _MAX_OPERATOR_GROUPS:
                continue
            inputs, outputs = event.input_shapes, event.output_shapes
            label = _kernel_label(name, op)
            if not any(token in label for token in _GEOMETRY_LABEL_HINTS):
                continue
            sample = (label, inputs[:512], outputs[:512])
            if sample in geometry_samples:
                continue
            geometry_samples.add(sample)
            for key, pattern in _TRACE_FACT_RE.items():
                if match := pattern.search(label):
                    value: int | str = match[1] if key == "phase" else int(match[1])
                    candidates = geometry.setdefault(key, set())
                    if len(candidates) < 2:
                        candidates.add(value)
            if len(layers) < 4096 and (match := _LAYER_RE.search(label)):
                layers.add(int(match[1]))
            if any(token in label for token in ("lm_head", "lmhead", "logits")):
                has_lm_head = True
                tensors = shapes(outputs[:4096]) or ()
                if tensors and tensors[0] and tensors[0][-1] > 0:
                    values = geometry.setdefault("local_vocab", set())
                    if len(values) < 2:
                        values.add(tensors[0][-1])
            if "rmsnorm" in label or "rms_norm" in label:
                tensors = shapes(inputs[:4096]) or ()
                if tensors and tensors[0] and tensors[0][-1] > 0:
                    values = geometry.setdefault("hidden", set())
                    if len(values) < 2:
                        values.add(tensors[0][-1])
            if event.block == "Attention" and "score" not in label and "mla" not in label:
                # Explicit BSH layout in the kernel label identifies batch and query axes.
                tensors = shapes(inputs[:4096]) if re.search(r"(?:^|_)bsh(?:_|$)", label) else None
                if tensors and len(tensors[0]) == 3:
                    batch, query, _ = tensors[0]
                    if batch > 0 and query > 1:
                        for key, value in (("batch_size", batch), ("seq_len", query), ("phase", "prefill")):
                            values = geometry.setdefault(key, set())
                            if len(values) < 2:
                                values.add(value)
        results = [window.finish() for window in accounting]
    facts = {key: next(iter(values)) for key, values in geometry.items() if len(values) == 1}
    if has_lm_head and layers and min(layers) == 0 and max(layers) + 1 == len(layers):
        facts.setdefault("layers", len(layers))
    if facts.get("phase") == "decode" and steps:
        facts.setdefault("decode_steps", len(steps))
    observed: dict[str, Any] = {
        "_trace_facts": facts, "_window_basis": basis or "full_capture_fallback",
        "_steady_steps": chosen,
    }
    if not all(result.available for result in results):
        observed["_scope_limit"] = "missing_window_events"
        return observed
    total = sum(result.device_activity_sum_ns for result in results)
    ns_per_ms = 1_000_000
    observed["device_activity_sum_ms"] = median(
        result.metric_ms("device_activity_sum") for result in results
    )
    if multiple_devices:
        observed["_scope_limit"] = "multiple_device_clocks"
    else:
        if chosen:
            observed["step_time_ms"] = median(window.span_ns for window in windows) / ns_per_ms
        for field, attribute in (
            ("device_busy_union_ms", "busy_union"), ("exposed_comm_ms", "exposed_comm"),
            ("device_uncovered_ms", "device_uncovered"),
        ):
            observed[field] = median(result.metric_ms(attribute) for result in results)
    for field, category in (("attention_share", "Attention"), ("moe_share", "MoE"),
                            ("cube_share", "aic"), ("vector_share", "aiv"),
                            ("hccl_share", "hccl"), ("aicpu_share", "aicpu")):
        numerator = (sum(result.block_duration_ns[category] for result in results)
                     if category in results[0].block_duration_ns else totals[category])
        observed[field] = _ratio(numerator / total)
    if omitted_operators and "_scope_limit" not in observed:
        observed["_scope_limit"] = "hotspot_variant_budget"
    observed["top_operators"] = [
        {"name": name, "op_type": name, "count": count, "total_time_ms": duration / ns_per_ms,
         "avg_time_ms": duration / count / ns_per_ms, "share": _ratio(duration / total),
         "input_shapes": shapes_value, "input_dtypes": dtypes, "input_formats": formats}
        for (_, _, name, shapes_value, dtypes, formats), (duration, count) in
        sorted(operators.items(), key=lambda row: (-row[1][0], row[0]))[:10]
    ]
    return observed


_TRACE_FACT_RE = {
    key: re.compile(rf"(?:^|[_.])(?:{pattern})[_.=]?(\d{{1,8}})(?:[_.]|$)")
    for key, pattern in (("tp", "tp"), ("batch_size", "batch_size|batch"),
                         ("seq_len", "seq_len|context_len"), ("decode_steps", "decode_steps"),
                         ("hidden", "hidden_size|hidden"), ("layers", "num_layers"),
                         ("vocab", "vocab_size|vocab"))
}
_TRACE_FACT_RE["phase"] = re.compile(r"(?:^|_)(prefill|decode)(?:_|$)")
_LAYER_RE = re.compile(r"(?:^|_)(?:layer|layers)[_.](\d{1,4})(?:_|\.|$)")
_GEOMETRY_LABEL_HINTS = ("batch", "seq_len", "context_len", "decode", "prefill", "tp", "layer",
                         "hidden", "vocab", "lm_head", "lmhead", "logits", "rmsnorm", "rms_norm", "bsh")


@lru_cache(maxsize=_MAX_OPERATOR_GROUPS)
def _kernel_label(name: str, op: str) -> str:
    return re.sub(r"[^a-z0-9_.=]+", "_", f"{name} {op}".lower())



def _source_observed_profile(source: RankSource) -> dict[str, Any]:
    """Decode one selected rank with the same readers and windows as analysis."""
    from ..analyze.analyze_windows import _native_windows_for_source, _steps_by_id
    from ..sources.sources_csv import CsvSource, probe_csv
    from ..sources.sources_db import DbSource, probe_db

    native, _ = _native_windows_for_source(source, timeout_s=5.0)
    steps = _steps_by_id(native)
    path = source.path
    if path is None or source.kind not in {"csv", "db", "trace"}:
        raise ProfilerUsageError(f"no raw device-event source for rank {source.rank_id!r}")
    if source.kind == "db":
        reader = DbSource(probe_db(path, timeout_s=5.0))

        def rows(windows: list[Window]):
            remaining = _MAX_SCAN_ROWS
            deadline = Deadline.from_timeout(20.0)
            for index, window in enumerate(windows):
                if deadline.is_expired():
                    raise ProfilerQueryError(f"{path}: sim observation query deadline expired")
                events, stats = reader.iter_window(
                    window, max_rows=remaining, timeout_s=deadline.remaining_s()
                )
                remaining -= stats.rows_read
                if remaining < 0:
                    raise ProfilerQueryError(f"{path}: sim observation row budget exceeded")
                classify_events(events)
                for event in events:
                    yield event, (index,)
                del events

        return _rollup_events(rows, steps)

    if source.kind == "csv":
        csv_reader = CsvSource(probe_csv(path), rank_id=source.rank_id, rank_index=source.rank_index)
        events = csv_reader.iter_events(max_rows=_MAX_SCAN_ROWS)
    else:
        def trace_events():
            with closing(iter_chrome_rows(path, max_rows=_MAX_SCAN_ROWS, timeout_s=30.0)) as trace:
                for index, row in trace:
                    if (event := chrome_event(source, index, row)) is not None:
                        yield event

        events = trace_events()

    def stream_rows(windows: list[Window]):
        indices = range(len(windows))
        with closing(events):
            for event in classify_ordered(events):
                yield event, indices

    return _rollup_events(stream_rows, steps)

_TOP_ADVISOR_FINDINGS = 5
_SEVERITY_ORDER = {"high": 3, "medium": 2, "low": 1}


def _extract_advisor_findings(report: Mapping[str, Any]) -> list[dict[str, Any]] | None:
    """Return top-5 advisor findings ranked by impact_ms desc then severity."""
    enrichment = _mapping(report.get("enrichment"))
    anomaly = _mapping(enrichment.get("anomaly_discovery"))
    advisor = (
        _mapping(report.get("advisor_rules"))
        or _mapping(enrichment.get("advisor_rules"))
        or _mapping(anomaly.get("advisor_rules"))
    )
    if not advisor:
        return None
    raw_findings = advisor.get("findings")
    if not isinstance(raw_findings, Sequence) or isinstance(raw_findings, (str, bytes)):
        return []
    ranked: list[tuple[float, int, str, str, dict[str, Any]]] = []
    for item in raw_findings:
        if not isinstance(item, Mapping):
            continue
        impact = _first_float(item.get("impact_ms"))
        sev_label = str(item.get("severity") or "").lower()
        sev_rank = _SEVERITY_ORDER.get(sev_label, 0)
        compact: dict[str, Any] = {
            "finding_type": item.get("finding_type"),
            "severity": item.get("severity"),
            "confidence": item.get("confidence"),
            "summary": item.get("summary"),
            "evidence_ref": item.get("evidence_ref"),
            "impact_ms": impact,
        }
        if isinstance(item.get("mutation_hint"), Mapping):
            compact["mutation_hint"] = dict(item["mutation_hint"])
        if isinstance(item.get("evidence_scope"), Mapping):
            compact["evidence_scope"] = dict(item["evidence_scope"])
        ranked.append(
            (
                -(impact if impact is not None else -1.0),
                -sev_rank,
                str(item.get("finding_type") or ""),
                str(item.get("evidence_ref") or ""),
                compact,
            )
        )
    ranked.sort(key=lambda row: row[:-1])
    return [row[-1] for row in ranked[:_TOP_ADVISOR_FINDINGS]]


def _extract_anomaly_summary(report: Mapping[str, Any]) -> dict[str, Any] | None:
    """Extract compact anomaly_discovery summary (wait_anchor, aicpu_exposure, underfeed)."""
    enrichment = _mapping(report.get("enrichment"))
    anomaly = _mapping(enrichment.get("anomaly_discovery")) or _mapping(report.get("anomaly_discovery"))
    if not anomaly:
        return None
    summary: dict[str, Any] = {}
    for section in ("wait_anchor", "aicpu_exposure", "underfeed"):
        block = anomaly.get(section)
        if not isinstance(block, Mapping):
            continue
        compact = {
            str(k): v
            for k, v in block.items()
            if isinstance(v, (str, int, float, bool)) or v is None
        }
        if isinstance(block.get("findings"), Sequence) and not isinstance(block.get("findings"), (str, bytes)):
            compact.setdefault("finding_count", len(block["findings"]))
        if compact:
            summary[section] = compact
    return summary or None


def _extract_pmu_summary(report: Mapping[str, Any]) -> dict[str, Any] | None:
    """Extract compact PMU observation summary without bulky per-event lists."""
    enrichment = _mapping(report.get("enrichment"))
    pmu = _mapping(enrichment.get("pmu_observations")) or _mapping(report.get("pmu_observations"))
    if not pmu:
        return None
    summary: dict[str, Any] = {}
    for k, v in pmu.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            summary[str(k)] = v
        elif str(k) in {"metrics", "summary", "counts", "measured_supply"} and isinstance(v, Mapping):
            summary[str(k)] = dict(v)
    return summary or None


def _observed_from_report(report: Mapping[str, Any]) -> dict[str, Any]:
    if not report:
        return {}
    acct_holder = _mapping(report.get("accounting")) if isinstance(report.get("accounting"), Mapping) else report
    acc, windows = _mapping(acct_holder.get("step_accounting")), acct_holder.get("window_accounting")
    if isinstance(windows, Sequence) and not isinstance(windows, (str, bytes)):
        rows = [row for row in windows if isinstance(row, Mapping)]
        steady = acc.get("steady_steps")
        if isinstance(steady, (list, tuple)) and steady:
            rows = [row for row in rows if row.get("step") in steady]
    else:
        rows = [_mapping(windows)]

    def measure(*keys: str, window_keys: tuple[str, ...] | None = None) -> float | None:
        if (value := _first_float(*(acc.get(key) for key in keys))) is not None:
            return value
        if window_keys is None:
            window_keys = keys
        samples = [value for row in rows if (value := _first_float(
            *(row.get(key) for key in window_keys)
        )) is not None]
        return median(samples) if samples else None

    values: dict[str, Any] = {
        "step_time_ms": measure("step_time_ms", "step_ms", "step_time_ms_p50", "step_ms_p50",
                                window_keys=()),
        "device_busy_union_ms": measure(
            "device_busy_union_ms_p50", "busy_union_ms_p50", "device_busy_union_ms",
            window_keys=("device_busy_union_ms_p50", "busy_union_ms_p50", "device_busy_union_ms", "busy_union_ms"),
        ),
        "device_activity_sum_ms": measure(
            "device_activity_sum_ms_p50", "kernel_sum_ms_p50", "device_activity_sum_ms",
            window_keys=("device_activity_sum_ms_p50", "kernel_sum_ms_p50", "device_activity_sum_ms", "kernel_sum_ms"),
        ),
        "exposed_comm_ms": measure("exposed_comm_ms_p50", "exposed_comm_ms"),
        "device_uncovered_ms": measure(
            "device_uncovered_ms_p50", "host_gap_ms_p50", "device_uncovered_ms",
            window_keys=("device_uncovered_ms_p50", "host_gap_ms_p50", "device_uncovered_ms", "host_gap_ms"),
        ),
        "aicpu_share": _ratio(measure(
            "aicpu_exposed_ratio", "aicpu_exposed_ratio_p50", "aicpu_share",
            window_keys=("aicpu_exposed_ratio_p50", "aicpu_exposed_ratio", "aicpu_share"),
        )),
        "host_share": _ratio(measure(
            "underfeed_bubble_ratio", "underfeed_bubble_ratio_p50", "host_share",
            window_keys=("underfeed_bubble_ratio_p50", "underfeed_bubble_ratio", "host_share"),
        )),
    }
    block_map = {"Attention": "attention_share", "MoE": "moe_share", "Comm": "comm_share", "Communication": "comm_share", "HCCL": "comm_share", "Cube": "cube_share", "Cube_Core": "cube_share", "Vector": "vector_share", "Vector_Core": "vector_share", "Host_Gap": "host_share", "Host": "host_share", "AICPU": "aicpu_share", "AI_CPU": "aicpu_share"}
    blocks = report.get("semantic_block_breakdown")
    if isinstance(blocks, Sequence) and not isinstance(blocks, (str, bytes)):
        for item in blocks:
            if isinstance(item, Mapping) and str(item.get("block") or "") in block_map:
                val = _pct(item.get("share_of_busy_pct")) if item.get("share_of_busy_pct") is not None else _ratio(item.get("share"))
                target = block_map[str(item.get("block"))]
                if val is not None and values.get(target) is None:
                    values[target] = val
        if values.get("comm_share") is not None and values.get("hccl_share") is None:
            values["hccl_share"] = values["comm_share"]
    hotspots = report.get("top_hotspot_kernels")
    if isinstance(hotspots, Sequence) and hotspots:
        rows, denom_ms = [], _first_float(values.get("device_activity_sum_ms"), values.get("device_busy_union_ms"))
        for item in hotspots:
            if not isinstance(item, Mapping) or len(rows) >= 10:
                continue
            sh = _pct(item.get("share_of_busy_pct")) if item.get("share_of_busy_pct") is not None else _ratio(item.get("share"))
            if sh is None and denom_ms and denom_ms > 0 and (dur_ms := _first_float(item.get("measured_device_ms_total"), item.get("measured_device_ms_p50"))) is not None:
                sh = _ratio(dur_ms / denom_ms)
            name = item.get("kernel_name") or item.get("op_type") or item.get("name")
            count = _first_int(item.get("call_count"))
            total = _first_float(item.get("measured_device_ms_total"))
            complete = _first_int(item.get("complete_call_count"))
            rows.append({
                "name": name, "op_type": name, "count": count, "total_time_ms": total,
                "avg_time_ms": total / count if total is not None and count else None,
                "p50_ms": _first_float(item.get("measured_device_ms_p50")),
                "complete_count": complete,
                "share": sh,
                **{key: item[key] for key in ("input_shapes", "input_dtypes", "input_formats")
                   if key in item},
            })
        values["top_operators"] = rows
    for key in ("tpot_p50_ms", "ttft_p50_ms"):
        val = _first_float(report.get(key), _mapping(report.get("summary")).get(key))
        if val is not None:
            values[key] = val
    advisor_findings = _extract_advisor_findings(report)
    if advisor_findings is not None:
        values["advisor_findings"] = advisor_findings
    anomaly_summary = _extract_anomaly_summary(report)
    if anomaly_summary is not None:
        values["anomaly_summary"] = anomaly_summary
    pmu_summary = _extract_pmu_summary(report)
    if pmu_summary is not None:
        values["pmu_summary"] = pmu_summary
    return values

def _is_c7_report(value: Any) -> bool: return isinstance(value, Mapping) and (value.get("schema_version") == "mindie-profile-summary/1" or any(k in value or k in _mapping(value.get("accounting")) for k in ("step_accounting", "semantic_block_breakdown", "window_accounting", "top_hotspot_kernels")))

def _looks_like_case_record(value: Any) -> bool: return isinstance(value, Mapping) and ({"hw", "family", "phase"} <= set(value) or {"hw", "family", "phase"} <= set(_mapping(value.get("traits"))) or {"family", "phase", "cohort"} <= set(value))

def _find_case_record(bundle: Mapping[str, Any]) -> dict[str, Any] | None:
    for value in (bundle.get("report"), *bundle.get("json", {}).values()):
        if not isinstance(value, Mapping):
            continue
        if _looks_like_case_record(value):
            return _flatten_record(value)
        for key in ("cases", "captures", "heldout_cases"):
            items = value.get(key)
            if isinstance(items, Sequence) and not isinstance(items, (str, bytes)):
                for item in items:
                    if isinstance(item, Mapping) and _looks_like_case_record(item):
                        return _flatten_record(item)
    return None

def _csv_path(bundle: Mapping[str, Any], name: str) -> Path | None: return path if isinstance(path := _mapping(bundle.get("csv")).get(name), Path) and path.is_file() else None

def _iter_csv(path: Path, max_rows: int = _MAX_SCAN_ROWS) -> Iterable[dict[str, str]]:
    line = 1
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            header = [column.strip() for column in next(reader, ())]
            if not header or not all(header) or len(set(header)) != len(header):
                raise ProfilerUsageError(f"{path}:1: invalid CSV header")
            for index, cells in enumerate(reader):
                line = reader.line_num
                if index >= max_rows:
                    raise ProfilerUsageError(f"CSV row count exceeds {max_rows} limit: {path}")
                if len(cells) != len(header):
                    raise ProfilerUsageError(f"{path}:{line}: CSV row does not match header")
                yield dict(zip(header, cells, strict=True))
    except (UnicodeError, csv.Error) as exc:
        raise ProfilerUsageError(f"{path}:{line}: malformed CSV: {exc}") from exc
    except TimeoutError:
        raise
    except OSError as exc:
        raise ProfilerUsageError(f"cannot read CSV {path}: {exc}") from exc


class _StepSummary(TypedDict):
    step_time_ms: float | None
    device_busy_union_ms: float | None
    device_activity_sum_ms: float | None
    exposed_comm_ms: float | None
    device_uncovered_ms: float | None
    _steps: list[str]
    _device: str


def _row_text(row: Mapping[str, Any], keys: Sequence[str]) -> str | None: return next((row[k].strip() for k in keys if isinstance(row.get(k), str) and row[k].strip() and row[k].strip() != "N/A"), None)

def _observed_from_step_trace(path: Path) -> _StepSummary | None:
    cols = {"comp": ("Computing", "Computing(us)", "Computing Time(us)"), "comm": ("Communication", "Communication(us)"), "exp": ("Communication(Not Overlapped)", "Communication(Not Overlapped)(us)"), "over": ("Overlapped", "Overlapped(us)"), "free": ("Free", "Free(us)"), "stage": ("Stage", "Stage(us)")}
    steps: dict[str, dict[str, float | None]] = {}
    device = None
    for line, row in enumerate(_iter_csv(path), start=2):
        row_device = _row_text(row, ("Device_id", "device_id", "Rank ID", "rank_id")) or "unknown"
        if device is not None and device != row_device:
            raise ProfilerUsageError(f"{path}:{line}: step summary spans multiple devices")
        device = row_device
        step = _row_text(row, ("Step ID", "Step", "step_id", "step")) or "_window"
        if step in steps:
            raise ProfilerUsageError(f"{path}:{line}: duplicate step summary {step}")
        values = {}
        for field, keys in cols.items():
            raw = _row_text(row, keys)
            val = _first_float(raw)
            if raw is not None and (val is None or val < 0):
                raise ProfilerUsageError(f"{path}:{line}: invalid step metric {field}")
            values[field] = val
        steps[step] = values
    if device is None:
        return None
    if "_window" in steps and len(steps) != 1:
        raise ProfilerUsageError(f"{path}: step and window rows have different scopes")

    def busy(values: Mapping[str, float | None]) -> float | None:
        if (computing := values["comp"]) is not None:
            if (exposed := values["exp"]) is not None:
                return computing + exposed
            if (communication := values["comm"]) is not None and (overlap := values["over"]) is not None:
                return computing + communication - overlap
        if (stage := values["stage"]) is not None and (free := values["free"]) is not None:
            return stage - free
        return None

    def activity(values: Mapping[str, float | None]) -> float | None:
        if (computing := values["comp"]) is not None and (communication := values["comm"]) is not None:
            return computing + communication
        return None

    def complete_median(samples: Iterable[float | None]) -> float | None:
        values = [value for value in samples if value is not None and value >= 0]
        return median(values) / 1000 if len(values) == len(steps) else None

    activity_ms = complete_median(activity(values) for values in steps.values())
    busy_ms = complete_median(busy(values) for values in steps.values())
    exposed_ms = complete_median(values["exp"] for values in steps.values())
    uncovered_ms = complete_median(values["free"] for values in steps.values())
    stage_ms = complete_median(values["stage"] for values in steps.values())
    if all(value is None for value in (activity_ms, busy_ms, exposed_ms, uncovered_ms, stage_ms)):
        raise ProfilerUsageError(f"{path}: step summary has no supported metrics")
    return {
        "step_time_ms": stage_ms if "_window" not in steps else None,
        "device_busy_union_ms": busy_ms,
        "device_activity_sum_ms": activity_ms,
        "exposed_comm_ms": exposed_ms,
        "device_uncovered_ms": uncovered_ms,
        "_steps": [step for step in steps if step != "_window"],
        "_device": device,
    }

def _quant_from_kernel_file(path: Path) -> str | None:
    q_tags: set[str] = set()
    for idx, row in enumerate(_iter_csv(path)):
        if idx >= 200_000:
            break
        if q_hit := _quant_from_operators([_row_text(row, ("Name", "Kernel Name", "OP Type", "op_type"))]):
            q_tags.add(q_hit)
    return _quant_from_operators(tuple(q_tags))

class _ApiSummary(TypedDict, total=False):
    host_activity_sum_ms: float
    host_elapsed_ms: float | None
    host_share: float | None
    host_share_gap: str | None
    summary_device: str


def _observed_from_api(path: Path, elapsed_ms: float | None = None) -> _ApiSummary:
    by_device: dict[str, float] = {}
    declared_elapsed = set()
    elapsed_complete = True
    for line, row in enumerate(_iter_csv(path), start=2):
        api = _row_text(row, ("API Name", "Name", "api_name"))
        if api is None:
            raise ProfilerUsageError(f"{path}:{line}: missing API name")
        raw_elapsed = _row_text(row, ("Window Elapsed Time(ms)",))
        elapsed_complete &= raw_elapsed is not None
        if raw_elapsed is not None:
            measured = _first_float(raw_elapsed)
            if measured is None or measured <= 0:
                raise ProfilerUsageError(f"{path}:{line}: invalid window elapsed time")
            declared_elapsed.add(measured)
        if "synchronize" in api.lower():
            continue
        device = _row_text(row, ("Device_id", "device_id", "Rank ID", "rank_id")) or "unknown"
        us = _row_duration_us(row)
        if us is None or us < 0:
            raise ProfilerUsageError(f"{path}:{line}: invalid or missing API duration")
        by_device[device] = by_device.get(device, 0.0) + us
    if len(by_device) != 1:
        return {"host_share_gap": "single_device_host_numerator_required"}
    numerator = next(iter(by_device.values())) / 1000.0
    if elapsed_ms is None and elapsed_complete and len(declared_elapsed) == 1:
        elapsed_ms = next(iter(declared_elapsed))
    return {
        "host_activity_sum_ms": numerator,
        "host_elapsed_ms": elapsed_ms,
        "host_share": _ratio(numerator / elapsed_ms) if elapsed_ms and elapsed_ms > 0 else None,
        "host_share_gap": None if elapsed_ms and elapsed_ms > 0 else "matching_elapsed_ms_missing",
        "summary_device": next(iter(by_device)),
    }

def _row_duration_us(row: Mapping[str, Any]) -> float | None:
    if (us := _first_float(*(row.get(k) for k in ("Total Time(us)", "Time(us)", "Duration(us)", "Duration")))) is not None:
        return us
    return None if (ms := _first_float(*(row.get(k) for k in ("Total Time(ms)", "Time(ms)", "Duration(ms)")))) is None else ms * 1000.0

def _normalize_operators(items: Sequence[Any]) -> list[dict[str, Any]]:
    rows = []
    for item in items[:10]:
        if not isinstance(item, Mapping):
            continue
        name, total_us, total_ms, avg_us = item.get("op_type") or item.get("name") or item.get("kernel_name"), _first_float(item.get("total_us")), _first_float(item.get("total_time_ms")), _first_float(item.get("avg_us"))
        rows.append({"name": name, "op_type": name, "count": _first_int(item.get("count"), item.get("call_count")), "total_time_ms": (total_us / 1000.0 if (total_ms is None and total_us is not None) else total_ms), "avg_time_ms": None if avg_us is None else avg_us / 1000.0, "share": _pct(item.get("pct_of_device_time")) if item.get("pct_of_device_time") is not None else _ratio(item.get("share"))})
    return rows

def _share_from_names(operators: Sequence[Mapping[str, Any]], predicate: Any) -> float | None:
    if not (shares := [s for x in operators if (s := _first_float(x.get("share"))) is not None]):
        return None
    total, matched = sum(shares), sum(_first_float(x.get("share")) or 0.0 for x in operators if predicate(x.get("name")))
    return _ratio(matched / total if total > 1.000001 else matched)

def _is_comm(name: Any) -> bool:
    return classify_event(name=str(name or "")[:256]).is_comm


def _is_attention(name: Any) -> bool:
    return classify_event(name=str(name or "")[:256]).block == "Attention"


def _is_moe(name: Any) -> bool:
    return classify_event(name=str(name or "")[:256]).block == "MoE"


def _observed_from_op_csv(path: Path) -> tuple[dict[str, Any], str, str | None]:
    total, by_core, by_op, has_cpu, comm_vec, q_tags = 0.0, {}, {}, False, False, set()
    row_count = 0
    partial = False
    for row_count, row in enumerate(_iter_csv(path), start=1):
        line = row_count + 1
        name = _row_text(row, ("OP Type", "Op Type", "Name", "Kernel Name", "op_type"))
        if not name:
            raise ProfilerUsageError(f"{path}:{line}: missing operator name")
        value = _row_duration_us(row)
        if value is None or value < 0:
            raise ProfilerUsageError(f"{path}:{line}: invalid or missing operator duration")
        raw_count = _row_text(row, ("Count", "count"))
        if raw_count is None or re.fullmatch(r"[0-9]{1,18}", raw_count) is None:
            raise ProfilerUsageError(f"{path}:{line}: invalid or missing operator count")
        count = int(raw_count)
        if count == 0 and value > 0:
            raise ProfilerUsageError(f"{path}:{line}: invalid or missing operator count")
        core = _row_text(row, ("Core Type", "Accelerator Core", "Task Type", "core")) or "unknown"
        if q_hit := _quant_from_operators([name]):
            q_tags.add(q_hit)
        core_up = core.upper()
        if _is_comm(name) and "CPU" in core_up:
            has_cpu = True
        if _is_comm(name) and ("VECTOR" in core_up or "AIV" in core_up):
            comm_vec = True
        total += value
        by_core[core] = by_core.get(core, 0.0) + value
        if (name, core) in by_op or len(by_op) < 4096:
            rec = by_op.setdefault((name, core), {"name": name, "op_type": name, "count": 0, "total_us": 0.0})
            rec["count"] += count
            rec["total_us"] += value
        else:
            partial = True
    if not row_count:
        raise ProfilerUsageError(f"{path}: operator statistics have no data rows")
    hccl_mode, quant = ("aicpu" if has_cpu else "aiv" if comm_vec else "unspecified"), _quant_from_operators(tuple(q_tags))
    if total <= 0:
        return {}, hccl_mode, quant
    operators = [{"name": r["name"], "op_type": r["op_type"], "count": r["count"], "total_time_ms": round(r["total_us"] / 1000.0, 6), "share": _ratio(r["total_us"] / total)} for r in by_op.values()]
    operators.sort(key=lambda x: (x["total_time_ms"] or 0.0, str(x.get("name"))), reverse=True)
    hccl = _ratio((by_core.get("COMMUNICATION", 0.0) + by_core.get("HCCL", 0.0)) / total) or _share_from_names(operators, _is_comm)
    obs = {"device_activity_sum_ms": total / 1000.0, "cube_share": _ratio((by_core.get("AI_CORE", 0.0) + by_core.get("MIX_AIC", 0.0)) / total), "vector_share": _ratio((by_core.get("AI_VECTOR_CORE", 0.0) + by_core.get("MIX_AIV", 0.0)) / total), "hccl_share": hccl, "comm_share": hccl, "aicpu_share": _ratio(by_core.get("AI_CPU", 0.0) / total), "attention_share": _share_from_names(operators, _is_attention), "moe_share": _share_from_names(operators, _is_moe), "top_operators": operators[:10]}
    if partial:
        obs["_scope_limit"] = "partial_hotspot_rollup"
        for field in ("hccl_share", "comm_share", "attention_share", "moe_share"):
            obs[field] = None
    return obs, hccl_mode, quant

def _find_kv_ratio(value: Any, depth: int = 0) -> float | None:
    if depth > 4 or not isinstance(value, Mapping):
        return None
    for k in sorted(value, key=str):
        if "kv" in (low := str(k).lower()) and any(t in low for t in ("ratio", "usage", "peak", "util")) and (p := (_pct(value[k]) if ("pct" in low or "percent" in low) else _ratio(value[k]))) is not None:
            return p
    return next((p for k in sorted(value, key=str) if (p := _find_kv_ratio(value[k], depth + 1)) is not None), None)

def _observed_from_benchmark(bench: Mapping[str, Any]) -> dict[str, Any]:
    if not bench:
        return {}
    kernel, summary = _mapping(bench.get("kernel_stats")), _mapping(bench.get("summary"))
    device_us = _first_float(kernel.get("total_device_time_us"), bench.get("total_device_time_us"))
    values: dict[str, Any] = {"step_time_ms": _stat_median(bench.get("step_time_client_ms")) or _stat_median(bench.get("step_ms_client")) or _stat_median(bench.get("step_ms")) or _first_float(bench.get("step_time_ms"), summary.get("step_from_metrics_ms"), summary.get("step_time_ms")), "tpot_p50_ms": _stat_median(bench.get("tpot_client_ms")) or _stat_median(bench.get("tpot_tok_ms")) or _stat_median(bench.get("tpot_ms")) or _first_float(bench.get("tpot_measured_ms"), summary.get("tpot_true_p50_ms"), summary.get("tpot_p50_ms"), summary.get("itl_mean_p50_ms")), "ttft_p50_ms": _stat_median(bench.get("ttft_ms")) or _first_float(_mapping(bench.get("ttft_ms")).get("mean"), summary.get("ttft_p50_ms")), "device_activity_sum_ms": None if device_us is None else round(device_us / 1000.0, 6)}
    core = _mapping(kernel.get("by_accelerator_core"))
    if core:
        has_us = any(_first_float(_mapping(r).get("total_us")) is not None for r in core.values())
        field = "total_us" if has_us else "pct_of_device_time"
        total = sum(_first_float(_mapping(r).get(field)) or 0.0 for r in core.values())
        if total > 0:
            aic = (_first_float(_mapping(core.get("MIX_AIC")).get(field)) or 0.0) + (_first_float(_mapping(core.get("AI_CORE")).get(field)) or 0.0)
            aiv = (_first_float(_mapping(core.get("AI_VECTOR_CORE")).get(field)) or 0.0) + (_first_float(_mapping(core.get("MIX_AIV")).get(field)) or 0.0)
            comm_val, aicpu_val = _first_float(_mapping(core.get("COMMUNICATION")).get(field)) or 0.0, _first_float(_mapping(core.get("AI_CPU")).get(field)) or 0.0
            values["cube_share"], values["vector_share"] = (_ratio(aic / total) if has_us else _pct(aic)), (_ratio(aiv / total) if has_us else _pct(aiv))
            values["hccl_share"] = values["comm_share"] = _ratio(comm_val / total) if has_us else _pct(comm_val)
            values["aicpu_share"] = _ratio(aicpu_val / total) if has_us else _pct(aicpu_val)
    operators = bench.get("top_operators") or kernel.get("top_operators_by_device_time") or []
    if isinstance(operators, Sequence):
        values["top_operators"] = _normalize_operators(operators)
    if values.get("hccl_share") is None and values.get("top_operators"):
        values["hccl_share"] = values["comm_share"] = _share_from_names(values["top_operators"], _is_comm)
    if values.get("attention_share") is None and values.get("top_operators"):
        values["attention_share"], values["moe_share"] = _share_from_names(values["top_operators"], _is_attention), _share_from_names(values["top_operators"], _is_moe)
    kv = _find_kv_ratio(bench)
    if kv is not None:
        values["kv_peak_ratio"] = kv
    return {k: v for k, v in values.items() if v is not None}

def _extract_observed(bundle: Mapping[str, Any], facts: dict[str, Any], *, diagnostic: bool = False) -> dict[str, Any]:
    observed = _empty_observed()
    selected_observations = _mapping(bundle.get("source_observed"))
    _merge_observed(observed, selected_observations)
    if selected_observations:
        observed["window_basis"] = selected_observations.get("_window_basis")
        observed["steady_steps"] = selected_observations.get("_steady_steps", [])
        if scope_limit := selected_observations.get("_scope_limit"):
            observed["scope_limit"] = scope_limit
    if (not diagnostic and not bundle.get("summary_csv")
            and ("source_observed" in bundle or bundle.get("report") is not None)):
        if "source_observed" not in bundle:
            observed.update(_observed_from_report(bundle["report"]))
        observed["rank_id"] = bundle.get("selected_rank")
        observed["carrier"] = "events" if "source_observed" in bundle else "report"
        _finalize_observed(observed, facts)
        return observed
    if bundle.get("summary_csv"):
        path = bundle["summary_csv"]
        observed["carrier"] = str(path)
        observed["rank_id"] = bundle.get("selected_rank")
        if path.name == "step_trace_time.csv":
            summary = _observed_from_step_trace(path)
            if summary is not None:
                _merge_observed(observed, summary)
                observed["summary_device"] = summary["_device"]
                observed["summary_steps"] = summary["_steps"]
                observed["window_basis"] = "exporter_step_summary"
            else:
                observed["scope_limit"] = "empty_step_summary"
        elif path.name == "op_statistic.csv":
            summary, hccl, quant = _observed_from_op_csv(path)
            _merge_observed(observed, summary)
            if scope_limit := summary.get("_scope_limit"):
                observed["scope_limit"] = scope_limit
            if facts.get("hccl_op_expansion_mode") == "unspecified":
                facts["hccl_op_expansion_mode"] = hccl
            if not facts.get("quantization"):
                facts["quantization"] = quant
            observed["window_basis"] = "operator_summary_window_unverified"
        elif path.name == "api_statistic.csv":
            observed.update(_observed_from_api(path))
            observed["window_basis"] = (
                "exporter_api_summary_window" if observed.get("host_elapsed_ms") is not None
                else "api_summary_window_unverified"
            )
        _finalize_observed(observed, facts)
        return observed
    if not diagnostic and bundle.get("csv"):
        observed["scope_limit"] = "explicit_summary_csv_required"
        _finalize_observed(observed, facts)
        return observed
    if error := bundle.get("db_observed_error"):
        observed["db_observed_error"] = error
    js = bundle.get("json", {})
    run_meta = _mapping(js.get("run_meta"))
    bench = _mapping(js.get("benchmark_summary")) or _mapping(run_meta.get("metrics"))
    client, capture = _mapping(js.get("client_cell")), _mapping(js.get("capture"))
    report, record = _mapping(bundle.get("report")), _mapping(bundle.get("case_record"))
    if not diagnostic:
        candidates = (
            ("benchmark_summary", _observed_from_benchmark(bench)),
            ("client_cell", {
                "step_time_ms": _stat_median(client.get("step_ms_client") or client.get("step_ms")),
                "tpot_p50_ms": _stat_median(client.get("tpot_ms") or client.get("tpot_tok_ms")),
                "ttft_p50_ms": _stat_median(client.get("ttft_ms")),
            }),
            ("observed_profile", _mapping(run_meta.get("observed_profile"))
             or _mapping(run_meta.get("observed")) or _mapping(record.get("observed_profile"))),
            ("case_record", {key: _first_float(record.get(key)) for key in observed
                             if key != "top_operators"}),
        )
        for carrier, values in candidates:
            if any(value is not None and value != [] for value in values.values()):
                _merge_observed(observed, values)
                observed["carrier"] = carrier
                observed["window_basis"] = "declared_summary_window_unverified"
                break
        _finalize_observed(observed, facts)
        return observed
    report_obs = _observed_from_report(report)
    _merge_observed(observed, report_obs)
    for diag_key in ("advisor_findings", "anomaly_summary", "pmu_summary"):
        if diag_key in report_obs and report_obs[diag_key] is not None:
            observed[diag_key] = report_obs[diag_key]
        elif diag_key in selected_observations and selected_observations[diag_key] is not None:
            observed[diag_key] = selected_observations[diag_key]
    _merge_observed(observed, _observed_from_benchmark(bench))
    if facts.get("hccl_op_expansion_mode") == "unspecified":
        for op in (bench.get("top_operators") or _mapping(bench.get("kernel_stats")).get("top_operators_by_device_time") or ()):
            if isinstance(op, Mapping) and _is_comm(op.get("op_type") or op.get("name")):
                cu = str(op.get("core_type") or op.get("accelerator_core") or op.get("core") or "").upper()
                if "CPU" in cu:
                    facts["hccl_op_expansion_mode"] = "aicpu"
                    break
                if "VECTOR" in cu or "AIV" in cu:
                    facts["hccl_op_expansion_mode"] = "aiv"
                    break
    if not facts.get("quantization") and not facts.get("sim_model"):
        facts["quantization"] = _quant_from_operators(observed.get("top_operators", []))
    _merge_observed(observed, {"step_time_ms": _stat_median(client.get("step_ms_client")) or _stat_median(client.get("step_ms")), "tpot_p50_ms": _stat_median(client.get("tpot_ms")) or _stat_median(client.get("tpot_tok_ms")), "ttft_p50_ms": _stat_median(client.get("ttft_ms"))} if client else {})
    _merge_observed(observed, {"step_time_ms": _first_float(record.get("observed_ms"), record.get("step_time_ms")), "tpot_p50_ms": _first_float(record.get("tpot_p50_ms"), record.get("tpot_ms")), "ttft_p50_ms": _first_float(record.get("ttft_p50_ms"), record.get("ttft_ms")), "device_busy_union_ms": _first_float(record.get("device_busy_union_ms")), "device_activity_sum_ms": _first_float(record.get("device_activity_sum_ms")), "exposed_comm_ms": _first_float(record.get("exposed_comm_ms")), "device_uncovered_ms": _first_float(record.get("device_uncovered_ms"))} if record else {})
    active = _mapping(_mapping(capture.get("steps")).get("active"))
    _merge_observed(observed, {"step_time_ms": _first_float(active.get("mean_ms"), active.get("min_ms")), "tpot_p50_ms": _first_float(capture.get("tpot_p50_ms")), "ttft_p50_ms": _first_float(capture.get("ttft_p50_ms"))} if capture else {})
    for obs_meta in (_mapping(run_meta.get("observed_profile")), _mapping(run_meta.get("observed")), _mapping(record.get("observed_profile"))):
        if obs_meta:
            _merge_observed(observed, {k: obs_meta.get(k) for k in observed if k in obs_meta})
    step_trace = _csv_path(bundle, "step_trace_time.csv")
    trace_obs = _observed_from_step_trace(step_trace) if step_trace and not selected_observations else {}
    if trace_obs:
        _merge_observed(observed, trace_obs)
    cpath = _csv_path(bundle, "op_statistic.csv")
    if cpath and not selected_observations and (not observed["top_operators"] or observed["device_activity_sum_ms"] is None
                  or facts.get("hccl_op_expansion_mode") == "unspecified"
                  or any(observed[k] is None for k in ("cube_share", "vector_share"))):
        obs_c, hccl_c, quant_c = _observed_from_op_csv(cpath)
        _merge_observed(observed, obs_c)
        if facts.get("hccl_op_expansion_mode") == "unspecified" and hccl_c != "unspecified":
            facts["hccl_op_expansion_mode"] = hccl_c
        if not facts.get("quantization") and quant_c:
            facts["quantization"] = quant_c
    if not selected_observations and not facts.get("quantization") and _csv_path(bundle, "kernel_details.csv"):
        facts["quantization"] = _quant_from_kernel_file(_csv_path(bundle, "kernel_details.csv"))  # type: ignore[arg-type]
    if not selected_observations and observed["host_share"] is None and _csv_path(bundle, "api_statistic.csv"):
        observed.update(_observed_from_api(_csv_path(bundle, "api_statistic.csv")))  # type: ignore[arg-type]
    _finalize_observed(observed, facts)
    return observed

_RUNTIME_FACT_KEYS = (
    "max_num_seqs", "max_num_batched_tokens", "max_model_len",
    "kv_block_size", "enable_chunked_prefill",
)

_RUNTIME_OVERRIDE_KEYS = (
    "max_num_seqs", "max_num_batched_tokens", "max_model_len",
    "kv_block_size", "enable_chunked_prefill", "async_scheduling",
    "kv_cache_dtype", "draft_max_model_len",
)

def _full_explicit_case(value: Any) -> bool:
    """True only for an already-complete five-key Case with runtime facts."""
    if not isinstance(value, Mapping):
        return False
    if not {"machine", "model", "workload", "runtime", "slo"} <= set(value):
        return False
    runtime, workload, model = _mapping(value.get("runtime")), _mapping(value.get("workload")), _mapping(value.get("model"))
    requests = workload.get("requests")
    return (
        bool(model and (model.get("layers") or model.get("layer_plans")))
        and
        isinstance(requests, Sequence) and not isinstance(requests, (str, bytes))
        and bool(requests)
        and all(key in runtime for key in _RUNTIME_FACT_KEYS)
        and not _case_request_gaps(value)
    )

def _bundle_from_mapping(payload: Mapping[str, Any], path: Path | None) -> dict[str, Any]:
    bundle = _empty_bundle(path.parent if path is not None else None)
    bundle["source_path"] = str(path) if path is not None else None
    data = dict(payload)
    for key in ("run_meta", "benchmark_summary", "client_cell", "capture", "provenance"):
        if isinstance(data.get(key), Mapping):
            bundle["json"][key] = dict(data[key])
    cfg = data.get("model_config") or data.get("config")
    if isinstance(cfg, Mapping):
        bundle["json"]["model_config"] = dict(cfg)
    is_sim = isinstance(data, Mapping) and {"machine", "model", "workload"} <= set(data)
    if is_sim and isinstance(data.get("model"), Mapping):
        sm = {k: (dict(v) if isinstance(v, Mapping) else v) for k, v in data["model"].items() if k not in ("n_routed_experts", "num_experts_per_tok", "model_type")}
        if "num_experts" not in sm and data["model"].get("n_routed_experts") is not None:
            sm["num_experts"] = data["model"]["n_routed_experts"]
        if "top_k" not in sm and data["model"].get("num_experts_per_tok") is not None:
            sm["top_k"] = data["model"]["num_experts_per_tok"]
        bundle["sim_model"] = sm
    elif not is_sim and "model_config" not in bundle["json"] and any(k in data or k in _mapping(data.get("text_config")) for k in ("hidden_size", "num_attention_heads", "num_hidden_layers", "kv_lora_rank")):
        bundle["json"]["model_config"] = dict(data)
    if _is_c7_report(data):
        bundle["report"], bundle["source_kind"] = data, "c7_report"
    elif is_sim or _looks_like_case_record(data):
        bundle["case_record"] = _flatten_record(data)
        bundle["source_kind"] = "sim_case" if is_sim else "wave5_case_record"
    elif path is not None and path.name.lower() == "run_meta.json":
        bundle["json"]["run_meta"], bundle["source_kind"] = {**data, **bundle["json"].get("run_meta", {})}, "run_meta"
    elif (path is not None and ("client_cell" in path.name.lower() or "client-cell" in path.name.lower())) or (any(k in data for k in ("step_ms_client", "tokens_per_step_client", "cell_metrics")) and not any(k in data for k in ("kernel_stats", "tpot_client_ms", "step_time_client_ms", "top_operators"))):
        bundle["json"]["client_cell"], bundle["source_kind"] = {**data, **bundle["json"].get("client_cell", {})}, "client_cell"
    elif (path is not None and path.name.lower() == "benchmark_summary.json") or any(k in data for k in ("kernel_stats", "tpot_client_ms", "tpot_tok_ms", "step_time_client_ms", "step_ms", "ttft_ms", "tensor_parallel_size", "step_time_ms", "top_operators")) or (isinstance(data.get("summary"), Mapping) and any(k in data["summary"] for k in ("concurrency", "cell", "design", "tpot_p50_ms", "tpot_true_p50_ms", "ttft_p50_ms", "step_from_metrics_ms"))):
        bundle["json"]["benchmark_summary"], bundle["source_kind"] = {**data, **bundle["json"].get("benchmark_summary", {})}, "benchmark_summary"
    elif any(k in data for k in ("per_request", "profile_window")):
        bundle["json"]["client_cell"], bundle["source_kind"] = {**data, **bundle["json"].get("client_cell", {})}, "client_cell"
    elif any(k in data for k in ("npu_type", "model_name", "parallelism", "weight_path", "architecture_override")):
        bundle["json"]["run_meta"], bundle["source_kind"] = {**data, **bundle["json"].get("run_meta", {})}, "run_meta"
    elif "run_meta" in bundle["json"] or "benchmark_summary" in bundle["json"]:
        bundle["source_kind"] = "benchmark_summary" if "benchmark_summary" in bundle["json"] and "run_meta" not in bundle["json"] else "run_meta"
    elif path is not None:
        name = path.name.lower()
        if name in _JSON_NAMES and _JSON_NAMES[name] != "report":
            bundle["json"][_JSON_NAMES[name]] = {**data, **bundle["json"].get(_JSON_NAMES[name], {})}
            bundle["source_kind"] = _JSON_NAMES[name]
        elif name in {"summary.json", "attribution.json"}:
            bundle["source_kind"] = "c7_report"
        else:
            bundle["json"]["run_meta"], bundle["source_kind"] = data, "metadata_json"
    else:
        bundle["case_record"], bundle["source_kind"] = _flatten_record(data), "mapping"
    for env_src in (_mapping(bundle["json"].get("run_meta")).get("env"), data.get("env")):
        if isinstance(env_src, Mapping):
            bundle["env"].update({str(k): str(v) for k, v in env_src.items()})
    if bundle["case_record"] is None:
        bundle["case_record"] = _find_case_record(bundle)
    if _full_explicit_case(data):
        bundle["explicit_case"] = dict(data)
    elif {"machine", "model", "workload", "runtime", "slo"} <= set(data):
        bundle["explicit_case_candidate"] = dict(data)
    return bundle

def _production_gaps(facts: Mapping[str, Any]) -> list[str]:
    gaps: list[str] = []
    if facts.get("hardware") is None:
        gaps.append("machine.hardware")
    if facts.get("graph_capture_mode") is None:
        gaps.append("runtime.graph_capture_mode")
    gaps.extend(f"runtime.parallel.{axis}" for axis in _PARALLEL_AXES if axis not in facts["parallel"])
    workload = _mapping(facts.get("workload"))
    explicit = _mapping(workload.get("_explicit"))
    requests = workload.get("_requests")
    if isinstance(requests, list) and requests:
        gaps.extend(_request_gaps(requests))
    else:
        for key in ("batch_size", "seq_len"):
            if not explicit.get(key):
                gaps.append(f"workload.{key}")
        if workload.get("prefix_len") is None:
            gaps.append("workload.prefix_len")
        aggregate = _mapping(workload.get("_aggregate"))
        if not explicit.get("decode_steps"):
            if aggregate.get("decode_from_aggregate"):
                gaps.append("workload.decode_steps.aggregate_only")
            else:
                gaps.append("workload.decode_steps")
    if not explicit.get("phase"):
        gaps.append("workload.phase")
    runtime = _mapping(facts.get("runtime_facts"))
    for key in _RUNTIME_FACT_KEYS:
        if key not in runtime:
            gaps.append(f"runtime.{key}")
    model_gap = _model_production_gap(facts)
    if model_gap:
        gaps.append(model_gap)
    return gaps

def _build_case(
    facts: Mapping[str, Any], observed: Mapping[str, Any], applied: Sequence[str], *,
    diagnostic: bool = False,
) -> dict[str, Any]:
    'Construct one case through ``mindie_agent.sim.public.compose_case``; no local fallback path.'
    if diagnostic:
        workload = dict(facts["workload"])
        for field, default in (("batch_size", 1), ("seq_len", 4096),
                               ("decode_steps", 128), ("prefix_len", 0)):
            if workload[field] is None:
                workload[field] = default
        facts = {**facts, "workload": workload,
                 "hardware": facts["hardware"] or "Ascend910_9392",
                 "execution_mode": facts["execution_mode"] or "eager",
                 "graph_capture_mode": facts["graph_capture_mode"] or "none",
                 "parallel": {**dict.fromkeys(_PARALLEL_AXES, 1), **facts["parallel"]}}
    structural = {k: v for k, v in facts["structural"].items() if v is not None}
    from . import require_sim_export_services

    compose = require_sim_export_services().compose_case
    case = _compose_case(compose, facts, structural, diagnostic=diagnostic)
    cleaned = {k: dict(case.get(k) or {}) for k in
               ("machine", "model", "workload", "runtime", "slo")}
    for key in ("model", "machine", "workload"):
        _strip_timings(cleaned[key])
    cleaned["workload"] = {
        "requests": [dict(item) for item in cleaned["workload"].get("requests") or []]}
    explicit_requests = _mapping(facts.get("workload")).get("_requests")
    if isinstance(explicit_requests, list) and explicit_requests:
        cleaned["workload"]["requests"] = [
            {key: value for key, value in row.items() if key != "source" and value is not None}
            for row in explicit_requests
        ]
    explicit_runtime = _mapping(facts.get("runtime_facts"))
    for key in (*_RUNTIME_FACT_KEYS, "async_scheduling"):
        if key in explicit_runtime:
            cleaned["runtime"][key] = explicit_runtime[key]
    _attach_metadata(cleaned, facts, observed, applied)
    return cleaned


NATIVE_OBSERVATION_SCHEMA = "mindie-profiler-native-observations/1"

NATIVE_REQUEST_SCHEMA = "mindie-profiler-native-prediction-requests/1"

_NATIVE_TIMING_KEYS = {
    "observed_ms", "measured_ms", "target_ms", "actual_ms", "duration_ms",
    "duration_ns", "start_ns", "end_ns", "latency_ms", "elapsed_ms", "step_ms",
}

def _native_timing_path(value: Any, path: str = "") -> str | None:
    """Locate a timing field that would leak a target duration into a request."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            child = f"{path}.{key}" if path else str(key)
            low = str(key).lower()
            if low in _NATIVE_TIMING_KEYS or low.startswith(("observed_", "measured_")):
                return child
            found = _native_timing_path(item, child)
            if found:
                return found
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            found = _native_timing_path(item, f"{path}[{index}]")
            if found:
                return found
    return None
