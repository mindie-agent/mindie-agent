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
  injected ``SimExportServices.compose_case`` (backed by ``sim.spec`` +
  ``sim.resolve`` via ``integrations/profiler_adapter.py``) and attach the
  measured-profile provenance.

[Invariants]
  * Construction precedence is explicit model override, supplied sim model,
    explicit HF config, then a resolved catalog key.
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
import json
import re
import shlex
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import ExitStack, closing
from functools import lru_cache
from math import prod
from pathlib import Path
from statistics import median
from typing import Any, Literal, NotRequired, TypedDict

from ...contracts.ascend_identity import detect_chip_family
from ...contracts.capture_evidence import DvfsEvidence
from ...core.outcome import Deadline, PreconditionError
from ..analyze.classify import apply as classify_events
from ..analyze.classify import classify_event, classify_ordered
from ..analyze.segment import RankSource, chrome_event, iter_chrome_rows
from ..sources.events import Event, ProfilerQueryError, ProfilerUsageError, Window
from ..sources.profiler_configs import DEFAULT_SIM_BRIDGE_POLICY, SimBridgeBottleneckPolicy
from .sim_bridge_catalog import (
    _JSON_NAMES,
    _PARALLEL_AXES,
    _RUN_DECLARATIONS,
    JsonObject,
    JsonValue,
    _attach_metadata,
    _case_request_gaps,
    _checkpoint_source,
    _command_flags,
    _config_identity,
    _empty_bundle,
    _empty_observed,
    _find_sim_model_key,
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
    _resolve_hw_spec,
    _runtime_bool,
    _strip_timings,
    _validate_export_admission,
    resolve_sim_model_key,
)


def _model_argument(
    facts: Mapping[str, Any],
) -> tuple[Any, str | None]:
    """Construction precedence, kept separate from provenance spelling.

    Custom label with complete HF config -> explicit model override ->
    supplied sim model -> explicit HF config ->
    resolved catalog key. The returned provenance keeps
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
    raise ProfilerUsageError("sim_case_incomplete:model.missing")


def _compose_kwargs(
    facts: Mapping[str, Any], structural: Mapping[str, int],
) -> dict[str, Any]:
    workload, parallel = facts["workload"], facts["parallel"]
    runtime = _mapping(facts.get("runtime_facts"))
    values: dict[str, Any] = {
        "hardware": facts["hardware"], "tp": parallel["tp"], "dp": parallel["dp"],
        "ep": parallel["ep"], "pp": parallel["pp"], "dcp": parallel["cp"],
        "pcp": parallel["pcp"],
        "prompt_tokens": workload["seq_len"],
        "output_tokens": workload["decode_steps"],
        "concurrency": workload["batch_size"],
        "graph_capture_mode": facts["graph_capture_mode"],
        "mtp_proposal_tokens": int(structural.get("spec_tokens") or 0),
        "mtp_acceptance_length": facts.get("mtp_acceptance_length"),
        "enable_chunked_prefill": runtime["enable_chunked_prefill"],
        "async_scheduling": bool(runtime.get("async_scheduling", False)),
    }
    if workload["prefix_len"] is not None:
        values["prefix_tokens"] = workload["prefix_len"]
    if facts.get("enable_prefix_caching") is True:
        values["prefix_cache_mode"] = "shared"
    if facts.get("sequence_parallel") is not None:
        values["sp"] = facts["sequence_parallel"]
    if facts.get("flashcomm1") is not None:
        values["enable_flashcomm1"] = facts["flashcomm1"]
    if spec_method := facts.get("spec_method"):
        values["spec_method"] = "mtp" if spec_method == "deepseek_mtp" else spec_method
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
    if quantization := facts.get("quantization"):
        # The catalog binds weights/activations and cache storage independently.
        values["quant"] = {"w8a8c8": "w8a8", "w4a4c8": "w4a4"}.get(quantization, quantization)
    if facts.get("graph_capture_mode") == "full_and_piecewise":
        values["graph_capture_mode"] = "piecewise"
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
    compose: Any, model_arg: Any, facts: Mapping[str, Any], structural: Mapping[str, int],
) -> dict[str, Any]:
    """Delegate the complete declared case to injected ``SimExportServices.compose_case``."""
    try:
        case = compose(model_arg, **_compose_kwargs(facts, structural))
    except TimeoutError:
        raise
    except ImportError as exc:
        raise ProfilerUsageError("mindie_agent.sim is required for sim-case composition") from exc
    except (ValueError, PreconditionError) as exc:
        detail = str(exc)
        if "invalid_ep_partition" in detail and facts["parallel_origins"].get("ep") == "launch_script:tp*dp*pcp":
            detail += ". Supply the recorded --ep degree and matching --tp/--dp/--pcp."
        raise ProfilerUsageError(f"invalid simulation case: {detail}") from exc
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


def _tensor_geometry(
    label: str, op_type: str, tensors: tuple[tuple[int, ...], ...],
) -> dict[str, int | str]:
    if not tensors or not tensors[0]:
        return {}
    query = tensors[0]
    if "prepare_pos_seq_lens_kernel" in label and len(query) == 1:
        return {"batch_size": query[0]}
    if "embedding" in label and len(tensors) > 1 and tensors[1]:
        return {"active_step_tokens": prod(tensors[1])}
    if "rmsnorm" in label or "rms_norm" in label:
        return {"hidden": query[-1], "active_step_tokens": prod(query[:-1])} if len(query) > 1 else {"hidden": query[-1]}
    if not (len(query) == 3 and re.search(r"(?:^|_)bsh(?:_|$)", label)):
        return {}
    batch, query_tokens, _ = query
    if batch < 1 or query_tokens < 1:
        return {}
    facts: dict[str, int | str] = {
        "batch_size": batch, "query_tokens": query_tokens, "active_step_tokens": batch * query_tokens,
    }
    native = op_type.lower().removeprefix("aclnn")
    if native.startswith("promptflashattention"):
        facts["phase"] = "prefill"
    elif native.startswith("increflashattention"):
        facts["phase"] = "decode"
    if len(tensors) >= 3:
        keys, values = tensors[1:3]
        if len(keys) == len(values) == 3 and keys[:2] == values[:2] and keys[0] == batch:
            facts["kv_seq_len"] = keys[1]
            if facts.get("phase") == "prefill" and keys[1] == query_tokens:
                facts["seq_len"] = query_tokens
    return facts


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
    devices: set[str] = set()
    kernel_occurrences = 0
    has_lm_head = False
    cache_ops = set()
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
                if event.device_id:
                    devices.add(event.device_id)
                kernel_occurrences += 1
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
            native = op.casefold()
            if native == "sparseflashmla":
                cache_ops.add("float_sparse_mla")
            elif native in {"kvquantsparseflashattentionvllm", "scatterpacache"}:
                cache_ops.add("quantized_sparse_cache")
            elif native == "scatterndupdate":
                dtypes = tuple(part.casefold().removeprefix("dt_") for part in event.input_dtypes.split(";"))
                if dtypes == ("bf16", "int32", "bf16"):
                    tensors = shapes(inputs[:4096]) or ()
                    if (len(tensors) == 3 and all(len(tensor) == 2 for tensor in tensors)
                            and tensors[1] == (tensors[2][0], 1)
                            and tensors[0][-1] == tensors[2][-1] and shapes(outputs[:4096]) == (tensors[0],)):
                        cache_ops.add("bf16_row_scatter")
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
            tensors = shapes(inputs[:4096]) or ()
            for key, value in _tensor_geometry(label, op, tensors).items():
                values = geometry.setdefault(key, set())
                if len(values) < 2 and (isinstance(value, str) or value > 0):
                    values.add(value)
        results = [window.finish() for window in accounting]
    facts = {key: next(iter(values)) for key, values in geometry.items() if len(values) == 1}
    if cache_ops == {"float_sparse_mla", "bf16_row_scatter"}:
        facts["kv_cache_write"] = "bf16_row_scatter"
    if has_lm_head and layers and min(layers) == 0 and max(layers) + 1 == len(layers):
        facts.setdefault("layers", len(layers))
    observed: dict[str, Any] = {
        "_trace_facts": facts, "_window_basis": basis if basis else "whole_capture_unscoped",
        "_steady_steps": chosen,
        "window_count": len(results),
        "kernel_occurrences": kernel_occurrences,
        "device_ids": sorted(devices),
    }
    if not all(result.available for result in results):
        observed["_scope_limit"] = "missing_window_events"
        return observed
    total = sum(result.device_activity_sum_ns for result in results)
    ns_per_ms = 1_000_000
    observed["device_activity_sum_ms"] = median(
        result.metric_ms("device_activity_sum") for result in results
    )
    if len(devices) > 1:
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
                         "hidden", "vocab", "lm_head", "lmhead", "logits", "embedding", "rmsnorm", "rms_norm", "bsh",
                         "prepare_pos_seq_lens_kernel")


@lru_cache(maxsize=_MAX_OPERATOR_GROUPS)
def _kernel_label(name: str, op: str) -> str:
    return re.sub(r"[^a-z0-9_.=]+", "_", f"{name} {op}".lower())



def _source_observed_profile(source: RankSource) -> dict[str, Any]:
    """Decode one selected rank with the same readers and windows as analysis."""
    from ..analyze.analyze_windows import _native_windows_for_source, _steps_by_id
    from ..sources.camodel import declares_simulated_trace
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
            metadata: dict[str, Any] = {}
            with closing(iter_chrome_rows(
                path, max_rows=_MAX_SCAN_ROWS, timeout_s=30.0, trace_metadata=metadata,
            )) as trace:
                for index, row in trace:
                    if declares_simulated_trace(row) or declares_simulated_trace(_mapping(row.get("args"))):
                        raise ProfilerUsageError("simulated trace cannot be exported as measured hardware evidence")
                    if (event := chrome_event(source, index, row)) is not None:
                        yield event
            if declares_simulated_trace(metadata):
                raise ProfilerUsageError("simulated trace cannot be exported as measured hardware evidence")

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

def _request_latency_summary(requests: Sequence[Mapping[str, Any]]) -> dict[str, str | float | int]:
    metrics: dict[str, str | float | int] = {"measurement_boundary": "profiled_client_requests"}
    for name in ("ttft", "tpot"):
        values = [
            value for request in requests
            if (value := _first_float(request.get(f"{name}_ms"))) is not None and value >= 0
            and (name == "ttft" or (_first_int(_mapping(request.get("usage")).get("completion_tokens"),
                                              request.get("output_tokens")) or 0) > 1)
        ]
        metrics[f"{name}_samples"] = len(values)
        if values:
            metrics[f"{name}_p50_ms"] = median(values)
    return metrics


def _profile_batches(requests: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    groups = defaultdict(list)
    for request in requests:
        groups[request.get("profile_batch", "batch-0")].append(request)
    return dict(groups)


def _attach_request_metrics(observed: dict[str, Any], requests: Sequence[Mapping[str, Any]]) -> None:
    """Keep request latency statistics separate from device windows and other batches."""
    batches = _profile_batches(requests)
    if len(batches) > 1:
        observed["request_metrics_by_batch"] = {
            batch: _request_latency_summary(rows) for batch, rows in batches.items()
        }
    elif batches:
        metrics = _request_latency_summary(next(iter(batches.values())))
        observed["request_metrics"] = metrics
        for key in ("ttft_p50_ms", "tpot_p50_ms"):
            if key in metrics:
                observed[key] = metrics[key]


def _capture_launch_declarations(bundle: Mapping[str, Any], facts: dict[str, Any]) -> None:
    """Retain source launch options through the bridge's coarse graph-mode selection."""
    sources = _mapping(bundle.get("json"))
    archive = _mapping(sources.get("capture_archive"))
    saved = {**_mapping(sources.get("capture")), **_mapping(sources.get("run_meta")),
             **archive, **_mapping(archive.get("result"))}
    argv = saved.get("serve_argv") or saved.get("argv") or saved.get("launch_argv")
    if not argv:
        command = bundle.get("cmd") or _first_string(saved.get("launch_command"), saved.get("command")) or ""
        argv = shlex.split(command.replace("\\\n", " "))
    if facts.get("serving_stack") == "vllm" and not facts.get("capture_compilation"):
        flags = _command_flags(shlex.join(argv))
        if compilation := flags.get("compilation-config"):
            facts["capture_compilation"] = _mapping(json.loads(compilation))
    for token in reversed(argv):
        flag, sep, value = token.partition("=")
        if flag in {"--enable-prefix-caching", "--no-enable-prefix-caching"}:
            enabled = flag == "--enable-prefix-caching" and (not sep or _runtime_bool(value) is True)
            facts["enable_prefix_caching"] = enabled
            facts["runtime_origins"]["enable_prefix_caching"] = f"launch_script:{flag}"
            return
    if type(enabled := _mapping(saved.get("features")).get("prefix_cache")) is bool:
        facts["enable_prefix_caching"] = enabled
        facts["runtime_origins"]["enable_prefix_caching"] = "capture:features.prefix_cache"


def _extract_observed(bundle: Mapping[str, Any], facts: dict[str, Any], *, diagnostic: bool = False) -> dict[str, Any]:
    for key in ("json", "report", "case_record"):
        if supplied := _native_timing_path(bundle.get(key), predicted_only=True):
            raise ProfilerUsageError(f"caller-supplied prediction is forbidden: {supplied}")
    _capture_launch_declarations(bundle, facts)
    observed = _empty_observed()
    selected_observations = _mapping(bundle.get("source_observed"))
    _merge_observed(observed, selected_observations)
    if selected_observations:
        observed["window_count"] = selected_observations.get("window_count")
        observed["kernel_occurrences"] = selected_observations.get("kernel_occurrences")
        observed["device_ids"] = selected_observations.get("device_ids")
        observed["window_basis"] = selected_observations.get("_window_basis")
        observed["steady_steps"] = selected_observations.get("_steady_steps", [])
        if scope_limit := selected_observations.get("_scope_limit"):
            observed["scope_limit"] = scope_limit
    _attach_request_metrics(observed, facts.get("profiled_requests") or [])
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
    if selected_observations:
        observed["carrier"] = "events"
        observed["rank_id"] = bundle.get("selected_rank")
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

def _bundle_from_mapping(
    payload: Mapping[str, Any], path: Path | None, *, diagnostic: bool = False,
) -> dict[str, Any]:
    _require_measured_lineage(payload)
    _validate_export_admission(payload, diagnostic=diagnostic)
    bundle = _empty_bundle(path.parent if path is not None else None)
    bundle["source_path"] = str(path) if path is not None else None
    if supplied := _native_timing_path(payload, predicted_only=True):
        raise ProfilerUsageError(f"caller-supplied prediction is forbidden: {supplied}")
    data = dict(payload)
    machine = _mapping(data.get("machine"))
    if machine:
        hardware = _first_string(machine.get("sku"), machine.get("hardware"))
        if hardware is None:
            raise ProfilerUsageError("sim_case_incomplete:machine.hardware")
        _resolve_hw_spec(hardware, strict=True)
    for key in _RUN_DECLARATIONS:
        if isinstance(data.get(key), Mapping):
            _validate_export_admission(data[key], diagnostic=diagnostic)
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


def _require_measured_lineage(document: Mapping[str, Any]) -> None:
    from ..sources.camodel import declares_simulated_trace

    runtime_doc = _mapping(document.get("runtime"))
    provenance = _mapping(runtime_doc.get("profiler_provenance"))
    # JSON wire input for Software.from_mapping: inspect wire runtime["metadata"] for simulated markers.
    legacy_meta = _mapping(runtime_doc.get("metadata"))
    for facts in (
        document, _mapping(document.get("scene")), _mapping(document.get("evidence")),
        provenance, _mapping(provenance.get("observed_profile")),
        legacy_meta, _mapping(legacy_meta.get("observed_profile")),
    ):
        if declares_simulated_trace(facts):
            raise ProfilerUsageError("simulated trace cannot be exported as measured hardware evidence")

class _ProfileSequence(TypedDict):
    request_id: str
    prompt_tokens: int
    prefix_tokens: NotRequired[int]
    samples: NotRequired[bool]
    media_encoded: NotRequired[bool]
    image_grid_thw: NotRequired[list[int]]


class _ProfileStep(TypedDict):
    phase: Literal["prefill", "decode"]
    selection_basis: Literal["declared_scenario", "observed_window"]
    scenario: str
    scope: Literal["model", "body"]
    query_tokens: int | list[int]
    context_tokens: int | list[int]
    sequences: list[_ProfileSequence]
    replica_assignment: dict[str, int]
    replica_assignment_basis: NotRequired[Literal["declared_balanced"]]
    image_size: NotRequired[int]
    media_tokens_per_sequence: NotRequired[int]
    step_id: NotRequired[str]


def _uniform_or_per_sequence(values: list[int]) -> int | list[int]:
    return values[0] if len(set(values)) == 1 else values


class _ProfileSteps(TypedDict):
    steps: list[_ProfileStep]


def _declared_profile_step(facts: Mapping[str, Any]) -> _ProfileStep | _ProfileSteps | None:
    workload = facts["workload"]
    batches = _profile_batches(workload["_requests"])
    if len(batches) <= 1:
        return _declare_step(facts)
    steps = []
    for identity, requests in batches.items():
        step = _declare_step({**facts, "workload": {**workload, "_requests": requests}})
        if step is None:
            return None
        step["step_id"] = identity
        steps.append(step)
    return {"steps": steps}


def _declare_step(facts: Mapping[str, Any]) -> _ProfileStep | None:
    workload, parallel = facts["workload"], facts["parallel"]
    phase = workload["phase"]
    if phase not in {"prefill", "decode"}:
        return None
    requests = workload["_requests"]
    if not requests:
        count, prompt, prefix = (workload[key] for key in ("batch_size", "seq_len", "prefix_len"))
        if None in (count, prompt, prefix):
            return None
        requests = [{"request_id": f"req-{index}", "prompt_tokens": prompt, "prefix_tokens": prefix}
                    for index in range(count)]
    sequences: list[_ProfileSequence] = []
    query, context, assignment = [], [], {}
    media = []
    for request in requests:
        prompt = request["prompt_tokens"]
        prefix = request["prefix_tokens"]
        if type(prompt) is not int or prompt < 1:
            return None
        if phase == "prefill" and (type(prefix) is not int or not 0 <= prefix < prompt):
            return None
        request_id = request["request_id"]
        if phase == "decode":
            query.append(1)
            context.append(prompt)
        else:
            query.append(prompt - prefix)
            context.append(prefix)
        view: _ProfileSequence = {
            "request_id": request_id, "prompt_tokens": prompt,
        }
        if phase == "prefill":
            view["samples"] = True
        if prefix:
            view["prefix_tokens"] = prefix
        if facts.get("image_size") is not None:
            view["media_encoded"] = phase == "decode"
            media.append(request.get("media_tokens"))
            if grid := request.get("image_grid_thw"):
                view["image_grid_thw"] = grid
        sequences.append(view)
        replica = _first_int(request.get("replica"), request.get("dp_rank"))
        if replica is not None or parallel.get("dp") == 1:
            assignment[request_id] = 0 if replica is None else replica
    step: _ProfileStep = {
        "phase": phase, "selection_basis": "declared_scenario",
        "scenario": "first_decode_after_prompt" if phase == "decode" else "full_prompt_prefill",
        "scope": "model", "query_tokens": _uniform_or_per_sequence(query),
        "context_tokens": _uniform_or_per_sequence(context),
        "sequences": sequences, "replica_assignment": assignment,
    }
    if facts["archived_capture"] and len(assignment) < len(sequences):
        # Client usage supplies geometry but may omit routing. Balance only
        # unrouted requests in this declared scenario and preserve known ranks.
        load = Counter(assignment.values())
        replicas = range(parallel["dp"])
        for sequence in sequences:
            request_id = sequence["request_id"]
            if request_id not in assignment:
                replica = min(replicas, key=load.__getitem__)
                assignment[request_id] = replica
                load[replica] += 1
        step["replica_assignment_basis"] = "declared_balanced"
    if (image_size := facts.get("image_size")) is not None:
        step["image_size"] = image_size
        if len(set(media)) == 1 and type(media[0]) is int:
            step["media_tokens_per_sequence"] = media[0]
    return step


def _profile_step_gaps(facts: Mapping[str, Any]) -> list[str]:
    step = _mapping(facts.get("profile_step"))
    if not step:
        return ["runtime.profiler_provenance.profile_step"]
    candidates = step.get("steps", (step,))
    if not isinstance(candidates, (list, tuple)) or not candidates:
        raise ProfilerUsageError("profile_step.steps must be a nonempty array")
    gaps = []
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            raise ProfilerUsageError("profile_step steps must be JSON objects")
        sequences = candidate.get("sequences") or ()
        assignment = _mapping(candidate.get("replica_assignment"))
        if {row["request_id"] for row in sequences} != assignment.keys():
            gaps.append("runtime.profiler_provenance.profile_step.replica_assignment")
        if (candidate.get("phase") == "prefill" and facts.get("image_size") is not None
                and candidate.get("media_tokens_per_sequence") is None):
            gaps.append("runtime.profiler_provenance.profile_step.processor_grid_or_media_tokens")
    return list(dict.fromkeys(gaps))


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
        gaps.extend(_request_gaps(
            requests, require_prefix=workload.get("phase") != "decode",
            require_arrival=facts.get("workload_timing") == "arrival_rate",
        ))
    else:
        if facts.get("workload_timing") == "arrival_rate":
            gaps.append("workload.requests")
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
    if facts.get("archived_capture"):
        if (facts.get("sequence_parallel") is None and facts.get("flashcomm1") is None
                and facts["parallel"].get("tp", 1) > 1):
            gaps.append("runtime.sequence_parallel")
        if not facts.get("quantization") and facts.get("serving_stack") != "vllm":
            gaps.append("model.quantization")
        if not runtime.get("kv_cache_dtype"):
            gaps.append("runtime.kv_cache_dtype")
        compilation = _mapping(facts.get("capture_compilation"))
        if facts.get("serving_stack") is None and facts["graph_capture_mode"] not in {None, "none"} and not (
            compilation.get("cudagraph_capture_sizes") or compilation.get("decode_cudagraph_capture_request_sizes")
        ):
            gaps.append("runtime.capture_buckets")
    return gaps

def _model_declaration(
    model_arg: Any, model: dict[str, Any], *, declared_quant: str | None,
) -> dict[str, Any]:
    if isinstance(model_arg, Mapping) and "layer_plans" not in model_arg:
        if catalog_key := model_arg.get("catalog_key"):
            declaration = {"catalog_key": catalog_key}
        elif any(key in model_arg for key in ("hf_config", "model_type", "architectures", "text_config")):
            config = model_arg.get("hf_config", model_arg)
            config = {
                key: value for key, value in config.items()
                if key not in {"_name_or_path", "auto_map", "_commit_hash"}
            }
            if isinstance(text := config.get("text_config"), Mapping):
                config = {key: value for key, value in config.items()
                          if key in {"architectures", "model_type"} or key not in text or value != text[key]}
                config["text_config"] = dict(text)
            declaration = {"hf_config": config}
        else:
            return model
    elif isinstance(model_arg, str) and (catalog_key := _find_sim_model_key(model_arg)):
        declaration = {"catalog_key": catalog_key}
    else:
        return model

    declaration.update({key: model[key] for key in (
        "name", "layers", "hidden_size", "num_experts", "top_k", "weight_dtype", "activation_dtype",
        "compute_dtype", "kv_dtype", "quant", "auxiliary", "vision",
    ) if key in model})
    if "hf_config" in declaration and "quant" in declaration:
        # Compose already materialized checkpoint exclusions as typed quant
        # overrides. Keep the source format and geometry, without repeating the
        # checkpoint's module names alongside the resolved representation.
        for config in (declaration["hf_config"], declaration["hf_config"].get("text_config")):
            if isinstance(config, dict) and isinstance(raw_quant := config.get("quantization_config"), Mapping):
                config["quantization_config"] = {
                    key: value for key, value in raw_quant.items()
                    if key not in {"ignore", "ignored_layers", "modules_to_not_convert"}
                }
    if auxiliary := declaration.get("auxiliary"):
        declaration["auxiliary"] = {
            key: _compact_draft(value) if key in {"mtp", "dspark"} and value else value
            for key, value in auxiliary.items()
        }
    if ("catalog_key" in declaration and declared_quant is None and "quant" in declaration
            and not _mapping(model_arg).get("quant")
            and any(name.startswith("module:") for name in declaration["quant"]["exclusions"])):
        # Expand checkpoint module exclusions from the catalog on Sim ingress.
        declaration.pop("quant")
        declaration.pop("weight_dtype")
    # Quantization can change recurrent-state storage independently of the
    # source model configuration. Carry that change in Sim's layer override format.
    overrides = {
        str(row["index"]): {key: row[key] for key in ("recurrent_state_dtype", "state_bytes")}
        for row in model["layer_plans"] if row["recurrent_state_elements"]
    }
    if overrides:
        declaration["layer_overrides"] = overrides
    return declaration


# Defaults shared by explicit target and draft layer declarations at Sim ingress.
# Nonzero geometry, ownership, and every configured execution feature are carried.
_LAYER_PLAN_DEFAULTS = {
    "attention": "gqa", "ffn": "dense", "architecture": "gqa", "indexer_type": "none",
    "indexer_kind": "", "mla_variant": "none", "q_output_gate_kind": "none",
    "q_gate_projection": "packed_q", "expert_latent_norm_position": "pre",
    "router_mode": "softmax", "router_dtype": "", "router_output_dtype": "",
    "projection_dtype": "", "recurrent_state_dtype": "fp32", "conv_state_dtype": "bf16",
    "kv_owner_layer_id": -1, "index_k_owner_layer_id": -1, "topk_owner_layer_id": -1,
    "candidate_source_layer_id": -1, "native_layer_id": -1,
    "index_source_layer_id": -1, "index_source_status": "exact", "hc_final_collapse": "learned",
    "cache_kind": "dense", "compressor_kind": "none", "compressor_width": 1,
    "compressor_norm_dtype": "bf16", "index_input": "hidden", "index_kpool": 1,
    "candidate_block_size": 1, "ffn_activation": "silu", "swiglu_alpha": 1,
    "activation_situ_beta": 1, "routed_scaling_factor": 1, "gdn_layout": "standard",
    "compress_ratio": 0, "window": 0, "q_lora_rank": 0, "kv_lora_rank": 0,
    "qk_nope_head_dim": 0, "qk_rope_head_dim": 0, "num_experts": 0, "top_k": 0,
    "moe_intermediate_size": 0, "num_shared_experts": 0, "linear_heads": 0,
    "linear_head_dim": 0, "conv_kernel": 0, "state_bytes": 0, "o_lora_rank": 0,
    "o_groups": 0, "expert_latent_size": 0, "router_input_size": 0, "router_groups": 0,
    "router_group_topk": 0, "shared_intermediate_size": 0, "linear_key_heads": 0,
    "linear_key_head_dim": 0, "linear_value_heads": 0, "gate_rank": 0, "conv_width": 0,
    "recurrent_state_elements": 0, "conv_state_elements": 0, "kv_cache_elements": 0,
    "hc_mult": 0, "hc_sinkhorn_iters": 0, "hc_lowrank": 0, "residual_block_size": 0,
    "compressor_state_rows": 0, "index_heads": 0, "index_dim": 0, "index_topk": 0,
    "candidate_topk_blocks": 0, "swiglu_limit": 0, "swiglu_shared_limit": 0,
    "swiglu_beta": 0, "zero_expert_num": 0,
    "kda_gate_lower_bound": None, "activation_situ_linear_beta": None,
    "indexer": False, "mtp": False, "candidate_filter": False, "mla_output_gate": False,
    "mla_qkv_a_gate_fused": False, "mla_use_nope": False, "index_share_for_mtp_iteration": False,
    "q_output_gate": False, "noncausal_attention": False, "router_precast_weight_copy": False,
    "router_norm_topk": False, "shared_expert_gate": False, "packed_input_projection": False,
    "owns_long_kv": False, "owns_index_k": False, "owns_topk": False, "owns_candidate_blocks": False,
    "engram": False, "hyper_connections": False, "index_query_per_layer": False,
    "index_kpool_compress": False, "index_kpool_always_select_tail": False,
    "qk_norm": False, "router_noaux_tc": False, "k_eq_v": False, "kda_batch_chunk_norm": False,
    "has_sandwich_norm": False, "norm_unit_offset": False, "v_norm": False,
}


def _compact_draft(draft: Mapping[str, Any]) -> dict[str, Any]:
    return {**draft, "layer_plans": [
        {key: value for key, value in row.items()
         if key not in _LAYER_PLAN_DEFAULTS or value != _LAYER_PLAN_DEFAULTS[key]}
        for row in draft["layer_plans"]
    ]}


def _optional_dict(container: Mapping[str, JsonValue] | None, key: str) -> JsonObject | None:
    if container is None:
        return None
    value = container.get(key)
    return value if isinstance(value, dict) else None


def _compact_index_cache_page_geometry(geometry: JsonObject) -> None:
    default_mgr = geometry.get("manager_block_size")
    default_kbs = geometry.get("default_kernel_block_size")
    default_ppm = geometry.get("pages_per_manager_block")
    default_row = {
        "manager_block_size": default_mgr,
        "kernel_block_size": default_kbs,
        "pages_per_manager_block": default_ppm,
    }
    layers = geometry.get("layers")
    if isinstance(layers, dict):
        geometry["layers"] = {key: row for key, row in layers.items() if row != default_row}
    elif isinstance(layers, list):
        geometry["layers"] = [
            row for row in layers
            if not (
                isinstance(row, Mapping)
                and row.get("manager_block_size") == default_mgr
                and row.get("kernel_block_size") == default_kbs
                and row.get("pages_per_manager_block") == default_ppm
            )
        ]


def _set_spine_field_origin(container: JsonObject, field_name: str, origin: str) -> None:
    origins = container.get("field_origins")
    if isinstance(origins, dict):
        origins[field_name] = origin
    elif isinstance(origins, list):
        for row in origins:
            if isinstance(row, dict) and row.get("field_name") == field_name:
                row["origin"] = origin
                return
        origins.append({"field_name": field_name, "origin": origin})


def _build_case(
    facts: Mapping[str, Any], observed: Mapping[str, Any], applied: Sequence[str],
) -> dict[str, Any]:
    """Construct one case through injected ``SimExportServices.compose_case``; no local fallback."""
    hardware = facts["hardware"]
    if hardware is None:
        raise ProfilerUsageError("sim_case_incomplete:machine.hardware")
    _resolve_hw_spec(hardware, strict=True)
    expansion = facts["hccl_op_expansion_mode"] if "hccl_expansion_mode" in applied else "unspecified"
    if (expansion in {"host", "aicpu"} and detect_chip_family(hardware) == "A3"
            and any(facts["parallel"][axis] > 1 for axis in ("tp", "ep", "pp", "pcp"))):
        mode = "AI_CPU" if expansion == "aicpu" else "HOST"
        raise ProfilerUsageError(
            f"hccl_expansion_mode_unmodeled: A3 multi-rank graph replay cannot schedule {mode} control; "
            "use --hccl-expansion-mode AIV for this geometry"
        )
    structural = {k: v for k, v in facts["structural"].items() if v is not None}
    from . import require_sim_export_services

    compose = require_sim_export_services().compose_case
    model_arg, _ = _model_argument(facts)
    case = _compose_case(compose, model_arg, facts, structural)
    cleaned = {k: dict(case.get(k) or {}) for k in
               ("machine", "model", "workload", "runtime", "slo")}
    for key in ("model", "machine", "workload"):
        _strip_timings(cleaned[key])
    cleaned["model"] = _model_declaration(
        model_arg, cleaned["model"], declared_quant=facts["quantization"],
    )
    machine = cleaned["machine"]
    cleaned["machine"] = {
        "backend": "ascend",
        "architecture": detect_chip_family(machine["sku"]),
        **{key: machine[key] for key in (
            "sku", "num_devices", "ranks_per_node", "physical_ranks_per_node",
            "ranks_per_node_explicit", "topology_preset",
        ) if key in machine},
    }
    if provenance := facts.get("capture_provenance"):
        dvfs = provenance[0]
        if isinstance(dvfs, DvfsEvidence) and dvfs.status == "observed" and dvfs.observed_aicore_freq_mhz is not None:
            cleaned["machine"]["observed_aicore_freq_mhz"] = dvfs.observed_aicore_freq_mhz
    runtime = cleaned["runtime"]
    if (stack_ctx := _optional_dict(runtime, "stack_context")) is not None:
        stack_ctx.pop("feature_track_report", None)
    if (typed_geom := _optional_dict(_optional_dict(runtime, "execution_overrides"), "index_cache_page_geometry")) is not None:
        _compact_index_cache_page_geometry(typed_geom)
    # JSON wire input for Software.from_mapping: strip/compact composed wire metadata fields.
    if (legacy_meta := _optional_dict(runtime, "metadata")) is not None:
        legacy_meta.pop("feature_track_report", None)
        if (legacy_geom := _optional_dict(legacy_meta, "index_cache_page_geometry")) is not None:
            _compact_index_cache_page_geometry(legacy_geom)
    cleaned["workload"] = {
        "requests": [{key: value for key, value in item.items() if key != "arrival_ms"}
                     for item in cleaned["workload"]["requests"]]}
    explicit_requests = _mapping(facts.get("workload")).get("_requests")
    if isinstance(explicit_requests, list) and explicit_requests:
        cleaned["workload"]["requests"] = [
            {key: value for key, value in row.items() if key not in {"source", "replica", "dp_rank", "image_grid_thw", "profile_batch"} and value is not None}
            for row in explicit_requests
        ]
    explicit_runtime = _mapping(facts.get("runtime_facts"))
    for key in (*_RUNTIME_FACT_KEYS, "async_scheduling", "gpu_memory_utilization"):
        if key in explicit_runtime:
            cleaned["runtime"][key] = explicit_runtime[key]
    compilation = _mapping(facts.get("capture_compilation"))
    spine_targets: list[tuple[JsonObject, JsonObject]] = []
    if ((typed_spine := _optional_dict(runtime, "spine_contract")) is not None
            and (typed_opts := _optional_dict(typed_spine, "requested_options")) is not None):
        spine_targets.append((typed_spine, typed_opts))
    # JSON wire input for Software.from_mapping: update composed wire single_spine options.
    legacy_meta = _optional_dict(runtime, "metadata")
    legacy_contract = _optional_dict(_optional_dict(legacy_meta, "single_spine"), "contract_inputs")
    if legacy_contract is not None and (legacy_opts := _optional_dict(legacy_contract, "requested_options")) is not None:
        spine_targets.append((legacy_contract, legacy_opts))
    if "enable_prefix_caching" in facts:
        prefix_origin = str(facts["runtime_origins"]["enable_prefix_caching"])
        for contract_node, _ in spine_targets:
            _set_spine_field_origin(contract_node, "enable_prefix_caching", prefix_origin)
    if expansion != "unspecified":
        for contract_node, options_node in spine_targets:
            options_node["hccl_op_expansion_mode"] = expansion
            _set_spine_field_origin(contract_node, "hccl_op_expansion_mode", "cli_override")
        if (shard_ov := _optional_dict(runtime, "sharding_overrides")) is not None:
            shard_ov.pop("shipping_collective_policy", None)
        if (exec_pol := _optional_dict(_optional_dict(runtime, "execution_overrides"), "execution_policy")) is not None:
            exec_pol.pop("shipping_collective_policy", None)
        if legacy_meta is not None:
            legacy_meta.pop("shipping_collective_policy", None)
            if (legacy_pol := _optional_dict(legacy_meta, "execution_policy")) is not None:
                legacy_pol.pop("shipping_collective_policy", None)
    graph_mode = _first_string(compilation.get("cudagraph_mode"), facts.get("capture_graph_mode"))
    mode = graph_mode.upper() if graph_mode else ""
    if mode == "FULL_DECODE_ONLY":
        mode = "DECODE_ONLY_GRAPH_CAPTURE"
    families = {"FULL": "full", "DECODE_ONLY_GRAPH_CAPTURE": "full",
                "PIECEWISE": "piecewise", "FULL_AND_PIECEWISE": "full_and_piecewise"}
    if mode in families and families[mode] == facts["graph_capture_mode"]:
        if (stack_ctx := _optional_dict(runtime, "stack_context")) is not None:
            stack_ctx["captured_execution_mode"] = mode
        if legacy_meta is not None:
            legacy_meta["captured_execution_mode"] = mode
        config = runtime.setdefault("compilation_config", {})
        config["cudagraph_mode"] = mode
        for _, options_node in spine_targets:
            options_node["cudagraph_mode"] = mode
        if sizes := compilation.get("cudagraph_capture_sizes"):
            config["cudagraph_capture_sizes"] = sizes
            for _, options_node in spine_targets:
                options_node["cudagraph_capture_sizes"] = sizes
            if mode in {"FULL", "DECODE_ONLY_GRAPH_CAPTURE", "FULL_AND_PIECEWISE"}:
                runtime["graph_capture_keys"] = sizes
            if mode in {"PIECEWISE", "FULL_AND_PIECEWISE"}:
                runtime["piecewise_capture_keys"] = sizes
        if sizes := compilation.get("decode_cudagraph_capture_request_sizes"):
            config["decode_cudagraph_capture_request_sizes"] = runtime["decode_cudagraph_capture_request_sizes"] = sizes
        if mode == "DECODE_ONLY_GRAPH_CAPTURE":
            facts = {**facts, "execution_mode": "full_decode_only"}
    _attach_metadata(cleaned, facts, observed, applied)
    trace = _mapping(facts.get("trace_facts"))
    if (trace.get("kv_cache_write") == "bf16_row_scatter"
            and cleaned["model"].get("kv_dtype") == "bf16"):
        # An observed scatter writes native BF16 rows. The optional MLA
        # compression epilog has a packed cache ABI and cannot bind these rows.
        if (exec_ov := _optional_dict(runtime, "execution_overrides")) is not None:
            trace_exec_pol = exec_ov.setdefault("execution_policy", {})
            if isinstance(trace_exec_pol, dict):
                trace_exec_pol["automatic_optional_fusions"] = False
        if (typed_prov := _optional_dict(runtime, "profiler_provenance")) is not None:
            typed_origins = typed_prov.setdefault("runtime_origins", {})
            if isinstance(typed_origins, dict):
                typed_origins["execution_policy.automatic_optional_fusions"] = {
                    "source": "trace:bf16_row_scatter",
                }
        # JSON wire input for Software.from_mapping: record trace override on exported wire metadata.
        if (legacy_meta := _optional_dict(runtime, "metadata")) is not None:
            legacy_exec_pol = legacy_meta.setdefault("execution_policy", {})
            if isinstance(legacy_exec_pol, dict):
                legacy_exec_pol["automatic_optional_fusions"] = False
            if (legacy_origins := _optional_dict(_optional_dict(legacy_meta, "profiler_provenance"), "runtime_origins")) is not None:
                legacy_origins["execution_policy.automatic_optional_fusions"] = {
                    "source": "trace:bf16_row_scatter",
                }
    return cleaned


NATIVE_OBSERVATION_SCHEMA = "mindie-profiler-native-observations/1"

NATIVE_REQUEST_SCHEMA = "mindie-profiler-native-prediction-requests/1"

_NATIVE_TIMING_KEYS = {
    "observed_ms", "measured_ms", "target_ms", "actual_ms", "duration_ms",
    "duration_ns", "start_ns", "end_ns", "latency_ms", "elapsed_ms", "step_ms",
}

def _native_timing_path(value: Any, path: str = "", *, predicted_only: bool = False) -> str | None:
    """Locate a timing field that would leak a target duration into a request."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            child = f"{path}.{key}" if path else str(key)
            low = str(key).lower()
            if low.startswith("predicted_") or (
                not predicted_only and (low in _NATIVE_TIMING_KEYS or low.startswith(("observed_", "measured_")))
            ):
                return child
            found = _native_timing_path(item, child, predicted_only=predicted_only)
            if found:
                return found
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            found = _native_timing_path(item, f"{path}[{index}]", predicted_only=predicted_only)
            if found:
                return found
    return None
