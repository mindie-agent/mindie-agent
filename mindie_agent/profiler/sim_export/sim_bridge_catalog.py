# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Declared-fact extraction and live ``mindie-sim`` identity resolution.

[Role]
  Scan bounded trace metadata into declared facts, and resolve model, hardware
  and quantization identities through ``mindie_sim`` instead of local mirrors.

[Invariants]
  * No static model geometry, SKU or context-window table lives here. Model
    resolution uses the live catalog or packaged catalog data; hardware resolution queries
    ``mindie_sim.backends.ascend.profiles()`` plus ``HARDWARE_ALIASES``.
  * Catalog keys and aliases are resolved from catalog declarations.
  * Missing facts stay absent so the export reports a concrete gap; timings are
    stripped from declared structure.
  * Every ``except OSError``/``except Exception`` is preceded by
    ``except TimeoutError: raise``.

[Timeouts & Locks]
  Bounded read-only file scans; no locks, subprocesses or network access.

[Side-Effect Policy]
  Pure in-memory transforms with bounded read-only source access.
"""
from __future__ import annotations

import json
import re
import shlex
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, TypeAlias

from mindie_agent.profiler.sources import _dfx_trace

from ...contracts.ascend_identity import HARDWARE_TOPOLOGY_ALIASES, resolve_ascend_sku
from ...contracts.capture_evidence import (
    CaptureModeProvenance,
    ClockSource,
    DvfsEvidence,
    ObservedClockSample,
    positive_clock_mhz,
)
from ...contracts.diagnostic import OnboardingGapLedger
from ...contracts.stage_e_admission import ProvenanceTier, SimulationAdmissionMode
from ...core.io import safe_read_bounded
from ...core.outcome import PreconditionError
from ..analyze.dvfs_provenance import capture_mode_to_dict, dvfs_to_dict
from ..sources.capture_bundle import canonicalize_capture_mode
from ..sources.events import PARSER_VERSION, ProfilerUsageError
from . import current_sim_export_services

BRIDGE_SCHEMA = "mindie-profiler-sim-bridge/1"

JsonScalar: TypeAlias = None | bool | int | float | str
JsonValue: TypeAlias = JsonScalar | Sequence["JsonValue"] | Mapping[str, "JsonValue"]
JsonObject: TypeAlias = dict[str, JsonValue]

def _compact(value: Any) -> str:
    return re.sub(r"[\s_.-]+", "", str(value).casefold())


_MODEL_LOOKUP_BY_SERVICE: dict[int, tuple[object, dict[str, str]]] = {}


@lru_cache(maxsize=1)
def _packaged_model_lookup() -> dict[str, str]:
    data_dir = Path(__file__).resolve().parents[2] / "sim" / "_data"
    keys = {
        path.stem
        for path in sorted((data_dir / "model_configs").glob("*.json"))
        if path.is_file()
    }
    checkpoints = data_dir / "checkpoints" / "curated_checkpoints.json"
    curated = _mapping(_read_json(checkpoints)) if checkpoints.is_file() else {}
    aliases = _mapping(curated.get("model_aliases"))
    keys.update(_mapping(curated.get("default_checkpoints")))
    lookup = {
        _compact(alias): target
        for alias, target in aliases.items()
        if target in keys
    }
    lookup.update((_compact(key), key) for key in sorted(keys))
    return lookup


def _model_lookup() -> dict[str, str]:
    """Use the injected catalog when available, otherwise packaged data."""
    services = current_sim_export_services()
    if services is None:
        return _packaged_model_lookup()
    cached = _MODEL_LOOKUP_BY_SERVICE.get(id(services))
    if cached is not None and cached[0] is services:
        return cached[1]
    catalog = services.list_model_catalog() or {}
    pairs: dict[str, str] = {
        str(k): str(v)
        for k, v in (catalog.get("aliases") or {}).items()
    }
    for key in (
        *(catalog.get("catalog_keys") or ()),
        *(catalog.get("preset_keys") or ()),
    ):
        pairs[str(key)] = str(key)
    built = {_compact(key): target for key, target in pairs.items()}
    if len(_MODEL_LOOKUP_BY_SERVICE) > 8:
        _MODEL_LOOKUP_BY_SERVICE.clear()
    _MODEL_LOOKUP_BY_SERVICE[id(services)] = (services, built)
    return built


_QUANT_SUFFIX_TOKENS: tuple[str, ...] = (
    "w4a4mxfp4", "w4a8mxfp4", "w4a4c8", "w8a8mxfp8", "w8a8c8",
    "w8a8dynamic", "w8a8quarot", "w4a8dynamic", "w4a16", "w8a16", "mxfp4", "mxfp8",
    "hifloat8", "hif8", "w4a4", "w4a8", "w8a8", "fp4e2m1", "fp4",
    "fp8e4m3", "fp8e5m2", "fp8", "int8", "int4", "bf16", "fp16",
)


@lru_cache(maxsize=1)
def _quant_suffixes() -> tuple[str, ...]:
    return tuple(sorted(set(_QUANT_SUFFIX_TOKENS), key=len, reverse=True))


def resolve_sim_model_key(raw: Any) -> str:
    """Resolve one raw model spelling to a simulation catalog key.

    Exact canonical/preset keys and aliases win; quantization suffixes and a
    synthetic ``synth-<model>-lL-eE-kK`` cell prefix are then stripped. Fuzzy
    prefix matching is deliberately absent so ``Qwen3-8B`` cannot resolve onto
    an unrelated catalog entry. An unresolved spelling raises.
    """
    if (resolved := _find_sim_model_key(raw)) is not None:
        return resolved
    raise ProfilerUsageError(f"unsupported or unrecognized model {raw!r}")


def _find_sim_model_key(raw: Any) -> str | None:
    lookup = _model_lookup()
    value = str(raw).strip().rstrip("/").rsplit("/", 1)[-1]
    synthetic = re.fullmatch(r"synth-(.+)-l\d+-e\d+-k\d+", value, re.I)
    if synthetic:
        value = synthetic.group(1)
    suffixes = _quant_suffixes()

    def exact(token: str) -> str | None:
        key = _compact(token)
        if key in lookup:
            return lookup[key]
        for suffix in suffixes:
            if key.endswith(suffix) and key[:-len(suffix)] in lookup:
                return lookup[key[:-len(suffix)]]
        return None

    result = exact(value)
    if result is not None:
        return result
    hits = {
        result for token in value.split("_")
        if (result := exact(token)) is not None
    }
    return hits.pop() if len(hits) == 1 else None


_HARDWARE_TOKEN_BOUNDARY = r"(?<![0-9a-z]){}(?![0-9a-z-])"


@lru_cache(maxsize=1)
def _hardware_tokens() -> tuple[tuple[str, str], ...]:
    """Packaged Ascend SKU keys plus canonical aliases, longest token first."""
    from ..abi.hardware_presets import hardware_aliases
    from ..abi.hardware_presets import supported_hardware_skus as _skus

    tokens: dict[str, str] = {}
    for sku in _skus():
        tokens.setdefault(str(sku).lower(), sku)
        tokens.setdefault(str(sku).lower().removeprefix("ascend"), sku)
    for alias, sku in hardware_aliases().items():
        tokens.setdefault(str(alias).lower(), sku)
    return tuple(sorted(tokens.items(), key=lambda item: len(item[0]), reverse=True))


def supported_hardware_skus() -> tuple[str, ...]:
    """Exact declared Ascend SKUs from packaged standalone presets."""
    from ..abi.hardware_presets import supported_hardware_skus as _skus

    return _skus()


_QUALIFIED_HW_RE = re.compile(
    r"(?i)(?:(?<![a-z])ascend[\s_-]*(?:910|950)[a-z]{0,3}[\s_-]*(?:\d{4}|\d{3}[a-z])"
    r"|(?<![0-9a-z])(?:910[a-z]{0,2}[\s_-]*\d{4}|950(?:pr|dt)[\s_-]*(?:\d{4}|\d{3}[a-z])))[a-z]?(?![0-9a-z])")


_COMPACT_SKU_RE = re.compile(
    r"(?i)(?:ascend[\s_-]*)?(910[a-z]{0,2}|950(?:pr|dt))[\s_-]*(\d{4}[a-z]?|\d{3}[a-z])"
)


def _exact_hw_spec(token: str) -> tuple[str, str | None] | None:
    """Resolve a capture token, requiring a packaged profile for simulation."""
    token = token.strip().lower()
    if token in {"9362", "9382"}:
        token = "910_" + token
    if match := _COMPACT_SKU_RE.fullmatch(token):
        # Insert the separator omitted in some capture directory names.
        token = f"{match[1]}_{match[2]}"
    stem = "".join(token.split()).removeprefix("ascend")
    if stem in {"910ba3", "910ca3", "910ba2"}:
        token = stem[-2:]
    elif stem == "950a5":
        token = "a5"
    elif stem in {"950dta5", "950pra5"}:
        token = stem[:-2] + "_a5"
    for spelling in (token, token.replace("-", "_"), token.replace("_", "-")):
        if (resolved := resolve_ascend_sku(spelling)) and resolved[0] in supported_hardware_skus():
            return resolved
    return None


def _resolve_hw_spec(text: str, *, strict: bool = False) -> tuple[str, str | None] | None:
    """Resolve a hardware spelling or extract a known token from capture metadata."""
    if resolved := _exact_hw_spec(text):
        return resolved
    lowered = text.strip().lower()
    if not strict:
        for token in sorted(HARDWARE_TOPOLOGY_ALIASES, key=len, reverse=True):
            if re.search(_HARDWARE_TOKEN_BOUNDARY.format(re.escape(token)), lowered):
                return resolve_ascend_sku(token)
    if qualified := _QUALIFIED_HW_RE.search(lowered):
        resolved = _exact_hw_spec(qualified[0])
        if resolved is not None or not strict:
            return resolved
    elif not strict:
        for token, _ in _hardware_tokens():
            if re.search(_HARDWARE_TOKEN_BOUNDARY.format(re.escape(token)), lowered):
                return _exact_hw_spec(token)
        if match := re.search(r"ascend[\s_-]*(910[\s_-]*[a-z0-9-]+|950[\s_-]*[a-z0-9-]+)", lowered):
            stem = re.sub(r"[\s_-]+", "", match[1])
            return _exact_hw_spec("ascend" + stem) or _exact_hw_spec(stem.removesuffix("a5"))
    if strict:
        raise ProfilerUsageError(f"unsupported or unrecognized hardware: {text}")
    return None


def _resolve_hw_token(text: str, *, strict: bool = False) -> str | None:
    """Resolve one declared hardware spelling without coercing a qualified SKU."""
    return None if (res := _resolve_hw_spec(text, strict=strict)) is None else res[0]


_JSON_NAMES = {"scene.json": "scene", "run_meta.json": "run_meta", "benchmark_summary.json": "benchmark_summary", "client_cell.json": "client_cell", "capture.json": "capture", "provenance.json": "provenance", "model_config.json": "model_config", "config.json": "model_config", "summary.json": "report", "attribution.json": "report", "analysis.json": "report", "report.json": "report"}

_JSON_NAMES.update(dict.fromkeys(("capture_meta.json", "capture_manifest.json"), "capture_archive"))
_RUN_DECLARATIONS = ("run_meta", "capture", "benchmark_summary", "client_cell", "provenance")

_CSV_NAMES = ("op_statistic.csv", "kernel_details.csv", "step_trace_time.csv", "api_statistic.csv")

_SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", "node_modules", "dist", "build"}


def _empty_bundle(root: Path | None) -> dict[str, Any]:
    return {"root": root, "json": {}, "env": {}, "cmd": "", "csv": {}, "report": None, "case_record": None, "source_kind": "directory", "source_path": None}

def _walk_err(exc: OSError) -> None:
    if isinstance(exc, TimeoutError):
        raise exc
    raise ProfilerUsageError(f"cannot scan directory: {exc}") from exc

_METADATA_BYTES = 16 * 1024**2


def _read_metadata(path: Path, *, root: Path, limit: int, kind: str) -> bytes:
    try:
        result = safe_read_bounded(path, root=root, max_bytes=limit)
    except TimeoutError:
        raise
    except (OSError, PreconditionError) as exc:
        raise ProfilerUsageError(f"cannot read {kind} {path}: {exc}") from exc
    if result.truncated:
        raise ProfilerUsageError(f"{kind} metadata exceeds {limit} byte budget: {path}")
    return result.data


def _decode_metadata_json(data: bytes, path: Path) -> Any:
    try:
        return json.loads(data.decode("utf-8-sig"))
    except (ValueError, RecursionError) as exc:
        raise ProfilerUsageError(f"invalid JSON in {path}: {exc}") from exc


def _read_json(path: Path) -> Any:
    return _decode_metadata_json(
        _read_metadata(path, root=path.parent, limit=_METADATA_BYTES, kind="JSON"), path
    )


def _read_text(path: Path, limit: int = _METADATA_BYTES) -> str:
    return _read_metadata(path, root=path.parent, limit=limit, kind="text").decode(
        "utf-8-sig", errors="replace"
    )


def _parse_env(text: str) -> dict[str, str]:
    env: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, value = line.split("=", 1)
        if key.strip():
            env[key.strip()] = value.strip().strip("'\"")
    return env

def _strip_spec_cmd(cmd: str) -> str: return re.sub(r"--(?:speculative[-_]config|draft[-_]model)(?:=|\s+)(?:'[^']*'|\"[^\"]*\"|\{[^}]*\}|\S+)", "", cmd)

def _runtime_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"1", "true", "yes", "on", "enabled"}:
            return True
        if low in {"0", "false", "no", "off", "disabled"}:
            return False
    return None

def _candidate_strings(*values: Any) -> list[str]:
    strings: list[str] = []
    def visit(val: Any, depth: int) -> None:
        if depth > 4 or len(strings) > 256:
            return
        if isinstance(val, str) and val.strip():
            strings.append(val.strip())
        elif isinstance(val, Mapping):
            for k in sorted(val, key=str):
                if str(k) not in {"speculative_config", "draft_model"}:
                    visit(val[k], depth + 1)
        elif isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
            for item in val[:32]:
                visit(item, depth + 1)
    for v in values:
        visit(v, 0)
    return strings

def _config_identity(config: Mapping[str, Any]) -> str | None:
    for key in ("_name_or_path", "name", "model_type", "architectures"):
        val = config.get(key)
        if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
            val = " ".join(str(x) for x in val)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None

def _normalize_quant(value: Any) -> str | None:
    text = str(value or "").strip().lower().replace("-", "").replace("_", "").replace(" ", "")
    return next((norm for pat, norm in (
        ("w4a4mxfp4", "w4a4_mxfp4"), ("w4a8mxfp4", "w4a8_mxfp4"),
        ("w4a4c8", "w4a4c8"), ("w8a8mxfp8", "w8a8_mxfp8"),
        ("w8a8c8", "w8a8c8"), ("w8a8dynamic", "w8a8_dynamic"),
        ("w4a8dynamic", "w4a8_dynamic"), ("w4a16", "w4a16"),
        ("w8a16", "w8a16"), ("mxfp4", "mxfp4"), ("mxfp8", "mxfp8"),
        ("hifloat8", "hif8"), ("hif8", "hif8"), ("w4a4", "w4a4"),
        ("w4a8", "w4a8"), ("w8a8", "w8a8"), ("fp4e2m1", "fp4_e2m1"),
        ("fp4", "fp4"), ("fp8", "fp8"), ("int8", "w8a8"),
        ("bf16", "bf16"), ("fp16", "fp16"),
    ) if pat in text), None)

def _empty_observed() -> dict[str, Any]:
    return {"step_time_ms": None, "tpot_p50_ms": None, "ttft_p50_ms": None, "device_busy_union_ms": None, "device_activity_sum_ms": None, "exposed_comm_ms": None, "device_uncovered_ms": None, "cube_share": None, "vector_share": None, "hccl_share": None, "comm_share": None, "aicpu_share": None, "host_share": None, "attention_share": None, "moe_share": None, "kv_peak_ratio": None, "dominant_bottleneck": None, "top_operators": []}

def _merge_observed(target: dict[str, Any], incoming: Mapping[str, Any]) -> None:
    for key, value in incoming.items():
        if key not in target or value is None:
            continue
        if key == "top_operators":
            if value and not target.get(key):
                target[key] = list(value)[:10]
        elif target.get(key) is None:
            target[key] = value

def _quant_from_operators(values: Sequence[Any]) -> str | None:
    names = " ".join(str(x.get("name") or x.get("op_type") or "") if isinstance(x, Mapping) else str(x) for x in values).lower()
    has_w8 = any(k in names for k in ("quantbatchmatmul", "dynamicquant", "w8a8"))
    if "w4a8" in names:
        return "w4a8"
    if "mxfp8" in names:
        return "w8a8_mxfp8" if has_w8 else "mxfp8"
    return "w8a8" if has_w8 else ("fp8" if "fp8" in names else None)

def _strip_timings(value: Any) -> None:
    if isinstance(value, dict):
        for key in list(value):
            if str(key).lower() != "latency_us" and any(t in str(key).lower() for t in ("observed", "latency", "step_time", "tpot", "ttft")):
                value.pop(key, None)
            else:
                _strip_timings(value[key])
    elif isinstance(value, list):
        for item in value:
            _strip_timings(item)

def _mapping(value: Any) -> dict[str, Any]: return dict(value) if isinstance(value, Mapping) else {}

def _quantization(override: Any, run_meta: Mapping[str, Any], env: Mapping[str, str], cmd: str, config: Mapping[str, Any], bench: Mapping[str, Any], record: Mapping[str, Any]) -> str | None:
    for exp in (override, record.get("quantization"), record.get("quant"), run_meta.get("quantization"), run_meta.get("quant"), env.get("QUANTIZATION"), env.get("QUANT"), _mapping(bench.get("extra")).get("quantization")):
        if isinstance(exp, str) and exp.strip():
            low = exp.strip().lower()
            if low in {"auto", "ascend"}:
                continue
            if low in {"none", "unquantized"}:
                return "bf16"
            if (norm := _normalize_quant(exp)) is None:
                raise ProfilerUsageError(f"unsupported or unrecognized quantization: {exp}")
            return norm
    vals = (cmd, config.get("quantization"), config.get("quant_method"), run_meta.get("model_name"), run_meta.get("model"), run_meta.get("weight_path"), env.get("MODEL_NAME"), env.get("WEIGHT_PATH"))
    return next((f for v in vals if (f := _normalize_quant(v))), None)

def _validate_export_admission(case: Mapping[str, object], *, diagnostic: bool) -> None:
    """Reject restricted source evidence before overrides can rebuild its runtime."""
    runtime = _mapping(case.get("runtime"))
    admission = _mapping(runtime.get("admission"))
    metadata = _mapping(runtime.get("metadata"))
    records = (case, runtime, admission, metadata)
    if any(
        record.get(field) == ProvenanceTier.DIAGNOSTIC_UNSEALED
        for record in records
        for field in ("provenance_tier", "admission_mode", "stage_e_admission_mode")
    ):
        raise ProfilerUsageError("diagnostic_unsealed_execution_forbidden")
    if not diagnostic and any(
        ("diagnostic_mode" in record and record["diagnostic_mode"] is not False)
        or ("production_prediction" in record and record["production_prediction"] is not True)
        for record in records
    ):
        raise ProfilerUsageError("invalid simulation case: diagnostic_case_not_production")


def _validate_case(case: Mapping[str, Any], *, precomposed: bool = False,
                   diagnostic: bool = False) -> None:
    from . import require_sim_export_services

    if isinstance(case, OnboardingGapLedger) or case == ProvenanceTier.DIAGNOSTIC_UNSEALED:
        raise ProfilerUsageError("diagnostic_unsealed_execution_forbidden")
    sections = ("machine", "model", "runtime", "workload", "slo")
    if missing := [key for key in sections if not isinstance(case.get(key), Mapping)]:
        raise ProfilerUsageError("invalid simulation case: missing_case_sections:" + ",".join(missing))
    _validate_export_admission(case, diagnostic=diagnostic)
    runtime, model = case["runtime"], case["model"]
    par = _mapping(runtime.get("parallel"))
    if precomposed and not diagnostic:
        if gaps := _case_request_gaps(case):
            raise ProfilerUsageError("invalid simulation case: " + ";".join(gaps))
        for key in ("max_num_seqs", "max_num_batched_tokens", "max_model_len", "kv_block_size"):
            if type(runtime.get(key)) is not int or runtime[key] < 1:
                raise ProfilerUsageError(f"invalid simulation case: runtime.{key}")
        if type(runtime.get("enable_chunked_prefill")) is not bool:
            raise ProfilerUsageError("invalid simulation case: runtime.enable_chunked_prefill")
        if not case["machine"]:
            raise ProfilerUsageError("invalid simulation case: machine.hardware")
        _graph_mode(runtime.get("graph_capture_mode", runtime.get("graph_mode")), {}, {}, "", {}, {}, {})
        if not _first_string(runtime.get("graph_capture_mode"), runtime.get("graph_mode")):
            raise ProfilerUsageError("invalid simulation case: runtime.graph_capture_mode")
        for axis in _PARALLEL_AXES:
            if axis not in par and not (axis == "cp" and "dcp" in par):
                raise ProfilerUsageError(f"invalid simulation case: runtime.parallel.{axis}")
    degrees = {}
    for axis in _PARALLEL_AXES:
        degree = par.get(axis, par.get("dcp", 1) if axis == "cp" else 1)
        if type(degree) is not int or degree < 1:
            raise ProfilerUsageError(f"invalid simulation case: {axis}_out_of_bounds:{degree}")
        degrees[axis] = degree
    tp, dp, ep, pp, pcp = (degrees[key] for key in ("tp", "dp", "ep", "pp", "pcp"))
    domain = tp * dp * pcp
    if domain % ep:
        raise ProfilerUsageError(f"invalid simulation case: ep_not_divisor_of_dp_tp_domain:{domain}%{ep}")
    layers = model.get("layers")
    if layers is not None and (type(layers) is not int or layers < pp):
        raise ProfilerUsageError(f"invalid simulation case: pp_exceeds_layers:{pp}>{layers}")
    if ep > 1:
        experts = model.get("num_experts", model.get("n_routed_experts"))
        if model.get("ffn", "moe") != "moe" or type(experts) is not int or experts < 2:
            raise ProfilerUsageError("invalid simulation case: ep_requires_moe_model")
        if experts % ep:
            raise ProfilerUsageError(f"invalid simulation case: ep_not_divisor_of_num_experts:{experts}%{ep}")
    services = require_sim_export_services()
    try:
        if validator := services.validate_case:
            validator(dict(case))
        else:
            # Structure export also parses the case. Skip expanding calls.
            services.export_structure(
                case, phase="prefill", tokens=1, scope="body", expand_calls=False,
            )
    except TimeoutError:
        raise
    except (ValueError, PreconditionError) as exc:
        raise ProfilerUsageError(f"invalid simulation case: {exc}") from exc

def _first_string(*values: Any) -> str | None: return next((v.strip() for v in values if isinstance(v, str) and v.strip()), None)

def _detect_hardware_spec(override: Any, run_meta: Mapping[str, Any], record: Mapping[str, Any], env: Mapping[str, str], provenance: Mapping[str, Any], cell_tag: str | None, strings: Sequence[str]) -> tuple[str | None, str | None]:
    explicit_preset = _first_string(run_meta.get("topology_preset"), record.get("topology_preset"), env.get("TOPOLOGY_PRESET"), provenance.get("topology_preset"))
    strict_val = _first_string(run_meta.get("hardware_sku"), run_meta.get("sku"), run_meta.get("npu_type"), run_meta.get("hardware"), run_meta.get("chip"), record.get("hw"), env.get("NPU_TYPE"))
    if (ov := _first_string(override)) and (res := _resolve_hw_spec(ov, strict=True)):
        # A bare chip that names the captured SKU keeps the captured node topology;
        # an unparseable captured spelling never vetoes the explicit override.
        try:
            captured = _resolve_hw_spec(strict_val, strict=True) if res[1] is None and strict_val else None
        except ProfilerUsageError:
            captured = None
        return (res[0], explicit_preset or captured[1]) if captured and captured[0] == res[0] else res
    if strict_val and (res := _resolve_hw_spec(strict_val, strict=True)):
        return (res[0], explicit_preset or res[1])
    for tag in (run_meta.get("host"), cell_tag):
        if isinstance(tag, str) and tag.strip() and _QUALIFIED_HW_RE.search(tag) and _resolve_hw_spec(tag, strict=False) is None:
            raise ProfilerUsageError(f"unsupported or unrecognized hardware: {tag.strip()}")
    cands = [t.strip() for t in (run_meta.get("host"), provenance.get("source"), cell_tag, *strings) if isinstance(t, str) and t.strip()]
    if hit := next((res for text in cands if (res := _resolve_hw_spec(text, strict=False))), None):
        return (hit[0], explicit_preset or hit[1])
    return None, explicit_preset


def _detect_hardware(override: Any, run_meta: Mapping[str, Any], record: Mapping[str, Any],
                     env: Mapping[str, str], provenance: Mapping[str, Any],
                     cell_tag: str | None, strings: Sequence[str]) -> str | None:
    return _detect_hardware_spec(override, run_meta, record, env, provenance, cell_tag, strings)[0]


def _checkpoint_source(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    slug = value.strip().removeprefix("https://huggingface.co/")
    if re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", slug):
        return f"https://huggingface.co/{slug}"
    return None

def _detect_model(override: Any, run_meta: Mapping[str, Any], record: Mapping[str, Any], env: Mapping[str, str], cmd: str, config: Mapping[str, Any], cell_tag: str | None, strings: Sequence[str], *, layers: int | None = None) -> str | None:
    if isinstance(override, str) and override.strip():
        return _checkpoint_source(override) or resolve_sim_model_key(override)
    m_srv = re.search(r"(?:vllm\s+serve|--model-path|--model|--weight-path)(?:=|\s+)['\"]?([^\s'\"]+)", cmd)
    explicit = (run_meta.get("model_name"), run_meta.get("model"), run_meta.get("model_path"), run_meta.get("weight_path"), run_meta.get("architecture_override"), record.get("model_name"), record.get("family"), env.get("MODEL_NAME"), env.get("WEIGHT_PATH"), _config_identity(config), m_srv.group(1) if m_srv else None)
    for value in explicit:
        if not isinstance(value, str):
            continue
        identity = Path(value).name
        if layers is not None:
            identity = re.sub(rf"(?i)[_-](?:{layers}l|l{layers})$", "", identity)
        canonical = _find_sim_model_key(identity)
        if canonical and _compact(identity) == _compact(canonical):
            return canonical
        if checkpoint := _checkpoint_source(value):
            return checkpoint
    for value in (*explicit, cmd, cell_tag, *strings):
        if found := _find_sim_model_key(value):
            return found
    return _first_string(*explicit)

def _graph_mode(override: Any, run_meta: Mapping[str, Any], env: Mapping[str, str], launch_mode: str, report: Mapping[str, Any], bench: Mapping[str, Any], record: Mapping[str, Any]) -> tuple[str | None, str | None]:
    raw = _first_string(override, _mapping(report.get("scene")).get("graph_mode"), record.get("graph_mode"), record.get("execution_mode"), run_meta.get("graph_mode"), run_meta.get("execution_mode"), _mapping(bench.get("extra")).get("graph_mode"), _mapping(bench.get("summary")).get("graph_mode"), env.get("GRAPH_MODE"))
    if raw is None:
        raw = launch_mode or None
    if raw is None and override is not None:
        raise ProfilerUsageError(f"invalid simulation case: unknown_graph_mode:{override}")
    if raw is None:
        flags = (record.get("is_eager"), run_meta.get("is_eager"),
                 _mapping(run_meta.get("workload")).get("is_eager"),
                 _mapping(bench.get("extra")).get("is_eager"),
                 env.get("IS_EAGER"), env.get("ENFORCE_EAGER"))
        if any(_runtime_bool(flag) is True for flag in flags):
            raw = "eager"
    if raw is None:
        return None, None
    aliases = {
        **dict.fromkeys(("eager", "none"), ("eager", "none")),
        **dict.fromkeys(("full", "aclgraph", "aclgraph_full", "torchair",
                         "full_decode", "full_decode_only", "decode_only_graph_capture"), ("aclgraph_full", "full")),
        **dict.fromkeys(("piecewise",), ("piecewise", "piecewise")),
        "full_and_piecewise": ("full_and_piecewise", "full_and_piecewise"),
    }
    if raw.lower() not in aliases:
        raise ProfilerUsageError(f"invalid simulation case: unknown_graph_mode:{raw}")
    return aliases[raw.lower()]

def _hccl_mode(override: Any, run_meta: Mapping[str, Any], env: Mapping[str, str], cmd: str, bench: Mapping[str, Any], record: Mapping[str, Any]) -> str:
    raw = override if override is not None else env.get("HCCL_OP_EXPANSION_MODE")
    if raw is None:
        m = re.search(r"HCCL_OP_EXPANSION_MODE\s*=\s*['\"]?([A-Za-z0-9_]+)", cmd)
        raw = m.group(1) if m else _first_string(record.get("hccl_op_expansion_mode"), run_meta.get("hccl_op_expansion_mode"), _mapping(run_meta.get("env")).get("HCCL_OP_EXPANSION_MODE"), _mapping(bench.get("extra")).get("hccl_op_expansion_mode"))
    text = str(raw or "").strip().lower()
    if text in {"", "unspecified"}:
        return "unspecified"
    if text == "ccu":
        return "ccu_sched"
    if text in {"aicpu", "ai_cpu", "ai cpu"}:
        return "aicpu"
    if text == "vector":
        return "aiv"
    if text in {"aiv", "ccu_sched", "ccu_ms", "sdma", "host", "host_ts"}:
        return text
    raise ProfilerUsageError(f"invalid simulation case: unknown_hccl_expansion_mode:{raw}")


def _first_float(*values: Any) -> float | None:
    for v in values:
        if v is not None and not isinstance(v, bool):
            try:
                if (num := float(v)) == num and abs(num) != float("inf"):
                    return num
            except (TypeError, ValueError) as exc:
                _dfx_trace.record_degraded("sim_bridge_numeric_evidence_invalid", str(exc))
    return None

_CLOCK_SAMPLE_SOURCES: dict[str, ClockSource] = {
    "trace_aicore_freq": "trace_aicore_freq",
    "db_aicore_freq": "db_aicore_freq",
    "capture_meta": "capture_meta",
}
_MAX_C7_CLOCK_SAMPLES = 64


def _report_capture_provenance(
    report: Mapping[str, Any],
) -> tuple[DvfsEvidence, CaptureModeProvenance, bool | None]:
    raw_dvfs = _mapping(report.get("dvfs"))
    raw_status = raw_dvfs.get("status")
    mhz = positive_clock_mhz(raw_dvfs.get("observed_aicore_freq_mhz"))
    source = _first_string(raw_dvfs.get("source"))
    if raw_status == "observed" and mhz is not None and source is not None:
        samples = []
        raw_samples = raw_dvfs.get("samples")
        if isinstance(raw_samples, list):
            for row in raw_samples[:_MAX_C7_CLOCK_SAMPLES]:
                sample = _mapping(row)
                timestamp, die_id = sample.get("timestamp_ns"), sample.get("die_id")
                sample_mhz = positive_clock_mhz(sample.get("freq_mhz"))
                source_name = str(sample.get("source"))
                if source_name == "npu_smi":
                    raise ValueError("invalid clock source")
                sample_source = _CLOCK_SAMPLE_SOURCES.get(source_name)
                if (type(timestamp) is int and timestamp >= 0 and sample_mhz is not None
                        and sample_source is not None and (die_id is None or type(die_id) is int and die_id >= 0)):
                    samples.append(ObservedClockSample(timestamp, sample_mhz, die_id, sample_source))
        dvfs = DvfsEvidence("observed", mhz, source, tuple(samples))
    elif not raw_dvfs and (mhz := positive_clock_mhz(report.get("observed_aicore_freq_mhz"))) is not None:
        dvfs = DvfsEvidence("observed", mhz, "c7_report.observed_aicore_freq_mhz")
    else:
        reason = _first_string(raw_dvfs.get("unobserved_reason")) or "no_aicore_freq_evidence"
        dvfs = DvfsEvidence("unobserved", source=source if raw_status == "unobserved" else None,
                            unobserved_reason=reason)
    raw_mode = _mapping(report.get("capture_mode"))
    canonical = canonicalize_capture_mode(_first_string(raw_mode.get("canonical_mode"))) or "unobserved"
    mode = CaptureModeProvenance(canonical, _first_string(raw_mode.get("raw_mode")),
                                 _first_string(raw_mode.get("source")))
    pipe = report.get("pipe_utilization_present")
    return dvfs, mode, pipe if isinstance(pipe, bool) else None


_SPEC_DRAFT_MODE_ALIASES: dict[str, str] = {
    "deepseek_mtp": "mtp",
    "qwen3_5_mtp": "mtp",
    "qwen3_next_mtp": "mtp",
    "glm_mtp": "mtp",
    "dflash_2": "dflash2",
    "mtp_dspark": "dspark",
}


def _canonical_draft_mode(raw_method: object) -> str:
    text = str(raw_method or "").strip().lower()
    if not text:
        return ""
    if text in _SPEC_DRAFT_MODE_ALIASES:
        return _SPEC_DRAFT_MODE_ALIASES[text]
    return text


def _attach_metadata(
    case: Mapping[str, JsonValue],
    facts: Mapping[str, JsonValue],
    observed: Mapping[str, JsonValue],
    applied: Sequence[str],
) -> None:
    runtime = case["runtime"]
    if not isinstance(runtime, dict):
        return
    structural = _mapping(facts.get("structural"))
    spec_k = structural.get("spec_tokens")
    acc_len = _first_float(facts.get("mtp_acceptance_length"))
    bucket_field = {"full": "graph_capture_keys", "piecewise": "piecewise_capture_keys"}.get(
        str(facts["graph_capture_mode"]),
    )
    graph_capture_gap = bucket_field if (bucket_field and not runtime.get(bucket_field)) else ""
    expansion = facts["hccl_op_expansion_mode"]
    expansion_active = str(expansion or "").strip().lower() not in {"", "unspecified"}
    if acc_len is not None and acc_len > 1.0:
        runtime["mtp_acceptance_length"] = round(float(acc_len), 4)

    # Update explicit typed admission/environment/speculative_input sections when present
    # without shadowing composed sections still hydrating via the legacy bridge.
    if isinstance(admission := runtime.get("admission"), dict):
        admission["stage_e_admission_mode"] = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE.value

    if isinstance(env_section := runtime.get("environment"), dict):
        if expansion_active:
            env_section["expansion_mode"] = expansion
        else:
            env_section.pop("expansion_mode", None)

    draft_mode_val = ""
    raw_method = ""
    dml: int | None = None
    spec_int = _first_int(spec_k)
    if spec_int is not None:
        spec_section = runtime.get("speculative_input")
        if spec_int > 0:
            # Draft structure is declared by compose; this records the mode
            # only and never mutates the composed model.
            model_map = _mapping(case.get("model"))
            aux = _mapping(model_map.get("auxiliary"))
            existing_mode = spec_section.get("draft_mode") if isinstance(spec_section, Mapping) else None
            raw_method = _canonical_draft_mode(facts.get("spec_method"))
            draft_mode_val = str(
                existing_mode
                or raw_method
                or (
                    "eagle3" if aux.get("eagle3")
                    else "dspark" if aux.get("dspark") and not aux.get("mtp")
                    else "mtp"
                )
            )
            facts_rt = _mapping(facts.get("runtime"))
            dml = _first_int(facts_rt.get("draft_max_model_len"))
        if isinstance(spec_section, dict):
            spec_section["num_speculative_tokens"] = spec_int
            spec_section["num_speculative_tokens_declared"] = True
            if spec_int > 0:
                if raw_method and not spec_section.get("spec_method"):
                    spec_section["spec_method"] = raw_method
                spec_section["draft_mode"] = draft_mode_val
                spec_section["draft_proposal_tokens"] = spec_int
                spec_section["draft_proposal_tokens_declared"] = True
                if dml is not None:
                    spec_section["draft_max_model_len"] = dml

    cap_prov = facts.get("capture_provenance")
    dvfs, mode, pipe = cap_prov if isinstance(cap_prov, tuple) else _report_capture_provenance({})
    compact_dvfs: JsonObject = _mapping(dvfs_to_dict(dvfs))
    compact_dvfs.pop("samples")
    compact_dvfs["sample_count"] = len(dvfs.samples)
    capture_extras: JsonObject = {
        "dvfs": dict(compact_dvfs),
        "observed_aicore_freq_mhz": dvfs.observed_aicore_freq_mhz,
        "pipe_utilization_present": pipe,
        "capture_mode": _mapping(capture_mode_to_dict(mode)),
    }
    observed_payload: JsonObject = {**dict(observed), **capture_extras}
    source_path = facts.get("source_path")
    source_name: JsonValue = Path(source_path).name if isinstance(source_path, (str, Path)) and source_path else source_path
    origins_map = _mapping(facts.get("runtime_origins"))
    prov_payload: JsonObject = {
        "schema_version": BRIDGE_SCHEMA,
        "parser_version": PARSER_VERSION,
        "source_path": source_name,
        "source_kind": facts.get("source_kind"),
        "cell_tag": facts.get("cell_tag"),
        "extracted_hardware": facts["hardware"],
        "extracted_model": facts.get("model_override_raw") or facts.get("model"),
        "execution_mode": facts["execution_mode"],
        "hccl_op_expansion_mode": facts["hccl_op_expansion_mode"],
        "overrides_applied": list(applied),
        "parallel_origins": dict(_mapping(facts.get("parallel_origins"))),
        "no_forward_latency_leakage": True,
        **capture_extras,
        "runtime_origins": {key: {"source": source} for key, source in origins_map.items()},
    }
    if facts.get("quantization_initialization"):
        prov_payload["quantization_initialization"] = facts["quantization_initialization"]
    model_map = _mapping(case.get("model"))
    system_summary: JsonObject = {
        "hardware": facts["hardware"],
        "model": facts.get("model"),
        "quantization": (
            facts.get("quantization")
            or _mapping(model_map.get("quant")).get("name")
            or model_map.get("quantization")
        ),
        "execution_mode": facts["execution_mode"],
        "spec_tokens": spec_k,
    }
    parallel_summary: JsonObject = dict(_mapping(facts.get("parallel")))
    workload_summary: JsonObject = {
        key: value for key, value in _mapping(facts.get("workload")).items() if not str(key).startswith("_")
    }
    for field in ("sequence_parallel", "flashcomm1"):
        if facts.get(field) is not None:
            parallel_summary["sp"] = facts[field]
    if facts.get("spec_method"):
        system_summary["spec_method"] = facts["spec_method"]
    if facts.get("image_size") is not None:
        workload_summary["image_size"] = facts["image_size"]
    if expansion_active:
        system_summary["hccl_op_expansion_mode"] = expansion
    bridge_summary: JsonObject = {
        "system": system_summary,
        "parallel": parallel_summary,
        "workload": workload_summary,
    }
    capture_model_config: JsonObject | None = None
    if _mapping(facts.get("model_config")).get("vision_config"):
        config = _mapping(facts.get("model_config"))
        capture_model_config = {
            key: config[key]
            for key in ("text_config", "language_config", "llm_config", "vision_config")
            if key in config
        }
    typed_prov: JsonObject = {
        **prov_payload,
        "observed_profile": dict(observed_payload),
        "bridge_summary": bridge_summary,
    }
    if graph_capture_gap:
        typed_prov["graph_capture_gap"] = graph_capture_gap
    if facts.get("trace_facts"):
        typed_prov["trace_geometry"] = dict(_mapping(facts.get("trace_facts")))
    if capture_model_config is not None:
        typed_prov["capture_model_config"] = capture_model_config
    if facts.get("workload_timing"):
        typed_prov["workload_timing"] = facts["workload_timing"]
    if facts.get("profile_step") is not None:
        typed_prov["profile_step"] = facts["profile_step"]
    runtime["profiler_provenance"] = typed_prov

    # JSON wire input for Software.from_mapping (and exported case wire contract).
    metadata = runtime.setdefault("metadata", {})
    if isinstance(metadata, dict):
        if graph_capture_gap:
            metadata["graph_capture_gap"] = graph_capture_gap
        metadata.update(
            execution_mode=facts["execution_mode"],
            observed_profile=observed_payload,
            stage_e_admission_mode=SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE.value,
        )
        if expansion_active:
            metadata["hccl_op_expansion_mode"] = expansion
        else:
            metadata.pop("hccl_op_expansion_mode", None)
        if spec_int is not None:
            metadata["spec_tokens"] = spec_int
            if spec_int > 0:
                if raw_method:
                    metadata["spec_method"] = raw_method
                metadata.update(draft_mode=draft_mode_val, draft_proposal_tokens=spec_int)
                if dml is not None:
                    metadata["draft_max_model_len"] = dml
        if facts.get("trace_facts"):
            metadata["trace_geometry"] = dict(_mapping(facts.get("trace_facts")))
        metadata["profiler_provenance"] = prov_payload
        metadata["bridge_summary"] = bridge_summary
        if capture_model_config is not None:
            metadata["capture_model_config"] = capture_model_config
        if facts.get("workload_timing"):
            metadata["workload_timing"] = facts["workload_timing"]
        if facts.get("profile_step") is not None:
            metadata["profile_step"] = facts["profile_step"]

def _first_int(*values: object) -> int | None:
    return None if (num := _first_float(*values)) is None else int(num)

def _flatten_record(item: Mapping[str, JsonValue]) -> JsonObject:
    record = {**_mapping(item.get("traits")), **dict(item)}
    if {"machine", "model", "workload"} <= set(item):
        m_hw = _mapping(item.get("machine"))
        m_mod = _mapping(item.get("model"))
        m_rt = _mapping(item.get("runtime"))
        m_wl = _mapping(item.get("workload"))
        m_par = _mapping(m_rt.get("parallel"))
        m_prov = _mapping(m_rt.get("profiler_provenance"))
        m_spec = _mapping(m_rt.get("speculative_input"))
        m_env = _mapping(m_rt.get("environment"))
        m_spine_opts = _mapping(_mapping(m_rt.get("spine_contract")).get("requested_options"))
        m_bridge_sys = _mapping(_mapping(m_prov.get("bridge_summary")).get("system"))
        raw_reqs = m_wl.get("requests")
        reqs = raw_reqs if isinstance(raw_reqs, Sequence) and not isinstance(raw_reqs, (str, bytes)) else []
        req0 = _mapping(reqs[0]) if reqs else {}
        n_exp = _first_int(m_mod.get("num_experts"), m_mod.get("n_routed_experts"))
        top_k = _first_int(m_mod.get("top_k"), m_mod.get("num_experts_per_tok"))
        sim_fields = {
            "hw": m_hw.get("sku") or m_hw.get("hardware_key") or m_hw.get("name"),
            "topology_preset": m_hw.get("topology_preset"),
            "model_name": m_mod.get("catalog_key") or m_mod.get("name"),
            "tp": m_par.get("tp", m_rt.get("tp")),
            "dp": m_par.get("dp", m_rt.get("dp")),
            "ep": m_par.get("ep", m_rt.get("ep")),
            "pp": m_par.get("pp", m_rt.get("pp")),
            "cp": m_par.get("dcp", m_par.get("cp", m_rt.get("cp"))),
            "pcp": m_par.get("pcp", m_par.get("prefill_context_parallel_size", m_rt.get("pcp"))),
            "concurrency": len(reqs) if reqs else None,
            "seq_len": req0.get("prompt_tokens"),
            "decode_steps": req0.get("output_tokens"),
            "prefix_len": req0.get("prefix_tokens"),
            "graph_mode": m_prov.get("execution_mode") or m_rt.get("graph_capture_mode") or m_rt.get("graph_mode"),
            "hccl_op_expansion_mode": m_env.get("expansion_mode") or m_prov.get("hccl_op_expansion_mode"),
            "layers": m_mod.get("layers"),
            "n_routed_experts": n_exp if (n_exp and n_exp > 0) else None,
            "num_experts_per_tok": top_k if (top_k and top_k > 0) else None,
            "spec_tokens": _first_int(
                m_spec.get("num_speculative_tokens"),
                m_spec.get("draft_proposal_tokens"),
                m_bridge_sys.get("spec_tokens"),
            ),
            "draft_max_model_len": _first_int(
                m_spec.get("draft_max_model_len"),
                m_spine_opts.get("draft_max_model_len"),
            ),
            "mtp_acceptance_length": _first_float(m_rt.get("mtp_acceptance_length")),
            "observed_profile": m_prov.get("observed_profile"),
        }
        record.update({k: v for k, v in sim_fields.items() if v is not None})
        if "profile_step" in m_prov:
            record["profile_step"] = m_prov["profile_step"]
        bridge_workload = _mapping(_mapping(m_prov.get("bridge_summary")).get("workload"))
        if bridge_workload.get("phase") is not None and record.get("phase") is None:
            record["phase"] = bridge_workload["phase"]
        elif (record.get("phase") is None and {"runtime", "slo"} <= set(item)
              and (output := _first_int(req0.get("output_tokens"))) is not None):
            record["phase"] = "prefill" if output <= 1 else "decode"
    if record.get("hardware") and not record.get("hw"):
        record["hw"] = record["hardware"]
    return record

# vLLM v0.11 EngineArgs OpenAI API server policy and Ascend platform cache policy.
# https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/engine/arg_utils.py
# https://github.com/vllm-project/vllm-ascend/blob/v0.11.0/vllm_ascend/platform.py
_VLLM_API_SERVER_LIMITS = (2048, 256)
_VLLM_LARGE_DEVICE_API_SERVER_LIMITS = (8192, 1024)
_VLLM_LARGE_DEVICE_GIB = 70
_ASCEND_KV_BLOCK_SIZE = 128
_MINDIE_PREFILL_TOKENS = 8192
_MINDIE_DECODE_SEQUENCES = 200
_SGLANG_PREFILL_TOKENS = 16384
_SGLANG_PREFILL_CHUNKS_BY_MEMORY_GIB = (
    (20, 2048), (32, 32768), (35, 2048), (60, 4096), (64, 32768),
    (160, 8192), (float("inf"), 16384),
)


def _command_flags(command: str) -> dict[str, Any]:
    tokens = shlex.split(command.replace("\\\n", " "))
    flags = {}
    for index, token in enumerate(tokens):
        if token.startswith("--"):
            key, sep, value = token[2:].partition("=")
            following = tokens[index + 1] if index + 1 < len(tokens) else ""
            flags[key.replace("_", "-")] = value if sep else following if following and not following.startswith("--") else True
    return flags


def _stack_defaults(
    stack: str | None, runtime: dict[str, Any], config: Mapping[str, Any], hardware: str | None,
    flags: Mapping[str, Any],
) -> dict[str, str]:
    if stack is None:
        return {}
    # Use the declared total device memory when available. Unversioned Ascend
    # launches use the vLLM Ascend API-server policy for the supported SKU.
    from ..abi.hardware_presets import resolve_chip_topology

    model_limit = _first_int(config.get("max_position_embeddings"), config.get("max_sequence_length"))
    defaults: dict[str, Any] = {"max_model_len": model_limit}
    if stack == "vllm" and hardware is not None:
        memory = resolve_chip_topology(hardware).memory_bytes
        limits = (_VLLM_LARGE_DEVICE_API_SERVER_LIMITS
                  if memory is not None and memory >= _VLLM_LARGE_DEVICE_GIB * 2**30 else _VLLM_API_SERVER_LIMITS)
        chunked = runtime.get("enable_chunked_prefill", True)
        model_limit = runtime.get("max_model_len", model_limit)
        batched = runtime.get("max_num_batched_tokens", limits[0] if chunked else model_limit)
        defaults.update(
            kv_block_size=_ASCEND_KV_BLOCK_SIZE, kv_cache_dtype="auto", enable_chunked_prefill=True,
            max_num_batched_tokens=batched, max_num_seqs=min(limits[1], batched) if batched else limits[1],
        )
    elif stack == "sglang":
        # SGLang v0.5.5 ServerArgs resolves the live sequence cap from KV memory.
        # https://github.com/sgl-project/sglang/blob/v0.5.5/python/sglang/srt/server_args.py
        defaults["kv_cache_dtype"] = "auto"
        if flags.get("attention-backend") in {None, "ascend"}:
            defaults["kv_block_size"] = _ASCEND_KV_BLOCK_SIZE
        chunk = _first_int(flags.get("chunked-prefill-size"))
        if chunk is None and hardware is not None and (memory := resolve_chip_topology(hardware).memory_bytes):
            chunk = next(tokens for gib, tokens in _SGLANG_PREFILL_CHUNKS_BY_MEMORY_GIB if memory < gib * 2**30)
        if chunk is not None:
            prefill = _first_int(flags.get("max-prefill-tokens")) or _SGLANG_PREFILL_TOKENS
            defaults["max_num_batched_tokens"] = min(prefill, chunk) if chunk > 0 else prefill
            defaults["enable_chunked_prefill"] = chunk > 0
    elif stack == "mindie":
        # MindIE Service 2.3 ScheduleConfig, Standard_LLM template.
        # https://www.hiascend.com/doc_center/source/en/mindie/230/LLMframe/llmdev/mindie_service0285.html
        defaults.update(
            kv_block_size=_ASCEND_KV_BLOCK_SIZE, enable_chunked_prefill=False,
            max_num_batched_tokens=_MINDIE_PREFILL_TOKENS, max_num_seqs=_MINDIE_DECODE_SEQUENCES,
        )
    origins = {}
    for key, value in defaults.items():
        if key not in runtime and value is not None:
            runtime[key] = value
            origins[key] = "stack_default"
    if stack == "sglang" and "chunked-prefill-size" in flags and "enable_chunked_prefill" in origins:
        origins["enable_chunked_prefill"] = "launch_script"
    if (stack == "sglang" and "max_num_batched_tokens" in origins
            and {"chunked-prefill-size", "max-prefill-tokens"} <= flags.keys()):
        origins["max_num_batched_tokens"] = "launch_script"
    return origins


def _runtime_facts(
    run_meta: Mapping[str, Any], bench: Mapping[str, Any],
    client: Mapping[str, Any], capture: Mapping[str, Any],
    report: Mapping[str, Any], record: Mapping[str, Any],
    env: Mapping[str, str], cmd: str,
) -> dict[str, Any]:
    """Collect only explicitly declared scheduler/runtime facts."""
    sources: list[Mapping[str, Any]] = []
    for source in (run_meta, bench, client, capture, report, record):
        if isinstance(source, Mapping):
            sources.append(source)
            sources.extend(source[name] for name in ("runtime", "scheduler", "engine")
                           if isinstance(source.get(name), Mapping))
    int_specs: tuple[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...] = (
        ("max_num_seqs", ("max_num_seqs", "max_num_seq", "max_seqs", "maxBatchSize"), ("MAX_NUM_SEQS", "MAX_SEQS"), ("max-num-seqs", "max-seqs", "max-running-requests")),
        ("max_num_batched_tokens", ("max_num_batched_tokens", "max_batched_tokens", "maxPrefillTokens"), ("MAX_NUM_BATCHED_TOKENS",), ("max-num-batched-tokens",)),
        ("max_model_len", ("max_model_len", "max_sequence_length", "max_seq_len"), ("MAX_MODEL_LEN", "MAX_SEQ_LEN"), ("max-model-len", "max-seq-len", "context-length")),
        ("kv_block_size", ("kv_block_size", "block_size", "cache_block_size", "cacheBlockSize"), ("KV_BLOCK_SIZE", "BLOCK_SIZE"), ("block-size", "kv-block-size", "page-size")),
    )
    result: dict[str, Any] = {}
    for key, names, env_names, flags in int_specs:
        value = _first_int(*(s.get(n) for s in sources for n in names), *(env.get(e) for e in env_names))
        if value is None:
            for flag in flags:
                if match := re.search(rf"--{re.escape(flag)}(?:=|\s+)(\d+)", cmd):
                    value = int(match.group(1))
                    break
        if value is not None:
            result[key] = value
    for key, names, env_key, flag in (
        ("enable_chunked_prefill", ("enable_chunked_prefill", "chunked_prefill", "enableSplitFuse"), "ENABLE_CHUNKED_PREFILL", "enable-chunked-prefill"),
        ("async_scheduling", ("async_scheduling",), "ASYNC_SCHEDULING", "async-scheduling"),
    ):
        raw_b = next((s.get(n) for s in sources for n in names if isinstance(s.get(n), (bool, str))), None)
        bval = _runtime_bool(raw_b)
        if bval is None:
            bval = _runtime_bool(env.get(env_key))
        if bval is None:
            bval = False if re.search(rf"--no-{flag}(?:\s|$)", cmd) else True if re.search(rf"--{flag}(?:\s|$)", cmd) else None
        if bval is not None:
            result[key] = bval
    if "enable_chunked_prefill" not in result:
        template = _first_string(*(source.get("templateType") for source in sources))
        if template in {"Standard", "Mix"}:
            result["enable_chunked_prefill"] = template == "Mix"
    if (utilization := _first_float(*(s.get("gpu_memory_utilization") for s in sources))) is not None:
        if not 0 < utilization <= 1:
            raise ProfilerUsageError("runtime.gpu_memory_utilization must be in (0, 1]")
        result["gpu_memory_utilization"] = utilization
    kv_dtype = _first_string(*(s.get("kv_cache_dtype") for s in sources), env.get("KV_CACHE_DTYPE"))
    if kv_dtype is None and (m := re.search(r"--kv-cache-dtype(?:=|\s+)['\"]?([A-Za-z0-9_.-]+)", cmd)):
        kv_dtype = m.group(1)
    if kv_dtype is not None:
        result["kv_cache_dtype"] = kv_dtype
    elif run_meta.get("dummy_c8_scales"):
        result["kv_cache_dtype"] = "int8"
    dml = _first_int(
        *(s.get("draft_max_model_len") for s in sources),
        *(_mapping(s.get("speculative_input")).get("draft_max_model_len") for s in sources),
        *(_mapping(s.get("speculative_config")).get("draft_max_model_len") for s in sources),
        env.get("DRAFT_MAX_MODEL_LEN"),
    )
    if dml is None and (m := re.search(r"--draft-max-model-len(?:=|\s+)(\d+)", cmd)):
        dml = int(m.group(1))
    if dml is not None:
        result["draft_max_model_len"] = dml
    return result

def _complete_model_config(config: Mapping[str, Any]) -> bool:
    hidden = _first_int(config.get("hidden_size"), config.get("d_model"), config.get("hidden_dim"))
    heads = _first_int(config.get("num_attention_heads"), config.get("num_heads"), config.get("n_heads"))
    layers = _first_int(config.get("num_hidden_layers"), config.get("layers"), config.get("num_layers"))
    intermediate = _first_int(config.get("intermediate_size"), config.get("ffn_intermediate_size"), config.get("ffn_dim"))
    vocab = _first_int(config.get("vocab_size"))
    return all(value is not None and value > 0 for value in (hidden, heads, layers, intermediate, vocab))

def _complete_sim_model(model: Mapping[str, Any]) -> bool:
    if isinstance(model.get("layer_plans"), Sequence) and model.get("layer_plans"):
        return True
    if key := model.get("catalog_key"):
        return _find_sim_model_key(key) is not None
    return _complete_model_config(_mapping(model.get("hf_config")) or model)

def _model_production_gap(facts: Mapping[str, Any]) -> str | None:
    model = facts.get("model")
    if not isinstance(model, str) or not model:
        return "model.missing"
    if isinstance(facts.get("sim_model"), Mapping) and _complete_sim_model(facts["sim_model"]):
        return None
    if _complete_model_config(_mapping(facts.get("config"))):
        return None
    if _checkpoint_source(model):
        return None
    return "model.generic_geometry" if _find_sim_model_key(model) is None else None

def _structural_overrides(run_meta: Mapping[str, Any], env: Mapping[str, str], config: Mapping[str, Any], record: Mapping[str, Any], report: Mapping[str, Any], bench: Mapping[str, Any] = {}, client: Mapping[str, Any] = {}, cmd: str = "") -> dict[str, int]:
    b_sum, b_extra = _mapping(bench.get("summary")), _mapping(bench.get("extra"))
    b_design, m_sc = _mapping(b_sum.get("design")) or _mapping(bench.get("design")), re.search(r"--speculative[-_]config(?:=|\s+)(?:'([^']*)'|\"([^\"]*)\"|(\{[^}]*\}))", cmd)
    sc_txt = next((g for g in m_sc.groups() if g is not None), "") if m_sc else ""
    spec_keys = ("spec_tokens", "spec_k", "num_speculative_tokens", "mtp_proposal_tokens")
    cmd_spec = {k: int(m.group(1)) for k in (*spec_keys, "num_nextn_predict_layers", "num_mtp_layers") if (m := re.search(rf'"{k}"\s*:\s*(\d+)', sc_txt))}
    spec_cfgs = tuple(_mapping(x) for x in (_mapping(run_meta.get("recipe")).get("speculative_config"), run_meta.get("speculative_config"), _mapping(b_extra.get("recipe")).get("speculative_config"), b_extra.get("speculative_config"), bench.get("speculative_config"), _mapping(client.get("extra")).get("speculative_config"), cmd_spec) if isinstance(x, Mapping) and x)
    rt_sources = (record, _mapping(run_meta.get("architecture_override")), _mapping(run_meta.get("structure")), _mapping(run_meta.get("workload")), run_meta, _mapping(report.get("scene")), bench, b_sum, b_design, b_extra, client)
    sources = (*rt_sources[:6], config, *rt_sources[6:])
    spec_map = {"layers": (("layers", "num_layers", "n_layers", "num_hidden_layers", "num_layers_per_stage"), ("NUM_LAYERS", "LAYERS", "N_LAYERS")), "n_routed_experts": (("n_routed_experts", "num_routed_experts", "num_experts", "n_experts", "num_local_experts"), ("NUM_EXPERTS", "N_ROUTED_EXPERTS", "NUM_ROUTED_EXPERTS", "N_EXPERTS")), "num_experts_per_tok": (("num_experts_per_tok", "top_k", "moe_top_k", "num_experts_per_token"), ("TOP_K", "NUM_EXPERTS_PER_TOK", "MOE_TOP_K"))}
    result = {f: v for f, (keys, env_keys) in spec_map.items() if (v := _first_int(*(s.get(k) for s in sources for k in keys), *(env.get(k) for k in env_keys))) is not None and v >= 1}
    spec_v = _first_int(*(s.get(k) for s in (*rt_sources[:6], *spec_cfgs) for k in spec_keys), *(env.get(k) for k in ("SPEC_K", "NUM_SPECULATIVE_TOKENS", "MTP_PROPOSAL_TOKENS")), *(s.get(k) for s in rt_sources[6:] for k in spec_keys), *(s.get(k) for s in (*rt_sources, *spec_cfgs) for k in ("num_nextn_predict_layers", "num_mtp_layers")))
    if spec_v is not None and spec_v >= 0:
        result["spec_tokens"] = spec_v
    return result

def _parallel_from_profiler_metadata(profiler_meta: Mapping[str, Any]) -> dict[str, int]:
    groups = _mapping(profiler_meta.get("parallel_group_info"))
    found: dict[str, int] = {}
    for entry in groups.values():
        if not isinstance(entry, Mapping):
            continue
        gname = str(entry.get("group_name") or "").strip().lower()
        ranks = entry.get("global_ranks")
        if gname in {"tp", "dp", "ep", "pp", "cp", "pcp"} and isinstance(ranks, Sequence) and not isinstance(ranks, (str, bytes)) and len(ranks) >= 1:
            found[gname] = len(ranks)
    return found


_PARALLEL_AXES = ("tp", "dp", "ep", "pp", "cp", "pcp")


def _parallel_overrides(
    overrides: Mapping[str, Any], run_meta: Mapping[str, Any], env: Mapping[str, str],
    bench: Mapping[str, Any], client: Mapping[str, Any], report: Mapping[str, Any],
    cell_tag: str | None, record: Mapping[str, Any], *, trace: Mapping[str, Any],
    profiler_meta: Mapping[str, Any], launch_parallel: Mapping[str, int | str | bool],
) -> tuple[dict[str, int], dict[str, str]]:
    declared = _mapping(run_meta.get("parallelism")) or _mapping(run_meta.get("parallel"))
    scene = _mapping(report.get("scene"))
    specs = (
        ("tp", "tensor_parallel_size", ("TP", "TENSOR_PARALLEL_SIZE")),
        ("dp", "data_parallel_size", ("DP", "DATA_PARALLEL_SIZE")),
        ("ep", "expert_parallel_size", ("EP", "EXPERT_PARALLEL_SIZE")),
        ("pp", "pipeline_parallel_size", ("PP", "PIPELINE_PARALLEL_SIZE")),
        ("cp", "decode_context_parallel_size", ("CP", "CONTEXT_PARALLEL_SIZE", "DCP")),
        ("pcp", "prefill_context_parallel_size", ("PCP", "PREFILL_CONTEXT_PARALLEL_SIZE")),
    )
    result: dict[str, int] = {}
    origins: dict[str, str] = {}
    meta_par = _parallel_from_profiler_metadata(profiler_meta)
    for key, long_key, env_keys in specs:
        cell_match = re.search(rf"(?<![a-z]){key}[_-]?(\d+)", cell_tag, re.I) if cell_tag else None
        candidates = (
            ("override", overrides.get(key)), ("record", record.get(key)),
            *(("run_meta", declared.get(name)) for name in (
                key, f"{key}_size", long_key, *(("dcp", "context_parallel_size") if key == "cp" else ()),
            )),
            ("capture.launch", _mapping(run_meta.get("launch_parallel")).get(key)),
            *(("environment", env.get(name)) for name in env_keys),
            *(("benchmark", bench.get(name)) for name in (f"{key}_size", f"{key}_parallel_size", long_key)),
            ("client", client.get(f"{key}_size")), ("report.scene", scene.get(key)),
            ("profiler_metadata.json", meta_par.get(key)),
            ("launch_script", launch_parallel.get(key)),
            ("cell_tag", cell_match[1] if cell_match else None),
            ("trace", trace.get(key)),
        )
        for origin, raw in candidates:
            if raw is None:
                continue
            value = _first_int(raw)
            if value is None or value < 1 or value != _first_float(raw):
                raise ProfilerUsageError(f"invalid simulation case: {key}_out_of_bounds:{raw}")
            result[key], origins[key] = value, origin
            break
    return result, origins

def _request_records(
    run_meta: Mapping[str, Any], bench: Mapping[str, Any],
    client: Mapping[str, Any], record: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Preserve real per-request identity/arrival/geometry when declared."""
    candidates = (
        ("capture.profiled_requests", run_meta.get("profiled_requests")),
        ("client_cell.per_request", client.get("per_request")),
        ("benchmark.requests", bench.get("requests")),
        ("run_meta.workload.requests", _mapping(run_meta.get("workload")).get("requests")),
        ("case.requests", _mapping(record.get("workload")).get("requests")),
        ("record.requests", record.get("requests")),
    )
    for source, value in candidates:
        if value is None:
            continue
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise ProfilerUsageError(f"invalid simulation case: {source} must be a request sequence")
        if not value:
            continue
        result = []
        for index, row in enumerate(value):
            if not isinstance(row, Mapping):
                raise ProfilerUsageError(f"invalid simulation case: {source}[{index}] must be a request mapping")
            usage = _mapping(row.get("usage"))
            result.append({
                "request_id": _first_string(row.get("request_id"), row.get("id"),
                                            row.get("request"), f"req-{index}"),
                "arrival_ms": _first_float(row.get("arrival_ms"), row.get("arrival"),
                                           row.get("arrive_ms")),
                "prompt_tokens": _first_float(row.get("prompt_tokens"), row.get("prompt_len"),
                                            usage.get("prompt_tokens"), row.get("input_len"),
                                            row.get("context_tokens")),
                "output_tokens": _first_float(row.get("output_tokens"),
                                             row.get("output_len"),
                                             row.get("completion_tokens"), usage.get("completion_tokens"),
                                             row.get("requested_max_tokens"),
                                             row.get("decode_steps"), row.get("max_tokens")),
                "prefix_tokens": _first_float(row.get("prefix_tokens"), row.get("prefix_len"),
                                              _mapping(usage.get("prompt_tokens_details")).get("cached_tokens")),
                **{key: row[key] for key in (
                    "priority", "prefix_cache_key", "media_tokens", "media_encoded",
                    "chain_id", "gap_ms", "replica", "dp_rank", "image_grid_thw", "profile_batch",
                ) if key in row},
                **({"text_prompt_tokens": text} if (text := _first_int(
                    row.get("text_prompt_tokens"), row.get("text_tokens"))) is not None else {}),
                "source": source,
            })
        for row in result:
            for field in ("prompt_tokens", "output_tokens", "prefix_tokens"):
                value = row[field]
                if isinstance(value, float) and value.is_integer():
                    row[field] = int(value)
        return result
    return []

def _request_gaps(requests: Sequence[Any], *, require_prefix: bool = True, require_arrival: bool = False) -> list[str]:
    gaps: list[str] = []
    for index, request in enumerate(requests):
        if not isinstance(request, Mapping):
            gaps.append(f"workload.requests[{index}]")
            continue
        if not _first_string(request.get("request_id"), request.get("id")):
            gaps.append(f"workload.requests[{index}].request_id")
        for field, aliases in (
            ("prompt_tokens", ("prompt_tokens", "prompt_len", "input_len")),
            ("output_tokens", ("output_tokens", "requested_max_tokens", "decode_steps")),
        ):
            value = _first_float(*(request.get(alias) for alias in aliases))
            if value is None or not value.is_integer() or value < 0:
                gaps.append(f"workload.requests[{index}].{field}")
        prefix = _first_float(request.get("prefix_tokens"), request.get("prefix_len"))
        prompt = _first_int(request.get("prompt_tokens"), request.get("prompt_len"),
                            request.get("input_len"))
        if (prefix is None and require_prefix) or (prefix is not None and (
            not prefix.is_integer() or prefix < 0 or (prompt is not None and prefix > prompt)
        )):
            gaps.append(f"workload.requests[{index}].prefix_tokens")
        arrival = request.get("arrival_ms", request.get("arrival"))
        if (arrival is not None or require_arrival) and (
            (timestamp := _first_float(arrival)) is None or timestamp < 0
        ):
            gaps.append(f"workload.requests[{index}].arrival_ms")
    return gaps

def _case_request_gaps(value: Mapping[str, Any]) -> list[str]:
    workload = _mapping(value.get("workload"))
    requests = workload.get("requests")
    if not isinstance(requests, Sequence) or isinstance(requests, (str, bytes)) or not requests:
        return ["workload.requests"]
    prov = _mapping(_mapping(value.get("runtime")).get("profiler_provenance"))
    bridge_workload = _mapping(_mapping(prov.get("bridge_summary")).get("workload"))
    return _request_gaps(
        requests, require_prefix=bridge_workload.get("phase") != "decode",
        require_arrival=prov.get("workload_timing") == "arrival_rate",
    )

def _workload(overrides: Mapping[str, Any], run_meta: Mapping[str, Any], bench: Mapping[str, Any], client: Mapping[str, Any], env: Mapping[str, str], record: Mapping[str, Any], report: Mapping[str, Any], cell_tag: str | None = None, *,
              trace: Mapping[str, Any] = {}, flags: Mapping[str, Any] = {}) -> dict[str, Any]:
    declared, summary, scene = _mapping(run_meta.get("workload")), _mapping(bench.get("summary")), _mapping(report.get("scene"))
    design, prof_cfg = _mapping(summary.get("design")) or _mapping(bench.get("design")), _mapping(summary.get("profile"))
    reqs = bench.get("requests") if isinstance(bench.get("requests"), Sequence) and not isinstance(bench.get("requests"), (str, bytes)) else (client.get("per_request") if isinstance(client.get("per_request"), Sequence) and not isinstance(client.get("per_request"), (str, bytes)) else ())
    req0 = _mapping(reqs[0]) if reqs else {}
    request_records = _request_records(run_meta, bench, client, record)
    if request_records:
        raw_batch = overrides.get("batch_size")
        if raw_batch is not None:
            batch_limit = _first_int(raw_batch)
            if batch_limit is None or not 1 <= batch_limit <= len(request_records):
                raise ProfilerUsageError("batch override exceeds the available capture request membership")
            request_records = request_records[:batch_limit]
        if overrides.get("seq_len") is not None:
            for row in request_records:
                row["prompt_tokens"] = int(overrides["seq_len"])
                row.pop("text_prompt_tokens", None)
        if overrides.get("decode_steps") is not None:
            for row in request_records:
                row["output_tokens"] = int(overrides["decode_steps"])
        if overrides.get("prefix_len") is not None:
            for row in request_records:
                row["prefix_tokens"] = int(overrides["prefix_len"])
    if request_records:
        req0 = request_records[0]
    request_count = len(request_records) if request_records else (len(reqs) if reqs else None)
    batch = _first_int(
        overrides.get("batch_size"), declared.get("batch_size"), declared.get("batch"),
        declared.get("concurrency"), run_meta.get("batch_size"), run_meta.get("batch"),
        run_meta.get("concurrency"), request_count, summary.get("concurrency"),
        *(source.get("concurrency") for source in (bench, client, scene, record)),
        env.get("CONCURRENCY"), *(flags.get(key) for key in ("batch", "batch-size", "concurrency")),
        trace.get("batch_size"),
    )
    prompt_keys = ("seq_len", "prompt_len", "prompt_tokens", "input_len", "context_tokens")
    output_keys = ("decode_steps", "decode_len", "output_len", "output_tokens", "max_tokens")
    sources = (declared, design, run_meta, bench, client, record, scene)
    declared_prompt = _first_int(
        *(source.get(key) for source in sources for key in prompt_keys),
        env.get("INPUT_LEN"), *(flags.get(key) for key in ("prompt-len", "input-len", "random-input-len")),
    )
    declared_output = _first_int(
        *(source.get(key) for source in sources for key in output_keys),
        prof_cfg.get("profile_max_tokens"), env.get("OUTPUT_LEN"),
        *(flags.get(key) for key in ("output-len", "random-output-len", "max-tokens")),
    )
    obs_p = next((x[0] for x in (client.get("observed_prompt_tokens"), bench.get("observed_prompt_tokens"))
                  if isinstance(x, Sequence) and not isinstance(x, (str, bytes)) and x), None)
    pref_suf = next((shared + suffix for source in (bench, client)
                     if (shared := _first_int(source.get("prefix_len"))) is not None
                     and (suffix := _first_int(source.get("suffix_len"))) is not None), None)
    seq = _first_int(
        overrides.get("seq_len"), req0.get("prompt_tokens"), declared_prompt,
        _mapping(req0.get("usage")).get("prompt_tokens"), obs_p, pref_suf, trace.get("seq_len"),
    )
    decode = _first_int(
        overrides.get("decode_steps"), req0.get("output_tokens"), declared_output,
        req0.get("requested_max_tokens"), req0.get("completion_tokens"),
        _mapping(req0.get("usage")).get("completion_tokens"), trace.get("decode_steps"),
    )
    out_tot = _first_int(summary.get("out_tokens"))
    n_ok = _first_int(summary.get("n_ok"), summary.get("concurrency"), batch)
    for row in request_records:
        if row["prompt_tokens"] is None:
            row["prompt_tokens"] = declared_prompt
        if row["output_tokens"] is None:
            row["output_tokens"] = declared_output
    prefix = _first_float(overrides.get("prefix_len"), req0.get("prefix_tokens"), declared.get("prefix_len"), declared.get("shared_tokens"), design.get("prefix_len"), design.get("shared_tokens"), bench.get("shared_tokens"), client.get("shared_tokens"), bench.get("prefix_tokens"), client.get("prefix_tokens"), record.get("prefix_len"), env.get("PREFIX_LEN"), env.get("SHARED_TOKENS"))
    if prefix is None and flags.get("no-enable-prefix-caching") is True:
        prefix = 0.0
    if prefix is not None:
        if not prefix.is_integer():
            raise ProfilerUsageError(f"invalid simulation case: invalid_prefix_length:{prefix}")
        prefix = int(prefix)
    if prefix is None and seq is not None and (reuse := _first_float(bench.get("prefix_cache_reuse_ratio"), client.get("prefix_cache_reuse_ratio"))) is not None and 0.0 <= reuse <= 1.0:
        prefix = int(round(seq * reuse))
    declared_prefix = _first_int(overrides.get("prefix_len"), declared.get("prefix_len"),
                                 declared.get("shared_tokens"))
    if declared_prefix is None and flags.get("no-enable-prefix-caching") is True:
        declared_prefix = 0
    for row in request_records:
        if row["prefix_tokens"] is None:
            row["prefix_tokens"] = declared_prefix
    phase_cands = (overrides.get("phase"), declared.get("phase"), declared.get("mode"), run_meta.get("phase"), bench.get("phase"), bench.get("mode"), summary.get("phase"), summary.get("mode"), record.get("phase"), record.get("mode"), scene.get("phase"), scene.get("mode"), env.get("PHASE"), env.get("MODE"))
    declared_phase = _first_string(overrides.get("phase")) or next(
        (
            value.strip() for value in phase_cands
            if isinstance(value, str)
            and value.strip().lower().startswith(("decode", "prefill"))
        ),
        None,
    )
    if overrides.get("phase") is not None and overrides["phase"] not in {"prefill", "decode"}:
        raise ProfilerUsageError("export phase must be prefill or decode")
    if declared_phase is None and cell_tag:
        tag_phase = re.search(r"(?:^|_)(prefill|decode)(?:[0-9]|_|$)", cell_tag.lower())
        if tag_phase:
            declared_phase = tag_phase[1]
    if declared_phase is None and request_records and all(row["output_tokens"] for row in request_records):
        declared_phase = "decode" if any(row["output_tokens"] > 1 for row in request_records) else "prefill"
    phase_low = (declared_phase or str(trace.get("phase") or "")).lower()
    phase = "prefill" if phase_low.startswith("prefill") else "decode" if phase_low.startswith("decode") else None
    if batch is not None and not 1 <= batch <= 4096:
        raise ProfilerUsageError(f"invalid simulation case: batch_size_out_of_bounds:{batch}")
    if ((seq is not None and seq < 1) or (decode is not None and decode < 1)
            or (prefix is not None and (prefix < 0 or (seq is not None and prefix > seq)))):
        raise ProfilerUsageError(f"invalid simulation case: workload_dimensions_out_of_bounds:seq={seq},decode={decode},prefix={prefix}")
    return {
        "batch_size": batch, "seq_len": seq,
        "decode_steps": decode,
        "prefix_len": prefix,
        "phase": phase,
        "_explicit": {
            "batch_size": bool(request_records) or batch is not None,
            "seq_len": bool(request_records) or seq is not None,
            "decode_steps": bool(request_records) or decode is not None,
            "phase": phase is not None,
            "requests": bool(request_records),
        },
        "_requests": request_records,
        "_aggregate": {
            "out_tokens": out_tot, "n_ok": n_ok,
            "decode_from_aggregate": decode is None and out_tot is not None,
        },
    }

def _archived_run(archive: Mapping[str, Any]) -> dict[str, Any]:
    """Map capture declarations and profiled request receipts onto bridge inputs."""
    if not archive:
        return {}
    saved = {**archive, **_mapping(archive.get("result"))}
    features = _mapping(saved.get("features"))
    batch = _mapping(saved.get("batch_profile"))
    parallel_meta = _mapping(saved.get("parallel_meta"))
    parallel = {**{axis: parallel_meta[axis] for axis in _PARALLEL_AXES if axis in parallel_meta},
                **_mapping(saved.get("parallel_strategy"))}
    argv = saved.get("serve_argv") or saved.get("argv") or []
    flags = {}
    for index, option in enumerate(argv[:-1]):
        if option.startswith("--"):
            name, separator, value = option.partition("=")
            flags[name] = value if separator else argv[index + 1]
    axes = {"tp": "tensor", "dp": "data", "pp": "pipeline", "cp": "decode-context", "pcp": "prefill-context"}
    launch_parallel = {}
    for axis, name in axes.items():
        if (value := flags.get(f"--{name}-parallel-size")) is not None:
            launch_parallel[axis] = value
    devices = saved.get("devices") or saved.get("devices_used")
    tp = _first_int(parallel.get("tp"), launch_parallel.get("tp"))
    dp = _first_int(parallel.get("dp"), launch_parallel.get("dp"))
    if isinstance(devices, list) and tp and dp and tp * dp == len(devices):
        for axis in ("pp", "pcp"):
            if axis not in parallel and axis not in launch_parallel:
                launch_parallel[axis] = 1
        if len(devices) == 1 and "cp" not in parallel and "cp" not in launch_parallel:
            launch_parallel["cp"] = 1
    ep_enabled = parallel.get("ep", "--enable-expert-parallel" in argv if argv else None)
    if ep_enabled is False:
        parallel["ep"] = 1
    elif ep_enabled is True:
        parallel.pop("ep", None)
    compilation = _mapping(json.loads(flags["--compilation-config"])) if "--compilation-config" in flags else {}
    graph_mode = _first_string(features.get("aclgraph_mode"), compilation.get("cudagraph_mode"),
                               parallel_meta.get("cudagraph_mode"), saved.get("graph_mode"))
    if "--enforce-eager" in argv or parallel_meta.get("eager") is True:
        graph_mode = "eager"
    workload = _mapping(saved.get("workload"))
    if "num_requests" in batch:
        workload["batch_size"] = batch["num_requests"]
    prompts = batch.get("prompt_lengths")
    if isinstance(prompts, list) and prompts:
        workload.setdefault("batch_size", len(prompts))
        if len(set(prompts)) == 1:
            workload.setdefault("seq_len", prompts[0])
    if "max_tokens" in batch:
        workload.setdefault("decode_steps", batch["max_tokens"])
    if phase := _first_string(saved.get("profiled_phase"), features.get("phase")):
        workload.setdefault("phase", phase)
    if batch.get("shared_prefix_tokens") == 0:
        workload.setdefault("prefix_len", 0)
    if "--no-enable-prefix-caching" in argv:
        workload.setdefault("prefix_len", 0)
    if features.get("prefill_scaling"):
        workload["phase"] = "prefill"
    if features.get("prefix_cache") is False or batch.get("prefix_hit_requests") == 0:
        workload.setdefault("prefix_len", 0)
    run = {
        **saved, **parallel_meta, "parallel": parallel, "launch_parallel": launch_parallel,
        "workload": workload, "graph_mode": graph_mode,
        "capture_compilation": compilation,
        "image_size": batch.get("image_size", saved.get("image_size")),
    }
    if utilization := flags.get("--gpu-memory-utilization"):
        run["gpu_memory_utilization"] = float(utilization)
    for line in (*saved.get("binding_log_excerpt", ()), *saved.get("server_log_highlights", ())):
        if match := re.search(r"Chunked prefill is enabled with max_num_batched_tokens=(\d+)", line):
            run["max_num_batched_tokens"] = int(match[1])
            run["enable_chunked_prefill"] = True
    if spec := flags.get("--speculative-config"):
        run["speculative_config"] = _mapping(json.loads(spec))
    if "--enable-sequence-parallel" in argv:
        run["sequence_parallel"] = True
    elif "--no-enable-sequence-parallel" in argv:
        run["sequence_parallel"] = False
    if not run.get("profiled_requests"):
        groups = saved.get("profiled") or []
        run["profiled_requests"] = [
            {**request, "profile_batch": f"batch-{index}"}
            for index, group in enumerate(groups) if isinstance(group, Mapping)
            for request in group.get("results", ()) if isinstance(request, Mapping)
        ]
    return run


def _extract_facts(bundle: Mapping[str, Any], overrides: Mapping[str, Any], *,
                   diagnostic: bool = False, runtime_overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    js = bundle.get("json", {})
    # A later declaration can replace the entire runtime during composition.
    # Check every contributing source independently before applying precedence.
    for name in _RUN_DECLARATIONS:
        if isinstance(js.get(name), Mapping):
            _validate_export_admission(js[name], diagnostic=diagnostic)
    if isinstance(js.get("capture_archive"), Mapping):
        selected = js["capture_archive"]
        _validate_export_admission(selected, diagnostic=diagnostic)
        _validate_export_admission(_mapping(selected.get("result")), diagnostic=diagnostic)
    raw_rm, bench, client = _mapping(js.get("run_meta")), _mapping(js.get("benchmark_summary")), _mapping(js.get("client_cell"))
    capture, provenance = _mapping(js.get("capture")), _mapping(js.get("provenance"))
    archive = _archived_run(_mapping(js.get("capture_archive")))
    run_meta = {**{key: value for item in (client, bench) for key, value in item.items()
                  if key not in ("summary", "metrics", "profile")}, **capture, **raw_rm, **archive}
    raw_cfg = _mapping(js.get("model_config"))
    nested_keys = ("text_config", "language_config", "llm_config")
    config = {**raw_cfg, **{key: value for name in nested_keys
                           for key, value in _mapping(raw_cfg.get(name)).items()}}
    if bundle.get("request_log") and not (
        run_meta.get("profiled_requests") or bench.get("requests") or client.get("per_request")
    ):
        client["per_request"] = bundle["request_log"]
    report, record = _mapping(bundle.get("report")), _mapping(bundle.get("case_record"))
    observed = _mapping(bundle.get("source_observed"))
    trace = _mapping(observed.get("_trace_facts"))
    for key, target in (("hidden", "hidden_size"), ("vocab", "vocab_size"), ("layers", "num_hidden_layers")):
        if config and trace.get(key):
            config.setdefault(target, trace[key])
    vocab, local_vocab = _first_int(config.get("vocab_size")), _first_int(trace.get("local_vocab"))
    if not trace.get("tp") and vocab and local_vocab and vocab % local_vocab == 0:
        trace["tp"] = vocab // local_vocab
    env, cmd = dict(bundle.get("env", {})), str(bundle.get("cmd", ""))
    argv = run_meta.get("serve_argv") or run_meta.get("argv") or run_meta.get("launch_argv")
    if not cmd and isinstance(argv, list) and all(isinstance(arg, str) for arg in argv):
        cmd = shlex.join(argv)
    cmd = cmd or _first_string(run_meta.get("launch_command"), run_meta.get("command")) or ""
    stack = next((name for name, pattern in (
        ("vllm", r"(?:^|[\s/])vllm\s+serve\s+|\bvllm\.entrypoints\.openai\.api_server\b"),
        ("sglang", r"\bsglang\.launch_server\b|(?:^|[\s/])sglang\s+(?:serve\b|--model-path\b)"),
        ("mindie", r"(?:^|[\s/])mindie(?:-service|service_daemon|serv_daemon|\s+(?:serve|--model|--config))\b"),
    ) if re.search(pattern, cmd, re.M)), None)
    command_flags = _command_flags(cmd)
    if hf_overrides := command_flags.get("hf-overrides"):
        if not isinstance(hf_overrides, str):
            raise ProfilerUsageError("--hf-overrides requires a JSON object")
        config_overrides = _mapping(json.loads(hf_overrides))
        config.update(config_overrides)
        for name in nested_keys:
            merged = {**_mapping(raw_cfg.get(name)), **_mapping(config_overrides.get(name))}
            if merged:
                config[name] = merged
                config.update(merged)
    services = current_sim_export_services()
    if stack == "vllm" and (services is None or services.parse_launch is None):
        raise ProfilerUsageError("sim_case_incomplete:canonical_launch_parser_required")
    launch = (services.parse_launch(f"{cmd}\n")
              if stack == "vllm" and services and services.parse_launch else None)
    launch_graph = "eager" if command_flags.get("disable-cuda-graph") is True and stack == "sglang" else ""
    launch_parallel: dict[str, int | str | bool] = {}
    if launch is None:
        launch_parallel = {
            axis: command_flags[flag] for axis, flag in (
                ("tp", "tensor-parallel-size"), ("dp", "data-parallel-size"), ("pp", "pipeline-parallel-size"),
                ("cp", "decode-context-parallel-size"), ("pcp", "prefill-context-parallel-size"),
            ) if flag in command_flags
        }
    if stack == "sglang":
        for axis in ("tp", "dp", "pp", "ep"):
            if axis not in launch_parallel and (value := command_flags.get(f"{axis}-size")) is not None:
                launch_parallel[axis] = value
    if stack == "mindie":
        backend = _mapping(config.get("BackendConfig"))
        deployment = _mapping(backend.get("ModelDeployConfig"))
        models = deployment.get("ModelConfig")
        checkpoint = _mapping(models[0]) if isinstance(models, list) and len(models) == 1 else {}
        service_runtime = {**_mapping(backend.get("ScheduleConfig")), "max_model_len": deployment.get("maxSeqLen")}
        run_meta["runtime"] = {**service_runtime, **_mapping(run_meta.get("runtime"))}
        if checkpoint.get("modelWeightPath"):
            run_meta.setdefault("model_path", checkpoint["modelWeightPath"])
    launch_flags = {}
    if launch is not None:
        launch_flags = dict(launch.raw_stack_flags)
        env = {**dict(launch_flags["env_vars"]), **env}
        origins = dict(launch.field_origins)
        parser_parallel = launch.parallel.to_dict()
        launch_parallel.update({
            ("cp" if axis == "dcp" else axis): size
            for axis, size in parser_parallel.items()
            if f"parallel.{axis}" in origins or (axis == "cp" and "parallel.dcp" in origins)
        })
        comp_cfg = dict(launch_flags["compilation_config"])
        launch_graph = (
            "eager"
            if "enforce_eager" in origins
            else _first_string(comp_cfg.get("cudagraph_mode")) or ""
        )
        if comp_cfg and "capture_compilation" not in run_meta:
            run_meta["capture_compilation"] = comp_cfg
        if "parallel.ep" in origins:
            # The parser's inferred EP degree embeds its TP/DP/PCP defaults.
            # Derive it below from resolved facts, including explicit overrides.
            launch_parallel.pop("ep")
            inferred_ep = parser_parallel["ep"]
            launch_domain = parser_parallel["tp"] * parser_parallel["dp"] * parser_parallel["pcp"]
            launch_ep_enabled = inferred_ep > 1
            if inferred_ep == 1 and launch_domain > 1:
                launch_parallel["ep"] = 1
        else:
            launch_ep_enabled = False
    else:
        launch_ep_enabled = False
    cmd_main = _strip_spec_cmd(cmd)
    strings = _candidate_strings(run_meta, bench, client, capture, provenance, config, report, record, env, cmd_main, bundle.get("source_path"), bundle.get("root"))
    b_sum = _mapping(bench.get("summary"))
    cell_tag = _first_string(run_meta.get("capture_id"), run_meta.get("cell_tag"), run_meta.get("cell"), run_meta.get("tag"), run_meta.get("label"), bench.get("cell"), bench.get("label"), b_sum.get("cell"), b_sum.get("label"), b_sum.get("tag"), client.get("cell"), client.get("label"), record.get("cell"), record.get("label"), record.get("cohort"), _mapping(report.get("scene")).get("label"), provenance.get("run_id"), capture.get("run_id")) or ((Path(str(bundle.get("source_path") or bundle.get("root"))).name or None) if (bundle.get("source_path") or bundle.get("root")) else None)
    execution_mode, graph_capture = _graph_mode(overrides.get("graph_mode"), run_meta, env, launch_graph, report, bench, record)
    dvfs, capture_mode, pipe = bundle.get("capture_provenance") or _report_capture_provenance(report)
    if capture_mode.canonical_mode == "unobserved":
        for field, raw in (("execution_mode", execution_mode), ("graph_capture_mode", graph_capture)):
            canonical = canonicalize_capture_mode(raw)
            if canonical is not None and canonical != "unobserved":
                capture_mode = CaptureModeProvenance(canonical, raw, f"facts.{field}")
                break
    if graph_capture is None and capture_mode.canonical_mode not in {"unobserved", "xlite_graph"}:
        execution_mode, graph_capture = _graph_mode(capture_mode.canonical_mode, {}, {}, "", {}, {}, {})
    acc_len = _first_float(record.get("mtp_acceptance_length"), record.get("acceptance_length"), run_meta.get("mtp_acceptance_length"), _mapping(run_meta.get("workload")).get("mtp_acceptance_length"), _mapping(report.get("scene")).get("mtp_acceptance_length"), bench.get("mtp_acceptance_length"), b_sum.get("mtp_acceptance_length"), env.get("MTP_ACCEPTANCE_LENGTH"))
    scene_chip = _first_string(_mapping(js.get("scene")).get("chip"), _mapping(report.get("scene")).get("chip"))
    capture_chip = _first_string(capture.get("npu_type"), capture.get("chip"), provenance.get("chip"))
    hardware, topology_preset = _detect_hardware_spec(
        overrides.get("chip") or scene_chip or capture_chip, run_meta, record, env, provenance,
        None, (),
    )
    spec_options = (_mapping(run_meta.get("speculative_config"))
                    or _mapping(_mapping(run_meta.get("recipe")).get("speculative_config"))
                    or dict(launch_flags.get("speculative_config") or ()))
    spec_match = re.search(r'"method"\s*:\s*"([a-zA-Z0-9_-]+)"', cmd)
    spec_method = _first_string(run_meta.get("spec_method"), run_meta.get("draft_mode"),
                                spec_options.get("method"), env.get("SPEC_METHOD"),
                                spec_match[1] if spec_match else None)
    structural = _structural_overrides(run_meta, env, config, record, report, bench, client, cmd)
    if (spec_tokens := _first_int(spec_options.get("num_speculative_tokens"))) is not None:
        structural["spec_tokens"] = spec_tokens
    parallel, parallel_origins = _parallel_overrides(
        overrides, run_meta, env, bench, client, report, cell_tag, record,
        trace=trace, profiler_meta=_mapping(js.get("profiler_metadata")),
        launch_parallel=launch_parallel,
    )
    if trace.get("layers") and parallel.get("pp", 1) == 1:
        structural.setdefault("layers", trace["layers"])
    if stack in {"vllm", "sglang"}:
        for axis in ("tp", "dp", "pp", "cp", "pcp"):
            if axis not in parallel:
                parallel[axis], parallel_origins[axis] = 1, "stack_default"
    if "ep" not in parallel and {"tp", "dp", "pcp"} <= parallel.keys():
        if launch_ep_enabled or command_flags.get("enable-expert-parallel") is True:
            parallel["ep"] = parallel["tp"] * parallel["dp"] * parallel["pcp"]
            parallel_origins["ep"] = "launch_script:tp*dp*pcp"
        elif stack in {"vllm", "sglang"}:
            parallel["ep"], parallel_origins["ep"] = 1, "stack_default"
    workload = _workload(overrides, run_meta, bench, client, env, record, report, cell_tag,
                         trace=trace, flags=command_flags)
    runtime_facts = _runtime_facts(run_meta, bench, client, capture, report, record, env, cmd_main)
    runtime_overrides = runtime_overrides or {}
    runtime_facts.update(runtime_overrides)
    runtime_origins = _stack_defaults(stack, runtime_facts, config, hardware, command_flags)
    runtime_origins.update(dict.fromkeys(runtime_overrides, "cli_override"))
    if parallel_origins.get("cp") == "stack_default":
        runtime_origins["parallel.cp"] = "stack_default"
    parallel_decl = _mapping(run_meta.get("parallel_strategy"))
    sequence_parallel = next((value for item in (
        overrides.get("sp"), run_meta.get("sequence_parallel"), parallel_decl.get("sp"),
        _mapping(run_meta.get("features")).get("sequence_parallel"), env.get("ENABLE_SEQUENCE_PARALLEL"),
    ) if (value := _runtime_bool(item)) is not None), None)
    additional_config = dict(launch_flags.get("additional_config") or ())
    flashcomm1 = _runtime_bool(additional_config.get("enable_flashcomm1"))
    if flashcomm1 is not None:
        runtime_origins["sequence_parallel"] = "launch_script:additional_config.enable_flashcomm1"
    else:
        flashcomm1 = _runtime_bool(run_meta.get("flashcomm1_sp"))
        if flashcomm1 is None:
            flashcomm1 = _runtime_bool(env.get("VLLM_ASCEND_ENABLE_FLASHCOMM1"))
    if sequence_parallel is None:
        if command_flags.get("enable-sequence-parallel") is True:
            sequence_parallel = True
        elif command_flags.get("no-enable-sequence-parallel") is True:
            sequence_parallel = False
        elif flashcomm1 is None and stack in {"vllm", "sglang"}:
            sequence_parallel = False
            runtime_origins["sequence_parallel"] = "stack_default"
    if overrides.get("sp") is not None and flashcomm1 is not None:
        flashcomm1, sequence_parallel = overrides["sp"], None
        runtime_origins["sequence_parallel"] = "cli_override"
    model_override = overrides.get("model")
    custom_model_config = False
    try:
        model = _detect_model(model_override, run_meta, record, env, cmd_main, config, cell_tag, strings,
                              layers=structural.get("layers"))
        if model is None and _complete_model_config(config):
            model = _config_identity(config)
    except ProfilerUsageError:
        if not overrides.get("explicit_model_config") or not isinstance(model_override, str) or "catalog_key" in config or not _complete_model_config(config):
            raise
        model = model_override.strip()
        custom_model_config = True
    if model and _complete_model_config(config):
        config.setdefault("name", model)
    return {
        "hardware": hardware,
        "topology_preset": topology_preset,
        "model": model,
        "custom_model_config": custom_model_config,
        "model_override": bool(overrides.get("model")),
        "model_override_raw": (
            str(overrides["model"]).strip().rstrip("/").rsplit("/", 1)[-1].lower()
            if overrides.get("model") else None),
        "sim_model": bundle.get("sim_model"),
        "structural": structural,
        "trace_facts": trace,
        "spec_method": spec_method.lower() if spec_method else None,
        "mtp_acceptance_length": acc_len,
        "parallel": parallel,
        "parallel_origins": parallel_origins,
        "execution_mode": execution_mode, "graph_capture_mode": graph_capture,
        "capture_provenance": (dvfs, capture_mode, pipe),
        "hccl_op_expansion_mode": _hccl_mode(overrides.get("hccl_expansion_mode"), run_meta, env, cmd_main, bench, record),
        "quantization": _quantization(overrides.get("quant"), run_meta, env, cmd_main, config, bench, record),
        "workload": workload, "runtime_facts": runtime_facts, "runtime_origins": runtime_origins,
        "profiled_requests": run_meta.get("profiled_requests"),
        "profile_step": run_meta.get("profile_step") or capture.get("profile_step") or record.get("profile_step"),
        "image_size": run_meta.get("image_size"),
        "sequence_parallel": sequence_parallel,
        "flashcomm1": flashcomm1,
        "capture_compilation": None if overrides.get("graph_mode") is not None else run_meta.get("capture_compilation"),
        "capture_graph_mode": None if overrides.get("graph_mode") is not None else run_meta.get("graph_mode"),
        "quantization_initialization": "dummy_c8_scales" if run_meta.get("dummy_c8_scales") else None,
        "archived_capture": bool(archive),
        "serving_stack": stack,
        "workload_timing": _first_string(run_meta.get("workload_timing"), _mapping(run_meta.get("workload")).get("timing_basis")),
        "model_config": raw_cfg,
        "cell_tag": cell_tag, "source_kind": bundle.get("source_kind") or "mapping",
        "source_path": bundle.get("source_path"), "config": config,
    }

def _has_explicit_config(facts: Mapping[str, Any]) -> bool:
    cfg = _mapping(facts.get("config"))
    return not facts.get("model_override") and "catalog_key" not in cfg and _complete_model_config(cfg)
