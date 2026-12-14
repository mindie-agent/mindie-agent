# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Workflow 1: Resumable multi-mode Ascend NPU profiling capture (`profile-capture`).

[Role] Implements the 5-stage resumable profiling campaign DAG
(`S0_PREFLIGHT_ENV -> S1_PREPARE_AND_LEASE -> S2_CAPTURE_MATRIX -> S3_COLLECT_EVIDENCE ->
S4_ANALYZE_AND_SUMMARIZE`) covering offline `msprof`, `framework_torch_npu`, CANN 9.x
`cann9_mspti_fast` / `cann9_aclprof_deep`, and `online_http` sweeps with monotone OOM
dominance pruning, strict `UNKNOWN_EXTERNAL` honesty, and Zero-Raw-Pull in-place analysis.
[Invariants]
- ISO-03/04/05: Zero direct imports of `mindie_profiler`, `mindie_sim`, `torch`, `torch_npu`,
  or `subprocess`; all profiler interactions route exclusively through `bridges.profiler_bridge`.
- All local subprocess execution routes through `core.process.run_owned` (`CREATE_NO_WINDOW`).
- All SQLite validation opens go through `core.sqlite.open_database(..., readonly=True)`.
- Every `except OSError:` is preceded by `except TimeoutError: raise`.
- Emitted campaign summaries and anomaly rollups remain strictly `< 64 KiB` (`SUMMARY_MAX_BYTES`).
[Timeouts & Locks] Enforces `outer_timeout_s >= sum(inner_budgets) + cleanup_grace_s` via
`core.outcome.Deadline`; campaign locking and crash recovery are owned by `CampaignKernel`.
[Side-Effect Policy] Zero disk/network writes on import or `--dry-run`; all state stays under
`<state_dir>/<campaign_id>/` and user-configured `output_dir`.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import locale
import logging
import math
import os
import re
import shlex
import shutil
import sqlite3
import sys
import threading
import time
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any, TypedDict

from mindie_agent.core.cli_kit import decode_output_object
from mindie_agent.core.io import atomic_write_text
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import Deadline, EffectState, ExitCode, MindieCoreError, OutcomeState
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.core.task_target import resolve_task_target
from mindie_agent.integrations import profiler_adapter as profiler_bridge
from mindie_agent.integrations.api import HttpCaptureReceipt
from mindie_agent.workflows.api import (
    DEFAULT_WORKFLOW_REGISTRY,
    SUMMARY_MAX_BYTES,
    ArtifactRecord,
    CampaignCancelledError,
    CampaignNotFoundError,
    CampaignSpec,
    CampaignSpecMismatchError,
    CampaignSummary,
    FailureClass,
    ReconcileRunningHook,
    StageSpec,
    UnitContext,
    UnitExecutionResult,
    UnitExecutor,
    UnitState,
    WorkflowRunOptions,
    WorkflowType,
    WorkUnitSpec,
)
from mindie_agent.workflows.kernel import (
    CampaignKernel,
    inspect_campaign,
    validate_workflow_model_target,
)

__all__ = (
    "CAPTURE_MODES",
    "PROFILE_CAPTURE_SPEC_SCHEMA",
    "STAGE_ANALYZE",
    "STAGE_CAPTURE",
    "STAGE_COLLECT",
    "STAGE_PREFLIGHT",
    "STAGE_PREPARE",
    "WORKFLOW_TYPE",
    "ProfileCaptureUsageError",
    "build_profile_capture_campaign_spec",
    "make_profile_capture_executor",
    "parse_profile_capture_spec",
    "resume_profile_capture",
    "run_profile_capture",
)


class ProfileCaptureUsageError(MindieCoreError, ValueError):
    """Fail-fast usage error (exit 2) for invalid profile-capture specs or missing mode inputs."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "INVALID_PROFILE_CAPTURE_SPEC",
        remediation: str = "",
    ) -> None:
        MindieCoreError.__init__(
            self,
            message,
            error_code=error_code,
            remediation=remediation,
            reportable=False,
            exit_code=ExitCode.USAGE_ERROR,
            effect_state=EffectState.NOT_APPLIED,
            retryable=False,
        )

WORKFLOW_TYPE: WorkflowType = WorkflowType.PROFILE_CAPTURE
PROFILE_CAPTURE_SPEC_SCHEMA: str = "mindie-profile-capture-spec/1"
CAPTURE_MODES: tuple[str, ...] = (
    "msprof",
    "framework_torch_npu",
    "cann9_mspti_fast",
    "cann9_aclprof_deep",
    "online_http",
)
_MODE_ALIASES: Mapping[str, str] = {
    "msprof": "msprof",
    "offline_msprof": "msprof",
    "framework_torch_npu": "framework_torch_npu",
    "torch_npu": "framework_torch_npu",
    "cann9_mspti_fast": "cann9_mspti_fast",
    "mspti": "cann9_mspti_fast",
    "cann9_aclprof_deep": "cann9_aclprof_deep",
    "aclprof": "cann9_aclprof_deep",
    "online_http": "online_http",
    "http": "online_http",
}

STAGE_PREFLIGHT: str = "S0_PREFLIGHT_ENV"
STAGE_PREPARE: str = "S1_PREPARE_AND_LEASE"
STAGE_CAPTURE: str = "S2_CAPTURE_MATRIX"
STAGE_COLLECT: str = "S3_COLLECT_EVIDENCE"
STAGE_ANALYZE: str = "S4_ANALYZE_AND_SUMMARIZE"

_OOM_ERROR_RE = re.compile(
    r"(?:ACL_ERROR_RT_MEMORY_ALLOCATION|(?:NPU|HBM|Ascend(?: NPU)?) out of memory|"
    r"(?:aclrtMalloc|rtMalloc)[^\n]*(?:failed|out of memory)|"
    r"out of memory[^\n]*(?:NPU|HBM|Ascend))",
    re.IGNORECASE,
)
_DEVICE_OOM_ERROR_CODES = frozenset({"NPU_OOM", "HBM_OOM", "ACL_OOM", "ACL_ERROR_RT_MEMORY_ALLOCATION"})
_CANN9_TERMINAL_NOTE_PREFIXES: tuple[str, ...] = (
    "worker_slot_exhausted",
    "no_npu_workers",
    "mspti_operator_table_overflow",
    "mspti_interval_overflow",
)
_CANN9_RETRYABLE_NOTE_PREFIXES: tuple[str, ...] = (
    "warmup_timeout",
    "capture_timeout",
    "process_drain_timeout",
    "incomplete_capture_window",
    "incomplete_worker_count",
    "mspti_records_dropped",
    "empty_mspti_capture_window",
    "worker_error",
    "msprof",
    "gear2_",
)
_PLACEHOLDER_RE = re.compile(
    r"\{(batch_size|batch|concurrency|prompt_len|decode_len|seq_len|seq|tp|ep|dp|output_dir|unit_id)\}"
)
_DEFAULT_TIMEOUTS: Mapping[str, float] = {
    "prep_s": 30.0,
    "warmup_s": 120.0,
    "capture_s": 60.0,
    "export_s": 90.0,
    "analyze_s": 60.0,
    "cleanup_grace_s": 15.0,
}


def _load_spec_source(spec: Mapping[str, Any] | Path | str | None) -> dict[str, Any]:
    if spec is None:
        return {}
    if isinstance(spec, Mapping):
        return dict(spec)
    if isinstance(spec, Path):
        return _read_spec_file(spec)
    if isinstance(spec, str):
        stripped = spec.strip()
        if not stripped:
            return {}
        if stripped.startswith("{"):
            parsed = json.loads(stripped)
            if not isinstance(parsed, Mapping):
                raise ValueError("Inline JSON profile-capture spec must be a JSON object")
            return dict(parsed)
        return _read_spec_file(Path(stripped))
    raise TypeError(f"Unsupported profile-capture spec type: {type(spec).__name__}")


def _read_spec_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Profile-capture spec file not found: {path}")
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".json":
        parsed = json.loads(text)
    else:
        import yaml

        parsed = yaml.safe_load(text)
    if parsed is None:
        return {}
    if not isinstance(parsed, Mapping):
        raise ValueError(f"Profile-capture spec file must contain a mapping: {path}")
    return dict(parsed)


def _positive_int(value: Any, *, field_name: str, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"{field_name} must be a positive integer, got {value!r}")
    parsed = int(value)
    if parsed < 1:
        raise ValueError(f"{field_name} must be >= 1, got {parsed}")
    return parsed


def _nonneg_int(value: Any, *, field_name: str, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"{field_name} must be an integer >= 0, got {value!r}")
    parsed = int(value)
    if parsed < 0:
        raise ValueError(f"{field_name} must be >= 0, got {parsed}")
    return parsed


def _finite_nonneg_float(value: Any, *, field_name: str, default: float) -> float:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"{field_name} must be a finite number >= 0, got {value!r}")
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0.0:
        raise ValueError(f"{field_name} must be finite >= 0, got {value!r}")
    return parsed


def _parse_int_list(raw: Any, *, field_name: str) -> list[int]:
    if raw is None:
        return []
    if isinstance(raw, str):
        parts = [tok.strip() for tok in raw.split(",") if tok.strip()]
        return [_positive_int(tok, field_name=field_name, default=1) for tok in parts]
    if isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        return [_positive_int(tok, field_name=field_name, default=1) for tok in raw]
    if isinstance(raw, int) and not isinstance(raw, bool):
        return [_positive_int(raw, field_name=field_name, default=1)]
    raise ValueError(f"{field_name} must be a sequence or comma-separated list of ints, got {raw!r}")


_LOGGER = logging.getLogger(__name__)
_WIN_PATH_TOKEN_RE = re.compile(r"(?:[A-Za-z]:\\|\\\\[^\\\s]+\\)")
_USABLE_TRACE_SUFFIXES: frozenset[str] = frozenset(
    {".csv", ".db", ".sqlite", ".sqlite3", ".json", ".jsonl", ".gz", ".bin", ".pb", ".dat"}
)
_WORKFLOW_INTERNAL_FILES: frozenset[str] = frozenset(
    {
        "capture_receipt.json",
        "scene.json",
        "http_control_receipt.json",
        "preflight_receipt.json",
        "prepare_receipt.json",
        "evidence_index.json",
    }
)


def _strip_matching_quotes(token: str) -> str:
    if len(token) >= 2 and token[0] == token[-1] and token[0] in ('"', "'"):
        return token[1:-1]
    return token


def _decode_process_output(data: bytes) -> str:
    """Decode child process stdout/stderr with UTF-8 -> locale/GB18030/GBK fallback."""
    if not data:
        return ""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    candidates: list[str] = []
    pref = locale.getpreferredencoding(False)
    if pref and pref.lower() not in ("utf-8", "utf8"):
        candidates.append(pref)
    for enc in ("gb18030", "gbk"):
        if enc not in [c.lower() for c in candidates]:
            candidates.append(enc)
    for enc in candidates:
        try:
            return data.decode(enc)
        except (LookupError, UnicodeDecodeError):
            continue
    return data.decode("utf-8", errors="replace")


def _parse_command_tokens(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return []
        use_non_posix = os.name == "nt" or bool(_WIN_PATH_TOKEN_RE.search(stripped))
        if use_non_posix:
            return [_strip_matching_quotes(tok) for tok in shlex.split(stripped, posix=False)]
        return shlex.split(stripped, posix=True)
    if isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        return [str(tok) for tok in raw if str(tok)]
    raise ValueError(f"command must be a string or sequence of tokens, got {type(raw).__name__}")


def _normalize_shape_entry(raw: Any, *, default_tp: int) -> dict[str, Any]:
    if isinstance(raw, str):
        parts = raw.lower().replace("*", "x").split("x")
        if len(parts) != 2:
            raise ValueError(f"Shape string must be '<batch>x<seq>', got {raw!r}")
        batch = _positive_int(parts[0], field_name="batch", default=1)
        seq = _positive_int(parts[1], field_name="seq", default=1024)
        entry: dict[str, Any] = {"batch": batch, "seq": seq}
    elif isinstance(raw, Mapping):
        entry = dict(raw)
    else:
        raise ValueError(f"Each shape entry must be a mapping or '<batch>x<seq>', got {raw!r}")

    has_batch = "batch_size" in entry or "batch" in entry
    conc_raw = entry.get("concurrency")
    conc = _positive_int(conc_raw, field_name="concurrency", default=1) if conc_raw is not None else None
    if has_batch:
        batch_val = _positive_int(
            entry.get("batch_size") if entry.get("batch_size") is not None else entry.get("batch"),
            field_name="batch_size",
            default=1,
        )
        eff_conc = conc if conc is not None else batch_val
    elif conc is not None:
        batch_val = conc
        eff_conc = conc
    else:
        batch_val = 1
        eff_conc = 1

    has_seq = entry.get("seq") is not None or entry.get("seq_len") is not None
    if has_seq:
        seq_val = _positive_int(
            entry.get("seq_len") if entry.get("seq_len") is not None else entry.get("seq"),
            field_name="seq_len",
            default=1024,
        )
        prompt_len = _nonneg_int(entry.get("prompt_len"), field_name="prompt_len", default=seq_val)
        decode_len = _nonneg_int(entry.get("decode_len"), field_name="decode_len", default=0)
    else:
        prompt_len = _positive_int(entry.get("prompt_len"), field_name="prompt_len", default=1024)
        decode_len = _nonneg_int(entry.get("decode_len"), field_name="decode_len", default=128)
        seq_val = prompt_len + decode_len

    tp = _positive_int(entry.get("tp"), field_name="tp", default=default_tp)
    ep = _positive_int(entry.get("ep"), field_name="ep", default=1)
    dp = _positive_int(entry.get("dp"), field_name="dp", default=1)
    model = str(entry.get("model") or "default").strip() or "default"
    raw_dtype = entry.get("dtype")
    if raw_dtype is None:
        dtype = "unspecified"
    elif isinstance(raw_dtype, str) and raw_dtype.strip():
        dtype = raw_dtype.strip().lower()
    else:
        raise ProfileCaptureUsageError(
            f"Shape entry 'dtype' must be a non-empty string when provided, got {raw_dtype!r}.",
            error_code="INVALID_ARGUMENTS",
        )
    aclgraph_mode = str(entry.get("aclgraph_mode") or "default").strip().lower() or "default"
    topo_key = f"tp{tp}_ep{ep}_dp{dp}_{model}_{dtype}_{aclgraph_mode}"

    return {
        "batch_size": batch_val,
        "concurrency": eff_conc,
        "prompt_len": prompt_len,
        "decode_len": decode_len,
        "seq_len": seq_val,
        "tp": tp,
        "ep": ep,
        "dp": dp,
        "model": model,
        "dtype": dtype,
        "aclgraph_mode": aclgraph_mode,
        "topo_key": topo_key,
    }


def _expand_cartesian_matrix(matrix_cfg: Mapping[str, Any], *, default_tp: int) -> list[dict[str, Any]]:
    prompts = _parse_int_list(matrix_cfg.get("prompt_len"), field_name="matrix.prompt_len") or [1024]
    decodes = _parse_int_list(matrix_cfg.get("decode_len"), field_name="matrix.decode_len") or [128]
    batches = _parse_int_list(matrix_cfg.get("batch_size"), field_name="matrix.batch_size")
    concs = _parse_int_list(matrix_cfg.get("concurrency"), field_name="matrix.concurrency")
    tps = _parse_int_list(matrix_cfg.get("tp"), field_name="matrix.tp") or [default_tp]
    eps = _parse_int_list(matrix_cfg.get("ep"), field_name="matrix.ep") or [1]
    dps = _parse_int_list(matrix_cfg.get("dp"), field_name="matrix.dp") or [1]

    if not batches and not concs:
        bc_pairs: list[tuple[int, int]] = [(1, 1)]
    elif not batches:
        bc_pairs = [(c, c) for c in concs]
    elif not concs:
        bc_pairs = [(b, b) for b in batches]
    else:
        bc_pairs = list(itertools.product(batches, concs))

    return [
        _normalize_shape_entry(
            {
                "prompt_len": p,
                "decode_len": d,
                "batch_size": b,
                "concurrency": c,
                "tp": tp,
                "ep": ep,
                "dp": dp,
            },
            default_tp=default_tp,
        )
        for p, d, (b, c), tp, ep, dp in itertools.product(prompts, decodes, bc_pairs, tps, eps, dps)
    ]


def _expand_matrix_cells(
    *,
    shapes: Any,
    concurrency_grid: Any,
    matrix_cfg: Mapping[str, Any],
    default_tp: int,
) -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = []
    conc_list = _parse_int_list(concurrency_grid, field_name="concurrency_grid")

    if shapes is not None:
        if isinstance(shapes, str):
            raw_shapes: Sequence[Any] = [tok.strip() for tok in shapes.split(",") if tok.strip()]
        elif isinstance(shapes, Sequence) and not isinstance(shapes, (bytes, bytearray)):
            raw_shapes = shapes
        else:
            raise ValueError(f"shapes must be a sequence or comma-separated string, got {shapes!r}")

        for item in raw_shapes:
            if conc_list and isinstance(item, Mapping) and "concurrency" not in item:
                for c_val in conc_list:
                    cells.append(_normalize_shape_entry({**item, "concurrency": c_val}, default_tp=default_tp))
                continue
            cells.append(_normalize_shape_entry(item, default_tp=default_tp))
    elif conc_list:
        prompt_default = _positive_int(matrix_cfg.get("prompt_len_default"), field_name="prompt_len", default=1024)
        decode_default = _nonneg_int(matrix_cfg.get("decode_len_default"), field_name="decode_len", default=128)
        for c_val in conc_list:
            cells.append(
                _normalize_shape_entry(
                    {
                        "batch_size": c_val,
                        "concurrency": c_val,
                        "prompt_len": prompt_default,
                        "decode_len": decode_default,
                        "tp": default_tp,
                    },
                    default_tp=default_tp,
                )
            )
    elif matrix_cfg:
        m_mode = str(matrix_cfg.get("mode") or "cartesian").strip().lower()
        if m_mode == "explicit" or matrix_cfg.get("explicit"):
            explicit_list = matrix_cfg.get("explicit") or ()
            if not isinstance(explicit_list, Sequence) or isinstance(explicit_list, (str, bytes)):
                raise ValueError("matrix.explicit must be a list of shape mappings")
            cells.extend(_normalize_shape_entry(item, default_tp=default_tp) for item in explicit_list)
        else:
            cells.extend(_expand_cartesian_matrix(matrix_cfg, default_tp=default_tp))

    if not cells:
        cells.append(
            _normalize_shape_entry(
                {"batch_size": 1, "prompt_len": 1024, "decode_len": 128, "tp": default_tp},
                default_tp=default_tp,
            )
        )

    # Deduplicate and sort strictly ascending by (topo_key, batch_size, seq_len, concurrency)
    # so monotone OOM dominance pruning maximizes skipped dominating points.
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for cell in sorted(
        cells,
        key=lambda c: (
            c["topo_key"],
            c["batch_size"],
            c["seq_len"],
            c["concurrency"],
            c["prompt_len"],
            c["decode_len"],
        ),
    ):
        sig = (
            cell["topo_key"],
            cell["batch_size"],
            cell["seq_len"],
            cell["concurrency"],
            cell["prompt_len"],
            cell["decode_len"],
        )
        if sig in seen:
            continue
        seen.add(sig)
        deduped.append(cell)
    return deduped


def parse_profile_capture_spec(
    spec: Mapping[str, Any] | Path | str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """[Cohesive-Pipeline] Parse & normalize YAML/JSON spec or mapping + CLI overrides."""
    raw = _load_spec_source(spec)
    overrides = {k: v for k, v in kwargs.items() if v is not None}

    raw_schema = overrides.get("schema") or raw.get("schema") or PROFILE_CAPTURE_SPEC_SCHEMA
    if str(raw_schema) != PROFILE_CAPTURE_SPEC_SCHEMA:
        raise ValueError(
            f"Unsupported profile-capture schema {raw_schema!r}; expected {PROFILE_CAPTURE_SPEC_SCHEMA!r}"
        )

    target_cfg = dict(raw.get("target")) if isinstance(raw.get("target"), Mapping) else {}
    capture_cfg = dict(raw.get("capture")) if isinstance(raw.get("capture"), Mapping) else {}
    matrix_cfg = dict(raw.get("matrix")) if isinstance(raw.get("matrix"), Mapping) else {}
    timeouts_cfg = dict(raw.get("timeouts")) if isinstance(raw.get("timeouts"), Mapping) else {}
    guards_cfg = dict(raw.get("guards")) if isinstance(raw.get("guards"), Mapping) else {}
    analysis_cfg = dict(raw.get("analysis")) if isinstance(raw.get("analysis"), Mapping) else {}

    raw_mode = (
        overrides.get("mode")
        or capture_cfg.get("mode")
        or raw.get("mode")
        or "msprof"
    )
    mode = _MODE_ALIASES.get(str(raw_mode).strip().lower())
    if mode is None:
        raise ValueError(
            f"Unsupported capture mode {raw_mode!r}; expected one of {CAPTURE_MODES}"
        )

    requested_host = (
        overrides.get("host")
        or overrides.get("target")
        or target_cfg.get("host")
        or raw.get("host")
        or (None if isinstance(raw.get("target"), Mapping) else raw.get("target"))
    )
    host = resolve_task_target(str(requested_host).strip() if requested_host is not None else None) or "local"

    cards = _positive_int(
        overrides.get("cards") if "cards" in overrides else (target_cfg.get("cards") or raw.get("cards")),
        field_name="cards",
        default=1,
    )
    raw_devices = overrides.get("devices") if "devices" in overrides else (target_cfg.get("devices") or raw.get("devices"))
    devices = [_nonneg_int(d, field_name="devices", default=0) for d in raw_devices] if raw_devices else None

    default_fw = "vllm" if mode == "online_http" else "torch_npu"
    framework = str(
        overrides.get("framework")
        or capture_cfg.get("framework")
        or raw.get("framework")
        or default_fw
    ).strip() or default_fw

    raw_command = (
        overrides.get("command")
        if "command" in overrides
        else (
            raw.get("command")
            or capture_cfg.get("workload_command_template")
            or capture_cfg.get("command")
        )
    )
    command = _parse_command_tokens(raw_command)

    http_cfg = dict(capture_cfg.get("online_http")) if isinstance(capture_cfg.get("online_http"), Mapping) else {}
    if isinstance(raw.get("online_http"), Mapping):
        http_cfg.update(raw["online_http"])
    endpoint_raw = (
        overrides.get("endpoint")
        if "endpoint" in overrides
        else (raw.get("endpoint") or http_cfg.get("endpoint"))
    )
    endpoint = str(endpoint_raw).strip() if endpoint_raw is not None and str(endpoint_raw).strip() else None
    if endpoint is not None:
        parsed_ep = urllib.parse.urlsplit(endpoint)
        if parsed_ep.scheme not in ("http", "https") or not parsed_ep.hostname:
            raise ValueError(f"Invalid HTTP endpoint URL: {endpoint!r}")
        http_cfg["endpoint"] = endpoint

    if "profiler_config_json" in overrides:
        http_cfg["profiler_config_json"] = str(overrides["profiler_config_json"])

    raw_out = (
        overrides.get("output_dir")
        or overrides.get("profile_dir")
        or raw.get("output_dir")
        or raw.get("profile_dir")
    )
    if raw_out is not None and str(raw_out).strip():
        output_dir = str(raw_out).strip()
        output_dir_explicit = bool(raw.get("output_dir_explicit", True))
    else:
        output_dir = ""
        output_dir_explicit = False

    # Timeouts with strict Principle 10 invariant: outer >= sum(inner) + cleanup_grace
    if isinstance(overrides.get("timeouts"), Mapping):
        timeouts_cfg.update(overrides["timeouts"])
    for key in ("prep_s", "warmup_s", "capture_s", "export_s", "analyze_s", "cleanup_grace_s", "outer_timeout_s"):
        if key in overrides:
            timeouts_cfg[key] = overrides[key]

    timeouts: dict[str, float] = {
        k: _finite_nonneg_float(timeouts_cfg.get(k), field_name=f"timeouts.{k}", default=default_val)
        for k, default_val in _DEFAULT_TIMEOUTS.items()
    }
    inner_budgets = (
        timeouts["prep_s"],
        timeouts["warmup_s"],
        timeouts["capture_s"],
        timeouts["export_s"],
        timeouts["analyze_s"],
    )
    if timeouts_cfg.get("outer_timeout_s") is not None:
        outer_s = _finite_nonneg_float(
            timeouts_cfg.get("outer_timeout_s"),
            field_name="timeouts.outer_timeout_s",
            default=0.0,
        )
        Deadline.assert_budget_invariant(
            outer_s,
            inner_budgets,
            cleanup_grace_s=timeouts["cleanup_grace_s"],
        )
        timeouts["outer_timeout_s"] = outer_s
    else:
        timeouts["outer_timeout_s"] = sum(inner_budgets) + timeouts["cleanup_grace_s"]

    # Guards & thermal check
    if isinstance(overrides.get("guards"), Mapping):
        guards_cfg.update(overrides["guards"])
    if "thermal_guard" in overrides:
        thermal_guard = bool(overrides["thermal_guard"])
    elif "thermal_guard" in raw:
        thermal_guard = bool(raw["thermal_guard"])
    elif "thermal_check" in guards_cfg:
        thermal_guard = bool(guards_cfg["thermal_check"])
    else:
        thermal_guard = True

    guards = {
        "thermal_check": thermal_guard,
        "max_temp_c": _finite_nonneg_float(guards_cfg.get("max_temp_c"), field_name="guards.max_temp_c", default=85.0),
        "max_clock_drift_pct": _finite_nonneg_float(
            guards_cfg.get("max_clock_drift_pct"), field_name="guards.max_clock_drift_pct", default=5.0
        ),
        "strict_steady_state": bool(guards_cfg.get("strict_steady_state", True)),
        "hbm_idle_floor_mb": _nonneg_int(
            guards_cfg.get("hbm_idle_floor_mb"), field_name="guards.hbm_idle_floor_mb", default=4096
        ),
    }

    # Analysis options
    if isinstance(overrides.get("analysis"), Mapping):
        analysis_cfg.update(overrides["analysis"])
    if "analyze" in overrides:
        analyze_enabled = bool(overrides["analyze"])
    elif "analyze" in raw:
        analyze_enabled = bool(raw["analyze"])
    elif "enabled" in analysis_cfg:
        analyze_enabled = bool(analysis_cfg["enabled"])
    else:
        analyze_enabled = True

    analysis = {
        "enabled": analyze_enabled,
        "in_place_remote": bool(analysis_cfg.get("in_place_remote", host != "local")),
        "auto_step": bool(analysis_cfg.get("auto_step", True)),
        "full_range": bool(analysis_cfg.get("full_range", False)),
        "step_window": str(analysis_cfg["step_window"]) if analysis_cfg.get("step_window") else None,
        "source": str(analysis_cfg.get("source") or "auto"),
        "top_n": _positive_int(analysis_cfg.get("top_n"), field_name="analysis.top_n", default=12),
        "group_by": str(analysis_cfg.get("group_by") or "variant"),
    }

    if "lease_required" in overrides:
        lease_required = bool(overrides["lease_required"])
    elif "lease_required" in raw:
        lease_required = bool(raw["lease_required"])
    elif "lease_required" in target_cfg:
        lease_required = bool(target_cfg["lease_required"])
    else:
        lease_required = host != "local"

    shapes_in = overrides.get("shapes") if "shapes" in overrides else raw.get("shapes")
    conc_in = overrides.get("concurrency_grid") if "concurrency_grid" in overrides else raw.get("concurrency_grid")
    if (
        shapes_in is None
        and conc_in is None
        and not matrix_cfg
        and isinstance(raw.get("matrix_cells"), Sequence)
        and not isinstance(raw.get("matrix_cells"), (str, bytes))
        and raw.get("matrix_cells")
    ):
        shapes_in = raw["matrix_cells"]
    matrix_cells = _expand_matrix_cells(
        shapes=shapes_in,
        concurrency_grid=conc_in,
        matrix_cfg=matrix_cfg,
        default_tp=cards,
    )

    oom_prune = bool(
        overrides.get(
            "oom_prune",
            raw.get("oom_prune", matrix_cfg.get("oom_prune", True)),
        )
    )
    max_failures = _positive_int(
        overrides.get("max_failures") if "max_failures" in overrides else raw.get("max_failures"),
        field_name="max_failures",
        default=3,
    )
    max_retries = _nonneg_int(
        overrides.get("max_retries") if "max_retries" in overrides else raw.get("max_retries"),
        field_name="max_retries",
        default=2,
    )

    msprof_cfg = dict(capture_cfg.get("msprof")) if isinstance(capture_cfg.get("msprof"), Mapping) else {}
    if isinstance(raw.get("msprof"), Mapping):
        msprof_cfg.update(raw["msprof"])

    native_cfg = dict(capture_cfg.get("native_cann9")) if isinstance(capture_cfg.get("native_cann9"), Mapping) else {}
    if isinstance(raw.get("native_cann9"), Mapping):
        native_cfg.update(raw["native_cann9"])
    if "attach_session_id" in overrides:
        native_cfg["attach_session_id"] = str(overrides["attach_session_id"])

    fw_cfg = dict(capture_cfg.get("framework_torch_npu")) if isinstance(capture_cfg.get("framework_torch_npu"), Mapping) else {}
    if isinstance(raw.get("framework_torch_npu"), Mapping):
        fw_cfg.update(raw["framework_torch_npu"])

    # Validate mode-specific required inputs BEFORE campaign setup (including --dry-run!).
    if mode == "online_http":
        for field, parse in (("delay_iterations", _nonneg_int), ("max_iterations", _positive_int)):
            if http_cfg.get(field) is not None:
                http_cfg[field] = parse(http_cfg[field], field_name=f"capture.online_http.{field}", default=1)
        http_cfg["duration_s"] = _finite_nonneg_float(
            http_cfg.get("duration_s", http_cfg.get("window_s")),
            field_name="capture.online_http.duration_s", default=timeouts["capture_s"],
        )
        if http_cfg["duration_s"] <= 0 or http_cfg["duration_s"] > timeouts["capture_s"]:
            raise ValueError("online HTTP duration must be positive and within timeouts.capture_s")
        if not endpoint:
            raise ProfileCaptureUsageError(
                "Capture mode 'online_http' requires an explicit --endpoint URL "
                "(e.g. --endpoint http://127.0.0.1:8000).",
                error_code="MISSING_HTTP_ENDPOINT",
                remediation="Pass --endpoint http://<host>:<port> or set capture.online_http.endpoint in the spec.",
            )
    elif mode in ("msprof", "framework_torch_npu"):
        if not command:
            raise ProfileCaptureUsageError(
                f"Capture mode {mode!r} requires a non-empty --command workload command.",
                error_code="MISSING_CAPTURE_COMMAND",
                remediation="Pass --command '<workload command>' or set capture.workload_command_template in the spec.",
            )
    elif mode in ("cann9_mspti_fast", "cann9_aclprof_deep"):
        attach_id = str(native_cfg.get("attach_session_id") or "").strip()
        if not command and not attach_id:
            raise ProfileCaptureUsageError(
                f"Capture mode {mode!r} requires a non-empty --command workload command "
                "or native_cann9.attach_session_id.",
                error_code="MISSING_CAPTURE_COMMAND",
                remediation="Pass --command '<workload command>' or configure native_cann9.attach_session_id.",
            )

    env_fp_id = str(overrides.get("env_fingerprint_id") or raw.get("env_fingerprint_id") or "").strip()
    if not env_fp_id:
        fp_info = profiler_bridge.compute_workflow_env_fingerprint(
            sku=str(overrides.get("sku") or target_cfg.get("sku") or raw.get("sku") or "unknown"),
            cann_version=str(overrides.get("cann_version") or target_cfg.get("cann_version") or raw.get("cann_version") or "unknown"),
            framework_name=framework,
        )
        env_fp_id = str(fp_info["env_fingerprint_id"])

    campaign_id_raw = overrides.get("campaign_id") or raw.get("campaign_id")
    campaign_id = str(campaign_id_raw).strip() if campaign_id_raw else None
    exp_id_raw = overrides.get("exp_id") or raw.get("exp_id")
    exp_id = str(exp_id_raw).strip() if exp_id_raw else None

    return {
        "schema": PROFILE_CAPTURE_SPEC_SCHEMA,
        "campaign_id": campaign_id,
        "campaign_name": str(overrides.get("campaign_name") or raw.get("campaign_name") or f"profile_capture_{mode}"),
        "exp_id": exp_id,
        "env_fingerprint_id": env_fp_id,
        "mode": mode,
        "host": host,
        "cards": cards,
        "devices": devices,
        "framework": framework,
        "command": command,
        "endpoint": endpoint,
        "output_dir": output_dir,
        "output_dir_explicit": output_dir_explicit,
        "matrix_cells": matrix_cells,
        "oom_prune": oom_prune,
        "analyze": analyze_enabled,
        "analysis": analysis,
        "thermal_guard": thermal_guard,
        "guards": guards,
        "lease_required": lease_required,
        "lease_ttl_s": _finite_nonneg_float(
            overrides.get("lease_ttl_s") if "lease_ttl_s" in overrides else target_cfg.get("lease_ttl_s"),
            field_name="lease_ttl_s",
            default=120.0,
        ),
        "lease_wait_s": _finite_nonneg_float(
            overrides.get("lease_wait_s") if "lease_wait_s" in overrides else target_cfg.get("lease_wait_s"),
            field_name="lease_wait_s",
            default=300.0,
        ),
        "timeouts": timeouts,
        "max_failures": max_failures,
        "max_retries": max_retries,
        "msprof": msprof_cfg,
        "native_cann9": native_cfg,
        "framework_torch_npu": fw_cfg,
        "online_http": http_cfg,
    }


def build_profile_capture_campaign_spec(
    spec: Mapping[str, Any] | Path | str | None = None,
    **kwargs: Any,
) -> CampaignSpec:
    """[Cohesive-Pipeline] Build deterministic 5-stage `CampaignSpec` with monotone OOM dominance keys."""
    parsed = parse_profile_capture_spec(spec, **kwargs)
    host = parsed["host"]
    timeouts = parsed["timeouts"]
    outer_s = float(timeouts["outer_timeout_s"])
    grace_s = float(timeouts["cleanup_grace_s"])
    cells: list[dict[str, Any]] = list(parsed["matrix_cells"])

    stages = (
        StageSpec(
            stage_id=STAGE_PREFLIGHT,
            stage_order=0,
            depends_on=(),
            description="Validate capture spec, probe environment fingerprint, and verify preflight guards.",
        ),
        StageSpec(
            stage_id=STAGE_PREPARE,
            stage_order=1,
            depends_on=(STAGE_PREFLIGHT,),
            description="Acquire HostQueue lease (if required) and validate capture runtime readiness.",
        ),
        StageSpec(
            stage_id=STAGE_CAPTURE,
            stage_order=2,
            depends_on=(STAGE_PREPARE,),
            description="Execute multi-shape/concurrency capture matrix with monotone OOM dominance pruning.",
        ),
        StageSpec(
            stage_id=STAGE_COLLECT,
            stage_order=3,
            depends_on=(STAGE_CAPTURE,),
            description="Validate captured traces, quarantine corrupt artifacts, and index evidence.",
        ),
        StageSpec(
            stage_id=STAGE_ANALYZE,
            stage_order=4,
            depends_on=(STAGE_COLLECT,),
            description="Run Zero-Raw-Pull in-place profile analysis and emit < 64 KiB anomaly rollup.",
        ),
    )

    units: list[WorkUnitSpec] = [
        WorkUnitSpec(
            unit_id="preflight_env",
            stage_id=STAGE_PREFLIGHT,
            unit_order=0,
            params={
                "mode": parsed["mode"],
                "host": host,
                "cards": parsed["cards"],
                "framework": parsed["framework"],
                "thermal_guard": parsed["thermal_guard"],
            },
            upstream_unit_ids=(),
            max_retries=1,
            target_host=host,
            outer_timeout_s=max(10.0, float(timeouts["prep_s"]) + grace_s),
            cleanup_grace_s=grace_s,
        ),
        WorkUnitSpec(
            unit_id="prepare_and_lease",
            stage_id=STAGE_PREPARE,
            unit_order=0,
            params={
                "mode": parsed["mode"],
                "host": host,
                "cards": parsed["cards"],
                "lease_required": parsed["lease_required"],
                "endpoint": parsed["endpoint"],
            },
            upstream_unit_ids=("preflight_env",),
            max_retries=1,
            target_host=host,
            outer_timeout_s=max(10.0, float(timeouts["prep_s"]) + grace_s),
            cleanup_grace_s=grace_s,
        ),
    ]

    for idx, cell in enumerate(cells):
        unit_id = f"capture_{idx:03d}"
        if parsed.get("output_dir_explicit") and parsed["output_dir"]:
            cell_out = (
                parsed["output_dir"]
                if len(cells) == 1
                else str(Path(parsed["output_dir"]) / unit_id)
            )
        else:
            cell_out = ""
        dom_key = (str(cell["topo_key"]), int(cell["batch_size"]), int(cell["seq_len"]))
        cell_params = {
            **cell,
            "cell_index": idx,
            "mode": parsed["mode"],
            "cell_output_dir": cell_out,
            "command": parsed["command"],
            "endpoint": parsed["endpoint"],
        }
        units.append(
            WorkUnitSpec(
                unit_id=unit_id,
                stage_id=STAGE_CAPTURE,
                unit_order=idx,
                params=cell_params,
                oom_dominance_key=dom_key,
                upstream_unit_ids=("prepare_and_lease",),
                max_retries=int(parsed["max_retries"]),
                target_host=host,
                outer_timeout_s=max(1.0, outer_s),
                cleanup_grace_s=grace_s,
            )
        )

    # S3 & S4 depend on prepare_and_lease and run strictly after S2 (stage_order 3 & 4 > 2),
    # ensuring succeeded matrix points are still collected & analyzed even when larger cells OOM.
    units.append(
        WorkUnitSpec(
            unit_id="collect_evidence",
            stage_id=STAGE_COLLECT,
            unit_order=0,
            params={"cell_count": len(cells), "output_dir": parsed["output_dir"]},
            upstream_unit_ids=("prepare_and_lease",),
            max_retries=1,
            target_host=host,
            outer_timeout_s=max(15.0, float(timeouts["prep_s"]) + grace_s),
            cleanup_grace_s=grace_s,
        )
    )
    units.append(
        WorkUnitSpec(
            unit_id="analyze_and_summarize",
            stage_id=STAGE_ANALYZE,
            unit_order=0,
            params={
                "analyze": parsed["analyze"],
                "analysis": parsed["analysis"],
                "cell_count": len(cells),
            },
            upstream_unit_ids=("collect_evidence",),
            max_retries=1,
            target_host=host,
            outer_timeout_s=max(15.0, float(timeouts["analyze_s"]) + grace_s),
            cleanup_grace_s=grace_s,
        )
    )

    return CampaignSpec(
        workflow_type=WORKFLOW_TYPE,
        units=tuple(units),
        schema_version=PROFILE_CAPTURE_SPEC_SCHEMA,
        campaign_id=parsed["campaign_id"],
        env_fingerprint_id=parsed["env_fingerprint_id"],
        stages=stages,
        metadata={
            "campaign_name": parsed["campaign_name"],
            "mode": parsed["mode"],
            "host": host,
            "profile_capture_spec": parsed,
        },
        exp_id=parsed["exp_id"],
        max_failures=int(parsed["max_failures"]),
        concurrency=1,
        oom_prune_enabled=bool(parsed["oom_prune"]),
    )


def _format_cell_command(tokens: Sequence[str], cell: Mapping[str, Any], *, output_dir: str, unit_id: str) -> list[str]:
    replacements = {
        "batch_size": str(cell.get("batch_size", 1)),
        "batch": str(cell.get("batch_size", 1)),
        "concurrency": str(cell.get("concurrency", cell.get("batch_size", 1))),
        "prompt_len": str(cell.get("prompt_len", 1024)),
        "decode_len": str(cell.get("decode_len", 128)),
        "seq_len": str(cell.get("seq_len", 1152)),
        "seq": str(cell.get("seq_len", 1152)),
        "tp": str(cell.get("tp", 1)),
        "ep": str(cell.get("ep", 1)),
        "dp": str(cell.get("dp", 1)),
        "output_dir": output_dir,
        "unit_id": unit_id,
    }
    return [_PLACEHOLDER_RE.sub(lambda m: replacements[m.group(1)], str(tok)) for tok in tokens]


def _capture_command_plan(
    spec: Mapping[str, Any], cell: Mapping[str, Any], *, output_dir: str, unit_id: str,
) -> dict[str, Any]:
    command = _format_cell_command(spec["command"], cell, output_dir=output_dir, unit_id=unit_id)
    return profiler_bridge.build_capture_command(
        spec["mode"], output_dir=output_dir, command=command or None, endpoint=spec["endpoint"],
        framework=spec["framework"], cards=spec["cards"], devices=spec["devices"],
        msprof_options=spec["msprof"], native_cann9_options=spec["native_cann9"],
        framework_options=spec["framework_torch_npu"], http_options=spec["online_http"],
        timeouts=spec["timeouts"],
    )


def _capture_preflight(
    spec: Mapping[str, Any], *, campaign_id: str | None, check_local: bool,
) -> dict[str, Any]:
    mode, host = spec["mode"], spec["host"]
    output = Path(spec["output_dir"]).expanduser()
    if host == "local":
        occupied = next((path for path in (output, *output.parents) if path.exists()), None)
        if occupied is not None and not occupied.is_dir():
            raise ProfileCaptureUsageError(
                f"Capture output directory is obstructed by {occupied}", error_code="INVALID_CAPTURE_OUTPUT",
            )
    native = spec["native_cann9"]
    if mode in {"cann9_mspti_fast", "cann9_aclprof_deep"}:
        session = native.get("attach_session_id")
        if session and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", session):
            raise ProfileCaptureUsageError("Invalid capture session ID", error_code="INVALID_CAPTURE_SESSION")
        for key in ("target_capture_steps", "min_warmup_steps", "steady_window_steps"):
            if key in native:
                _positive_int(native[key], field_name=key, default=1)
        workers = _positive_int(native.get("expected_workers"), field_name="expected_workers", default=spec["cards"])
        if workers > 32:
            raise ProfileCaptureUsageError("expected_workers must be in 1..32", error_code="INVALID_CAPTURE_WORKERS")
        for key in ("max_cv_pct", "lock_timeout_s"):
            if key in native:
                _finite_nonneg_float(native[key], field_name=key, default=0.0)
    plans = [
        _capture_command_plan(spec, cell, output_dir=str(output), unit_id="preview")
        for cell in spec["matrix_cells"]
    ]
    deferred = ["device_health", "cann_runtime", "capture_evidence"]
    if host != "local" or not check_local:
        deferred.append("workload_executable")
    else:
        for cell in spec["matrix_cells"]:
            argv = _format_cell_command(spec["command"], cell, output_dir=str(output), unit_id="preview")
            if argv and shutil.which(os.path.expanduser(argv[0])) is None:
                raise ProfileCaptureUsageError(
                    f"Capture executable is unavailable on the local target: {argv[0]}",
                    error_code="CAPTURE_EXECUTABLE_NOT_FOUND",
                )
            for flag in ("--model", "--model-path"):
                model = next((value.split("=", 1)[1] for value in argv if value.startswith(f"{flag}=")), None)
                if flag in argv:
                    index = argv.index(flag) + 1
                    model = argv[index] if index < len(argv) else ""
                if model is not None and (not model or model.startswith(("/", ".", "~"))):
                    validate_workflow_model_target(model)
    if mode == "msprof":
        deferred.append("msprof_runtime")
    return {
        "schema": "mindie-profile-preflight/1", "campaign_id": campaign_id, "mode": mode,
        "backend": plans[0]["mode"], "host": host, "cards": spec["cards"], "devices": spec["devices"],
        "outer_timeout_s": plans[0]["outer_timeout_s"], "submission": "not_sent",
        "expected_artifacts": ["preflight_receipt.json", "capture_receipt", "profile_capture_rollup.json"],
        "deferred_live_checks": deferred,
    }


def _is_oom_failure(raw: Mapping[str, Any]) -> bool:
    status = str(raw.get("status") or raw.get("outcome") or "").lower()
    code = raw.get("exit_code", raw.get("process_exit_code"))
    failed = status in {"failed", "error", "oom"} or (
        not status and isinstance(code, int) and not isinstance(code, bool) and code != 0
    )
    if not failed:
        return False
    if str(raw.get("error_code") or "").upper() in _DEVICE_OOM_ERROR_CODES:
        return True
    combined = "\n".join(str(raw.get(key) or "") for key in (
        "stderr", "stderr_tail", "process_stderr_tail", "error_message", "message", "error_reason",
    ))
    return bool(_OOM_ERROR_RE.search(combined))


def _check_thermal_violation(raw: Mapping[str, Any], guards: Mapping[str, Any]) -> str | None:
    if not guards.get("thermal_check", True):
        return None
    if raw.get("thermal_valid") is False or raw.get("throttling_detected") is True:
        return "thermal_guard_reported_throttling"
    temp_c = raw.get("temp_c")
    max_temp = float(guards.get("max_temp_c", 85.0))
    if isinstance(temp_c, (int, float)) and not isinstance(temp_c, bool) and float(temp_c) >= max_temp:
        return f"temp_c={float(temp_c):.1f}>=max_temp_c={max_temp:.1f}"
    drift = raw.get("clock_drift_pct")
    max_drift = float(guards.get("max_clock_drift_pct", 5.0))
    if isinstance(drift, (int, float)) and not isinstance(drift, bool) and abs(float(drift)) > max_drift:
        return f"clock_drift_pct={float(drift):.2f}>max_clock_drift_pct={max_drift:.1f}"
    return None


def _classify_cann9_notes(notes: Sequence[Any]) -> tuple[UnitState, FailureClass, str] | None:
    for item in notes:
        text = str(item or "").strip()
        if any(text.startswith(prefix) for prefix in _CANN9_TERMINAL_NOTE_PREFIXES):
            return UnitState.FAILED_TERMINAL, FailureClass.TERMINAL_ABI, f"cann9_terminal_note:{text[:120]}"
        if any(text.startswith(prefix) for prefix in _CANN9_RETRYABLE_NOTE_PREFIXES):
            return UnitState.FAILED_RETRYABLE, FailureClass.RETRYABLE_TRANSIENT, f"cann9_incomplete_note:{text[:120]}"
    return None


def _has_usable_local_trace_evidence(trace_dir: Path, *, excluded: frozenset[Path] = frozenset()) -> bool:
    """Return True iff local trace_dir contains at least one non-empty usable trace artifact."""
    if trace_dir.is_file():
        return (
            trace_dir not in excluded
            and trace_dir.name not in _WORKFLOW_INTERNAL_FILES
            and trace_dir.suffix.lower() in _USABLE_TRACE_SUFFIXES
            and trace_dir.stat().st_size > 0
        )
    if not trace_dir.is_dir():
        return False
    for item in trace_dir.rglob("*"):
        try:
            if item in excluded or not item.is_file():
                continue
            name = item.name
            if name in _WORKFLOW_INTERNAL_FILES or name.endswith(".tmp"):
                continue
            if item.suffix.lower() not in _USABLE_TRACE_SUFFIXES:
                continue
            if item.stat().st_size > 0:
                return True
        except TimeoutError:
            raise
        except OSError as exc:
            _LOGGER.warning("Skipping unreadable trace entry %s: %s", item, exc)
            continue
    return False


def _resolve_thermal_validity(raw: Mapping[str, Any]) -> bool | None:
    """Return True only when thermal telemetry was actually observed and passed; None when absent."""
    raw_valid = raw.get("thermal_valid")
    temp_c = raw.get("temp_c")
    drift = raw.get("clock_drift_pct")
    has_temp = isinstance(temp_c, (int, float)) and not isinstance(temp_c, bool)
    has_drift = isinstance(drift, (int, float)) and not isinstance(drift, bool)
    has_telemetry = raw_valid is not None or has_temp or has_drift
    if not has_telemetry:
        return None
    return raw_valid is not False


class CaptureObservation(TypedDict, total=False):
    status: str
    outcome: str
    trace_dir: str
    evidence_present: bool
    trace_file_count: int
    exit_code: int
    remote_job_id: str
    remote_target: str
    drained_clean: bool
    stop_receipt: HttpCaptureReceipt
    cancelled: bool
    unknown_external: bool
    transient_contaminated: bool
    notes: Sequence[Any]
    error_code: str
    message: str


class PreflightObservation(TypedDict, total=False):
    ok: bool
    error_code: str
    message: str


def _classify_capture_outcome(
    ctx: UnitContext,
    raw: CaptureObservation,
    *,
    mode: str,
    guards: Mapping[str, Any],
    default_trace_dir: str,
) -> UnitExecutionResult:
    """[Cohesive-Pipeline] Classify raw capture outcome into strict 7-state UnitExecutionResult."""
    if not isinstance(raw, Mapping) or not any(
        isinstance(raw.get(key), str) and raw[key].strip() for key in ("status", "outcome")
    ):
        raise ProfileCaptureUsageError(
            "Capture runner must return an observation with an explicit status or outcome",
            error_code="INVALID_CAPTURE_OBSERVATION",
        )
    if ctx.check_cancelled():
        raw = {**raw, "cancelled": True}

    status = str(raw.get("status") or "").strip().lower()
    outcome_str = str(raw.get("outcome") or "").strip().lower()
    exit_code_raw = raw.get("exit_code")
    exit_code = int(exit_code_raw) if isinstance(exit_code_raw, int) and not isinstance(exit_code_raw, bool) else None
    stderr_tail = str(raw.get("stderr_tail") or raw.get("stderr") or "")[-2048:] or None
    raw_job_id = raw.get("remote_job_id")
    remote_job_id = raw_job_id if isinstance(raw_job_id, str) and raw_job_id.strip() else None
    card_seconds = float(raw.get("card_seconds", 0.0) or 0.0)

    # 0. Explicit cancellation
    if raw.get("cancelled") is True or status == "cancelled" or str(raw.get("error_code") or "").upper() == "CANCELLED":
        return UnitExecutionResult(
            state=UnitState.FAILED_RETRYABLE,
            failure_class=FailureClass.CANCELLED,
            error_code="CANCELLED",
            message=str(raw.get("message") or "Capture cancelled"),
            remote_job_id=remote_job_id,
            thermal_valid=_resolve_thermal_validity(raw),
            exit_code=exit_code,
            stderr_tail=stderr_tail,
            card_seconds=max(0.0, card_seconds),
        )

    # 1. Fail-closed UNKNOWN_EXTERNAL (post-dispatch ambiguous HTTP/remote timeout)
    target_host = ctx.unit_spec.target_host or "local"
    is_success = status in ("succeeded", "completed", "ok") or (
        not status and outcome_str in ("succeeded", "completed", "ok")
    )
    stop_receipt = raw.get("stop_receipt")
    remote_confirmed = (
        isinstance(stop_receipt, HttpCaptureReceipt) and stop_receipt.action == "stop"
        and stop_receipt.outcome is OutcomeState.SUCCEEDED
        and stop_receipt.execution_id == f"{ctx.campaign_id}-{ctx.unit_spec.unit_id}-a{ctx.attempt_no}"
        if mode == "online_http"
        else (raw.get("drained_clean") is True and bool(remote_job_id) and exit_code == 0
              and raw.get("remote_target") == target_host)
    )
    drain_unconfirmed = target_host != "local" and is_success and not remote_confirmed
    if (drain_unconfirmed or raw.get("unknown_external") is True or status == "unknown"
            or outcome_str == "unknown" or raw.get("attach_stop_ack") == "unknown"):
        hint = (
            dict(raw["reconcile_hint"])
            if isinstance(raw.get("reconcile_hint"), Mapping)
            else {
                "unit_id": ctx.unit_spec.unit_id,
                "mode": mode,
                "endpoint": ctx.unit_spec.params.get("endpoint"),
                "remote_job_id": remote_job_id,
                "host": raw.get("remote_target") or ctx.unit_spec.target_host,
                "trace_dir": raw.get("trace_dir") or default_trace_dir,
            }
        )
        return UnitExecutionResult(
            state=UnitState.UNKNOWN_EXTERNAL,
            failure_class=FailureClass.UNKNOWN_EXTERNAL,
            error_code=str(raw.get("error_code") or (
                "REMOTE_CAPTURE_DRAIN_UNCONFIRMED" if drain_unconfirmed else "CAPTURE_UNKNOWN_EXTERNAL"
            )),
            message=str(raw.get("error_reason") or raw.get("message") or "Ambiguous post-dispatch capture state"),
            reconcile_hint=hint,
            remote_job_id=remote_job_id,
            thermal_valid=_resolve_thermal_validity(raw),
            exit_code=exit_code,
            stderr_tail=stderr_tail,
            card_seconds=max(0.0, card_seconds),
        )

    # 2. Monotone OOM detection -> TERMINAL_OOM
    if _is_oom_failure(raw):
        return UnitExecutionResult(
            state=UnitState.FAILED_TERMINAL,
            failure_class=FailureClass.TERMINAL_OOM,
            error_code=str(raw.get("error_code") or "NPU_OOM"),
            message=str(raw.get("error_message") or raw.get("message") or stderr_tail or "Ascend NPU HBM OOM"),
            remote_job_id=remote_job_id,
            thermal_valid=_resolve_thermal_validity(raw),
            exit_code=exit_code,
            stderr_tail=stderr_tail,
            card_seconds=max(0.0, card_seconds),
        )

    # 3. CANN 9.x steady-state & fatal note strict honesty
    if mode in ("cann9_mspti_fast", "cann9_aclprof_deep"):
        if guards.get("strict_steady_state", True) and raw.get("transient_contaminated") is True:
            return UnitExecutionResult(
                state=UnitState.FAILED_RETRYABLE,
                failure_class=FailureClass.RETRYABLE_TRANSIENT,
                error_code="TRANSIENT_CONTAMINATED",
                message="CANN 9.x capture window was transient_contaminated under strict_steady_state guard",
                remote_job_id=remote_job_id,
                thermal_valid=_resolve_thermal_validity(raw),
                card_seconds=max(0.0, card_seconds),
            )
        notes = raw.get("notes")
        if isinstance(notes, Sequence) and not isinstance(notes, (str, bytes)):
            note_verdict = _classify_cann9_notes(notes)
            if note_verdict is not None:
                n_state, n_class, n_detail = note_verdict
                return UnitExecutionResult(
                    state=n_state,
                    failure_class=n_class,
                    error_code="CANN9_CAPTURE_NOTE_FAILURE",
                    message=n_detail,
                    remote_job_id=remote_job_id,
                    thermal_valid=_resolve_thermal_validity(raw),
                    card_seconds=max(0.0, card_seconds),
                )

    # 4. Thermal / clock-drift guard (Never-Overwrite-Qualified)
    thermal_reason = _check_thermal_violation(raw, guards)
    if thermal_reason is not None:
        return UnitExecutionResult(
            state=UnitState.FAILED_RETRYABLE,
            failure_class=FailureClass.RETRYABLE_TRANSIENT,
            error_code="THERMAL_THROTTLED",
            message=f"Capture rejected by thermal guard ({thermal_reason}); qualified cache not overwritten.",
            remote_job_id=remote_job_id,
            thermal_valid=False,
            card_seconds=max(0.0, card_seconds),
        )

    # 5. Explicit failures
    if not is_success:
        raw_err_code = str(raw.get("error_code") or str(raw.get("failure_class") or "CAPTURE_FAILED").upper())
        is_terminal_cfg = (
            raw_err_code
            in (
                "PROFILE_WINDOW_UNAVAILABLE",
                "INVALID_ARGUMENTS",
                "MISSING_CAPTURE_COMMAND",
                "MISSING_HTTP_ENDPOINT",
                "NEEDS_RECONCILIATION",
                "HOST_LEASE_ACQUIRE_FAILED",
                "REMOTE_HOST_UNAVAILABLE",
                "NO_TRACE_EVIDENCE",
                "ABI_MISSING",
                "CAPTURE_EXECUTABLE_NOT_FOUND",
                "MODEL_PATH_NOT_FOUND",
                "MODEL_CONFIG_NOT_FOUND",
                "MISSING_EXECUTABLE",
                "TARGET_EXECUTABLE_NOT_FOUND",
                "WORKLOAD_EXECUTABLE_NOT_FOUND",
                "LAUNCH_TARGET_NOT_FOUND",
            )
            or exit_code in (2, 126, 127)
            or raw.get("terminal") is True
        )
        return UnitExecutionResult(
            state=UnitState.FAILED_TERMINAL if is_terminal_cfg else UnitState.FAILED_RETRYABLE,
            failure_class=FailureClass.TERMINAL_CONFIG if is_terminal_cfg else FailureClass.RETRYABLE_TRANSIENT,
            error_code=raw_err_code,
            message=str(raw.get("error_message") or raw.get("error_reason") or raw.get("message") or stderr_tail or "Capture failed"),
            remote_job_id=remote_job_id,
            thermal_valid=_resolve_thermal_validity(raw),
            exit_code=exit_code,
            stderr_tail=stderr_tail,
            card_seconds=max(0.0, card_seconds),
        )

    # 6. Verify usable trace evidence exists before marking SUCCEEDED (P1-7)
    trace_dir = str(raw.get("trace_dir") or raw.get("profile_dir") or default_trace_dir)
    explicit_missing_evidence = raw.get("evidence_present") is False or (
        isinstance(raw.get("trace_file_count"), int)
        and not isinstance(raw.get("trace_file_count"), bool)
        and int(raw["trace_file_count"]) == 0
    )
    if (
        explicit_missing_evidence
        or (target_host == "local" and not _has_usable_local_trace_evidence(Path(trace_dir)))
        or (target_host != "local" and PurePosixPath(trace_dir) != PurePosixPath(default_trace_dir))
    ):
        return UnitExecutionResult(
            state=UnitState.FAILED_TERMINAL,
            failure_class=FailureClass.TERMINAL_CONFIG,
            error_code="NO_TRACE_EVIDENCE",
            message=(
                f"Capture lacks usable trace evidence bound to {target_host!r} at {trace_dir!r}."
            ),
            remote_job_id=remote_job_id,
            thermal_valid=_resolve_thermal_validity(raw),
            exit_code=exit_code,
            stderr_tail=stderr_tail,
            card_seconds=max(0.0, card_seconds),
        )

    # 7. Success: write immutable per-unit capture_receipt.json and register artifact(s)
    resolved_thermal_valid = _resolve_thermal_validity(raw)
    receipt_payload = {
        "schema": "mindie-profile-capture-unit/1",
        "unit_id": ctx.unit_spec.unit_id,
        "generation": ctx.generation,
        "attempt_no": ctx.attempt_no,
        "mode": mode,
        "trace_dir": trace_dir,
        "host": target_host,
        "cell": dict(ctx.unit_spec.params),
        "request_wall_ms": raw.get("request_wall_ms"),
        "thermal_valid": resolved_thermal_valid,
        "temp_c": raw.get("temp_c"),
        "clock_drift_pct": raw.get("clock_drift_pct"),
        "remote_job_id": remote_job_id,
        "receipt_warning": raw.get("receipt_warning"),
    }
    receipt_file = _capture_receipt_root(ctx.campaign_dir, target_host, ctx.unit_spec.unit_id) / f"run_{ctx.generation:08d}-attempt_{ctx.attempt_no:08d}.json"
    atomic_write_text(receipt_file, json.dumps(receipt_payload, indent=2, sort_keys=True) + "\n", mode=0o600)
    receipt_art = ctx.register_artifact(name=f"{ctx.unit_spec.unit_id}_receipt", path=receipt_file, kind="capture_receipt")

    artifacts: list[ArtifactRecord] = [receipt_art]
    if target_host != "local":
        artifacts.append(
            ctx.register_artifact(
                name=f"{ctx.unit_spec.unit_id}_remote_trace",
                path=trace_dir,
                kind="capture_trace",
                location_type="remote_ref",
                host_alias=target_host,
            )
        )
    return UnitExecutionResult(
        state=UnitState.SUCCEEDED,
        artifacts=tuple(artifacts),
        summary={
            "unit_id": ctx.unit_spec.unit_id,
            "mode": mode,
            "trace_dir": trace_dir,
            "request_wall_ms": raw.get("request_wall_ms"),
            "thermal_valid": resolved_thermal_valid,
        },
        remote_job_id=remote_job_id,
        thermal_valid=resolved_thermal_valid,
        exit_code=exit_code if exit_code is not None else 0,
        card_seconds=max(0.0, card_seconds),
    )


class _CtxCancellationToken:
    """Lightweight CancellationToken adapter wrapping UnitContext.cancel_token / check_cancelled."""

    __slots__ = ("_ctx", "_lease_failed", "_local", "_reason")

    def __init__(self, ctx: UnitContext, *, lease_failed: threading.Event | None = None) -> None:
        self._ctx = ctx
        self._lease_failed = lease_failed
        self._local = threading.Event()
        self._reason: str | None = None

    @property
    def is_cancelled(self) -> bool:
        if self._local.is_set() or (self._lease_failed is not None and self._lease_failed.is_set()):
            return True
        tok = self._ctx.cancel_token
        if tok is not None and bool(getattr(tok, "is_cancelled", False)):
            return True
        return self._ctx.check_cancelled()

    @property
    def reason(self) -> str | None:
        if self._reason is not None:
            return self._reason
        if self._lease_failed is not None and self._lease_failed.is_set():
            return "HOST_LEASE_HEARTBEAT_FAILED"
        tok = self._ctx.cancel_token
        if tok is not None:
            tok_reason = getattr(tok, "reason", None)
            if tok_reason:
                return str(tok_reason)
        return "cancelled" if self.is_cancelled else None

    def cancel(self, reason: str = "cancelled") -> None:
        if self._reason is None:
            self._reason = reason
        self._local.set()


def _host_queue_target(host: str) -> tuple[str, str | None]:
    """Use the transport's registered container binding for host-scoped leases."""
    endpoint, slash, _ = host.partition("/")
    if not slash or "@" in endpoint or ":" in endpoint:
        return host, None

    from mindie_agent.remote.target import resolve_target

    target = resolve_target(host)
    if target.source != "machines_json" or not target.alias or not target.container_name:
        raise ProfileCaptureUsageError(
            f"HostQueue requires a registered host and named container for {host!r}",
            error_code="INVALID_CAPTURE_LEASE_TARGET",
        )
    return target.alias, target.container_name


class _LeaseLifecycle:
    """Campaign-scoped HostQueue / custom lease lifecycle with background renewal & RT-22 release."""

    __slots__ = (
        "_active",
        "_cards",
        "_coordination_epoch",
        "_devices",
        "_fence_token",
        "_hb_error",
        "_hb_failed_event",
        "_hb_thread",
        "_host",
        "_hq_client",
        "_hq_host",
        "_lease_id",
        "_lease_manager",
        "_lease_required",
        "_lease_ttl_s",
        "_lease_wait_s",
        "_lock",
        "_phy_ids",
        "_stop_event",
    )

    def __init__(
        self,
        *,
        host: str,
        cards: int,
        devices: Sequence[int] | None,
        lease_required: bool,
        lease_ttl_s: float,
        lease_wait_s: float,
        lease_manager: Any | None = None,
    ) -> None:
        self._host = host
        self._cards = max(1, int(cards))
        self._devices = tuple(int(d) for d in devices) if devices else ()
        self._lease_required = bool(lease_required)
        self._lease_ttl_s = max(1.0, float(lease_ttl_s))
        self._lease_wait_s = max(0.0, float(lease_wait_s))
        self._lease_manager = lease_manager
        self._lock = threading.Lock()
        self._active = False
        self._lease_id: str | None = None
        self._fence_token: int | None = None
        self._coordination_epoch: str | None = None
        self._phy_ids: tuple[int, ...] = ()
        self._hq_client: Any = None
        self._hq_host = host
        self._stop_event: threading.Event | None = None
        self._hb_thread: threading.Thread | None = None
        self._hb_error: ProfileCaptureUsageError | None = None
        self._hb_failed_event = threading.Event()

    @property
    def heartbeat_error(self) -> ProfileCaptureUsageError | None:
        return self._hb_error if self._hb_failed_event.is_set() else None

    def capture_context(self, ctx: UnitContext) -> UnitContext:
        token = _CtxCancellationToken(ctx, lease_failed=self._hb_failed_event)
        return replace(ctx, cancel_token=token, _cancel_check_cb=lambda: token.is_cancelled)

    def _run_heartbeat(
        self, renew: Callable[[], Any], stop_event: threading.Event, interval_s: float,
    ) -> None:
        renewal_error: str | None = None
        stopped = False
        try:
            while not stop_event.wait(timeout=interval_s):
                renew()
            stopped = True
        except TimeoutError:
            renewal_error = "heartbeat_timeout"
        except (MindieCoreError, OSError, RuntimeError, ValueError) as exc:
            renewal_error = f"{type(exc).__name__}: {exc}"
        finally:
            if not stopped:
                self._hb_error = ProfileCaptureUsageError(
                    renewal_error or "Heartbeat thread exited unexpectedly",
                    error_code="HOST_LEASE_HEARTBEAT_FAILED",
                )
                self._hb_failed_event.set()

    def current_info(self) -> dict[str, Any]:
        with self._lock:
            return {
                "required": self._lease_required,
                "lease_id": self._lease_id,
                "fence_token": self._fence_token,
                "coordination_epoch": self._coordination_epoch,
                "allowed_phy_ids": list(self._phy_ids),
            }

    def env_overrides(self) -> tuple[tuple[str, str], ...]:
        with self._lock:
            pairs: list[tuple[str, str]] = []
            if self._lease_id:
                pairs.append(("MINDIE_LEASE_ID", self._lease_id))
            if self._fence_token is not None:
                pairs.append(("MINDIE_FENCE_TOKEN", str(self._fence_token)))
            if self._phy_ids:
                pairs.append(("ASCEND_RT_VISIBLE_DEVICES", ",".join(str(p) for p in self._phy_ids)))
            return tuple(pairs)

    def ensure_acquired(self) -> dict[str, Any]:
        if not self._lease_required:
            return self.current_info()
        with self._lock:
            if (heartbeat_error := self.heartbeat_error) is not None:
                raise heartbeat_error
            if self._active and self._lease_id:
                return {
                    "required": True,
                    "lease_id": self._lease_id,
                    "fence_token": self._fence_token,
                    "coordination_epoch": self._coordination_epoch,
                    "allowed_phy_ids": list(self._phy_ids),
                }

        interval_s = min(30.0, max(0.05, self._lease_ttl_s / 3.0))
        if self._lease_manager is not None:
            renew_fn = getattr(self._lease_manager, "renew", None) or getattr(self._lease_manager, "heartbeat", None)
            release_fn = getattr(self._lease_manager, "release", None)
            if not callable(release_fn):
                raise ProfileCaptureUsageError("Lease manager requires release", error_code="INVALID_LEASE_MANAGER")
            if renew_fn is not None and not callable(renew_fn):
                raise ProfileCaptureUsageError(
                    "Lease manager 'renew'/'heartbeat' must be callable when provided",
                    error_code="INVALID_LEASE_MANAGER",
                )
            acquired = self._lease_manager.acquire(
                host=self._host,
                cards=self._cards,
                ttl_s=self._lease_ttl_s,
            )
            if isinstance(acquired, Mapping):
                lease_id = str(acquired.get("lease_id") or "").strip() or None
                raw_ft = acquired.get("fence_token")
                fence_token = int(raw_ft) if isinstance(raw_ft, int) and not isinstance(raw_ft, bool) else None
                coord_epoch = acquired.get("coordination_epoch")
                raw_phys = acquired.get("allowed_phy_ids") or ()
                phy_ids = tuple(int(p) for p in raw_phys)
            else:
                lease_id = str(getattr(acquired, "lease_id", "") or "").strip() or None
                raw_ft = getattr(acquired, "fence_token", None)
                fence_token = int(raw_ft) if isinstance(raw_ft, int) and not isinstance(raw_ft, bool) else None
                coord_epoch = getattr(acquired, "coordination_epoch", None)
                raw_phys = getattr(acquired, "allowed_phy_ids", ()) or ()
                phy_ids = tuple(int(p) for p in raw_phys)
            if not lease_id or fence_token is None or fence_token < 1 or not isinstance(coord_epoch, str) or not coord_epoch.strip():
                raise ProfileCaptureUsageError(
                    f"Lease for {self._host!r} requires lease ID, fence token and coordination epoch",
                    error_code="INVALID_LEASE_OWNERSHIP",
                )
            custom_interval = getattr(self._lease_manager, "heartbeat_interval_s", None)
            if isinstance(custom_interval, (int, float)) and not isinstance(custom_interval, bool) and custom_interval > 0:
                interval_s = float(custom_interval)
            ownership = {
                "lease_id": lease_id, "host": self._host,
                "fence_token": fence_token, "coordination_epoch": coord_epoch,
            }
            stop_ev = threading.Event()
            hb_thread: threading.Thread | None = None
            if callable(renew_fn):
                hb_thread = threading.Thread(
                    target=self._run_heartbeat,
                    args=(lambda: renew_fn(**ownership), stop_ev, interval_s),
                    name=f"wf-lease-hb-{lease_id[:8]}",
                    daemon=True,
                )
                hb_thread.start()
            with self._lock:
                self._active = True
                self._lease_id = lease_id
                self._fence_token = fence_token
                self._coordination_epoch = coord_epoch
                self._phy_ids = phy_ids
                self._stop_event = stop_ev
                self._hb_thread = hb_thread
            return self.current_info()

        # Default production HostQueue path (lazy import keeps cold start < 25ms)
        from mindie_agent.coord.api import DEFAULT_HEARTBEAT_INTERVAL_S, LeaseRequest
        from mindie_agent.coord.host_queue_client import HostQueueClient
        from mindie_agent.coord.identity import resolve_owner

        hq = HostQueueClient()
        host_alias, container_name = _host_queue_target(self._host)
        req = LeaseRequest(
            host_alias=host_alias,
            container_name=container_name,
            owner=resolve_owner(None),
            mode="exclusive",
            requested_count=0 if self._devices else self._cards,
            requested_devices=self._devices,
            heartbeat_ttl_s=self._lease_ttl_s,
            wait_s=self._lease_wait_s,
        )
        receipt = hq.submit_acquire(req)
        if receipt.state != "active" or not receipt.lease_id:
            raise RuntimeError(
                f"Failed to acquire active HostQueue lease on {self._host!r} (state={receipt.state!r})."
            )
        hb_interval = min(float(DEFAULT_HEARTBEAT_INTERVAL_S), max(1.0, self._lease_ttl_s / 3.0))
        stop_ev = threading.Event()
        lease_id = receipt.lease_id
        coord_epoch = receipt.coordination_epoch
        fence_token = receipt.fence_token

        def _renew_host_queue() -> None:
            hq.heartbeat(
                receipt.host_alias,
                lease_id=lease_id,
                coordination_epoch=coord_epoch,
                fence_token=fence_token,
                timeout_s=min(15.0, max(2.0, hb_interval)),
            )

        hb_thread = threading.Thread(
            target=self._run_heartbeat,
            args=(_renew_host_queue, stop_ev, hb_interval),
            name=f"wf-hq-hb-{lease_id[:8]}",
            daemon=True,
        )
        hb_thread.start()
        with self._lock:
            self._active = True
            self._hq_client = hq
            self._hq_host = receipt.host_alias
            self._lease_id = lease_id
            self._fence_token = fence_token
            self._coordination_epoch = coord_epoch
            self._phy_ids = tuple(receipt.allowed_phy_ids)
            self._stop_event = stop_ev
            self._hb_thread = hb_thread
        return self.current_info()

    def release(self) -> None:
        with self._lock:
            if not self._active:
                return
            self._active = False
            lease_id = self._lease_id
            fence_token = self._fence_token
            coord_epoch = self._coordination_epoch
            stop_ev = self._stop_event
            hb_thread = self._hb_thread
            hq = self._hq_client
            hq_host = self._hq_host
            mgr = self._lease_manager
            self._stop_event = None
            self._hb_thread = None

        # RT-22 strict shutdown ordering: stop & join heartbeat thread BEFORE releasing lease!
        if stop_ev is not None:
            stop_ev.set()
        if hb_thread is not None and hb_thread.is_alive():
            hb_thread.join(timeout=2.0)

        if not lease_id:
            return
        if mgr is not None:
            try:
                mgr.release(
                    lease_id=lease_id, host=self._host, fence_token=fence_token, coordination_epoch=coord_epoch,
                )
            except TimeoutError:
                raise
            except Exception as exc:
                raise MindieCoreError(
                    f"Lease release unconfirmed for {lease_id} on {self._host}: {exc}",
                    error_code="HOST_LEASE_RELEASE_UNCONFIRMED",
                    exit_code=ExitCode.UNCERTAIN,
                    effect_state=EffectState.UNKNOWN,
                ) from exc
            return

        if hq is not None:
            try:
                hq.release(
                    hq_host,
                    lease_id=lease_id,
                    coordination_epoch=coord_epoch,
                    fence_token=fence_token,
                    quiet=True,
                )
            except TimeoutError:
                raise
            except Exception as exc:
                _LOGGER.warning("HostQueue lease release failed for %s on %s: %s", lease_id, self._host, exc)


def _build_remote_shell_command(argv: Sequence[str], env_pairs: Sequence[tuple[str, str]]) -> str:
    cmd_str = shlex.join([str(tok) for tok in argv])
    if not env_pairs:
        return cmd_str
    env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in env_pairs)
    return f"env {env_prefix} {cmd_str}"


def _execute_remote_capture_via_ops(
    *,
    host: str,
    cmd_str: str,
    cell_out: str,
    outer_s: float,
    cleanup_grace_s: float,
    unit_id: str,
    cancel_token: Any,
    on_job: Callable[[str, str], None] | None = None,
    create_trace_dir: bool = True,
) -> dict[str, Any]:
    """Run capture on the named host and reserve time to stop and drain its job."""
    from mindie_agent.remote.api import JobAction, RemoteBashRequest, RemoteJobRequest
    from mindie_agent.remote.ops_exec import remote_bash, remote_job, stop_remote_job

    budget = Deadline.from_timeout(outer_s, cleanup_grace_s=cleanup_grace_s)
    active = Deadline(budget.deadline_monotonic - cleanup_grace_s, cleanup_grace_s=0.0)
    identity: dict[str, Any] = {"remote_target": host, "remote_job_id": None, "trace_dir": cell_out}
    if cancel_token is not None and cancel_token.is_cancelled:
        return {**identity, "status": "failed", "cancelled": True, "error_code": "CANCELLED"}
    if active.is_expired():
        return {**identity, "status": "failed", "error_code": "REMOTE_CAPTURE_TIMEOUT",
                "message": "No remote capture budget remains after reserving cleanup"}

    res = remote_bash(
        RemoteBashRequest(
            command=f"mkdir -p {shlex.quote(cell_out)} && {cmd_str}" if create_trace_dir else cmd_str,
            target=host,
            yield_ms=min(1000, int(active.remaining_s() * 1000)),
            timeout_ms=max(1, int(active.remaining_s() * 1000)), description=f"profile-capture {unit_id}",
        ),
        deadline=active, cancel_token=cancel_token,
    )
    payload = dict(res.payload) if isinstance(res.payload, Mapping) else {}
    job_id = str(payload["job_id"]) if payload.get("job_id") else None
    identity.update(remote_job_id=job_id, target_key=payload.get("target_key"))
    if job_id is not None and on_job is not None:
        on_job(job_id, host)

    stdout = ""
    stderr = ""
    cursor = stderr_cursor = 0
    terminal_states = {"completed", "failed", "killed"}

    def accumulate(doc: Mapping[str, Any]) -> None:
        nonlocal stdout, stderr, cursor, stderr_cursor
        stdout = (stdout + str(doc.get("stdout") or ""))[-4096:]
        stderr = (stderr + str(doc.get("stderr") or ""))[-2048:]
        cursor = max(cursor, int(doc.get("cursor") or 0))
        stderr_cursor = max(stderr_cursor, int(doc.get("stderr_cursor") or 0))

    def terminal(doc: Mapping[str, Any]) -> dict[str, Any] | None:
        state = str(doc.get("state") or "").lower()
        exit_code = doc.get("exit_code")
        if state not in terminal_states or doc.get("drained_clean") is not True or type(exit_code) is not int:
            return None
        return {**identity, "status": "succeeded" if exit_code == 0 and state == "completed" else "failed",
                "exit_code": exit_code, "drained_clean": True, "stdout": stdout, "stderr": stderr}

    accumulate(payload)
    reason = res.error_code or "REMOTE_CAPTURE_UNCERTAIN"
    message = res.message or f"Remote terminal exit and drain are unconfirmed on {host!r}"
    if res.outcome is not OutcomeState.UNKNOWN and not res.is_error:
        settled = terminal(payload)
        if settled is not None:
            return settled
        if job_id:
            while not active.is_expired() and not (cancel_token is not None and cancel_token.is_cancelled):
                poll = remote_job(
                    RemoteJobRequest(
                        action=JobAction.OUTPUT, target=host, job_id=job_id, cursor=cursor,
                        stderr_cursor=stderr_cursor, wait_ms=min(1000, max(1, int(active.remaining_s() * 1000))),
                    ),
                    deadline=active, cancel_token=cancel_token,
                )
                if poll.is_error or poll.outcome is OutcomeState.UNKNOWN or not isinstance(poll.payload, Mapping):
                    reason = poll.error_code or "REMOTE_POLL_UNCERTAIN"
                    message = poll.message or message
                    break
                accumulate(poll.payload)
                settled = terminal(poll.payload)
                if settled is not None:
                    return settled
                if str(poll.payload.get("state") or "").lower() in terminal_states:
                    break
    elif res.outcome is not OutcomeState.UNKNOWN and not job_id:
        if cancel_token is not None and cancel_token.is_cancelled:
            return {**identity, "status": "failed", "cancelled": True, "error_code": "CANCELLED"}
        return {**identity, "status": "failed", "error_code": res.error_code or "REMOTE_CAPTURE_FAILED",
                "message": message, "terminal": str(res.error_code or "").upper() in {
                    "TARGET_NOT_FOUND", "SSH_CONFIG_ERROR", "HOST_NOT_FOUND",
                }}

    cancelled = bool(cancel_token is not None and cancel_token.is_cancelled)
    if active.is_expired():
        reason = "REMOTE_CAPTURE_TIMEOUT"
        message = f"Remote capture exceeded its active budget on {host!r}"
    if job_id and not budget.is_expired():
        try:
            remaining_ms = int(budget.remaining_s() * 1000)
            stopped = stop_remote_job(
                host, job_id, deadline=budget, grace_ms=max(0, min(1000, remaining_ms - 3000)),
                drain_ms=max(0, remaining_ms),
            )
            if stopped.drained_clean is True and stopped.state.value in terminal_states and type(stopped.exit_code) is int:
                return {**identity, "status": "failed", "cancelled": cancelled, "drained_clean": True,
                        "exit_code": stopped.exit_code, "error_code": "CANCELLED" if cancelled else reason,
                        "message": message, "stdout": stdout, "stderr": stderr}
        except TimeoutError as exc:
            _LOGGER.warning("Timed out draining remote job %s on %s: %s", job_id, host, exc)
        except Exception as exc:
            _LOGGER.warning("Could not confirm drain of remote job %s on %s: %s", job_id, host, exc)
    return {**identity, "status": "unknown", "unknown_external": True, "error_code": reason, "message": message,
            "reconcile_hint": {**identity, "reason": reason}, "stdout": stdout, "stderr": stderr}


def _execute_online_capture(
    ctx: UnitContext, spec: Mapping[str, Any], cell_out: str, cancel: _CtxCancellationToken,
    controller_cls: type[Any] | None,
) -> dict[str, Any]:
    options = spec["online_http"]
    duration = float(options["duration_s"])
    timeouts = spec["timeouts"]
    exec_id = f"{ctx.campaign_id}-{ctx.unit_spec.unit_id}-a{ctx.attempt_no}"
    receipt = ctx.work_dir / "http_control_receipt.json"

    def hold_window(_context: Mapping[str, Any]) -> None:
        window = Deadline.from_timeout(duration, cleanup_grace_s=0.0)
        while not cancel.is_cancelled and (remaining := window.remaining_s()) > 0:
            time.sleep(min(0.05, remaining))

    result = profiler_bridge.run_http_profile_window(
        str(spec["endpoint"]),
        profile_dir=cell_out,
        execution_id=exec_id,
        framework=str(spec["framework"]),
        profiler_config_json=options.get("profiler_config_json"),
        delay_iterations=options.get("delay_iterations"),
        max_iterations=options.get("max_iterations"),
        receipt_path=receipt,
        timeout_s=max(0.01, float(timeouts["warmup_s"])),
        export_timeout_s=max(0.01, float(timeouts["export_s"])),
        workload_fn=hold_window,
        controller_cls=controller_cls,
    )
    result.update(trace_dir=result.get("profile_dir") or cell_out, duration_s=duration)
    if result.get("status") == "failed" and result.get("phase") == "stop_profile":
        result.update(
            status="unknown", outcome=OutcomeState.UNKNOWN.value, unknown_external=True,
            error_code="HTTP_STOP_UNKNOWN_EXTERNAL",
            reconcile_hint={
                "phase": "stop_profile", "endpoint": result.get("endpoint"), "execution_id": exec_id,
                "receipt_path": str(receipt),
            },
        )
    elif result.get("status") == "completed" and cancel.is_cancelled:
        result.update(status="failed", outcome=OutcomeState.FAILED.value, cancelled=True)
    return result


def _execute_default_capture(
    ctx: UnitContext,
    parsed_spec: Mapping[str, Any],
    cell: Mapping[str, Any],
    command_plan: Mapping[str, Any],
    *,
    http_controller_cls: type[Any] | None = None,
    remote_runner: Any | None = None,
    lease_env_overrides: Sequence[tuple[str, str]] = (),
) -> Mapping[str, Any]:
    """Execute one capture cell via profiler_bridge / remote / core.process when no custom runner is injected."""
    mode = str(parsed_spec["mode"])
    host = str(parsed_spec["host"])
    timeouts = parsed_spec["timeouts"]
    cell_out = str(cell.get("cell_output_dir") or parsed_spec["output_dir"])
    if host == "local":
        Path(cell_out).mkdir(parents=True, exist_ok=True)
    cancel_token = _CtxCancellationToken(ctx)

    if cancel_token.is_cancelled:
        return {
            "status": "failed",
            "cancelled": True,
            "error_code": "CANCELLED",
            "message": "Capture cancelled before execution",
        }

    if mode == "online_http":
        return _execute_online_capture(ctx, parsed_spec, cell_out, cancel_token, http_controller_cls)

    argv = list(command_plan.get("argv") or ())
    if not argv:
        return {
            "status": "failed",
            "error_code": "MISSING_CAPTURE_COMMAND",
            "message": f"Capture mode {mode!r} requires a non-empty command",
            "terminal": True,
        }

    outer_s = float(timeouts["outer_timeout_s"])
    outer_deadline = Deadline.from_timeout(outer_s)
    cleanup_grace_s = max(0.0, float(timeouts.get("cleanup_grace_s", 0.0)))
    merged_env = dict((str(k), str(v)) for k, v in (command_plan.get("env") or {}).items())
    for k, v in lease_env_overrides:
        merged_env[str(k)] = str(v)
    env_pairs = tuple(sorted(merged_env.items()))

    # The native controller owns its warmup, capture, export and cleanup phases.
    native = mode in ("cann9_mspti_fast", "cann9_aclprof_deep")
    if native and host == "local":
        if not parsed_spec["lease_required"]:
            cap_idx = argv.index("capture") + 1 if "capture" in argv else 0
            out = profiler_bridge.capture_native(argv[cap_idx:], timeout_s=outer_s, env_overrides=env_pairs)
            parsed = dict(out.parsed_json) if isinstance(out.parsed_json, Mapping) else {}
            parsed.setdefault("status", "completed" if out.outcome is OutcomeState.SUCCEEDED else "failed")
            parsed.setdefault("exit_code", out.exit_code)
            parsed.setdefault("stderr_tail", out.stderr_tail)
        else:
            # The leased local worker must observe the cancellation token while capture is in flight.
            native_argv = (sys.executable, *argv[1:])
            separator = native_argv.index("--") if "--" in native_argv else len(native_argv)
            proc = run_owned(ProcessSpec(
                argv=(*native_argv[:separator], "--json", *native_argv[separator:]),
                deadline=outer_deadline, env_overrides=env_pairs, cancel_token=cancel_token,
            ))
            parsed = decode_output_object(_decode_process_output(proc.stdout)) or {}
            parsed.setdefault("status", "completed" if proc.exit_code == 0 else "failed")
            parsed.setdefault("exit_code", proc.exit_code)
            parsed.setdefault("stderr_tail", _decode_process_output(proc.stderr)[-2048:])
            if proc.cancelled:
                parsed.update(status="failed", cancelled=True, error_code="CANCELLED")
        parsed.setdefault("trace_dir", parsed.get("generation_output_dir") or cell_out)
        return parsed

    def run_phase(phase_argv: Sequence[str], phase: str, phase_s: float) -> dict[str, Any]:
        if cancel_token.is_cancelled:
            return {"status": "failed", "cancelled": True, "error_code": "CANCELLED"}
        now = time.monotonic()
        timeout_s = min(phase_s, outer_deadline.remaining_s(now=now) - cleanup_grace_s)
        if timeout_s <= 0.0:
            return {
                "status": "failed", "error_code": f"{phase.upper()}_TIMEOUT",
                "message": f"No timeout budget remains for {phase}",
            }
        phase_deadline = Deadline(now + timeout_s, cleanup_grace_s=cleanup_grace_s)
        if host != "local":
            cmd_str = _build_remote_shell_command(phase_argv, env_pairs)
            if remote_runner is None:
                return _execute_remote_capture_via_ops(
                    host=host, cmd_str=cmd_str, cell_out=cell_out,
                    outer_s=phase_deadline.remaining_s() + cleanup_grace_s,
                    cleanup_grace_s=cleanup_grace_s, unit_id=ctx.unit_spec.unit_id,
                    cancel_token=cancel_token,
                    on_job=lambda job_id, target: ctx.register_pre_dispatch(
                        remote_job_id=job_id, remote_host=target,
                        metadata={"phase": phase, "mode": mode, "host": target, "trace_dir": cell_out, "remote_job_id": job_id},
                    ),
                )
            from mindie_agent.remote.api import JobLifecycleState, JobOutputChunk

            rem = remote_runner(host, cmd_str, None, timeout_s)
            if isinstance(rem, JobOutputChunk):
                job_id = rem.job_id
                completed = rem.state is JobLifecycleState.COMPLETED and type(rem.exit_code) is int and rem.exit_code == 0
                drained = rem.eof is True and rem.drained_clean is True
                status = "succeeded" if completed else "failed"
                if not drained or not job_id:
                    status = "unknown"
                if job_id:
                    ctx.register_pre_dispatch(
                        remote_job_id=job_id, remote_host=host,
                        metadata={"phase": phase, "mode": mode, "host": host, "trace_dir": cell_out},
                    )
            else:
                job_id = getattr(rem, "job_id", None)
                drained = None
                status = "unknown" if rem.ok or getattr(rem, "status", None) == "unknown" else "failed"
            return {
                "status": status,
                "remote_target": host, "remote_job_id": job_id,
                "exit_code": rem.exit_code, "stdout": rem.stdout, "stderr": rem.stderr,
                "drained_clean": drained,
                "error_code": "REMOTE_CAPTURE_DRAIN_UNCONFIRMED" if status == "unknown" else None,
                "trace_dir": cell_out,
            }

        proc = run_owned(ProcessSpec(
            argv=tuple(phase_argv), deadline=phase_deadline,
            env_overrides=env_pairs, cancel_token=cancel_token,
        ))
        stderr_text = _decode_process_output(proc.stderr)[-2048:]
        if proc.cancelled:
            return {
                "status": "failed", "cancelled": True, "error_code": "CANCELLED",
                "message": f"Local {phase} cancelled cleanly",
                "stderr": stderr_text, "exit_code": proc.exit_code,
            }
        if proc.pid is None and not proc.timed_out:
            return {
                "status": "failed", "terminal": True, "error_code": "CAPTURE_EXECUTABLE_NOT_FOUND",
                "message": stderr_text,
            }
        if proc.timed_out:
            return {
                "status": "failed", "error_code": f"{phase.upper()}_TIMEOUT",
                "message": f"Local {phase} timed out after {timeout_s:.1f}s",
                "stderr": stderr_text, "exit_code": proc.exit_code,
            }
        return {
            "status": "succeeded" if proc.exit_code == 0 else "failed",
            "exit_code": proc.exit_code, "stdout": _decode_process_output(proc.stdout)[-2048:],
            "stderr": stderr_text, "trace_dir": cell_out,
        }

    capture_result = run_phase(argv, "capture", outer_s if native else float(timeouts["capture_s"]))
    export_argv = command_plan.get("export_argv")
    if capture_result["status"] == "succeeded" and export_argv:
        export_result = run_phase(export_argv, "export", float(timeouts["export_s"]))
        if export_result["status"] != "succeeded":
            export_result.setdefault("error_code", "EXPORT_FAILED")
            export_result.setdefault("message", f"Profile export failed with exit code {export_result.get('exit_code')}")
            return export_result
    return capture_result


def _inspect_corrupt_local_dbs(trace_dir: Path) -> list[dict[str, str | None]]:
    """Record rejected DBs at their original trace location."""
    corrupt: list[dict[str, str | None]] = []
    candidates = [trace_dir] if trace_dir.is_file() and trace_dir.suffix == ".db" else sorted(trace_dir.rglob("*.db"))
    for db_file in candidates:
        try:
            if db_file.stat().st_size == 0:
                error = "database is empty"
            else:
                conn = open_database(db_file, policy=SqlitePolicy(create=False, readonly=True, busy_timeout_ms=2000, sealed_snapshot=not Path(f'{db_file}-wal').exists() and not Path(f'{db_file}-shm').exists()))
                if conn is None:
                    corrupt.append({"path": str(db_file), "rank": None, "error": "database disappeared during inspection"})
                    continue
                try:
                    row = conn.execute("PRAGMA quick_check(1);").fetchone()
                    if row and str(row[0]).lower() == "ok":
                        continue
                    error = str(row[0]) if row else "quick_check returned no result"
                finally:
                    conn.close()
        except TimeoutError:
            raise
        except (sqlite3.DatabaseError, OSError, MindieCoreError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        matched_rank = re.search(r"(?:^|[/_\\.-])(?:rank|worker)[_-]?(\d+)(?:[\\/_.-]|$)", str(db_file), re.IGNORECASE)
        corrupt.append({"path": str(db_file), "rank": matched_rank.group(1) if matched_rank else None, "error": error[:512]})
    return corrupt


def _safe_trace_component(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", value)[:48]
    if cleaned == value:
        return cleaned
    return f"{cleaned}_{hashlib.sha256(value.encode()).hexdigest()[:12]}"


def _capture_receipt_root(campaign_dir: Path, host: str, unit_id: str) -> Path:
    return campaign_dir / "artifacts" / "profile-capture-receipts" / _safe_trace_component(host) / _safe_trace_component(unit_id)


def _summarize_fast_capture(
    ctx: UnitContext, trace_dir: str, host: str, top_n: int, timeout_s: float, cleanup_s: float,
    remote_runner: Any | None,
) -> dict[str, Any] | None:
    args = ("summarize", "--root", trace_dir, "--top", str(top_n))
    if host == "local":
        run = profiler_bridge.capture_native(args, timeout_s=timeout_s, env_overrides=())
        if run.outcome is not OutcomeState.SUCCEEDED:
            return {"ok": False, "error_code": "MSPTI_SUMMARY_FAILED", "error_message": run.stderr_tail}
        result = run.parsed_json
    else:
        argv = profiler_bridge.build_remote_capture_argv(args)
        cmd = _build_remote_shell_command(argv, ())
        if remote_runner is not None:
            run = remote_runner(host, cmd, None, timeout_s)
            succeeded, stdout = run.ok and run.exit_code == 0, run.stdout
        else:
            run = _execute_remote_capture_via_ops(
                host=host, cmd_str=cmd, cell_out=trace_dir, outer_s=timeout_s + cleanup_s,
                cleanup_grace_s=cleanup_s, unit_id=ctx.unit_spec.unit_id,
                cancel_token=_CtxCancellationToken(ctx), create_trace_dir=False,
            )
            succeeded, stdout = run["status"] == "succeeded", run.get("stdout", "")
        if not succeeded:
            return {"ok": False, "error_code": "MSPTI_SUMMARY_FAILED", "error_message": "Remote worker summary command failed"}
        try:
            result = json.loads(stdout)
        except ValueError as exc:
            return {"ok": False, "error_code": "INVALID_MSPTI_ARTIFACT", "error_message": str(exc)}
    if not isinstance(result, dict):
        return {"ok": False, "error_code": "INVALID_MSPTI_ARTIFACT", "error_message": "Expected a worker rollup object"}
    return None if result.get("status") in {"absent", "csv_discovered"} else result


def _find_unit_capture_receipt(campaign_dir: Path, unit: Mapping[str, Any], host: str) -> dict[str, Any] | None:
    unit_id = unit["unit_id"]
    attempt_no = unit["attempt_count"]
    attempt_id = f"att_{attempt_no:04d}_{unit_id}"
    for artifact in unit["artifacts"]:
        if (artifact["kind"] != "capture_receipt" or artifact["attempt_id"] != attempt_id
                or artifact["qualified"] is not True or artifact["quarantined"]
                or artifact["location_type"] != "local" or artifact["unit_id"] != unit_id):
            continue
        generation = artifact["generation"]
        path = _capture_receipt_root(campaign_dir, host, unit_id) / f"run_{generation:08d}-attempt_{attempt_no:08d}.json"
        if Path(artifact["path"]) != path:
            continue
        try:
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != artifact["sha256"]:
                continue
            receipt = json.loads(data)
        except TimeoutError:
            raise
        except (OSError, ValueError) as exc:
            _LOGGER.warning("Cannot read capture custody for %s: %s", unit_id, exc)
            continue
        if (isinstance(receipt, dict) and receipt.get("schema") == "mindie-profile-capture-unit/1"
                and receipt.get("unit_id") == unit_id and receipt.get("host") == host
                and receipt.get("generation") == generation and receipt.get("attempt_no") == attempt_no
                and isinstance(receipt.get("trace_dir"), str) and receipt["trace_dir"].strip()):
            if host != "local" and not any(
                trace["kind"] == "capture_trace" and trace["location_type"] == "remote_ref"
                and trace["unit_id"] == unit_id and trace["attempt_id"] == attempt_id
                and trace["generation"] == generation and trace["host_alias"] == host
                and trace["qualified"] is True and not trace["quarantined"] and trace["path"] == receipt["trace_dir"]
                for trace in unit["artifacts"]
            ):
                continue
            return receipt
    return None


def _bound_rollup_payload(rollup: dict[str, Any]) -> dict[str, Any]:
    """Ensure serialized anomaly rollup strictly respects SUMMARY_MAX_BYTES (< 64 KiB)."""
    encoded = json.dumps(rollup, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(encoded) < SUMMARY_MAX_BYTES - 1024:
        return rollup
    bounded = dict(rollup)
    bounded["anomalies"] = list(rollup.get("anomalies") or ())[:24]
    bounded["analysis_errors"] = list(rollup.get("analysis_errors") or ())[:24]
    bounded["scaling_table"] = list(rollup.get("scaling_table") or ())[:64]
    bounded["truncated_for_budget"] = True
    return bounded


def _make_profile_capture_executor_with_lease(
    spec: Mapping[str, Any] | Path | str | None = None,
    *,
    capture_runner: Callable[[UnitContext, dict[str, Any], dict[str, Any]], CaptureObservation] | None = None,
    analyze_runner: Callable[[UnitContext, dict[str, Any], dict[str, Any]], Any] | None = None,
    preflight_runner: Callable[[UnitContext, dict[str, Any]], PreflightObservation] | None = None,
    lease_manager: Any | None = None,
    http_controller_cls: type[Any] | None = None,
    remote_runner: Any | None = None,
    machines: Sequence[Any] | Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> tuple[UnitExecutor, _LeaseLifecycle]:
    """[Cohesive-Pipeline] Build the 5-stage `UnitExecutor` and bound `_LeaseLifecycle`."""
    parsed_spec = parse_profile_capture_spec(spec, **kwargs)
    lease_lifecycle = _LeaseLifecycle(
        host=str(parsed_spec["host"]),
        cards=int(parsed_spec["cards"]),
        devices=parsed_spec.get("devices"),
        lease_required=bool(parsed_spec["lease_required"]),
        lease_ttl_s=float(parsed_spec["lease_ttl_s"]),
        lease_wait_s=float(parsed_spec["lease_wait_s"]),
        lease_manager=lease_manager,
    )

    def _run_s0_preflight(ctx: UnitContext) -> UnitExecutionResult:
        ctx.raise_if_cancelled()
        try:
            receipt = _capture_preflight(
                parsed_spec, campaign_id=ctx.campaign_id, check_local=capture_runner is None,
            )
        except ValueError as exc:
            if isinstance(exc, MindieCoreError) or capture_runner is None:
                raise
            # Preserve the per-capture validation result for an injected executor.
            receipt = {"ok": False, "error_code": "INVALID_CAPTURE_COMMAND", "message": str(exc)}
        observation: PreflightObservation = (
            preflight_runner(ctx, dict(parsed_spec)) if preflight_runner is not None else {"ok": True}
        )
        if not isinstance(observation, Mapping) or type(observation.get("ok")) is not bool:
            raise ProfileCaptureUsageError(
                "Preflight requires an explicit boolean observation", error_code="INVALID_PREFLIGHT_OBSERVATION",
            )
        ctx.raise_if_cancelled()
        if observation["ok"] is False:
            return UnitExecutionResult(
                state=UnitState.FAILED_TERMINAL,
                failure_class=FailureClass.TERMINAL_CONFIG,
                error_code=str(observation.get("error_code") or "PREFLIGHT_FAILED"),
                message=str(observation.get("message") or "Preflight environment check failed"),
            )
        receipt.update({
            "env_fingerprint_id": parsed_spec["env_fingerprint_id"],
            "matrix_cell_count": len(parsed_spec["matrix_cells"]),
            "thermal_guard": parsed_spec["thermal_guard"],
            "extra": dict(observation),
        })
        out_file = ctx.work_dir / "preflight_receipt.json"
        atomic_write_text(out_file, json.dumps(receipt, indent=2, sort_keys=True) + "\n", mode=0o600)
        art = ctx.register_artifact("preflight_env", out_file, kind="preflight_env")
        return UnitExecutionResult(state=UnitState.SUCCEEDED, artifacts=(art,), summary=receipt)

    def _run_s1_prepare(ctx: UnitContext) -> UnitExecutionResult:
        ctx.raise_if_cancelled()
        if parsed_spec["lease_required"]:
            try:
                lease_info = lease_lifecycle.ensure_acquired()
            except TimeoutError:
                raise
            except Exception as exc:
                return UnitExecutionResult(
                    state=UnitState.FAILED_TERMINAL,
                    failure_class=FailureClass.TERMINAL_CONFIG,
                    error_code="HOST_LEASE_ACQUIRE_FAILED",
                    message=(
                        f"Required HostQueue lease acquisition failed for host "
                        f"{parsed_spec['host']!r}: {type(exc).__name__}: {exc}"
                    ),
                )
            if not lease_info.get("lease_id"):
                return UnitExecutionResult(
                    state=UnitState.FAILED_TERMINAL,
                    failure_class=FailureClass.TERMINAL_CONFIG,
                    error_code="HOST_LEASE_ACQUIRE_FAILED",
                    message=f"Required HostQueue lease for host {parsed_spec['host']!r} returned null lease_id.",
                )
            ctx.register_pre_dispatch(
                remote_host=parsed_spec["host"],
                lease_id=str(lease_info["lease_id"]),
                fence_token=(
                    int(lease_info["fence_token"])
                    if isinstance(lease_info.get("fence_token"), int)
                    and not isinstance(lease_info.get("fence_token"), bool)
                    else None
                ),
                metadata={"stage": STAGE_PREPARE, "host": parsed_spec["host"]},
            )
        else:
            lease_info = lease_lifecycle.current_info()

        receipt = {
            "schema": "mindie-profile-prepare/1",
            "mode": parsed_spec["mode"],
            "host": parsed_spec["host"],
            "lease": lease_info,
            "endpoint": parsed_spec["endpoint"],
        }
        out_file = ctx.work_dir / "prepare_receipt.json"
        atomic_write_text(out_file, json.dumps(receipt, indent=2, sort_keys=True) + "\n", mode=0o600)
        art = ctx.register_artifact("prepare_and_lease", out_file, kind="prepare_lease")
        return UnitExecutionResult(state=UnitState.SUCCEEDED, artifacts=(art,), summary=receipt)

    def _default_scoped_trace_dir(ctx: UnitContext, host: str, unit_id: str, attempt_no: int) -> str:
        suffix = (
            _safe_trace_component(host), _safe_trace_component(unit_id),
            f"run_{ctx.generation:08d}", f"attempt_{attempt_no:08d}",
        )
        if host == "local":
            return str(ctx.campaign_dir.joinpath("artifacts", "profile-traces", *suffix))
        return str(PurePosixPath("/var/tmp/mindie-profile-capture", _safe_trace_component(ctx.campaign_id), *suffix))


    def _heartbeat_failed(error: ProfileCaptureUsageError) -> UnitExecutionResult:
        return UnitExecutionResult(
            state=UnitState.FAILED_TERMINAL,
            failure_class=FailureClass.TERMINAL_CONFIG,
            error_code=error.error_code, message=str(error),
        )

    def _run_s2_capture(ctx: UnitContext) -> UnitExecutionResult:
        ctx.raise_if_cancelled()
        cell = dict(ctx.unit_spec.params)
        mode = str(parsed_spec["mode"])
        host = str(parsed_spec["host"])
        explicit_out = str(cell.get("cell_output_dir") or "").strip()
        if parsed_spec.get("output_dir_explicit") and explicit_out:
            cell_out = explicit_out
        else:
            cell_out = _default_scoped_trace_dir(ctx, host, ctx.unit_spec.unit_id, ctx.attempt_no)
        cell["cell_output_dir"] = cell_out

        # Ensure required HostQueue lease is active (even on resume where S1 was a cache hit!).
        if parsed_spec["lease_required"]:
            try:
                lease_info = lease_lifecycle.ensure_acquired()
            except TimeoutError:
                raise
            except Exception as exc:
                if (heartbeat_error := lease_lifecycle.heartbeat_error) is not None:
                    record_degraded(heartbeat_error.error_code, str(heartbeat_error))
                    return _heartbeat_failed(heartbeat_error)
                return UnitExecutionResult(
                    state=UnitState.FAILED_TERMINAL,
                    failure_class=FailureClass.TERMINAL_CONFIG,
                    error_code="HOST_LEASE_ACQUIRE_FAILED",
                    message=(
                        f"Required HostQueue lease unavailable before capture on "
                        f"{host!r}: {type(exc).__name__}: {exc}"
                    ),
                )
        else:
            lease_info = lease_lifecycle.current_info()

        try:
            command_plan = _capture_command_plan(
                parsed_spec, cell, output_dir=cell_out, unit_id=ctx.unit_spec.unit_id,
            )
        except ValueError as exc:
            return UnitExecutionResult(
                state=UnitState.FAILED_TERMINAL,
                failure_class=FailureClass.TERMINAL_CONFIG,
                error_code="INVALID_CAPTURE_COMMAND",
                message=str(exc),
            )

        if (heartbeat_error := lease_lifecycle.heartbeat_error) is not None:
            return _heartbeat_failed(heartbeat_error)

        # Pre-dispatch barrier (submission_state='in_flight') for external/remote mutating dispatches (P1-1):
        # crash recovery transitions stale in_flight units to UNKNOWN_EXTERNAL instead of blindly dispatching attempt 2!
        native_attach = bool((parsed_spec.get("native_cann9") or {}).get("attach_session_id"))
        active_lease_id = str(lease_info["lease_id"]) if lease_info.get("lease_id") else None
        active_fence = (
            int(lease_info["fence_token"])
            if isinstance(lease_info.get("fence_token"), int)
            and not isinstance(lease_info.get("fence_token"), bool)
            else None
        )
        is_external_mutating = (
            mode == "online_http"
            or host != "local"
            or native_attach
            or active_lease_id is not None
        )
        if is_external_mutating:
            job_id = f"{ctx.campaign_id}-{ctx.unit_spec.unit_id}-a{ctx.attempt_no}"
            ctx.register_pre_dispatch(
                remote_job_id=job_id,
                remote_host=host,
                lease_id=active_lease_id,
                fence_token=active_fence,
                metadata={
                    "mode": mode,
                    "host": host,
                    "endpoint": parsed_spec["endpoint"],
                    "cell_output_dir": cell_out,
                    "unit_id": ctx.unit_spec.unit_id,
                    "lease_id": active_lease_id,
                },
            )

        capture_ctx = lease_lifecycle.capture_context(ctx) if parsed_spec["lease_required"] else ctx
        try:
            if capture_runner is not None:
                raw_outcome = capture_runner(capture_ctx, cell, command_plan)
            else:
                raw_outcome = _execute_default_capture(
                    capture_ctx,
                    parsed_spec,
                    cell,
                    command_plan,
                    http_controller_cls=http_controller_cls,
                    remote_runner=remote_runner,
                    lease_env_overrides=lease_lifecycle.env_overrides(),
                )
        except FileNotFoundError as exc:
            return UnitExecutionResult(
                state=UnitState.FAILED_TERMINAL, failure_class=FailureClass.TERMINAL_CONFIG,
                error_code="CAPTURE_EXECUTABLE_NOT_FOUND", message=str(exc),
            )
        except CampaignCancelledError:
            if (heartbeat_error := lease_lifecycle.heartbeat_error) is None:
                raise
            return _heartbeat_failed(heartbeat_error)

        if host != "local" and isinstance(raw_outcome, Mapping):
            atomic_write_text(
                _capture_receipt_root(ctx.campaign_dir, host, ctx.unit_spec.unit_id) / f"remote-run_{ctx.generation:08d}-attempt_{ctx.attempt_no:08d}.json",
                json.dumps({
                    "host": host, "remote_job_id": raw_outcome.get("remote_job_id"),
                    "trace_dir": raw_outcome.get("trace_dir") or cell_out,
                    "status": raw_outcome.get("status"), "exit_code": raw_outcome.get("exit_code"),
                    "drained_clean": raw_outcome.get("drained_clean"),
                    "error_code": raw_outcome.get("error_code"),
                }, sort_keys=True) + "\n", mode=0o600,
            )
        result = _classify_capture_outcome(
            ctx,
            raw_outcome,
            mode=mode,
            guards=parsed_spec["guards"],
            default_trace_dir=cell_out,
        )
        if (heartbeat_error := lease_lifecycle.heartbeat_error) is not None:
            if result.state is UnitState.UNKNOWN_EXTERNAL:
                return replace(result, error_code=heartbeat_error.error_code, message=str(heartbeat_error))
            return replace(
                result, state=UnitState.FAILED_TERMINAL, failure_class=FailureClass.TERMINAL_CONFIG,
                error_code=heartbeat_error.error_code, message=str(heartbeat_error),
            )
        if ctx.check_cancelled() or result.failure_class is FailureClass.CANCELLED:
            lease_lifecycle.release()
        return result

    def _run_s3_collect(ctx: UnitContext) -> UnitExecutionResult:
        # All S2 captures are complete; release exclusive NPU lease promptly before post-processing.
        try:
            lease_lifecycle.release()
        except MindieCoreError as exc:
            if exc.effect_state is not EffectState.UNKNOWN:
                raise
            return UnitExecutionResult(
                state=UnitState.UNKNOWN_EXTERNAL, failure_class=FailureClass.UNKNOWN_EXTERNAL,
                error_code=exc.error_code, message=str(exc),
                reconcile_hint={"host": parsed_spec["host"], **lease_lifecycle.current_info()},
            )
        if (heartbeat_error := lease_lifecycle.heartbeat_error) is not None:
            return _heartbeat_failed(heartbeat_error)
        ctx.raise_if_cancelled()
        inspected = inspect_campaign(ctx.campaign_dir)
        units = list((inspected or {}).get("units") or ())
        s2_units = [u for u in units if u.get("stage_id") == STAGE_CAPTURE]
        host = str(parsed_spec["host"])
        records: list[dict[str, Any]] = []
        total_corrupt = 0

        for urow in s2_units:
            uid = str(urow["unit_id"])
            state = str(urow["state"])
            params = json.loads(str(urow.get("params_canonical_json") or "{}"))
            succeeded = state == UnitState.SUCCEEDED.value
            receipt = _find_unit_capture_receipt(ctx.campaign_dir, urow, host) if succeeded else None
            if (
                receipt is None and succeeded and host == "local" and parsed_spec["mode"] == "online_http"
                and parsed_spec["output_dir_explicit"] and len(s2_units) == 1
                and urow["attempts"] and urow["attempts"][-1]["state"] == "ADOPTED_SUCCEEDED"
            ):
                receipt = {"trace_dir": parsed_spec["output_dir"], "custody": "operator_reconciled"}
            trace_dir = receipt["trace_dir"] if receipt is not None else None
            corrupt_dbs: list[dict[str, str | None]] = []
            qualified = receipt is not None
            error_code = urow.get("last_error_code")
            if succeeded and receipt is None:
                error_code = "CAPTURE_RECEIPT_UNCONFIRMED"
            if host == "local" and trace_dir is not None:
                corrupt_dbs = _inspect_corrupt_local_dbs(Path(trace_dir))
                total_corrupt += len(corrupt_dbs)
                rejected = frozenset(Path(db["path"]) for db in corrupt_dbs if db["path"] is not None)
                if qualified and not _has_usable_local_trace_evidence(Path(trace_dir), excluded=rejected):
                    qualified = False
                    error_code = "NO_USABLE_TRACE_EVIDENCE"

            records.append(
                {
                    "unit_id": uid,
                    "state": state,
                    "qualified": qualified,
                    "skip_reason": urow.get("skip_reason"),
                    "error_class": urow.get("last_error_class"),
                    "error_code": error_code,
                    "trace_dir": trace_dir,
                    "location_type": "local" if host == "local" else "remote_ref",
                    "host": host,
                    "cell": {
                        "batch_size": params.get("batch_size"),
                        "concurrency": params.get("concurrency"),
                        "prompt_len": params.get("prompt_len"),
                        "decode_len": params.get("decode_len"),
                        "seq_len": params.get("seq_len"),
                        "tp": params.get("tp"),
                        "ep": params.get("ep"),
                    },
                    "request_wall_ms": receipt.get("request_wall_ms") if receipt else None,
                    "corrupt_databases": corrupt_dbs,
                }
            )

        index_payload = {
            "schema": "mindie-profile-evidence-index/1",
            "mode": parsed_spec["mode"],
            "host": host,
            "total_cells": len(records),
            "succeeded_cells": sum(1 for r in records if r["qualified"]),
            "oom_pruned_cells": sum(1 for r in records if r.get("skip_reason") == "oom_dominated"),
            "corrupt_db_count": total_corrupt,
            "cells": records,
        }
        out_file = ctx.work_dir / "evidence_index.json"
        atomic_write_text(out_file, json.dumps(index_payload, indent=2, sort_keys=True) + "\n", mode=0o600)
        art = ctx.register_artifact("evidence_index", out_file, kind="evidence_index")
        return UnitExecutionResult(
            state=UnitState.SUCCEEDED,
            artifacts=(art,),
            summary={
                "total_cells": index_payload["total_cells"],
                "succeeded_cells": index_payload["succeeded_cells"],
                "oom_pruned_cells": index_payload["oom_pruned_cells"],
                "corrupt_db_count": total_corrupt,
            },
        )

    def _run_s4_analyze(ctx: UnitContext) -> UnitExecutionResult:
        ctx.raise_if_cancelled()
        collected = inspect_campaign(ctx.campaign_dir, unit_id="collect_evidence", include_attempts=False)
        assert collected is not None
        source = next(
            artifact for artifact in collected["units"][0]["artifacts"]
            if artifact["kind"] == "evidence_index" and not artifact["quarantined"]
        )
        data = Path(source["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != source["sha256"]:
            raise ProfileCaptureUsageError("Evidence index digest mismatch", error_code="CAPTURE_EVIDENCE_CORRUPT")
        evidence_index = json.loads(data)

        analysis_cfg = parsed_spec["analysis"]
        analyze_enabled = bool(parsed_spec["analyze"])
        host = str(parsed_spec["host"])
        scaling_table: list[dict[str, Any]] = []
        aggregated_anomalies: list[dict[str, Any]] = []
        analysis_errors: list[dict[str, Any]] = []
        cell_artifacts: list[ArtifactRecord] = []
        analyzed_ok_cells = 0
        analyzed_failed_cells = 0

        for entry in evidence_index.get("cells") or ():
            uid = str(entry.get("unit_id") or "")
            cell_info = entry.get("cell") or {}
            row: dict[str, Any] = {
                "unit_id": uid,
                "status": entry.get("state"),
                "skip_reason": entry.get("skip_reason"),
                "error_class": entry.get("error_class"),
                "tp": cell_info.get("tp"),
                "ep": cell_info.get("ep"),
                "batch_size": cell_info.get("batch_size"),
                "concurrency": cell_info.get("concurrency"),
                "seq_len": cell_info.get("seq_len"),
                "trace_dir": entry.get("trace_dir"),
                "analysis_ok": None,
                "analysis_error_code": None,
                "analysis_error_message": None,
                "step_ms": None,
                "bubble_pct": None,
                "hccl_pct": None,
                "aicpu_pct": None,
                "top_kernel": None,
            }
            if entry.get("qualified") and analyze_enabled:
                if analyze_runner is not None:
                    ana = analyze_runner(ctx, dict(entry), dict(parsed_spec))
                else:
                    ana = None
                    analysis_timeout = float(parsed_spec["timeouts"]["analyze_s"])
                    if parsed_spec["mode"] in {"cann9_mspti_fast", "cann9_aclprof_deep"}:
                        ana = _summarize_fast_capture(
                            ctx, entry["trace_dir"], host, int(analysis_cfg["top_n"]), analysis_timeout,
                            float(parsed_spec["timeouts"]["cleanup_grace_s"]), remote_runner,
                        )
                    if ana is None:
                        ana = profiler_bridge.run_inplace_profile_analysis(
                            entry["trace_dir"],
                            host=host,
                            auto_step=bool(analysis_cfg.get("auto_step", True)),
                            full_range=bool(analysis_cfg.get("full_range", False)),
                            step_window=analysis_cfg.get("step_window"),
                            source=str(analysis_cfg.get("source") or "auto"),
                            top_n=int(analysis_cfg.get("top_n", 12)),
                            group_by=str(analysis_cfg.get("group_by") or "variant"),
                            request_wall_ms=entry.get("request_wall_ms"),
                            timeout_s=max(10.0, analysis_timeout),
                            machines=machines,
                            remote_runner=remote_runner,
                        )
                if isinstance(ana, Mapping):
                    per_cell_file = ctx.work_dir / f"{uid}_analysis.json"
                    atomic_write_text(per_cell_file, json.dumps(dict(ana), indent=2, sort_keys=True) + "\n", mode=0o600)
                    cell_artifacts.append(
                        ctx.register_artifact(f"{uid}_analysis", per_cell_file, kind="cell_analysis")
                    )
                    if ana.get("ok") is False:
                        analyzed_failed_cells += 1
                        err_code = str(ana.get("error_code") or "INPLACE_ANALYSIS_FAILED")
                        err_msg = str(
                            ana.get("error_message")
                            or ana.get("message")
                            or "In-place profile analysis returned ok=false"
                        )
                        row["status"] = "ANALYSIS_FAILED"
                        row["analysis_ok"] = False
                        row["analysis_error_code"] = err_code
                        row["analysis_error_message"] = err_msg[:512]
                        analysis_errors.append(
                            {"unit_id": uid, "error_code": err_code, "error_message": err_msg[:512]}
                        )
                    else:
                        analyzed_ok_cells += 1
                        row["analysis_ok"] = True
                        decomp = ana.get("decomposition") if isinstance(ana.get("decomposition"), Mapping) else {}
                        row["step_ms"] = decomp.get("step_ms")
                        row["bubble_pct"] = decomp.get("bubble_pct")
                        row["hccl_pct"] = decomp.get("hccl_pct")
                        row["aicpu_pct"] = decomp.get("aicpu_pct")
                        top_k = ana.get("top_kernels")
                        if isinstance(top_k, Sequence) and top_k and isinstance(top_k[0], Mapping):
                            row["top_kernel"] = top_k[0].get("name")
                        for flag in ana.get("anomalies") or ():
                            if isinstance(flag, Mapping):
                                aggregated_anomalies.append({"unit_id": uid, **dict(flag)})
                else:
                    analyzed_failed_cells += 1
                    row["status"] = "ANALYSIS_FAILED"
                    row["analysis_ok"] = False
                    row["analysis_error_code"] = "INVALID_ANALYSIS_PAYLOAD"
                    row["analysis_error_message"] = f"Unexpected analysis return type: {type(ana).__name__}"
                    analysis_errors.append(
                        {
                            "unit_id": uid,
                            "error_code": "INVALID_ANALYSIS_PAYLOAD",
                            "error_message": row["analysis_error_message"],
                        }
                    )
            scaling_table.append(row)

        rollup = _bound_rollup_payload(
            {
                "schema": "mindie-profile-capture-rollup/1",
                "campaign_id": ctx.campaign_id,
                "mode": parsed_spec["mode"],
                "host": host,
                "env_fingerprint_id": parsed_spec["env_fingerprint_id"],
                "zero_raw_pull": True,
                "analyze_enabled": analyze_enabled,
                "total_cells": int(evidence_index.get("total_cells", len(scaling_table))),
                "succeeded_cells": int(evidence_index.get("succeeded_cells", 0)),
                "analyzed_ok_cells": analyzed_ok_cells,
                "analyzed_failed_cells": analyzed_failed_cells,
                "oom_pruned_cells": int(evidence_index.get("oom_pruned_cells", 0)),
                "analysis_errors": analysis_errors,
                "anomalies": aggregated_anomalies,
                "scaling_table": scaling_table,
            }
        )
        rollup_file = ctx.work_dir / "profile_capture_rollup.json"
        atomic_write_text(rollup_file, json.dumps(rollup, indent=2, sort_keys=True) + "\n", mode=0o600)
        rollup_art = ctx.register_artifact("anomaly_rollup", rollup_file, kind="anomaly_rollup")
        summary_dict = {
            "zero_raw_pull": True,
            "succeeded_cells": rollup["succeeded_cells"],
            "analyzed_ok_cells": analyzed_ok_cells,
            "analyzed_failed_cells": analyzed_failed_cells,
            "oom_pruned_cells": rollup["oom_pruned_cells"],
            "anomaly_count": len(rollup["anomalies"]),
            "rollup_path": str(rollup_file),
        }
        if analyzed_failed_cells > 0:
            first_err = analysis_errors[0]
            return UnitExecutionResult(
                state=UnitState.FAILED_TERMINAL,
                failure_class=FailureClass.TERMINAL_CONFIG,
                error_code=str(first_err["error_code"]),
                message=(
                    f"In-place profile analysis failed for {analyzed_failed_cells} cell(s): "
                    f"{first_err['error_message']}"
                ),
                artifacts=(rollup_art, *cell_artifacts),
                summary=summary_dict,
            )
        if analyze_enabled and not analyzed_ok_cells:
            failed = next((cell for cell in evidence_index["cells"] if cell.get("error_code")), None)
            return UnitExecutionResult(
                state=UnitState.FAILED_TERMINAL, failure_class=FailureClass.TERMINAL_CONFIG,
                error_code=failed["error_code"] if failed else "NO_ANALYZED_CAPTURES",
                message="No capture produced usable analysis evidence.",
                artifacts=(rollup_art, *cell_artifacts), summary=summary_dict,
            )
        return UnitExecutionResult(
            state=UnitState.SUCCEEDED,
            artifacts=(rollup_art, *cell_artifacts),
            summary=summary_dict,
        )

    def _executor(ctx: UnitContext) -> UnitExecutionResult:
        stage = ctx.unit_spec.stage_id
        if stage == STAGE_PREFLIGHT:
            return _run_s0_preflight(ctx)
        if stage == STAGE_PREPARE:
            return _run_s1_prepare(ctx)
        if stage == STAGE_CAPTURE:
            return _run_s2_capture(ctx)
        if stage == STAGE_COLLECT:
            return _run_s3_collect(ctx)
        if stage == STAGE_ANALYZE:
            return _run_s4_analyze(ctx)
        return UnitExecutionResult(
            state=UnitState.FAILED_TERMINAL,
            failure_class=FailureClass.TERMINAL_CONFIG,
            error_code="UNKNOWN_STAGE",
            message=f"Unsupported profile-capture stage: {stage!r}",
        )

    _executor.close = lease_lifecycle.release  # type: ignore[attr-defined]
    return _executor, lease_lifecycle


def make_profile_capture_executor(
    spec: Mapping[str, Any] | Path | str | None = None,
    *,
    capture_runner: Callable[[UnitContext, dict[str, Any], dict[str, Any]], CaptureObservation] | None = None,
    analyze_runner: Callable[[UnitContext, dict[str, Any], dict[str, Any]], Any] | None = None,
    preflight_runner: Callable[[UnitContext, dict[str, Any]], PreflightObservation] | None = None,
    lease_manager: Any | None = None,
    http_controller_cls: type[Any] | None = None,
    remote_runner: Any | None = None,
    machines: Sequence[Any] | Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> UnitExecutor:
    """[Cohesive-Pipeline] Build the 5-stage `UnitExecutor` driving Workflow 1 (`profile-capture`)."""
    executor, _ = _make_profile_capture_executor_with_lease(
        spec,
        capture_runner=capture_runner,
        analyze_runner=analyze_runner,
        preflight_runner=preflight_runner,
        lease_manager=lease_manager,
        http_controller_cls=http_controller_cls,
        remote_runner=remote_runner,
        machines=machines,
        **kwargs,
    )
    return executor


def run_profile_capture(
    spec: Mapping[str, Any] | Path | str | None = None,
    *,
    options: WorkflowRunOptions | None = None,
    kernel: CampaignKernel | None = None,
    capture_runner: Callable[[UnitContext, dict[str, Any], dict[str, Any]], CaptureObservation] | None = None,
    analyze_runner: Callable[[UnitContext, dict[str, Any], dict[str, Any]], Any] | None = None,
    preflight_runner: Callable[[UnitContext, dict[str, Any]], PreflightObservation] | None = None,
    lease_manager: Any | None = None,
    http_controller_cls: type[Any] | None = None,
    remote_runner: Any | None = None,
    machines: Sequence[Any] | Mapping[str, Any] | None = None,
    cancel_event: threading.Event | None = None,
    reconcile_running_hook: ReconcileRunningHook | None = None,
    **kwargs: Any,
) -> CampaignSummary:
    """Create and execute a resumable `profile-capture` campaign."""
    opts = options if options is not None else WorkflowRunOptions()
    resolved_kernel = kernel if kernel is not None else CampaignKernel(state_dir=opts.state_dir)
    if opts.resume and opts.campaign_id and spec is None and not kwargs:
        return resume_profile_capture(
            opts.campaign_id,
            options=opts,
            kernel=resolved_kernel,
            capture_runner=capture_runner,
            analyze_runner=analyze_runner,
            preflight_runner=preflight_runner,
            lease_manager=lease_manager,
            http_controller_cls=http_controller_cls,
            remote_runner=remote_runner,
            machines=machines,
            cancel_event=cancel_event,
            reconcile_running_hook=reconcile_running_hook,
        )
    campaign_spec = build_profile_capture_campaign_spec(spec, **kwargs)
    executor, lease_lifecycle = _make_profile_capture_executor_with_lease(
        campaign_spec.metadata["profile_capture_spec"],
        capture_runner=capture_runner,
        analyze_runner=analyze_runner,
        preflight_runner=preflight_runner,
        lease_manager=lease_manager,
        http_controller_cls=http_controller_cls,
        remote_runner=remote_runner,
        machines=machines,
    )
    try:
        summary = resolved_kernel.run(
            campaign_spec,
            executor,
            options=opts,
            cancel_event=cancel_event,
            reconcile_running_hook=reconcile_running_hook,
        )
        if opts.dry_run:
            receipt = _capture_preflight(
                campaign_spec.metadata["profile_capture_spec"],
                campaign_id=summary.campaign_id, check_local=capture_runner is None,
            )
            return replace(summary, preflight=receipt)
        return summary
    finally:
        lease_lifecycle.release()


def resume_profile_capture(
    campaign_id: str,
    *,
    options: WorkflowRunOptions | None = None,
    kernel: CampaignKernel | None = None,
    capture_runner: Callable[[UnitContext, dict[str, Any], dict[str, Any]], CaptureObservation] | None = None,
    analyze_runner: Callable[[UnitContext, dict[str, Any], dict[str, Any]], Any] | None = None,
    preflight_runner: Callable[[UnitContext, dict[str, Any]], PreflightObservation] | None = None,
    lease_manager: Any | None = None,
    http_controller_cls: type[Any] | None = None,
    remote_runner: Any | None = None,
    machines: Sequence[Any] | Mapping[str, Any] | None = None,
    cancel_event: threading.Event | None = None,
    reconcile_running_hook: ReconcileRunningHook | None = None,
    **kwargs: Any,
) -> CampaignSummary:
    """Resume an existing `profile-capture` campaign by `campaign_id` with zero duplicate work."""
    base_opts = options if options is not None else WorkflowRunOptions()
    resolved_kernel = kernel if kernel is not None else CampaignKernel(state_dir=base_opts.state_dir)
    cdir = resolved_kernel.campaign_dir(campaign_id)
    inspected = inspect_campaign(cdir, include_attempts=False)
    if inspected is None:
        raise CampaignNotFoundError(campaign_id, cdir)

    camp = inspected["campaign"]
    if str(camp.get("workflow_type")) != WORKFLOW_TYPE.value:
        raise CampaignSpecMismatchError(
            campaign_id,
            f"existing campaign has workflow_type={camp.get('workflow_type')!r}, expected {WORKFLOW_TYPE.value!r}",
            error_code="CAMPAIGN_WORKFLOW_MISMATCH",
        )

    spec_doc = json.loads(str(camp["spec_canonical_json"]))
    saved_spec = dict((spec_doc.get("metadata") or {}).get("profile_capture_spec") or {})
    if spec_doc.get("env_fingerprint_id"):
        saved_spec["env_fingerprint_id"] = str(spec_doc["env_fingerprint_id"])

    campaign_spec = replace(build_profile_capture_campaign_spec(saved_spec), campaign_id=campaign_id)
    executor, lease_lifecycle = _make_profile_capture_executor_with_lease(
        saved_spec,
        capture_runner=capture_runner,
        analyze_runner=analyze_runner,
        preflight_runner=preflight_runner,
        lease_manager=lease_manager,
        http_controller_cls=http_controller_cls,
        remote_runner=remote_runner,
        machines=machines,
        **kwargs,
    )

    from_stage = base_opts.from_stage
    if base_opts.retry_failed and from_stage is None:
        units = inspected.get("units") or ()
        has_retryable_s2 = any(
            u.get("stage_id") == STAGE_CAPTURE and u.get("state") == UnitState.FAILED_RETRYABLE.value
            for u in units
        )
        s3_done = any(
            u.get("stage_id") == STAGE_COLLECT and u.get("state") == UnitState.SUCCEEDED.value
            for u in units
        )
        if has_retryable_s2 and s3_done:
            from_stage = STAGE_COLLECT

    resume_opts = replace(
        base_opts,
        campaign_id=campaign_id,
        resume=True,
        from_stage=from_stage,
    )
    try:
        summary = resolved_kernel.run(
            campaign_spec,
            executor,
            options=resume_opts,
            cancel_event=cancel_event,
            reconcile_running_hook=reconcile_running_hook,
        )
        if resume_opts.dry_run:
            return replace(summary, preflight=_capture_preflight(
                saved_spec, campaign_id=campaign_id, check_local=False,
            ))
        return summary
    finally:
        lease_lifecycle.release()


def _registered_workflow_runner(
    options: WorkflowRunOptions,
    params: Mapping[str, Any],
) -> CampaignSummary:
    if options.resume and options.campaign_id:
        return resume_profile_capture(options.campaign_id, options=options)
    return run_profile_capture(params, options=options)


DEFAULT_WORKFLOW_REGISTRY.register(WORKFLOW_TYPE, _registered_workflow_runner)
