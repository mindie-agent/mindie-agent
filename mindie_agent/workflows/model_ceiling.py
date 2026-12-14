# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Workflow 3 (`model-ceiling`): pure-CPU roofline, 4D efficiency & SLA/PD Pareto.

[Role] Evaluates theoretical roofline, 4D efficiency breakdown, multi-SKU comparison, and
colocated vs PD-disaggregation Pareto frontiers through the resumable `CampaignKernel`
using `mindie_agent.integrations.sim_adapter` exclusively, with auto-discovered read-only user
calibration overlays, `offload.router` remote CPU-pool dispatch, and bounded child-process isolation.
[Invariants]
- Strictly pure-CPU (zero device context): invokes `sim_bridge.assert_dev_zero_ctx()` and NEVER
  imports `mindie_sim`, `mindie_profiler`, `torch`, `torch_npu`, or `subprocess`.
- Domain-1 fail-fast: explicit `deployment_mode` required; rejects `"auto"` or invalid values
  with `ExitCode.USAGE_ERROR` (2).
- Calibration overlay honesty: read-only via `sim_bridge.load_sim_calibration_bundle`, zero
  `_data/` writes, fail-closed `CalibrationSkuMismatchError` (exit 2) unless overridden, and
  explicit `covered_families` / `baseline_fallback_families` in JSON and Markdown outputs.
- Every `except OSError:` is preceded by `except TimeoutError: raise`.
[Timeouts & Locks] Pure-CPU grid workflow with bounded per-cell timeout (`MINDIE_WORKFLOW_SIM_TIMEOUT_S`,
host-specific default) and a total sweep budget; serialized per campaign by `CampaignKernel` `campaign.lock`.
[Side-Effect Policy] Zero disk writes on import, validation errors, or `--dry-run`; atomic
artifacts written via `core.io.atomic_write_text` to `<campaign_dir>/artifacts/` and optional `out_dir`.
"""

from __future__ import annotations

import base64
import contextlib
import csv
import hashlib
import importlib
import io
import json
import logging
import math
import os
import re
import signal
import sqlite3
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from datetime import UTC, datetime
from functools import cache, partial
from pathlib import Path
from threading import Event
from typing import Any, Literal, Protocol, TypedDict

from mindie_agent.contracts.digest import canonical_sha256
from mindie_agent.core.api import Deadline
from mindie_agent.core.dfx_progress import SimHeartbeatEmitter
from mindie_agent.core.io import atomic_write_text, safe_read_bounded
from mindie_agent.core.outcome import EffectState, ExitCode, MindieCoreError, PreconditionError
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.core.result import rehydrate_worker_error, serialize_worker_error
from mindie_agent.core.task_target import resolve_task_target, task_target
from mindie_agent.integrations.api import DEFAULT_SERVING_STACK, SUPPORTED_SERVING_STACKS
from mindie_agent.workflows.api import (
    DEFAULT_WORKFLOW_REGISTRY,
    SUMMARY_MAX_BYTES,
    ArtifactRecord,
    CalibrationSkuMismatchError,
    CampaignCancelledError,
    CampaignError,
    CampaignNotFoundError,
    CampaignSpec,
    CampaignSpecMismatchError,
    CampaignState,
    CampaignSummary,
    DomainResult,
    DomainVerdict,
    FailureClass,
    ModelBlueprint,
    ModelCeilingOptions,
    StageSpec,
    UnitContext,
    UnitExecutionResult,
    UnitState,
    WorkflowRunOptions,
    WorkflowType,
    WorkUnitSpec,
)
from mindie_agent.workflows.calibrate_stack import (
    discover_calibration_bundle,
    verify_workflow_calibration_bundle,
)
from mindie_agent.workflows.calibration_staging import (
    build_calibration_bundle_stage,
    collect_calibration_bundle_members,
    extract_calibration_bundle_stage,
)
from mindie_agent.workflows.kernel import (
    CampaignKernel,
    _sealed_resume_metadata,
    bind_sim_reproduction,
    inspect_campaign,
    resolve_campaigns_root,
    validate_workflow_model_target,
)

__all__ = (
    "CEILING_REPORT_SCHEMA",
    "KV_TRANSFER_HEADROOM_MIN_RATIO",
    "VALID_DEPLOYMENT_MODES",
    "VALID_SOLVE_MODES",
    "VALID_STACKS",
    "WORKFLOW_TYPE",
    "CeilingGridCell",
    "CeilingUsageError",
    "AnalyticalCellOutcome",
    "CellEvaluator",
    "ResolvedModelTarget",
    "build_model_ceiling_campaign_spec",
    "compute_pareto_frontier",
    "compute_sku_comparison_matrix",
    "enrich_pd_vs_colocated_analysis",
    "parse_contexts",
    "parse_num_devices",
    "parse_skus",
    "parse_sla_values",
    "render_ceiling_summary_markdown",
    "render_pareto_csv",
    "resume_model_ceiling",
    "run_model_ceiling",
    "validate_calibration_overlay",
    "validate_ceiling_deployment_mode",
)

WORKFLOW_TYPE: WorkflowType = WorkflowType.MODEL_CEILING
CEILING_REPORT_SCHEMA: str = "mindie-workflow.ceiling-report/1"
_WORKFLOW_SPEC_SCHEMA: str = "mindie-model-ceiling-spec/1"
_CELL_ARTIFACT_SCHEMA: str = "mindie-workflow.ceiling-cell/1"
_SERVING_PLAN_SCHEMA = "mindie-sim.serving-plan/2"

VALID_DEPLOYMENT_MODES: tuple[str, ...] = (
    "colocated",
    "pd_disaggregated",
    "pd_prefill",
    "pd_decode",
    "compare_colocated_vs_pd",
)
VALID_STACKS = SUPPORTED_SERVING_STACKS
_ANALYTICAL_PREVIEW_MODE = "analytical_preview"
VALID_SOLVE_MODES: tuple[str, ...] = ("analytical", "modeling", "simulation", _ANALYTICAL_PREVIEW_MODE)

KV_TRANSFER_HEADROOM_MIN_RATIO: float = 1.15

_DEFAULT_CONTEXTS: tuple[tuple[int, int], ...] = ((4096, 1024),)
_DEFAULT_TPOT_SLA_MS: float = 50.0
_DEFAULT_PREFILL_TTFT_SLA_MS: float = 2000.0
_MAX_MODEL_FILE_BYTES: int = 16 * 1024 * 1024
_REMOTE_B64_ARG_CHUNK_BYTES: int = 65_536
_MAX_REMOTE_PAYLOAD_B64_BYTES: int = 1_500_000
_DOMINANCE_EPS: float = 1e-9
_UNSET: Any = object()
_LOGGER = logging.getLogger(__name__)

_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MISMATCH_SKU_RE = re.compile(
    r"bundle SKU ['\"]([^'\"]+)['\"].*target SKU ['\"]([^'\"]+)['\"]",
    re.IGNORECASE,
)

class CeilingUsageError(CampaignError):
    """Fail-closed usage/validation error for `model-ceiling` (ExitCode.USAGE_ERROR = 2)."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "CEILING_USAGE_ERROR",
        remediation: str = "Verify --model, --sku/--skus, --deployment-mode, SLA, and bundle options.",
    ) -> None:
        super().__init__(
            message,
            error_code=error_code,
            remediation=remediation,
            reportable=False,
            exit_code=ExitCode.USAGE_ERROR,
            effect_state=EffectState.NOT_APPLIED,
            retryable=False,
        )



def _calibration_failure(
    message: str, *, error_code: str = "CALIBRATION_BUNDLE_INVALID", remediation: str | None = None,
) -> CeilingUsageError:
    if error_code in ("CALIBRATION_BUNDLE_UNREADABLE", "CALIBRATION_BUNDLE_NOT_FOUND"):
        return CeilingUsageError(message, error_code="CALIBRATION_BUNDLE_INVALID", remediation=remediation or "Verify --calibration-bundle.")
    return CeilingUsageError(message, error_code="CALIBRATION_BUNDLE_INVALID")


_collect_calibration_bundle_members = partial(collect_calibration_bundle_members, failure=_calibration_failure)
_build_calibration_bundle_stage = partial(build_calibration_bundle_stage, failure=_calibration_failure)
_extract_calibration_bundle_stage = partial(extract_calibration_bundle_stage, failure=_calibration_failure)


@dataclass(frozen=True, slots=True)
class CeilingGridCell:
    """One deterministic pure-CPU evaluation point in the model-ceiling sweep grid."""

    sku: str
    topology_preset: str
    num_devices: int
    deployment_mode: str
    prompt_tokens: int
    output_tokens: int
    ttft_sla_ms: float | None
    tpot_sla_ms: float | None
    quant: str | None = None
    kv_cache_dtype: str | None = None
    stack: str = DEFAULT_SERVING_STACK
    solve_mode: str = "modeling"

    def to_params(self) -> dict[str, Any]:
        return {
            "sku": self.sku,
            "topology_preset": self.topology_preset,
            "num_devices": self.num_devices,
            "deployment_mode": self.deployment_mode,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "ttft_sla_ms": self.ttft_sla_ms,
            "tpot_sla_ms": self.tpot_sla_ms,
            "quant": self.quant,
            "kv_cache_dtype": self.kv_cache_dtype,
            "stack": self.stack,
            "solve_mode": self.solve_mode,
        }


@dataclass(frozen=True, slots=True)
class ResolvedModelTarget:
    """Normalized model specification ready for deterministic hashing and `sim_bridge` calls."""

    model_id: str
    model_digest: str
    sim_input: str | Mapping[str, Any]
    architecture_family: str
    total_params_b: float | None = None
    active_params_b: float | None = None
    model_coverage: str = "complete"
    unmodeled_features: tuple[str, ...] = ()
    source_kind: str = "catalog"
    source_ref: str = ""

    def to_report_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "blueprint_sha256": self.model_digest,
            "architecture_family": self.architecture_family,
            "total_params_b": self.total_params_b,
            "active_params_b": self.active_params_b,
            "model_coverage": self.model_coverage,
            "unmodeled_features": list(self.unmodeled_features),
            "source_kind": self.source_kind,
        }

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_digest": self.model_digest,
            "sim_input": (
                dict(self.sim_input) if isinstance(self.sim_input, Mapping) else str(self.sim_input)
            ),
            "architecture_family": self.architecture_family,
            "total_params_b": self.total_params_b,
            "active_params_b": self.active_params_b,
            "model_coverage": self.model_coverage,
            "unmodeled_features": list(self.unmodeled_features),
            "source_kind": self.source_kind,
            "source_ref": self.source_ref,
        }

    @classmethod
    def from_metadata_dict(cls, raw: Mapping[str, Any]) -> ResolvedModelTarget:
        sim_in = raw.get("sim_input")
        sim_input: str | Mapping[str, Any] = (
            dict(sim_in) if isinstance(sim_in, Mapping) else str(sim_in or raw.get("model_id") or "")
        )
        return cls(
            model_id=str(raw.get("model_id") or "unknown-model"),
            model_digest=str(raw.get("model_digest") or ""),
            sim_input=sim_input,
            architecture_family=str(raw.get("architecture_family") or "unknown"),
            total_params_b=_safe_float(raw.get("total_params_b")),
            active_params_b=_safe_float(raw.get("active_params_b")),
            model_coverage=str(raw.get("model_coverage") or "complete"),
            unmodeled_features=tuple(str(x) for x in (raw.get("unmodeled_features") or ())),
            source_kind=str(raw.get("source_kind") or "catalog"),
            source_ref=str(raw.get("source_ref") or ""),
        )


class CeilingMetrics(TypedDict):
    ttft_ms: float | None
    tpot_ms: float | None
    goodput_output_tps_per_die: float
    goodput_prefill_tps_per_die: float
    max_batch_feasible: int
    hbm_used_gib_per_die: float | None
    hbm_capacity_gib_per_die: float | None
    hbm_utilization: float | None
    hbm_usable_gib_per_die: float | None


@dataclass(frozen=True, slots=True)
class AnalyticalCellOutcome:
    feasible: bool
    metrics: CeilingMetrics
    provenance: str
    infeasible_reason: str | None = None
    parallel: Mapping[str, Any] | None = None
    roofline: Mapping[str, Any] | None = None
    efficiency_4d: Mapping[str, Any] | None = None
    top_bottleneck_families: Sequence[str] = ()
    pd_analysis: Mapping[str, Any] | None = None
    calibration_overlay: Mapping[str, Any] | None = None


class CellEvaluator(Protocol):
    """Injectable evaluator protocol for deterministic unit tests and real `sim_bridge` runs."""

    def __call__(
        self,
        cell: CeilingGridCell,
        model_target: ResolvedModelTarget,
        calibration_overlay: Mapping[str, Any] | None,
        *,
        allow_cross_sku_overlay: bool,
        solve_kwargs: Mapping[str, Any],
    ) -> AnalyticalCellOutcome | Mapping[str, Any]: ...


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _safe_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = float(value)
    except (OverflowError, TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _safe_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _slug(text: str, *, max_len: int = 24) -> str:
    cleaned = _SLUG_RE.sub("_", str(text).strip().lower()).strip("._-")
    return (cleaned or "x")[:max_len]


def _normalize_stack(stack: str) -> str:
    from mindie_agent.integrations.sim_adapter import normalize_serving_stack_id

    resolved = normalize_serving_stack_id(stack, canonical_separators=True)
    if resolved not in VALID_STACKS:
        raise CeilingUsageError(
            f"Unsupported stack {stack!r}; expected one of {', '.join(VALID_STACKS)}.",
            error_code="INVALID_STACK",
        )
    return resolved


def _normalize_solve_mode(mode: str | None, solve_mode: str | None) -> str:
    m1 = mode.strip().lower() if isinstance(mode, str) and mode.strip() else None
    m2 = solve_mode.strip().lower() if isinstance(solve_mode, str) and solve_mode.strip() else None
    if m1 is not None and m2 is not None and m1 != m2:
        raise CeilingUsageError(
            f"Conflicting mode={mode!r} and solve_mode={solve_mode!r}; pass only one.",
            error_code="INVALID_SOLVE_MODE",
        )
    resolved = m2 or m1 or "modeling"
    if resolved not in VALID_SOLVE_MODES:
        raise CeilingUsageError(
            f"Unsupported solve mode {resolved!r}; expected one of {', '.join(VALID_SOLVE_MODES)}.",
            error_code="INVALID_SOLVE_MODE",
        )
    return resolved


def validate_ceiling_deployment_mode(deployment_mode: str | None) -> tuple[str, tuple[str, ...]]:
    """Validate explicit deployment_mode (rejects 'auto' or invalid values with exit 2)."""
    import mindie_agent.integrations.sim_adapter as sim_bridge

    raw = deployment_mode.strip().lower() if isinstance(deployment_mode, str) else ""
    if raw == "compare_colocated_vs_pd":
        return "compare_colocated_vs_pd", ("colocated", "pd_disaggregated")
    if raw in ("colocated", "pd_disaggregated", "pd_prefill", "pd_decode"):
        mode_checked, hint = sim_bridge.validate_deployment_mode(raw, command_name="model-ceiling")
        if hint is not None or mode_checked is None:
            raise CeilingUsageError(
                hint.problem if hint is not None else f"Invalid deployment_mode={deployment_mode!r}",
                error_code="INVALID_DEPLOYMENT_MODE",
                remediation=hint.suggestion if hint is not None else "",
            )
        return str(mode_checked), (str(mode_checked),)

    _, hint = sim_bridge.validate_deployment_mode(raw or None, command_name="model-ceiling")
    problem = (
        "Explicit --deployment-mode='auto' is forbidden; model-ceiling never guesses deployment topology."
        if raw == "auto"
        else (
            hint.problem
            if hint is not None
            else f"Invalid deployment_mode={deployment_mode!r}; expected one of {', '.join(VALID_DEPLOYMENT_MODES)}."
        )
    )
    raise CeilingUsageError(
        problem,
        error_code="INVALID_DEPLOYMENT_MODE",
        remediation=(
            f"Pass --deployment-mode with one of: {', '.join(VALID_DEPLOYMENT_MODES)}."
        ),
    )


def _resolve_hardware_target(raw_sku: str) -> tuple[str, str | None]:
    from mindie_agent.integrations import sim_adapter

    token = "".join(raw_sku.lower().split())
    target = sim_adapter.resolve_ceiling_hardware(token)
    if target is None:
        # The profiler catalog still carries legacy SKU spellings.
        from mindie_agent.integrations.profiler_adapter import resolve_hardware_sku

        canonical = resolve_hardware_sku(token)
        target = sim_adapter.resolve_ceiling_hardware(canonical) if canonical else None
    if target is None:
        raise CeilingUsageError(f"Unsupported Ascend hardware SKU {raw_sku!r}.", error_code="UNSUPPORTED_SKU")
    return target


def _parse_sku_tokens(sku: str | None, skus: Sequence[str] | str | None) -> tuple[str, ...]:
    items = (skus,) if isinstance(skus, str) else (skus if skus is not None else ())
    if not isinstance(items, Sequence) or any(not isinstance(item, str) for item in items):
        raise CeilingUsageError(f"Invalid SKU list {skus!r}.", error_code="INVALID_SKU")
    raw_tokens = [token.strip() for item in (*items, sku or "") for token in item.split(",") if token.strip()]

    if not raw_tokens:
        raise CeilingUsageError(
            "At least one Ascend target SKU is required via `sku` or `skus`.",
            error_code="MISSING_SKU",
        )

    return tuple(raw_tokens)


def parse_skus(
    sku: str | None = None,
    skus: Sequence[str] | str | None = None,
) -> tuple[str, ...]:
    """Parse single or multi-SKU input into deduplicated canonical Ascend SKU names."""
    import mindie_agent.integrations.sim_adapter as sim_bridge

    sim_bridge.assert_dev_zero_ctx()
    return tuple(dict.fromkeys(_resolve_hardware_target(token)[0] for token in _parse_sku_tokens(sku, skus)))


def parse_num_devices(num_devices: int | Sequence[int] | str = 8) -> tuple[int, ...]:
    """Parse single or comma-separated/sequence device counts into strictly positive ints."""
    raw_items: list[Any]
    if isinstance(num_devices, bool):
        raise CeilingUsageError("num_devices must be a positive integer.", error_code="INVALID_NUM_DEVICES")
    if isinstance(num_devices, int):
        raw_items = [num_devices]
    elif isinstance(num_devices, str):
        raw_items = [tok.strip() for tok in num_devices.split(",") if tok.strip()]
    elif isinstance(num_devices, Sequence):
        raw_items = list(num_devices)
    else:
        raise CeilingUsageError(
            f"Unsupported num_devices value: {num_devices!r}",
            error_code="INVALID_NUM_DEVICES",
        )

    if not raw_items:
        raise CeilingUsageError("num_devices must contain at least one count.", error_code="INVALID_NUM_DEVICES")

    parsed: list[int] = []
    seen: set[int] = set()
    for item in raw_items:
        if isinstance(item, bool):
            raise CeilingUsageError(f"Invalid num_devices entry: {item!r}", error_code="INVALID_NUM_DEVICES")
        try:
            val = int(item)
        except (TypeError, ValueError) as exc:
            raise CeilingUsageError(
                f"Invalid num_devices entry {item!r}: expected integer >= 1.",
                error_code="INVALID_NUM_DEVICES",
            ) from exc
        if val < 1:
            raise CeilingUsageError(
                f"num_devices must be >= 1, got {val}.",
                error_code="INVALID_NUM_DEVICES",
            )
        if val not in seen:
            seen.add(val)
            parsed.append(val)
    return tuple(parsed)


def _parse_single_context_token(token: Any) -> tuple[int, int]:
    if isinstance(token, Mapping):
        p = _safe_int(token.get("prompt_tokens") if "prompt_tokens" in token else token.get("prompt"))
        o = _safe_int(token.get("output_tokens") if "output_tokens" in token else token.get("output"))
    elif isinstance(token, str):
        cleaned = token.strip()
        sep = ":" if ":" in cleaned else ("x" if "x" in cleaned.lower() else "")
        if not sep:
            raise CeilingUsageError(
                f"Invalid context token {token!r}; expected 'PROMPT:OUTPUT' (e.g. '4096:1024').",
                error_code="INVALID_CONTEXT",
            )
        parts = re.split(r"[:xX]", cleaned, maxsplit=1)
        if len(parts) != 2:
            raise CeilingUsageError(f"Invalid context token {token!r}.", error_code="INVALID_CONTEXT")
        p = _safe_int(parts[0].strip())
        o = _safe_int(parts[1].strip())
    elif isinstance(token, Sequence) and len(token) == 2:
        p = _safe_int(token[0])
        o = _safe_int(token[1])
    else:
        raise CeilingUsageError(
            f"Invalid context specification {token!r}; expected (prompt_tokens, output_tokens) or 'PROMPT:OUTPUT'.",
            error_code="INVALID_CONTEXT",
        )

    if p is None or o is None or p < 1 or o < 1:
        raise CeilingUsageError(
            f"Context prompt_tokens and output_tokens must be integers >= 1, got {token!r}.",
            error_code="INVALID_CONTEXT",
        )
    return p, o


def parse_contexts(
    contexts: Sequence[tuple[int, int] | str | Mapping[str, Any]] | str | None = None,
) -> tuple[tuple[int, int], ...]:
    """Parse context specifications into deduplicated `(prompt_tokens, output_tokens)` tuples."""
    if contexts is None:
        return _DEFAULT_CONTEXTS
    if isinstance(contexts, str):
        raw_items: list[Any] = [tok.strip() for tok in contexts.split(",") if tok.strip()]
    elif isinstance(contexts, Sequence):
        if (
            len(contexts) == 2
            and isinstance(contexts[0], int)
            and not isinstance(contexts[0], bool)
            and isinstance(contexts[1], int)
            and not isinstance(contexts[1], bool)
        ):
            raw_items = [contexts]
        else:
            raw_items = list(contexts)
    else:
        raise CeilingUsageError(f"Unsupported contexts type: {type(contexts).__name__}", error_code="INVALID_CONTEXT")

    if not raw_items:
        raise CeilingUsageError("contexts must contain at least one prompt:output pair.", error_code="INVALID_CONTEXT")

    out: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for item in raw_items:
        pair = _parse_single_context_token(item)
        if pair not in seen:
            seen.add(pair)
            out.append(pair)
    return tuple(out)


def parse_sla_values(
    values: float | int | Sequence[float | int | None] | str | None,
    *,
    name: str,
    allow_none: bool = True,
) -> tuple[float | None, ...]:
    """Parse scalar, CSV string, or sequence SLA values into validated positive finite floats."""
    if values is None:
        if allow_none:
            return (None,)
        raise CeilingUsageError(f"{name} is required and must be > 0.", error_code="INVALID_SLA")
    if isinstance(values, bool):
        raise CeilingUsageError(f"{name} must be a positive number, got {values!r}.", error_code="INVALID_SLA")
    if isinstance(values, (int, float)):
        raw_items: list[Any] = [values]
    elif isinstance(values, str):
        raw_items = [tok.strip() for tok in values.split(",") if tok.strip()]
    elif isinstance(values, Sequence):
        raw_items = list(values)
    else:
        raise CeilingUsageError(f"Unsupported {name} value: {values!r}", error_code="INVALID_SLA")

    if not raw_items:
        if allow_none:
            return (None,)
        raise CeilingUsageError(f"{name} cannot be empty.", error_code="INVALID_SLA")

    out: list[float | None] = []
    seen: set[float | None] = set()
    for item in raw_items:
        if item is None or (isinstance(item, str) and item.lower() in {"none", "null", "unconstrained"}):
            if not allow_none:
                raise CeilingUsageError(f"{name} cannot be None.", error_code="INVALID_SLA")
            if None not in seen:
                seen.add(None)
                out.append(None)
            continue
        parsed = _safe_float(item)
        if parsed is None or parsed <= 0.0:
            raise CeilingUsageError(
                f"{name} entries must be finite numbers > 0, got {item!r}.",
                error_code="INVALID_SLA",
            )
        if parsed not in seen:
            seen.add(parsed)
            out.append(parsed)
    return tuple(out)


def _extract_model_blueprint_target(bp: Mapping[str, Any], *, source_kind: str, source_ref: str) -> ResolvedModelTarget:
    proj = bp.get("sim_config_projection") if isinstance(bp.get("sim_config_projection"), Mapping) else {}
    hf_cfg = proj.get("hf_config") if isinstance(proj.get("hf_config"), Mapping) else None
    raw_src = bp.get("source") if isinstance(bp.get("source"), Mapping) else {}
    src_path_str = str(raw_src.get("model_path") or raw_src.get("location") or raw_src.get("path") or "").strip()
    raw_catalog = proj.get("catalog_model")
    catalog_model = raw_catalog.strip() if isinstance(raw_catalog, str) else ""
    if catalog_model:
        sim_input: str | Mapping[str, Any] = catalog_model
    elif hf_cfg is not None and not proj.get("modelslim_quant_summary"):
        sim_input = dict(hf_cfg)
    elif source_kind in ("local_checkpoint_dir", "local_config_file") and source_ref:
        sim_input = source_ref
    elif src_path_str and Path(src_path_str).exists():
        sim_input = src_path_str
    else:
        sim_input = dict(hf_cfg) if hf_cfg is not None else dict(bp)
    arch = bp.get("architecture") if isinstance(bp.get("architecture"), Mapping) else {}
    wa = bp.get("weight_accounting") if isinstance(bp.get("weight_accounting"), Mapping) else {}
    total_p = _safe_float(wa.get("total_params"))
    active_p = _safe_float(wa.get("active_params_per_token"))
    digest = str(bp.get("blueprint_sha256") or "") or canonical_sha256(bp)
    fallback_model_type = (
        (hf_cfg.get("model_type") if isinstance(hf_cfg, Mapping) else None)
        or bp.get("model_type")
        or (sim_input.get("model_type") if isinstance(sim_input, Mapping) else None)
    )
    model_id = str(bp.get("model_id") or fallback_model_type or "custom:blueprint")
    return ResolvedModelTarget(
        model_id=model_id,
        model_digest=digest,
        sim_input=sim_input,
        architecture_family=str(arch.get("architecture_family") or fallback_model_type or "custom"),
        total_params_b=total_p / _BYTES_PER_GB if total_p and total_p > 0 else None,
        active_params_b=active_p / _BYTES_PER_GB if active_p and active_p > 0 else None,
        model_coverage="complete",
        unmodeled_features=(),
        source_kind=source_kind,
        source_ref=source_ref,
    )


def _read_bounded_json_file(path: Path, *, label: str) -> dict[str, Any]:
    try:
        result = safe_read_bounded(path, root=path.resolve().parent, max_bytes=_MAX_MODEL_FILE_BYTES)
        if result.truncated:
            raise CeilingUsageError(
                f"{label} exceeds {_MAX_MODEL_FILE_BYTES} bytes: {path} ({result.total_bytes} bytes).",
                error_code="MODEL_FILE_TOO_LARGE",
            )
    except TimeoutError:
        raise
    except (OSError, PreconditionError) as exc:
        raise CeilingUsageError(
            f"Cannot read {label} at {path}: {exc}",
            error_code="MODEL_FILE_UNREADABLE",
        ) from exc
    try:
        parsed = json.loads(result.data.decode("utf-8-sig"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise CeilingUsageError(
            f"Invalid JSON in {label} at {path}: {exc}",
            error_code="MODEL_JSON_INVALID",
        ) from exc
    if not isinstance(parsed, dict):
        raise CeilingUsageError(
            f"{label} at {path} must contain a JSON object.",
            error_code="MODEL_JSON_INVALID",
        )
    return parsed


def _inspect_local_checkpoint_lazily(path: Path) -> ModelBlueprint:
    advisor_mod = importlib.import_module("mindie_agent.workflows.model_advisor")
    return advisor_mod.inspect_model_blueprint(path)


def _resolve_model_target(
    model: str | Path | ModelBlueprint | ResolvedModelTarget | Mapping[str, Any] | None,
    *,
    allow_unverified_model: bool = False,
) -> ResolvedModelTarget:
    """Resolve catalog ID, `ModelBlueprint`, blueprint JSON, local checkpoint dir, or config mapping."""
    import mindie_agent.integrations.sim_adapter as sim_bridge

    if model is None:
        raise CeilingUsageError("Target --model is required.", error_code="MISSING_MODEL")

    if isinstance(model, ResolvedModelTarget):
        return model

    if isinstance(model, ModelBlueprint):
        return _extract_model_blueprint_target(
            model.to_dict(),
            source_kind="model_blueprint_object",
            source_ref=model.model_id,
        )

    if isinstance(model, Mapping):
        if not model:
            raise CeilingUsageError("Model mapping must be non-empty.", error_code="INVALID_MODEL")
        schema = str(model.get("schema_version") or model.get("schema") or "")
        if schema in {"mindie-model-blueprint/1", "mindie-workflow.model-blueprint/1"} or isinstance(
            model.get("sim_config_projection"), Mapping
        ):
            return _extract_model_blueprint_target(
                model,
                source_kind="model_blueprint_mapping",
                source_ref=str(model.get("model_id") or "inline"),
            )
        plain = dict(model)
        model_id = str(
            plain.get("model_id")
            or plain.get("_name_or_path")
            or plain.get("name")
            or plain.get("model_type")
            or "custom:inline"
        )
        return ResolvedModelTarget(
            model_id=model_id,
            model_digest=canonical_sha256(plain),
            sim_input=plain,
            architecture_family=str(plain.get("architecture_family") or plain.get("model_type") or "custom"),
            total_params_b=_safe_float(plain.get("total_params_b")),
            active_params_b=_safe_float(plain.get("active_params_b")),
            source_kind="inline_mapping",
            source_ref=model_id,
        )

    if not isinstance(model, (str, Path)):
        raise CeilingUsageError(
            f"Unsupported model argument type: {type(model).__name__}",
            error_code="INVALID_MODEL",
        )

    raw_str = str(model).strip()
    if not raw_str:
        raise CeilingUsageError("Target --model must be non-empty.", error_code="MISSING_MODEL")

    validated = validate_workflow_model_target(
        model,
        allow_unverified_model=bool(allow_unverified_model),
        catalog_rows=sim_bridge.list_sim_catalog_model_identities(),
        error_factory=lambda msg, *, error_code, remediation=None: CeilingUsageError(
            msg, error_code=error_code, remediation=remediation
        ),
    )

    if validated.source_kind in ("local_dir", "local_file"):
        assert validated.resolved_path is not None
        candidate = validated.resolved_path
        if validated.source_kind == "local_dir":
            bp_file = candidate / "model_blueprint.v1.json"
            if bp_file.is_file():
                doc = _read_bounded_json_file(bp_file, label="model_blueprint")
                return _extract_model_blueprint_target(
                    doc,
                    source_kind="model_blueprint_file",
                    source_ref=str(bp_file),
                )
        else:
            doc = _read_bounded_json_file(candidate, label="model_json")
            schema = str(doc.get("schema_version") or doc.get("schema") or "")
            if schema in {"mindie-model-blueprint/1", "mindie-workflow.model-blueprint/1"} or isinstance(
                doc.get("sim_config_projection"), Mapping
            ):
                return _extract_model_blueprint_target(
                    doc, source_kind="model_blueprint_file", source_ref=str(candidate),
                )
        blueprint = _inspect_local_checkpoint_lazily(candidate)
        return _extract_model_blueprint_target(
            blueprint.to_dict(),
            source_kind="local_checkpoint_dir" if validated.source_kind == "local_dir" else "local_config_file",
            source_ref=str(candidate),
        )

    if validated.source_kind in ("remote_path", "unverified_identifier"):
        return ResolvedModelTarget(
            model_id=raw_str,
            model_digest=canonical_sha256({validated.source_kind: raw_str}),
            sim_input=raw_str,
            architecture_family="custom",
            total_params_b=None,
            active_params_b=None,
            source_kind=validated.source_kind,
            source_ref=raw_str,
        )

    matched_row = validated.catalog_entry or {}
    raw_str = str(matched_row["key"])
    arch_family = str(
        matched_row.get("architecture_family")
        or matched_row.get("family")
        or matched_row.get("architecture")
        or "catalog"
    )
    return ResolvedModelTarget(
        model_id=raw_str,
        model_digest=canonical_sha256({"catalog_model_id": raw_str}),
        sim_input=raw_str,
        architecture_family=arch_family,
        source_kind="catalog",
        source_ref=raw_str,
    )


def _roofline_inputs(model: str | Mapping[str, Any], quant: str | None) -> tuple[int, int, float]:
    from mindie_agent.integrations import sim_adapter

    case = sim_adapter.project_advisor_model(model, quant=quant)
    facts = case["model"]["catalog_facts"]
    total = int(facts["parameter_count_body"])
    active = sim_adapter.active_body_parameter_count(case, total)
    return total, active, facts["resident_weight_bytes_body"]


@cache
def _catalog_roofline_inputs(model_id: str, quant: str | None = None) -> tuple[int, int, float]:
    return _roofline_inputs(model_id, quant)


def _preview_cell_roofline(
    cell: CeilingGridCell, model: ResolvedModelTarget, sku_info: Mapping[str, Any],
) -> Mapping[str, Any]:
    total, active, resident_bytes = (
        _catalog_roofline_inputs(model.model_id, cell.quant) if model.source_kind == "catalog"
        else _roofline_inputs(model.sim_input, cell.quant)
    )
    active_bytes = resident_bytes * active / total
    fleet_cube = max(sku_info["compute_peaks"].values()) * cell.num_devices
    fleet_hbm = sku_info["hbm_bytes_per_s"] * cell.num_devices

    def roofline(tokens: int) -> dict[str, float]:
        cube_ms = (2 * active * tokens / fleet_cube) * 1000
        hbm_ms = (active_bytes / fleet_hbm) * 1000
        return {"cube_ms": cube_ms, "weight_read_ms": hbm_ms, "ideal_ms": max(cube_ms, hbm_ms)}

    return {
        "basis": "active_body_parameters_at_fleet_peak",
        "resident_body_weights_bytes": resident_bytes,
        "installed_fleet_hbm_bytes": sku_info["memory_bytes"] * cell.num_devices,
        "prefill": roofline(cell.prompt_tokens) if cell.deployment_mode != "pd_decode" else None,
        "decode": roofline(1) if cell.deployment_mode != "pd_prefill" else None,
    }


class _CeilingSimAdvisor:
    @staticmethod
    def doctor_report(*, compile_accel: bool) -> Mapping[str, Any]:
        from mindie_agent.integrations import sim_adapter

        return sim_adapter.ceiling_host_readiness(compile_accel=compile_accel)


def _extract_bundle_sku_hint(
    calibration_bundle: Path | str | Mapping[str, Any],
) -> str | None:
    if isinstance(calibration_bundle, Mapping):
        doc: Mapping[str, Any] = calibration_bundle
    else:
        path = Path(calibration_bundle).expanduser()
        latest = path / "calibration_bundle.v2.json"
        target = (latest if latest.is_file() else path / "calibration_bundle.v1.json") if path.is_dir() else path
        if not target.is_file():
            return None
        try:
            doc = json.loads(target.read_text(encoding="utf-8"))
        except TimeoutError:
            raise
        except (OSError, json.JSONDecodeError) as exc:
            _LOGGER.warning("Unable to inspect calibration bundle SKU hint at %s: %s", target, exc)
            return None
        if not isinstance(doc, Mapping):
            return None
    ts = doc.get("target_stack") if isinstance(doc.get("target_stack"), Mapping) else {}
    tg = doc.get("target") if isinstance(doc.get("target"), Mapping) else {}
    val = ts.get("sku") or tg.get("sku") or doc.get("sku")
    return str(val).strip() if isinstance(val, str) and val.strip() else None


def _build_placement_metadata(target: str, force_local: bool) -> dict[str, Any]:
    """Build canonical placement metadata persisted in campaign specs for faithful resume."""
    target = resolve_task_target(target, force_local=force_local) or target
    clean_target = str(target or "auto").strip() or "auto"
    eff_force = bool(force_local)
    if clean_target not in ("auto", "local"):
        mode = "remote"
        target_host: str | None = clean_target
    elif clean_target == "local" or eff_force:
        mode = "local"
        target_host = None
    else:
        mode = "auto"
        target_host = None
    return {
        "mode": mode,
        "target": clean_target,
        "target_host": target_host,
        "force_local": eff_force,
    }


def _restore_persisted_placement(meta: Mapping[str, Any]) -> tuple[str, bool]:
    """Restore `(target, force_local)` placement intent from persisted campaign metadata."""
    placement = meta.get("placement")
    if isinstance(placement, Mapping):
        mode = str(placement.get("mode") or "").strip().lower()
        raw_target = placement.get("target")
        raw_host = placement.get("target_host")
        raw_force = placement.get("force_local")
        if mode == "remote" and isinstance(raw_host, str) and raw_host.strip():
            return raw_host.strip(), (bool(raw_force) if raw_force is not None else False)
        if mode == "local":
            target_val = (
                raw_target.strip()
                if isinstance(raw_target, str) and raw_target.strip()
                else "local"
            )
            force_val = bool(raw_force) if raw_force is not None else (target_val != "local")
            return target_val, force_val
        if isinstance(raw_target, str) and raw_target.strip():
            return raw_target.strip(), (bool(raw_force) if raw_force is not None else False)
        return "auto", (bool(raw_force) if raw_force is not None else False)
    raw_top_target = meta.get("target")
    target_val = (
        raw_top_target.strip()
        if isinstance(raw_top_target, str) and raw_top_target.strip()
        else "auto"
    )
    return target_val, bool(meta.get("force_local", False))


def _resolve_resume_placement(
    meta: Mapping[str, Any],
    *,
    target: str | None,
    force_local: bool | None,
) -> tuple[str, bool]:
    """Restore persisted placement unless explicit resume override flags were supplied."""
    target = resolve_task_target(target, force_local=bool(force_local))
    persisted_target, persisted_force = _restore_persisted_placement(meta)
    if target is None and force_local is None:
        return persisted_target, persisted_force
    if target is not None and force_local is not None:
        return str(target), bool(force_local)
    if target is not None:
        return str(target), False
    if force_local:
        return "auto", True
    return persisted_target, False


def validate_calibration_overlay(
    calibration_bundle: Path | str | Mapping[str, Any] | None,
    *,
    skus: Sequence[str],
    allow_cross_sku_overlay: bool = False,
    auto_calibration: bool = False,
    cann_version: str | None = None,
    framework: str | None = None,
    calibration_data_home: Path | str | None = None,
) -> dict[str, dict[str, Any]]:
    """Validate optional calibration bundle read-only per target SKU via `sim_bridge`.

    When `calibration_bundle is None` and `auto_calibration=True`, auto-discovers matching
    bundles under `$MINDIE_DATA_HOME/calibrations/`.
    Raises `CalibrationSkuMismatchError` (exit 2) when SKU mismatches without
    `allow_cross_sku_overlay=True`. Zero mutations to installed package `_data/`.
    """
    import mindie_agent.integrations.sim_adapter as sim_bridge

    sim_bridge.assert_dev_zero_ctx()
    per_sku: dict[str, dict[str, Any]] = {}
    for target_sku in skus:
        eff_bundle: Path | str | Mapping[str, Any] | None = calibration_bundle
        auto_disc = False
        if eff_bundle is None and auto_calibration:
            discovered = discover_calibration_bundle(
                target_sku,
                cann_version=cann_version,
                framework=framework,
                data_home=calibration_data_home,
            )
            if discovered is not None:
                _LOGGER.info("Auto-discovered calibration bundle for SKU %s: %s", target_sku, discovered)
                eff_bundle = discovered
                auto_disc = True
        if eff_bundle is None:
            continue
        if not isinstance(eff_bundle, Mapping):
            manifest_path = Path(eff_bundle).expanduser()
            if manifest_path.is_dir():
                manifest_path /= "calibration_bundle.v1.json"
            verify_workflow_calibration_bundle(manifest_path)
        try:
            loaded = sim_bridge.load_sim_calibration_bundle(
                eff_bundle,
                target_sku=target_sku,
                allow_cross_sku_overlay=allow_cross_sku_overlay,
            )
        except ValueError as exc:
            msg = str(exc)
            if "CALIBRATION_SKU_MISMATCH" in msg:
                m = _MISMATCH_SKU_RE.search(msg)
                bundle_sku = (
                    m.group(1)
                    if m is not None
                    else (_extract_bundle_sku_hint(eff_bundle) or "unknown")
                )
                mismatch_target = m.group(2) if m is not None else target_sku
                raise CalibrationSkuMismatchError(bundle_sku, mismatch_target) from exc
            raise CeilingUsageError(
                f"Invalid calibration bundle for target SKU {target_sku!r}: {msg}",
                error_code="CALIBRATION_BUNDLE_INVALID",
                remediation="Provide a readable mindie-calibration-bundle/1 JSON file or directory.",
            ) from exc
        entry = dict(loaded)
        entry["auto_discovered"] = auto_disc
        if auto_disc:
            bpath = entry.get("bundle_path") or str(eff_bundle)
            entry["bundle_path"] = bpath
            entry["warnings"] = [f"auto_calibration_bundle_loaded:{bpath}", *list(entry.get("warnings") or ())]
        per_sku[target_sku] = entry
    return per_sku


def _build_report_calibration_overlay_block(
    overlays_by_sku: Mapping[str, Mapping[str, Any]],
    points: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], str, list[str]]:
    """Aggregate per-SKU read-only overlay metadata into report-level block + provenance."""
    if not overlays_by_sku:
        return (
            {
                "applied": False,
                "admitted": False,
                "auto_discovered": False,
                "bundle_path": None,
                "bundle_sha256": None,
                "stack_fingerprint": None,
                "bundle_sku": None,
                "covered_families": [],
                "baseline_fallback_families": [],
                "cross_sku_overlay": False,
                "warnings": [],
            },
            "sim-builtin-baseline",
            [],
        )

    applied = {pt["sku"]: pt["calibration_overlay"] for pt in points if pt.get("calibration_overlay") and pt["calibration_overlay"].get("applied")}
    first_sku = next(iter(applied or overlays_by_sku))
    first = {**overlays_by_sku[first_sku], **applied.get(first_sku, {})}
    any_cross = any(overlays_by_sku[sku].get("cross_sku_overlay") for sku in applied)
    any_auto = any(bool(v.get("auto_discovered")) for v in overlays_by_sku.values())
    warnings: list[str] = []
    seen_w: set[str] = set()
    receipts = [pt["calibration_overlay"] for pt in points if pt.get("calibration_overlay")]
    for info in (*overlays_by_sku.values(), *receipts):
        for w in info.get("warnings") or ():
            ws = str(w)
            if ws and ws not in seen_w:
                seen_w.add(ws)
                warnings.append(ws)

    covered = list(first.get("covered_families") or ())
    fallback = list(first.get("baseline_fallback_families") or ())
    provenance = (
        "user-calibrated-bundle-cross-sku-warning"
        if any_cross
        else "user-calibrated-bundle" if applied else "sim-builtin-baseline"
    )
    block = {
        "applied": bool(applied),
        "admitted": True,
        "auto_discovered": any_auto,
        "bundle_path": first.get("bundle_path"),
        "bundle_sha256": first.get("bundle_sha256"),
        "stack_fingerprint": first.get("stack_fingerprint"),
        "bundle_sku": first.get("bundle_sku"),
        "covered_families": covered,
        "baseline_fallback_families": fallback,
        "cross_sku_overlay": any_cross,
        "warnings": warnings,
    }
    return block, provenance, warnings


def _extract_parallel_block(
    deployment_mode: str,
    best_cfg: Mapping[str, Any] | None,
) -> dict[str, Any]:
    cfg = best_cfg or {}

    def _clean_par(raw: Mapping[str, Any] | None, dies: int) -> dict[str, int]:
        src = raw if isinstance(raw, Mapping) else {}
        return {
            "dies": max(1, dies),
            "tp": max(1, int(src.get("tp", 1) or 1)),
            "dp": max(1, int(src.get("dp", 1) or 1)),
            "ep": max(1, int(src.get("ep", 1) or 1)),
            "pp": max(1, int(src.get("pp", 1) or 1)),
            "pcp": max(1, int(src.get("pcp", 1) or 1)),
            "dcp": max(1, int(src.get("dcp", src.get("cp", 1)) or 1)),
        }

    if deployment_mode == "pd_disaggregated":
        p_dies = _safe_int(cfg.get("prefill_used_dies"))
        d_dies = _safe_int(cfg.get("decode_used_dies"))
        return {
            "colocated": None,
            "prefill": _clean_par(cfg.get("prefill_parallel"), p_dies) if p_dies else None,
            "decode": _clean_par(cfg.get("decode_parallel"), d_dies) if d_dies else None,
            "p_to_d_ratio": cfg.get("pd_ratio"),
        }

    used_dies = _safe_int(cfg.get("used_dies"))
    par = _clean_par(cfg.get("parallel"), used_dies) if used_dies else None
    if deployment_mode == "pd_prefill":
        return {"colocated": None, "prefill": par, "decode": None, "p_to_d_ratio": None}
    if deployment_mode == "pd_decode":
        return {"colocated": None, "prefill": None, "decode": par, "p_to_d_ratio": None}
    return {"colocated": par, "prefill": None, "decode": None, "p_to_d_ratio": None}


def _project_pd_analysis(cell: CeilingGridCell, winner: Mapping[str, Any], kpis: Mapping[str, Any]) -> dict[str, Any] | None:
    if cell.deployment_mode != "pd_disaggregated" or not winner:
        return None
    requests = _safe_int(winner.get("replay_request_count"))
    handoff_bytes = _safe_int(winner.get("handoff_bytes"))
    bytes_per_request = _cell_metric(winner.get("kv_transfer_bytes_per_req"))
    if bytes_per_request is None and handoff_bytes is not None and requests and requests > 0:
        bytes_per_request = handoff_bytes / requests
    transfer_ms = _cell_metric(_receipt_metric(kpis, "kv_transfer_total_ms", winner, "kv_transfer_ms_per_request"))
    available_bw = _cell_metric(winner.get("kv_transfer_bw_gbps"))
    rps = _cell_metric(_receipt_metric(kpis, "qps", winner, "qps"))
    if rps is None:
        rps = _cell_metric(winner.get("sustainable_rps"))
    required_bw = bytes_per_request * rps / _BYTES_PER_GB if bytes_per_request is not None and rps is not None else None
    headroom = available_bw / required_bw if available_bw is not None and required_bw else None
    return {
        "kv_transfer_bytes_per_req": bytes_per_request,
        "kv_transfer_ms_per_request": transfer_ms,
        "kv_transfer_required_bw_gbps": required_bw,
        "kv_transfer_available_bw_gbps": available_bw,
        "kv_transfer_headroom_ratio": headroom,
        "kv_transfer_bound": (headroom is not None and headroom < KV_TRANSFER_HEADROOM_MIN_RATIO) or (
            transfer_ms is not None and cell.ttft_sla_ms is not None and transfer_ms > cell.ttft_sla_ms
        ),
        "colocated_baseline_tps_per_die": None,
        "pd_vs_colocated_goodput_ratio": None,
        "pd_recommended": None,
    }


_DEFAULT_CEILING_BUDGET_S = 1800.0
_SLOW_CEILING_BUDGET_S = 300.0
_DEFAULT_CEILING_CELL_TIMEOUT_S = 600.0
_SLOW_CEILING_CELL_TIMEOUT_S = 90.0
_BUDGET_ENV = "MINDIE_SIM_BUDGET_S"
_BUDGET_REMEDIATION = "Resume with --retry-failed and a larger budget, or offload to a faster host."
_CELL_CLEANUP_GRACE_S = 0.5
_BYTES_PER_GB = 10**9
_BYTES_PER_GIB = 1 << 30


class _CeilingSimWorkerError(MindieCoreError):
    """Raised when a bounded or offloaded ceiling simulation cell crashes or times out."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str,
        remediation: str | None = None,
        retryable: bool | None = None,
    ) -> None:
        is_retryable = (error_code == "SIM_WORKER_TIMEOUT") if retryable is None else retryable
        super().__init__(
            message,
            error_code=error_code,
            remediation=(
                remediation
                if remediation is not None
                else (
                    "Narrow the grid, offload to a remote Linux/Ascend server via `--target <alias>`, "
                    "or increase `MINDIE_WORKFLOW_SIM_TIMEOUT_S`."
                )
            ),
            reportable=False,
            exit_code=ExitCode.RUNTIME_ERROR,
            retryable=is_retryable,
        )


def _resolve_budget_s(explicit: float | None) -> float | None:
    raw_env = os.environ.get(_BUDGET_ENV)
    for name, raw in ((_BUDGET_ENV, raw_env), ("--budget-s", explicit)):
        if raw is not None and (isinstance(raw, bool) or (value := _safe_float(raw)) is None or value <= 0):
            raise CeilingUsageError(f"{name} must be a positive finite number of seconds", error_code="INVALID_SIM_BUDGET")
    return float(explicit) if explicit is not None else float(raw_env) if raw_env is not None else None


def _resolve_cell_timeout_s(explicit: float | None, *, c11_active: bool | None) -> float:
    if explicit is not None and math.isfinite(float(explicit)) and float(explicit) > 0:
        return float(explicit)
    env_name = "MINDIE_WORKFLOW_SIM_TIMEOUT_S"
    raw_env = os.environ.get(env_name, "")
    if not raw_env.strip():
        return _SLOW_CEILING_CELL_TIMEOUT_S if c11_active is False else _DEFAULT_CEILING_CELL_TIMEOUT_S
    try:
        timeout = float(raw_env)
    except ValueError as exc:
        raise ValueError(f"invalid_timeout_env:{env_name}={raw_env!r}") from exc
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"invalid_timeout_env:{env_name}={raw_env!r}")
    return timeout


def _describe_worker_crash(exit_code: int | None) -> str:
    if exit_code is None:
        return "unknown signal"
    sig_num: int | None = None
    if exit_code < 0:
        sig_num = -exit_code
    elif exit_code >= 128:
        sig_num = exit_code - 128
    if sig_num is not None:
        try:
            return f"{signal.Signals(sig_num).name} (rc={exit_code})"
        except ValueError:
            return f"signal {sig_num} (rc={exit_code})"
    return f"rc={exit_code}"


def _build_ceiling_child_env() -> tuple[tuple[str, str], ...]:
    pkg_parent = str(Path(__file__).resolve().parents[2])
    existing = os.environ.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p]
    if pkg_parent not in parts:
        parts.insert(0, pkg_parent)
    return (
        ("MINDIE_SIM_ZERO_DEVICE_CTX", "1"),
        ("PYTHONPATH", os.pathsep.join(parts)),
    )


def _restore_sim_worker_error(err: Mapping[str, Any], target_sku: str) -> Exception:
    message = str(err.get("message") or "Ceiling simulation worker failed.")
    if err.get("error_type") == "CalibrationSkuMismatchError" or "CALIBRATION_SKU_MISMATCH" in message:
        return CalibrationSkuMismatchError(str(err.get("bundle_sku") or "unknown"), target_sku)
    if err.get("error_type") == "CeilingUsageError":
        return CeilingUsageError(message, error_code=str(err.get("error_code") or "CALIBRATION_BUNDLE_INVALID"))
    return rehydrate_worker_error(err, default_message=message, default_error_code="SIM_WORKER_ERROR")


def _cell_solve_budget(deadline: Deadline, remaining_s: float) -> float:
    return remaining_s - min(deadline.cleanup_grace_s, remaining_s / 2)


def _invoke_ceiling_cell_isolated(
    req_payload: Mapping[str, Any],
    *,
    target_sku: str,
    deadline: Deadline,
    cancel_token=None,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="mindie-ceil-sim-") as tmp_dir:
        req_path = Path(tmp_dir) / "req.json"
        resp_path = Path(tmp_dir) / "resp.json"
        timeout_s = deadline.remaining_s()
        if timeout_s <= 0:
            raise _CeilingSimWorkerError("Ceiling cell deadline expired before launch", error_code="SIM_WORKER_TIMEOUT")
        solve_budget_s = _cell_solve_budget(deadline, timeout_s)
        req_payload = {**req_payload, "call_kwargs": {
            **req_payload["call_kwargs"], "budget_s": solve_budget_s,
            "deadline_monotonic": deadline.deadline_monotonic - (timeout_s - solve_budget_s),
        }}
        req_path.write_text(json.dumps(req_payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        outcome = run_owned(
            ProcessSpec(
                argv=(
                    sys.executable,
                    "-m",
                    "mindie_agent.workflows.model_ceiling",
                    "--_sim-cell-worker",
                    str(req_path),
                    str(resp_path),
                ),
                deadline=deadline,
                cancel_token=cancel_token,
                env_overrides=(
                    *_build_ceiling_child_env(),
                    ("TMPDIR", tmp_dir), ("TMP", tmp_dir), ("TEMP", tmp_dir),
                ),
                env_unset=(_BUDGET_ENV,),
                max_capture_bytes=4 * 1024 * 1024,
            )
        )
        if outcome.cancelled:
            raise CampaignCancelledError(None, "Ceiling cell worker cancelled")
        if outcome.timed_out:
            raise _CeilingSimWorkerError(
                f"Ceiling cell simulation timed out after {timeout_s:.1f}s on SKU {target_sku!r}.",
                error_code="SIM_WORKER_TIMEOUT",
            )
        exit_code = outcome.exit_code
        if exit_code is None or exit_code < 0 or exit_code >= 128:
            raise _CeilingSimWorkerError(
                f"Ceiling cell simulation crashed on SKU {target_sku!r} with {_describe_worker_crash(exit_code)}.",
                error_code="SIM_WORKER_CRASHED",
            )
        if resp_path.is_file():
            doc = json.loads(resp_path.read_text(encoding="utf-8"))
            if isinstance(doc, Mapping):
                if doc.get("ok") is True and isinstance(doc.get("result"), dict):
                    return dict(doc["result"])
                if isinstance(doc.get("error"), Mapping):
                    raise _restore_sim_worker_error(doc["error"], target_sku)
        stderr_txt = outcome.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(stderr_txt or f"Ceiling simulation worker exited with rc={exit_code}")


def _invoke_ceiling_cell_remote(
    req_payload: Mapping[str, Any],
    *,
    target_sku: str,
    offload_decision: Any,
    offload_policy: Any,
    offload_remote_runner: Any = None,
    deadline: Deadline,
) -> dict[str, Any]:
    from mindie_agent.offload.executor import execute_offloaded

    timeout_s = deadline.remaining_s()
    if timeout_s <= 0:
        raise _CeilingSimWorkerError("Ceiling cell deadline expired before offload", error_code="SIM_WORKER_TIMEOUT")
    solve_budget_s = _cell_solve_budget(deadline, timeout_s)
    req_payload = {**req_payload, "call_kwargs": {**req_payload["call_kwargs"], "budget_s": solve_budget_s}}
    raw_bytes = json.dumps(req_payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    b64_payload = base64.b64encode(raw_bytes).decode("ascii")
    if len(b64_payload) > _MAX_REMOTE_PAYLOAD_B64_BYTES:
        raise CeilingUsageError(
            f"Remote ceiling simulation payload exceeds {_MAX_REMOTE_PAYLOAD_B64_BYTES} bytes ({len(b64_payload)} bytes).",
            error_code="CALIBRATION_BUNDLE_INVALID",
        )
    b64_chunks = [
        b64_payload[idx : idx + _REMOTE_B64_ARG_CHUNK_BYTES]
        for idx in range(0, len(b64_payload), _REMOTE_B64_ARG_CHUNK_BYTES)
    ] or [""]
    eff_policy = replace(offload_policy, outer_timeout_s=timeout_s)
    receipt = execute_offloaded(
        eff_policy,
        offload_decision,
        [
            "python3",
            "-m",
            "mindie_agent.workflows.model_ceiling",
            "--_sim-cell-worker-b64",
            *b64_chunks,
        ],
        remote_runner=offload_remote_runner,
    )
    if receipt.error_code == "TIMEOUT":
        raise _CeilingSimWorkerError(
            f"Remote ceiling cell on {offload_decision.target_host!r} timed out after {timeout_s:.1f}s.",
            error_code="SIM_WORKER_TIMEOUT",
        )
    if receipt.exit_code < 0 or receipt.exit_code >= 128:
        raise _CeilingSimWorkerError(
            f"Remote ceiling cell on {offload_decision.target_host!r} crashed with "
            f"{_describe_worker_crash(receipt.exit_code)}.",
            error_code="SIM_WORKER_CRASHED",
        )
    parsed = receipt.parsed_json
    if isinstance(parsed, Mapping):
        if parsed.get("ok") is True and isinstance(parsed.get("result"), dict):
            return dict(parsed["result"])
        if isinstance(parsed.get("error"), Mapping):
            raise _restore_sim_worker_error(parsed["error"], target_sku)
    if receipt.error_code in ("REMOTE_PYTHON_TOO_OLD", "MISSING_EXTERNAL_PACKAGE"):
        raise MindieCoreError(
            str(receipt.error_message or receipt.error_code),
            error_code=str(receipt.error_code),
            exit_code=ExitCode.PRECONDITION_DENIED,
        )
    raise RuntimeError(
        str(receipt.error_message or receipt.stderr_tail or f"Remote ceiling worker exited with rc={receipt.exit_code}")
    )


def _evaluate_cell_causal_via_bridge(
    cell: CeilingGridCell,
    model_target: ResolvedModelTarget,
    calibration_bundle: Path | str | Mapping[str, Any] | None,
    *,
    allow_cross_sku_overlay: bool,
    solve_kwargs: Mapping[str, Any],
    offload_decision: Any = None,
    offload_policy: Any = None,
    offload_remote_runner: Any = None,
    deadline: Deadline,
    cancel_token=None,
) -> dict[str, Any]:
    """Run causal deployment ceiling via `sim_bridge.run_sim_model_ceiling` (remote or bounded isolated child)."""
    import mindie_agent.integrations.sim_adapter as sim_bridge

    sim_bridge.assert_dev_zero_ctx()
    call_kw: dict[str, Any] = dict(solve_kwargs)
    call_kw.pop("max_model_len", None)
    call_kw.pop("jobs", None)
    call_kw["granted_workers"] = offload_decision.resolved_jobs if offload_decision else 1
    if cell.solve_mode == "analytical" and (batch_size := call_kw.pop("batch_size", None)) is not None:
        call_kw.setdefault("max_sequences_per_dp", batch_size)
    mode = "modeling" if cell.solve_mode == "analytical" else cell.solve_mode
    target_track = call_kw.get("target_track")
    if (
        mode == "modeling"
        and cell.deployment_mode != "pd_disaggregated"
        and (
            target_track is None
            or str(target_track).strip().lower() == "target"
            or call_kw.get("rewrite_plan") is not None
        )
    ):
        call_kw.setdefault("allow_unbound_formula", True)
    call_kw.update(
        {
            "num_devices": cell.num_devices,
            "prompt_tokens": cell.prompt_tokens,
            "output_tokens": cell.output_tokens,
            "mode": mode,
            "topology_preset": cell.topology_preset,
        }
    )
    if cell.deployment_mode != "pd_prefill" and cell.tpot_sla_ms is not None:
        call_kw["tpot_slo_ms"] = cell.tpot_sla_ms
    else:
        call_kw.pop("tpot_slo_ms", None)
    if cell.deployment_mode != "pd_decode" and cell.ttft_sla_ms is not None:
        call_kw["ttft_slo_ms"] = cell.ttft_sla_ms
    else:
        call_kw.pop("ttft_slo_ms", None)
    if cell.quant:
        call_kw["quant"] = cell.quant
    if cell.kv_cache_dtype:
        call_kw["kv_cache_dtype"] = cell.kv_cache_dtype

    is_remote_offload = bool(
        offload_decision is not None
        and getattr(offload_decision, "location", "local") == "remote"
        and offload_policy is not None
    )

    serialized_bundle: Any = None
    staged_bundle: dict[str, Any] | None = None
    if isinstance(calibration_bundle, Mapping):
        serialized_bundle = dict(calibration_bundle)
    elif calibration_bundle is not None:
        if is_remote_offload:
            staged_bundle = _build_calibration_bundle_stage(calibration_bundle)
            serialized_bundle = None
        else:
            _collect_calibration_bundle_members(calibration_bundle)
            serialized_bundle = str(calibration_bundle)

    req_payload = {
        "sim_input": model_target.sim_input,
        "sku": cell.sku,
        "deployment_mode": cell.deployment_mode,
        "stack": cell.stack,
        "calibration_bundle": serialized_bundle,
        "calibration_bundle_stage": staged_bundle,
        "allow_cross_sku_overlay": allow_cross_sku_overlay,
        "include_efficiency_4d": True,
        "call_kwargs": call_kw,
    }
    if is_remote_offload:
        return _invoke_ceiling_cell_remote(
            req_payload,
            target_sku=cell.sku,
            offload_decision=offload_decision,
            offload_policy=offload_policy,
            offload_remote_runner=offload_remote_runner,
            deadline=deadline,
        )
    return _invoke_ceiling_cell_isolated(
        req_payload,
        target_sku=cell.sku,
        deadline=deadline,
        cancel_token=cancel_token,
    )


def _winner_efficiency(solve: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    roofline: dict[str, Any] = {"prefill": None, "decode": None}
    efficiency: dict[str, Any] = {"prefill": None, "decode": None}
    receipt = solve.get("bottleneck_roofline")
    if not receipt:
        return roofline, efficiency, []
    phase = receipt["geometry"]["phase"]
    utilization = receipt["roofline"]
    roofline[phase] = {"realized_ms": receipt["step_ms"], "geometry": receipt["geometry"]}
    efficiency[phase] = {
        "compute_eff": utilization["cube_mfu"],
        "vector_eff": utilization["vec_mfu"],
        "memory_bw_eff": utilization["mbu"],
        "link_util": utilization["link_util"],
        "cv_overlap": utilization["cv_overlap"],
        "roofline_efficiency": utilization["roofline_efficiency"],
        "primary_bottleneck": receipt.get("primary_bottleneck"),
    }
    families = [{"exposed_ms": row["duration_ms"], **row} for row in receipt["top_families"]]
    return roofline, efficiency, families


def _cell_metric(value: Any) -> float | None:
    return _safe_float(value) if type(value) in (int, float) else None


def _require_cell_metrics(
    cell: CeilingGridCell, *, feasible: bool, ttft: Any, tpot: Any, prefill: Any, output: Any, batch: Any,
) -> None:
    if not feasible:
        return
    required = []
    if cell.deployment_mode != "pd_decode":
        required.extend((ttft, prefill))
    if cell.deployment_mode != "pd_prefill":
        required.extend((tpot, output))
    if type(batch) is not int or batch <= 0 or any(
        (metric := _cell_metric(value)) is None or metric <= 0 for value in required
    ):
        raise CeilingUsageError(
            "Feasible ceiling cell is missing positive role latency, goodput or batch evidence",
            error_code="CEILING_METRICS_UNCONFIRMED",
        )


def _ceiling_memory_receipts(cell: CeilingGridCell, solve: Mapping[str, Any], *, feasible: bool) -> tuple[Mapping[str, Any], ...]:
    roles = {
        "colocated": ("colocated",),
        "pd_prefill": ("prefill",),
        "pd_decode": ("decode",),
        "pd_disaggregated": ("prefill", "decode"),
    }[cell.deployment_mode]
    observed = solve.get("memory_capacity_receipts")
    if observed is None and not feasible:
        return ()
    if not isinstance(observed, Mapping) or (feasible and any(role not in observed for role in roles)):
        raise CeilingUsageError(
            f"Causal solve lacks memory capacity receipts for {', '.join(roles)}",
            error_code="CEILING_MEMORY_RECEIPTS_UNCONFIRMED",
        )
    receipts = tuple(observed[role] for role in roles if role in observed)
    for receipt in receipts:
        if isinstance(receipt, Mapping):
            used = receipt.get("total_used_bytes")
            usable = receipt.get("usable_hbm_budget_bytes")
            installed = receipt.get("installed_hbm_bytes")
            fits = receipt.get("fits_hbm")
            if (type(used) is int and type(usable) is int and type(installed) is int and type(fits) is bool
                    and used > 0 and 0 < usable <= installed and fits == (used <= usable)):
                continue
        raise CeilingUsageError(
            "Causal solve contains an invalid memory capacity receipt",
            error_code="CEILING_MEMORY_RECEIPTS_UNCONFIRMED",
        )
    return receipts


def _receipt_metric(kpis: Mapping[str, Any], key: str, winner: Mapping[str, Any], row_key: str) -> Any:
    value = kpis.get(key)
    return winner.get(row_key) if value is None else value


def _normalize_cell_outcome(
    cell: CeilingGridCell,
    unit_id: str,
    unit_key: str,
    raw_outcome: AnalyticalCellOutcome | Mapping[str, Any],
    *,
    sku_info: Mapping[str, Any],
) -> dict[str, Any]:
    """Project the canonical serving plan and its companion solve evidence."""
    if isinstance(raw_outcome, Mapping) and isinstance(raw_outcome.get("solve"), Mapping):
        solve = raw_outcome["solve"]
        if (solve.get("domain_outcome") == "partial"
                or (solve.get("deployment_outcome") or {}).get("status") == "budget_incomplete"):
            raise _CeilingSimWorkerError(
                "The cell solver stopped with incomplete coverage", error_code="SIM_BUDGET_EXHAUSTED", retryable=True,
            )
        feasible = solve.get("feasible")
        if type(feasible) is not bool:
            raise CeilingUsageError("Causal solve lacks a feasibility verdict", error_code="INVALID_CEILING_OUTCOME")
        plan = solve.get("serving_plan")
        kpis = plan.get("kpi_receipt") if isinstance(plan, Mapping) else None
        kpis = kpis if isinstance(kpis, Mapping) else {}
        deployment = solve.get("recommended_deployment") or {}
        winner = deployment.get("best_configuration") or {}
        diagnostic = solve.get("infeasible_receipt")
        infeasible_reason = None if feasible else (diagnostic or {}).get("reason") or solve.get("error_code") or "infeasible_sla_or_hbm"
        if cell.deployment_mode == "pd_decode" and infeasible_reason == "fleet_checkpoint_hbm_oom":
            infeasible_reason = "decode_hbm_oom"

        ttft_ms = tpot_ms = None
        goodput_pre = goodput_out = 0.0
        batch = 0
        if feasible:
            if cell.deployment_mode != "pd_decode":
                ttft_ms = _cell_metric(_receipt_metric(kpis, "ttft_service_ms", winner, "ttft_ms"))
                if cell.deployment_mode == "pd_disaggregated":
                    dies = winner.get("prefill_used_dies")
                    if type(dies) is not int or dies <= 0:
                        raise CeilingUsageError(
                            "Feasible disaggregated ceiling cell lacks a positive prefill die count",
                            error_code="CEILING_METRICS_UNCONFIRMED",
                        )
                else:
                    dies = winner.get("used_dies", kpis.get("used_dies"))
                if winner.get("prefill_rps_per_die") is not None:
                    prefill_rps_die = _cell_metric(winner["prefill_rps_per_die"])
                else:
                    rps = _cell_metric(_receipt_metric(kpis, "qps", winner, "qps"))
                    if rps is None:
                        rps = _cell_metric(winner.get("sustainable_rps"))
                    prefill_rps_die = rps / dies if rps is not None and type(dies) is int and dies > 0 else None
                goodput_pre = prefill_rps_die * cell.prompt_tokens if prefill_rps_die is not None else None
            if cell.deployment_mode != "pd_prefill":
                tpot_ms = _cell_metric(_receipt_metric(kpis, "tpot_mean_ctx_ms", winner, "effective_tpot_ms"))
                if cell.deployment_mode == "pd_decode":
                    rate = _receipt_metric(kpis, "decode_only_tps_per_decode_die", winner, "decode_tps_per_die")
                else:
                    rate = _receipt_metric(kpis, "goodput_tps_per_allocated_die", winner, "e2e_tps_per_die")
                goodput_out = _cell_metric(rate)
            batch = _receipt_metric(kpis, "b_goodput_opt", winner, "b_feasible")
            if batch is None:
                batch = kpis.get("b_active_per_dp")
            _require_cell_metrics(cell, feasible=feasible, ttft=ttft_ms, tpot=tpot_ms,
                                  prefill=goodput_pre, output=goodput_out, batch=batch)

        receipts = _ceiling_memory_receipts(cell, solve, feasible=feasible)
        if feasible and (not kpis or plan.get("schema") != _SERVING_PLAN_SCHEMA):
            raise CeilingUsageError("Feasible solve lacks a sealed serving plan", error_code="INVALID_CEILING_OUTCOME")
        memory = max(receipts, key=lambda receipt: receipt["total_used_bytes"], default=None)
        hbm_cap = _safe_float(sku_info.get("memory_gib")) or 0.0
        hbm_used = hbm_usable = None
        if memory is not None:
            hbm_cap = memory["installed_hbm_bytes"] / _BYTES_PER_GIB
            hbm_used = memory["total_used_bytes"] / _BYTES_PER_GIB
            hbm_usable = memory["usable_hbm_budget_bytes"] / _BYTES_PER_GIB
            if feasible and any(not receipt["fits_hbm"] for receipt in receipts):
                raise CeilingUsageError("Serving plan contradicts its memory receipts", error_code="INVALID_CEILING_OUTCOME")
        hbm_util = round(hbm_used / hbm_usable, 4) if hbm_used is not None and hbm_usable else None

        roofline_block, eff4d_block, top_fams = _winner_efficiency(solve)
        return {
            "schema": _CELL_ARTIFACT_SCHEMA,
            "unit_id": unit_id,
            "unit_key": unit_key,
            "sku": cell.sku,
            "topology_preset": cell.topology_preset,
            "num_devices": cell.num_devices,
            "deployment_mode": cell.deployment_mode,
            "context": {"prompt_tokens": cell.prompt_tokens, "output_tokens": cell.output_tokens},
            "sla": {"ttft_sla_ms": cell.ttft_sla_ms, "tpot_sla_ms": cell.tpot_sla_ms},
            "feasible": feasible,
            "infeasible_reason": infeasible_reason,
            "domain_outcome": "ok" if feasible else "infeasible",
            "error_code": solve.get("error_code"),
            "infeasible_receipt": diagnostic,
            "serving_plan": plan,
            "coverage_receipt": solve.get("coverage_receipt"),
            "resolved_deployment_bindings": solve.get("resolved_deployment_bindings"),
            "quantization": {"weight": cell.quant, "kv_cache": cell.kv_cache_dtype},
            "accelerator_use": (raw_outcome.get("efficiency_4d") or {}).get("accelerator_use"),
            "modeled_target": {"scope": "model", "deployment_mode": cell.deployment_mode, "solve_mode": cell.solve_mode},
            "is_pareto_optimal": False,
            "provenance": raw_outcome.get("provenance") or solve.get("provenance") or "sim-builtin-baseline",
            "calibration_overlay": raw_outcome.get("calibration_overlay") or solve.get("calibration_overlay"),
            "parallel": _extract_parallel_block(cell.deployment_mode, winner),
            "metrics": {
                "ttft_ms": ttft_ms,
                "tpot_ms": tpot_ms,
                "goodput_output_tps_per_die": goodput_out,
                "goodput_prefill_tps_per_die": goodput_pre,
                "prefill_input_tps": cell.prompt_tokens * 1000 / ttft_ms if ttft_ms else None,
                "operating_batch": batch if feasible else None,
                "max_batch_feasible": 0 if not feasible else (
                    kpis.get("b_sla_max") if kpis.get("b_sla_certified_global") else None
                ),
                "max_batch_capacity": kpis.get("b_vram_max"),
                "hbm_used_gib_per_die": round(hbm_used, 3) if hbm_used is not None else None,
                "hbm_capacity_gib_per_die": round(hbm_cap, 3) if hbm_cap > 0 else None,
                "hbm_utilization": hbm_util,
                "hbm_usable_gib_per_die": round(hbm_usable, 3) if hbm_usable is not None else None,
            },
            "roofline": roofline_block,
            "efficiency_4d": eff4d_block,
            "top_bottleneck_families": top_fams,
            "pd_analysis": _project_pd_analysis(cell, winner, kpis),
        }

    if not isinstance(raw_outcome, AnalyticalCellOutcome) or type(raw_outcome.feasible) is not bool:
        raise CeilingUsageError(
            "Evaluator must return an analytical outcome or a causal solve receipt", error_code="INVALID_CEILING_OUTCOME",
        )
    metrics = raw_outcome.metrics
    if not isinstance(metrics, Mapping):
        raise CeilingUsageError("Analytical outcome has invalid metrics", error_code="INVALID_CEILING_OUTCOME")
    _require_cell_metrics(
        cell, feasible=raw_outcome.feasible, ttft=metrics.get("ttft_ms"), tpot=metrics.get("tpot_ms"),
        prefill=metrics.get("goodput_prefill_tps_per_die"), output=metrics.get("goodput_output_tps_per_die"),
        batch=metrics.get("max_batch_feasible"),
    )
    metrics = {
        "ttft_ms": None, "tpot_ms": None, "goodput_output_tps_per_die": 0.0, "goodput_prefill_tps_per_die": 0.0,
        "max_batch_feasible": 0, "hbm_used_gib_per_die": None, "hbm_usable_gib_per_die": None,
        "hbm_capacity_gib_per_die": None, "hbm_utilization": None, **metrics,
    }
    for name, value in metrics.items():
        if name == "max_batch_feasible":
            valid = type(value) is int and value >= 0
        else:
            valid = (value is None and name not in {"goodput_output_tps_per_die", "goodput_prefill_tps_per_die"}
                     or type(value) in (int, float) and math.isfinite(value) and value >= 0)
        if not valid:
            raise CeilingUsageError(f"Invalid analytical metric {name!r}", error_code="INVALID_CEILING_OUTCOME")
    if raw_outcome.feasible:
        capacities = [metrics[key] for key in (
            "hbm_used_gib_per_die", "hbm_usable_gib_per_die", "hbm_capacity_gib_per_die",
        )]
        if any(value is None for value in capacities) or not 0 <= capacities[0] <= capacities[1] <= capacities[2]:
            raise CeilingUsageError("Analytical HBM capacity is unconfirmed", error_code="CEILING_MEMORY_RECEIPTS_UNCONFIRMED")
    if not raw_outcome.feasible and not raw_outcome.infeasible_reason:
        raise CeilingUsageError("Analytical outcome lacks an infeasibility reason", error_code="INVALID_CEILING_OUTCOME")

    pd_block = dict(raw_outcome.pd_analysis) if raw_outcome.pd_analysis is not None else None
    if pd_block is not None:
        req_bw = _safe_float(pd_block.get("kv_transfer_required_bw_gbps"))
        avail_bw = _safe_float(pd_block.get("kv_transfer_available_bw_gbps"))
        if pd_block.get("kv_transfer_headroom_ratio") is None and req_bw and req_bw > 0 and avail_bw and avail_bw > 0:
            pd_block["kv_transfer_headroom_ratio"] = round(avail_bw / req_bw, 4)
        hr = _safe_float(pd_block.get("kv_transfer_headroom_ratio"))
        pd_block.setdefault("kv_transfer_bound", hr is not None and hr < KV_TRANSFER_HEADROOM_MIN_RATIO)

    return {
        "schema": _CELL_ARTIFACT_SCHEMA,
        "unit_id": unit_id,
        "unit_key": unit_key,
        "sku": cell.sku,
        "topology_preset": cell.topology_preset,
        "num_devices": cell.num_devices,
        "deployment_mode": cell.deployment_mode,
        "context": {"prompt_tokens": cell.prompt_tokens, "output_tokens": cell.output_tokens},
        "sla": {"ttft_sla_ms": cell.ttft_sla_ms, "tpot_sla_ms": cell.tpot_sla_ms},
        "feasible": raw_outcome.feasible,
        "infeasible_reason": raw_outcome.infeasible_reason,
        "is_pareto_optimal": False,
        "provenance": raw_outcome.provenance,
        "calibration_overlay": raw_outcome.calibration_overlay,
        "parallel": raw_outcome.parallel if raw_outcome.parallel is not None
        else _extract_parallel_block(cell.deployment_mode, None),
        "metrics": dict(metrics),
        "roofline": raw_outcome.roofline or {"prefill": None, "decode": None},
        "efficiency_4d": raw_outcome.efficiency_4d or {"prefill": None, "decode": None},
        "top_bottleneck_families": list(raw_outcome.top_bottleneck_families),
        "pd_analysis": pd_block,
    }


def enrich_pd_vs_colocated_analysis(points: list[dict[str, Any]]) -> None:
    """Pair every `pd_disaggregated` point with its matching `colocated` baseline in place."""
    colocated_index: dict[tuple[Any, ...], dict[str, Any]] = {}
    for pt in points:
        if pt.get("deployment_mode") != "colocated":
            continue
        ctx = pt.get("context") or {}
        sla = pt.get("sla") or {}
        key = (
            pt.get("sku"),
            pt.get("num_devices"),
            ctx.get("prompt_tokens"),
            ctx.get("output_tokens"),
            sla.get("ttft_sla_ms"),
            sla.get("tpot_sla_ms"),
        )
        colocated_index[key] = pt

    for pt in points:
        if pt.get("deployment_mode") != "pd_disaggregated":
            continue
        ctx = pt.get("context") or {}
        sla = pt.get("sla") or {}
        key = (
            pt.get("sku"),
            pt.get("num_devices"),
            ctx.get("prompt_tokens"),
            ctx.get("output_tokens"),
            sla.get("ttft_sla_ms"),
            sla.get("tpot_sla_ms"),
        )
        pd_block = pt.get("pd_analysis")
        if not isinstance(pd_block, dict):
            pd_block = {
                "kv_transfer_bytes_per_req": None,
                "kv_transfer_ms_per_request": None,
                "kv_transfer_required_bw_gbps": None,
                "kv_transfer_available_bw_gbps": None,
                "kv_transfer_headroom_ratio": None,
                "kv_transfer_bound": False,
                "colocated_baseline_tps_per_die": None,
                "pd_vs_colocated_goodput_ratio": None,
                "pd_recommended": None,
            }
            pt["pd_analysis"] = pd_block

        # Ensure kv_transfer_headroom_ratio & kv_transfer_bound stay self-consistent.
        req_bw = _safe_float(pd_block.get("kv_transfer_required_bw_gbps"))
        avail_bw = _safe_float(pd_block.get("kv_transfer_available_bw_gbps"))
        hr = _safe_float(pd_block.get("kv_transfer_headroom_ratio"))
        if hr is None and req_bw is not None and req_bw > 0.0 and avail_bw is not None and avail_bw > 0.0:
            hr = round(avail_bw / req_bw, 4)
            pd_block["kv_transfer_headroom_ratio"] = hr
        kv_ms = _safe_float(pd_block.get("kv_transfer_ms_per_request"))
        ttft_sla = _safe_float(sla.get("ttft_sla_ms"))
        if (hr is not None and hr < KV_TRANSFER_HEADROOM_MIN_RATIO) or (
            kv_ms is not None and ttft_sla is not None and kv_ms > ttft_sla
        ):
            pd_block["kv_transfer_bound"] = True

        base = colocated_index.get(key)
        if base is None:
            continue
        base_tps = _safe_float((base.get("metrics") or {}).get("goodput_output_tps_per_die"))
        pd_tps = _safe_float((pt.get("metrics") or {}).get("goodput_output_tps_per_die"))
        pd_block["colocated_baseline_tps_per_die"] = base_tps

        if pt.get("feasible") and not base.get("feasible"):
            pd_block["pd_vs_colocated_goodput_ratio"] = None
            pd_block["pd_recommended"] = True
        elif pt.get("feasible") and base.get("feasible") and base_tps and base_tps > 0.0 and pd_tps is not None:
            pd_block["pd_vs_colocated_goodput_ratio"] = round(pd_tps / base_tps, 4)
            pd_block["pd_recommended"] = pd_tps > base_tps
        else:
            pd_block["pd_vs_colocated_goodput_ratio"] = None
            pd_block["pd_recommended"] = False


def _point_goodput(point: Mapping[str, Any]) -> float:
    metric = ("goodput_prefill_tps_per_die" if point.get("deployment_mode") == "pd_prefill"
              else "goodput_output_tps_per_die")
    return _safe_float((point.get("metrics") or {}).get(metric)) or 0.0


def _dominates(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Return True iff feasible point `a` Pareto-dominates feasible point `b`."""
    ma = a.get("metrics") or {}
    mb = b.get("metrics") or {}

    standalone = {"pd_prefill", "pd_decode"}
    roles = {a.get("deployment_mode"), b.get("deployment_mode")}
    if roles & standalone and len(roles) != 1:
        return False
    a_tps, b_tps = _point_goodput(a), _point_goodput(b)

    # Higher throughput is better; lower TPOT and TTFT are better (when defined on both).
    if a_tps < b_tps - _DOMINANCE_EPS:
        return False
    strictly_better = a_tps > b_tps + _DOMINANCE_EPS

    for lat_key in ("tpot_ms", "ttft_ms"):
        la = _safe_float(ma.get(lat_key))
        lb = _safe_float(mb.get(lat_key))
        if la is None or lb is None:
            continue
        if la > lb + _DOMINANCE_EPS:
            return False
        if la < lb - _DOMINANCE_EPS:
            strictly_better = True

    return strictly_better


def compute_pareto_frontier(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mark `is_pareto_optimal` per `(context, sla)` bucket and return non-dominated frontier groups."""
    for pt in points:
        pt["is_pareto_optimal"] = False

    buckets: dict[tuple[Any, ...], list[int]] = {}
    for idx, pt in enumerate(points):
        if not pt.get("feasible"):
            continue
        ctx = pt.get("context") or {}
        sla = pt.get("sla") or {}
        bkey = (
            ctx.get("prompt_tokens"),
            ctx.get("output_tokens"),
            sla.get("ttft_sla_ms"),
            sla.get("tpot_sla_ms"),
        )
        buckets.setdefault(bkey, []).append(idx)

    frontier_groups: list[dict[str, Any]] = []
    for bkey, indices in sorted(
        buckets.items(),
        key=lambda item: (
            int(item[0][0] or 0),
            int(item[0][1] or 0),
            float(item[0][2]) if item[0][2] is not None else -1.0,
            float(item[0][3]) if item[0][3] is not None else -1.0,
        ),
    ):
        non_dom_indices: list[int] = []
        for i in indices:
            pi = points[i]
            if any(_dominates(points[j], pi) for j in indices if j != i):
                continue
            pi["is_pareto_optimal"] = True
            non_dom_indices.append(i)

        non_dom_indices.sort(key=lambda index: -_point_goodput(points[index]))
        frontier_groups.append(
            {
                "context": {"prompt_tokens": bkey[0], "output_tokens": bkey[1]},
                "sla": {"ttft_sla_ms": bkey[2], "tpot_sla_ms": bkey[3]},
                "point_indices": non_dom_indices,
                "points": [
                    {
                        "point_index": i,
                        "unit_id": points[i].get("unit_id"),
                        "sku": points[i].get("sku"),
                        "num_devices": points[i].get("num_devices"),
                        "deployment_mode": points[i].get("deployment_mode"),
                        "goodput_output_tps_per_die": (points[i].get("metrics") or {}).get(
                            "goodput_output_tps_per_die"
                        ),
                        "goodput_prefill_tps_per_die": (points[i].get("metrics") or {}).get(
                            "goodput_prefill_tps_per_die"
                        ),
                        "prefill_input_tps": (points[i].get("metrics") or {}).get("prefill_input_tps"),
                        "tpot_ms": (points[i].get("metrics") or {}).get("tpot_ms"),
                        "ttft_ms": (points[i].get("metrics") or {}).get("ttft_ms"),
                        "provenance": points[i].get("provenance"),
                    }
                    for i in non_dom_indices
                ],
            }
        )
    return frontier_groups


def compute_sku_comparison_matrix(points: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Compute pairwise speedup and goodput/die ratios across SKUs under identical scenarios."""
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for pt in points:
        if not pt.get("feasible"):
            continue
        ctx = pt.get("context") or {}
        sla = pt.get("sla") or {}
        gkey = (
            pt.get("num_devices"),
            pt.get("deployment_mode"),
            ctx.get("prompt_tokens"),
            ctx.get("output_tokens"),
            sla.get("ttft_sla_ms"),
            sla.get("tpot_sla_ms"),
        )
        groups.setdefault(gkey, []).append(pt)

    matrix: list[dict[str, Any]] = []
    for gkey, rows in groups.items():
        if len(rows) < 2:
            continue
        ordered = sorted(rows, key=lambda r: str(r.get("sku") or ""))
        for i in range(len(ordered)):
            for j in range(i + 1, len(ordered)):
                a, b = ordered[i], ordered[j]
                if a.get("sku") == b.get("sku"):
                    continue
                ma, mb = a.get("metrics") or {}, b.get("metrics") or {}
                a_tps = _point_goodput(a)
                b_tps = _point_goodput(b)
                a_tpot = _safe_float(ma.get("tpot_ms"))
                b_tpot = _safe_float(mb.get("tpot_ms"))
                a_ttft = _safe_float(ma.get("ttft_ms"))
                b_ttft = _safe_float(mb.get("ttft_ms"))
                matrix.append(
                    {
                        "baseline_sku": a.get("sku"),
                        "target_sku": b.get("sku"),
                        "num_devices": gkey[0],
                        "deployment_mode": gkey[1],
                        "context": {"prompt_tokens": gkey[2], "output_tokens": gkey[3]},
                        "sla": {"ttft_sla_ms": gkey[4], "tpot_sla_ms": gkey[5]},
                        "goodput_metric": ("input_tokens_per_second_per_die" if gkey[1] == "pd_prefill"
                                           else "output_tokens_per_second_per_die"),
                        "goodput_tps_per_die_ratio": (
                            round(b_tps / a_tps, 4) if (a_tps and a_tps > 0 and b_tps is not None) else None
                        ),
                        "tpot_speedup_ratio": (
                            round(a_tpot / b_tpot, 4) if (a_tpot and b_tpot and b_tpot > 0) else None
                        ),
                        "ttft_speedup_ratio": (
                            round(a_ttft / b_ttft, 4) if (a_ttft and b_ttft and b_ttft > 0) else None
                        ),
                    }
                )
    return matrix


def _fmt_num(val: Any, digits: int = 2) -> str:
    num = _safe_float(val)
    if num is None:
        return "-"
    return f"{num:.{digits}f}"


def _format_parallel_cell(par: Mapping[str, Any] | None) -> str:
    if not isinstance(par, Mapping):
        return "-"
    if par.get("p_to_d_ratio"):
        p = par.get("prefill") or {}
        d = par.get("decode") or {}
        return f"PD {par['p_to_d_ratio']} (P:TP{p.get('tp', 1)}/DP{p.get('dp', 1)}, D:TP{d.get('tp', 1)}/DP{d.get('dp', 1)})"
    slot = par.get("colocated") or par.get("prefill") or par.get("decode") or {}
    return f"TP{slot.get('tp', 1)}/DP{slot.get('dp', 1)}/EP{slot.get('ep', 1)}/PP{slot.get('pp', 1)}"


def render_ceiling_summary_markdown(report: Mapping[str, Any]) -> str:
    """Render an executive `< 64 KiB` Markdown summary with provenance, overlay, Pareto, and 4D tables."""
    model_meta = report.get("model") or {}
    cal = report.get("calibration_overlay") or {}
    grid = report.get("grid_summary") or {}
    points = list(report.get("points") or ())
    warnings = list(report.get("warnings") or ())

    lines: list[str] = [
        f"# Model Theoretical Ceiling Report — `{model_meta.get('model_id', 'unknown')}`",
        "",
        "## Provenance & Execution Envelope",
        f"- **Campaign ID**: `{report.get('campaign_id', '')}`",
        f"- **Provenance**: `{report.get('provenance', 'sim-builtin-baseline')}`",
        f"- **Confidence Tier**: `{report.get('confidence_tier', 'causal_sim')}`",
        f"- **Pure-CPU (Zero NPU Context) Verified**: `{bool(report.get('dev_zero_ctx_verified', False))}`",
        (
            f"- **Grid Summary**: total={grid.get('total_cells', 0)}, succeeded={grid.get('succeeded', 0)}, "
            f"feasible={grid.get('feasible', 0)}, infeasible={grid.get('infeasible_sla_or_hbm', 0)}, "
            f"failed_terminal={grid.get('failed_terminal', 0)}"
        ),
        "",
        "## Calibration Overlay",
        f"- **Applied**: `{bool(cal.get('applied', False))}`",
        f"- **Bundle Path**: `{cal.get('bundle_path') or 'none'}`",
        f"- **Bundle SHA-256**: `{cal.get('bundle_sha256') or 'none'}`",
        f"- **Cross-SKU Overlay**: `{bool(cal.get('cross_sku_overlay', False))}`",
        (
            "- **Covered Families (`covered_families`)**: "
            + (", ".join(str(f) for f in (cal.get("covered_families") or ())) or "none")
        ),
        (
            "- **Baseline Fallback Families (`baseline_fallback_families`)**: "
            + (", ".join(str(f) for f in (cal.get("baseline_fallback_families") or ())) or "none")
        ),
    ]
    if warnings:
        lines.append("- **Warnings**: " + "; ".join(str(w) for w in warnings))

    lines.extend(
        [
            "",
            "## Pareto Frontier & SLA Grid",
            "| SKU | Dies | Mode | Context | SLA (TTFT/TPOT ms) | Feasible | Parallel | TTFT (ms) | TPOT (ms) | Goodput (tok/s/die) | Operating batch | Certified maximum | HBM (GiB) | Pareto |",
            "| --- | ---: | --- | --- | --- | :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
    )
    for pt in points:
        ctx = pt.get("context") or {}
        sla = pt.get("sla") or {}
        met = pt.get("metrics") or {}
        ctx_str = f"{ctx.get('prompt_tokens', '-')}:{ctx.get('output_tokens', '-')}"
        sla_str = f"{_fmt_num(sla.get('ttft_sla_ms'), 0)}/{_fmt_num(sla.get('tpot_sla_ms'), 1)}"
        hbm_str = f"{_fmt_num(met.get('hbm_used_gib_per_die'), 1)}/{_fmt_num(met.get('hbm_capacity_gib_per_die'), 0)}"
        feasible = pt.get("feasible")
        verdict = "unverified" if feasible is None else "yes" if feasible else "no"
        lines.append(
            f"| {pt.get('sku')} | {pt.get('num_devices')} | {pt.get('deployment_mode')} | {ctx_str} | "
            f"{sla_str} | {verdict} | {_format_parallel_cell(pt.get('parallel'))} | "
            f"{_fmt_num(met.get('ttft_ms'), 2)} | {_fmt_num(met.get('tpot_ms'), 2)} | "
            f"{_fmt_num(_point_goodput(pt), 2)} | {_fmt_num(met.get('operating_batch'), 0)} | "
            f"{_fmt_num(met.get('max_batch_feasible'), 0)} | {hbm_str} | "
            f"{'★' if pt.get('is_pareto_optimal') else ''} |"
        )

    lines.extend(
        [
            "",
            "## 4D Efficiency & Primary Bottleneck",
            "| SKU | Dies | Mode | Phase | Compute Eff | HBM BW Eff | Comm Overlap | Sched/Bubble | Primary Bottleneck | Top Op Family |",
            "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for pt in points:
        eff_map = pt.get("efficiency_4d") or {}
        phase_name = "decode" if isinstance(eff_map.get("decode"), Mapping) else "prefill"
        eff = eff_map.get(phase_name) if isinstance(eff_map.get(phase_name), Mapping) else {}
        top_fams = pt.get("top_bottleneck_families") or []
        top_label = (
            f"{top_fams[0].get('family', '-')} ({_fmt_num((top_fams[0].get('share_of_step') or 0.0) * 100.0, 1)}%)"
            if top_fams and isinstance(top_fams[0], Mapping)
            else "-"
        )
        lines.append(
            f"| {pt.get('sku')} | {pt.get('num_devices')} | {pt.get('deployment_mode')} | {phase_name} | "
            f"{_fmt_num(eff.get('compute_eff'), 3)} | {_fmt_num(eff.get('memory_bw_eff'), 3)} | "
            f"{_fmt_num(eff.get('comm_overlap_eff'), 3)} | {_fmt_num(eff.get('sched_batch_bubble_eff'), 3)} | "
            f"`{eff.get('primary_bottleneck') or '-'}` | {top_label} |"
        )

    pd_points = [pt for pt in points if isinstance(pt.get("pd_analysis"), Mapping)]
    if pd_points:
        lines.extend(
            [
                "",
                "## PD-Disaggregation vs. Colocated & KV-Transfer Headroom",
                "| SKU | Dies | Context | P:D Ratio | PD/Colocated Gain | KV Req/Avail (GB/s) | Headroom | KV Bound | PD Recommended |",
                "| --- | ---: | --- | --- | ---: | --- | ---: | :---: | :---: |",
            ]
        )
        for pt in pd_points:
            ctx = pt.get("context") or {}
            pd = pt["pd_analysis"]
            par = pt.get("parallel") or {}
            bw_str = f"{_fmt_num(pd.get('kv_transfer_required_bw_gbps'), 2)}/{_fmt_num(pd.get('kv_transfer_available_bw_gbps'), 1)}"
            rec = pd.get("pd_recommended")
            rec_str = "yes" if rec is True else ("no" if rec is False else "-")
            lines.append(
                f"| {pt.get('sku')} | {pt.get('num_devices')} | {ctx.get('prompt_tokens')}:{ctx.get('output_tokens')} | "
                f"{par.get('p_to_d_ratio') or '-'} | {_fmt_num(pd.get('pd_vs_colocated_goodput_ratio'), 3)}x | "
                f"{bw_str} | {_fmt_num(pd.get('kv_transfer_headroom_ratio'), 2)}x | "
                f"{'YES' if pd.get('kv_transfer_bound') else 'no'} | {rec_str} |"
            )

    sku_matrix = list(report.get("sku_comparison_matrix") or ())
    if sku_matrix:
        lines.extend(
            [
                "",
                "## Multi-SKU Comparison Matrix",
                "| Baseline SKU | Target SKU | Dies | Mode | Goodput Ratio | TPOT Speedup | TTFT Speedup |",
                "| --- | --- | ---: | --- | ---: | ---: | ---: |",
            ]
        )
        for row in sku_matrix:
            lines.append(
                f"| {row.get('baseline_sku')} | {row.get('target_sku')} | {row.get('num_devices')} | "
                f"{row.get('deployment_mode')} | {_fmt_num(row.get('goodput_tps_per_die_ratio'), 3)}x | "
                f"{_fmt_num(row.get('tpot_speedup_ratio'), 3)}x | {_fmt_num(row.get('ttft_speedup_ratio'), 3)}x |"
            )

    text = "\n".join(lines) + "\n"
    raw_bytes = text.encode("utf-8")
    if len(raw_bytes) < SUMMARY_MAX_BYTES:
        return text

    # Strictly cap rendered Markdown below SUMMARY_MAX_BYTES (64 KiB) preserving header & overlay.
    footer = "\n> *(Truncated to stay strictly under 64 KiB; see full `ceiling_report.v1.json` and `pareto_frontier.csv`.)*\n"
    budget = SUMMARY_MAX_BYTES - len(footer.encode("utf-8")) - 64
    trimmed_lines: list[str] = []
    used = 0
    for line in lines:
        line_bytes = len((line + "\n").encode("utf-8"))
        if used + line_bytes > budget:
            break
        trimmed_lines.append(line)
        used += line_bytes
    return "\n".join(trimmed_lines) + "\n" + footer


def render_pareto_csv(points: Sequence[Mapping[str, Any]]) -> str:
    """Render flat RFC-4180 LF-only CSV with `is_pareto_optimal` column."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "is_pareto_optimal",
            "unit_id",
            "unit_key",
            "sku",
            "topology_preset",
            "num_devices",
            "deployment_mode",
            "prompt_tokens",
            "output_tokens",
            "ttft_sla_ms",
            "tpot_sla_ms",
            "feasible",
            "infeasible_reason",
            "provenance",
            "ttft_ms",
            "tpot_ms",
            "goodput_output_tps_per_die",
            "goodput_prefill_tps_per_die",
            "max_batch_feasible",
            "hbm_used_gib_per_die",
            "hbm_capacity_gib_per_die",
            "hbm_utilization",
            "compute_eff",
            "memory_bw_eff",
            "comm_overlap_eff",
            "sched_batch_bubble_eff",
            "primary_bottleneck",
            "p_to_d_ratio",
            "pd_vs_colocated_goodput_ratio",
            "kv_transfer_headroom_ratio",
            "kv_transfer_bound",
        ]
    )
    for pt in points:
        ctx = pt.get("context") or {}
        sla = pt.get("sla") or {}
        met = pt.get("metrics") or {}
        par = pt.get("parallel") or {}
        pd = pt.get("pd_analysis") or {}
        eff_map = pt.get("efficiency_4d") or {}
        eff = eff_map.get("decode") if isinstance(eff_map.get("decode"), Mapping) else (
            eff_map.get("prefill") if isinstance(eff_map.get("prefill"), Mapping) else {}
        )
        writer.writerow(
            [
                bool(pt.get("is_pareto_optimal", False)),
                pt.get("unit_id", ""),
                pt.get("unit_key", ""),
                pt.get("sku", ""),
                pt.get("topology_preset", ""),
                pt.get("num_devices", ""),
                pt.get("deployment_mode", ""),
                ctx.get("prompt_tokens", ""),
                ctx.get("output_tokens", ""),
                "" if sla.get("ttft_sla_ms") is None else sla.get("ttft_sla_ms"),
                "" if sla.get("tpot_sla_ms") is None else sla.get("tpot_sla_ms"),
                bool(pt.get("feasible", False)),
                "" if pt.get("infeasible_reason") is None else pt.get("infeasible_reason"),
                pt.get("provenance", ""),
                "" if met.get("ttft_ms") is None else met.get("ttft_ms"),
                "" if met.get("tpot_ms") is None else met.get("tpot_ms"),
                "" if met.get("goodput_output_tps_per_die") is None else met.get("goodput_output_tps_per_die"),
                "" if met.get("goodput_prefill_tps_per_die") is None else met.get("goodput_prefill_tps_per_die"),
                met.get("max_batch_feasible", ""),
                "" if met.get("hbm_used_gib_per_die") is None else met.get("hbm_used_gib_per_die"),
                "" if met.get("hbm_capacity_gib_per_die") is None else met.get("hbm_capacity_gib_per_die"),
                "" if met.get("hbm_utilization") is None else met.get("hbm_utilization"),
                "" if eff.get("compute_eff") is None else eff.get("compute_eff"),
                "" if eff.get("memory_bw_eff") is None else eff.get("memory_bw_eff"),
                "" if eff.get("comm_overlap_eff") is None else eff.get("comm_overlap_eff"),
                "" if eff.get("sched_batch_bubble_eff") is None else eff.get("sched_batch_bubble_eff"),
                eff.get("primary_bottleneck") or "",
                par.get("p_to_d_ratio") or "",
                "" if pd.get("pd_vs_colocated_goodput_ratio") is None else pd.get("pd_vs_colocated_goodput_ratio"),
                "" if pd.get("kv_transfer_headroom_ratio") is None else pd.get("kv_transfer_headroom_ratio"),
                "" if not pd else bool(pd.get("kv_transfer_bound", False)),
            ]
        )
    return buf.getvalue()


def _is_empty_or_all_none_sla(value: Any) -> bool:
    """Return True when an SLA argument is unset, None, empty, or contains only None entries."""
    if value is _UNSET or value is None:
        return True
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return len(value) == 0 or all(item is None for item in value)
    return False


def _resolve_slas_for_modes(
    modes: Sequence[str],
    ttft_sla_ms: Any,
    tpot_sla_ms: Any,
) -> tuple[tuple[float | None, ...], tuple[float | None, ...]]:
    has_prefill_only = list(modes) == ["pd_prefill"]
    has_decode_only = list(modes) == ["pd_decode"]

    if has_prefill_only and not _is_empty_or_all_none_sla(tpot_sla_ms):
        raise CeilingUsageError(
            "tpot_sla_ms is incompatible with deployment_mode='pd_prefill'.",
            error_code="INVALID_SLA_FOR_MODE",
        )
    if has_decode_only and not _is_empty_or_all_none_sla(ttft_sla_ms):
        raise CeilingUsageError(
            "ttft_sla_ms is incompatible with deployment_mode='pd_decode'.",
            error_code="INVALID_SLA_FOR_MODE",
        )

    if has_decode_only:
        ttft_vals: tuple[float | None, ...] = (None,)
    elif ttft_sla_ms is _UNSET:
        ttft_vals = (_DEFAULT_PREFILL_TTFT_SLA_MS,) if has_prefill_only else (None,)
    else:
        ttft_vals = parse_sla_values(ttft_sla_ms, name="ttft_sla_ms", allow_none=not has_prefill_only)

    if has_prefill_only:
        tpot_vals: tuple[float | None, ...] = (None,)
    elif tpot_sla_ms is _UNSET:
        tpot_vals = (_DEFAULT_TPOT_SLA_MS,)
    else:
        tpot_vals = parse_sla_values(tpot_sla_ms, name="tpot_sla_ms", allow_none=False)
    return ttft_vals, tpot_vals


def _compute_ceiling_env_fingerprint(
    skus: Sequence[str],
    stack: str,
    solve_mode: str,
    bundle_sha256: str | None,
) -> str:
    payload = {
        "skus": list(skus),
        "stack": stack,
        "solve_mode": solve_mode,
        "calibration_bundle_sha256": bundle_sha256 or "none",
    }
    digest = canonical_sha256(payload)[:16]
    return f"env-ceiling-cpu-{digest}"


def _build_grid_cells(
    *,
    targets: Sequence[tuple[str, str]],
    device_counts: Sequence[int],
    expanded_modes: Sequence[str],
    contexts: Sequence[tuple[int, int]],
    ttft_values: Sequence[float | None],
    tpot_values: Sequence[float | None],
    quant: str | None,
    kv_cache_dtype: str | None,
    stack: str,
    solve_mode: str,
) -> tuple[CeilingGridCell, ...]:
    cells: list[CeilingGridCell] = []
    for sku_name, preset in targets:
        for num_dev in device_counts:
            for dep_mode in expanded_modes:
                for prompt_tok, output_tok in contexts:
                    for ttft in ttft_values:
                        eff_ttft = None if dep_mode == "pd_decode" else ttft
                        for tpot in tpot_values:
                            eff_tpot = None if dep_mode == "pd_prefill" else tpot
                            cells.append(
                                CeilingGridCell(
                                    sku=sku_name,
                                    topology_preset=preset,
                                    num_devices=num_dev,
                                    deployment_mode=dep_mode,
                                    prompt_tokens=prompt_tok,
                                    output_tokens=output_tok,
                                    ttft_sla_ms=eff_ttft,
                                    tpot_sla_ms=eff_tpot,
                                    quant=quant,
                                    kv_cache_dtype=kv_cache_dtype,
                                    stack=stack,
                                    solve_mode=solve_mode,
                                )
                            )
    return tuple(cells)


def build_model_ceiling_campaign_spec(
    *,
    model: str | Path | ModelBlueprint | ResolvedModelTarget | Mapping[str, Any],
    sku: str | None = None,
    skus: Sequence[str] | str | None = None,
    deployment_mode: str = "colocated",
    num_devices: int | Sequence[int] | str = 8,
    contexts: Sequence[tuple[int, int] | str | Mapping[str, Any]] | str | None = None,
    ttft_sla_ms: float | Sequence[float | None] | str | None = _UNSET,
    tpot_sla_ms: float | Sequence[float | None] | str | None = _UNSET,
    quant: str | None = None,
    kv_cache_dtype: str | None = None,
    stack: str = DEFAULT_SERVING_STACK,
    mode: str | None = None,
    solve_mode: str | None = None,
    calibration_bundle: Path | str | Mapping[str, Any] | None = None,
    allow_cross_sku_overlay: bool = False,
    auto_calibration: bool = True,
    cann_version: str | None = None,
    calibration_data_home: Path | str | None = None,
    target: str = "auto",
    force_local: bool = False,
    allow_unverified_model: bool = False,
    out_dir: Path | str | None = None,
    campaign_id: str | None = None,
    max_failures: int | None = None,
    solve_kwargs: Mapping[str, Any] | None = None,
) -> tuple[
    CampaignSpec,
    ResolvedModelTarget,
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    tuple[CeilingGridCell, ...],
]:
    """Validate inputs read-only and construct deterministic `CampaignSpec` for Workflow 3."""
    import mindie_agent.integrations.sim_adapter as sim_bridge

    sim_bridge.assert_dev_zero_ctx()
    norm_stack = _normalize_stack(stack)
    norm_solve_mode = _normalize_solve_mode(mode, solve_mode)
    raw_mode, expanded_modes = validate_ceiling_deployment_mode(deployment_mode)
    raw_skus = _parse_sku_tokens(sku, skus)
    hardware_targets = tuple(map(_resolve_hardware_target, raw_skus))
    sku_inventory = {name: sim_bridge.ceiling_hardware_facts(name)
                     for name in dict.fromkeys(name for name, _ in hardware_targets)}
    targets = tuple(dict.fromkeys(
        (name, preset or sku_inventory[name]["default_topology_preset"])
        for name, preset in hardware_targets
    ))
    parsed_skus = tuple(dict.fromkeys(name for name, _ in targets))
    parsed_devices = parse_num_devices(num_devices)
    parsed_contexts = parse_contexts(contexts)
    ttft_vals, tpot_vals = _resolve_slas_for_modes(expanded_modes, ttft_sla_ms, tpot_sla_ms)

    model_target = _resolve_model_target(model, allow_unverified_model=bool(allow_unverified_model))
    overlays_by_sku = validate_calibration_overlay(
        calibration_bundle,
        skus=parsed_skus,
        allow_cross_sku_overlay=allow_cross_sku_overlay,
        auto_calibration=bool(auto_calibration),
        cann_version=cann_version,
        framework=norm_stack,
        calibration_data_home=calibration_data_home,
    )

    clean_quant = clean_kv = None
    if quant and quant.casefold() not in {"auto", "none", "from-blueprint"}:
        from mindie_agent.workflows.model_advisor import _map_quant_for_sim

        clean_quant = _map_quant_for_sim({}, "auto", quant)
    if kv_cache_dtype:
        from mindie_agent.workflows.model_advisor import _map_kv_dtype_for_sim

        clean_kv = _map_kv_dtype_for_sim(kv_cache_dtype)
    solver_options = dict(solve_kwargs or {})
    model_cap = solver_options.get("max_model_len")
    if model_cap is not None and (
        type(model_cap) is not int or any(prompt + output > model_cap for prompt, output in parsed_contexts)
    ):
        raise CeilingUsageError(
            "Every prompt + output length must fit within max_model_len.", error_code="INVALID_CONTEXT_LENGTH",
        )
    cells = _build_grid_cells(
        targets=targets,
        device_counts=parsed_devices,
        expanded_modes=expanded_modes,
        contexts=parsed_contexts,
        ttft_values=ttft_vals,
        tpot_values=tpot_vals,
        quant=clean_quant,
        kv_cache_dtype=clean_kv,
        stack=norm_stack,
        solve_mode=norm_solve_mode,
    )

    bundle_sha = next((str(v.get("bundle_sha256") or "") for v in overlays_by_sku.values()), "") or None
    env_fp = _compute_ceiling_env_fingerprint(parsed_skus, norm_stack, norm_solve_mode, bundle_sha)

    units: list[WorkUnitSpec] = []
    for idx, cell in enumerate(cells):
        sku_overlay = overlays_by_sku.get(cell.sku) or {}
        sku_bundle_sha = str(sku_overlay.get("bundle_sha256") or bundle_sha or "none")
        cell_params = {
            **cell.to_params(),
            "model_id": model_target.model_id,
            "model_digest": model_target.model_digest,
            "solve_kwargs": solver_options,
            "calibration_bundle_sha256": sku_bundle_sha,
            "allow_cross_sku_overlay": bool(allow_cross_sku_overlay),
        }
        cell_hash = canonical_sha256(cell_params)[:8]
        unit_id = (
            f"cell_{idx:04d}_{_slug(cell.sku, max_len=20)}_{_slug(cell.deployment_mode, max_len=16)}_{cell_hash}"
        )
        units.append(
            WorkUnitSpec(
                unit_id=unit_id,
                stage_id="ceiling_eval",
                unit_order=idx,
                params=cell_params,
                max_retries=1,
            )
        )

    bundle_meta_path: str | None = None
    bundle_meta_inline: dict[str, Any] | None = None
    if isinstance(calibration_bundle, Mapping):
        bundle_meta_inline = dict(calibration_bundle)
    elif calibration_bundle is not None:
        bundle_meta_path = str(Path(calibration_bundle).expanduser())
    elif overlays_by_sku:
        first_path = next((v.get("bundle_path") for v in overlays_by_sku.values() if v.get("bundle_path")), None)
        if first_path:
            bundle_meta_path = str(first_path)

    has_prefill_only = list(expanded_modes) == ["pd_prefill"]
    has_decode_only = list(expanded_modes) == ["pd_decode"]
    placement_meta = _build_placement_metadata(target, force_local)
    metadata: dict[str, Any] = {
        "resolved_model": model_target.to_metadata_dict(),
        "skus": list(parsed_skus),
        "deployment_mode": raw_mode,
        "num_devices": list(parsed_devices),
        "contexts": [[p, o] for p, o in parsed_contexts],
        "ttft_sla_ms": [] if has_decode_only else list(ttft_vals),
        "tpot_sla_ms": [] if has_prefill_only else list(tpot_vals),
        "quant": clean_quant,
        "kv_cache_dtype": clean_kv,
        "stack": norm_stack,
        "solve_mode": norm_solve_mode,
        "calibration_bundle_path": bundle_meta_path,
        "calibration_bundle_inline": bundle_meta_inline,
        "auto_calibration": bool(auto_calibration),
        "cann_version": cann_version,
        "allow_cross_sku_overlay": bool(allow_cross_sku_overlay),
        "out_dir": str(out_dir) if out_dir is not None else None,
        "solve_kwargs": solver_options,
        "target": placement_meta["target"],
        "force_local": placement_meta["force_local"],
        "placement": placement_meta,
    }
    if targets != tuple((name, sku_inventory[name]["default_topology_preset"]) for name in parsed_skus):
        metadata["sku_requests"] = list(raw_skus)
    spec = CampaignSpec(
        workflow_type=WORKFLOW_TYPE,
        schema_version=_WORKFLOW_SPEC_SCHEMA,
        campaign_id=campaign_id,
        env_fingerprint_id=env_fp,
        stages=(
            StageSpec(
                stage_id="ceiling_eval",
                stage_order=0,
                description="Pure-CPU per-cell theoretical roofline, 4D efficiency, and SLA/PD Pareto evaluation",
            ),
        ),
        units=tuple(units),
        metadata=metadata,
        max_failures=max_failures if max_failures is not None else max(1, len(units)),
        concurrency=1,
        oom_prune_enabled=False,
    )
    return spec, model_target, overlays_by_sku, sku_inventory, cells


def _resolve_out_target_and_options(
    out_dir: Path | str | None,
    options: WorkflowRunOptions | None,
) -> tuple[Path | None, Path | None, WorkflowRunOptions]:
    """Resolve optional output directory or `.json` report file target alongside `WorkflowRunOptions`."""
    opts = options if options is not None else WorkflowRunOptions()
    resolved_dir: Path | None = None
    resolved_json_file: Path | None = None
    if out_dir is not None:
        p = Path(out_dir)
        if p.suffix.lower() == ".json":
            resolved_json_file = p
            resolved_dir = p.parent
            if opts.out_path is not None and Path(opts.out_path) == p:
                opts = replace(opts, out_path=None)
        else:
            resolved_dir = p
            if opts.out_path is not None and Path(opts.out_path) == p:
                opts = replace(opts, out_path=p / "summary.json")
    elif opts.out_path is not None:
        cand = Path(opts.out_path)
        if cand.suffix.lower() != ".json":
            resolved_dir = cand
            opts = replace(opts, out_path=cand / "summary.json")
    return resolved_dir, resolved_json_file, opts


def _make_ceiling_executor(
    *,
    cells_by_unit_id: Mapping[str, CeilingGridCell],
    model_target: ResolvedModelTarget,
    overlays_by_sku: Mapping[str, Mapping[str, Any]],
    sku_inventory: Mapping[str, Mapping[str, Any]],
    calibration_bundle: Path | str | Mapping[str, Any] | None,
    allow_cross_sku_overlay: bool,
    cell_evaluator: CellEvaluator | None,
    solve_kwargs: Mapping[str, Any],
    offload_decision: Any = None,
    offload_policy: Any = None,
    offload_remote_runner: Any = None,
    sim_timeout_s: float,
    deadline: Deadline,
) -> Any:
    def _execute(ctx: UnitContext) -> UnitExecutionResult:
        import mindie_agent.integrations.sim_adapter as sim_bridge

        ctx.raise_if_cancelled()
        sim_bridge.assert_dev_zero_ctx()
        uid = ctx.unit_spec.unit_id
        cell = cells_by_unit_id[uid]
        overlay = overlays_by_sku.get(cell.sku)
        sku_info = sku_inventory.get(cell.sku, {})
        effective_cell_bundle: Path | str | Mapping[str, Any] | None = calibration_bundle
        if effective_cell_bundle is None and isinstance(overlay, Mapping) and overlay.get("bundle_path"):
            effective_cell_bundle = str(overlay["bundle_path"])

        try:
            is_preview = cell.solve_mode == _ANALYTICAL_PREVIEW_MODE and cell_evaluator is None
            if cell_evaluator is not None:
                raw_outcome = cell_evaluator(
                    cell,
                    model_target,
                    overlay,
                    allow_cross_sku_overlay=allow_cross_sku_overlay,
                    solve_kwargs=solve_kwargs,
                )
            elif is_preview:
                raw_outcome = AnalyticalCellOutcome(
                    feasible=False,
                    metrics={
                        "ttft_ms": None, "tpot_ms": None, "max_batch_feasible": 0,
                        "goodput_output_tps_per_die": 0.0, "goodput_prefill_tps_per_die": 0.0,
                        "hbm_used_gib_per_die": None, "hbm_utilization": None,
                        "hbm_capacity_gib_per_die": None, "hbm_usable_gib_per_die": None,
                    },
                    provenance="analytical-roofline-preview",
                    infeasible_reason="feasibility_unverified",
                    roofline=_preview_cell_roofline(cell, model_target, sku_info),
                )
            else:
                raw_outcome = _evaluate_cell_causal_via_bridge(
                    cell,
                    model_target,
                    effective_cell_bundle,
                    allow_cross_sku_overlay=allow_cross_sku_overlay,
                    solve_kwargs=solve_kwargs,
                    cancel_token=ctx.cancel_token,
                    offload_decision=offload_decision,
                    offload_policy=offload_policy,
                    offload_remote_runner=offload_remote_runner,
                    deadline=deadline.tighter(Deadline.from_timeout(sim_timeout_s, cleanup_grace_s=_CELL_CLEANUP_GRACE_S)),
                )
                solve = raw_outcome["solve"]
                if solve.get("domain_outcome") == "partial" and (frontier := solve.get("pareto_frontier")):
                    path = ctx.work_dir / "partial_candidate_frontier.json"
                    evidence = {
                        "unit_id": uid, "pareto_frontier": frontier, "coverage_receipt": solve.get("coverage_receipt"),
                    }
                    atomic_write_text(path, json.dumps(evidence, ensure_ascii=False, allow_nan=False), mode=0o600)
                    ctx.register_artifact(path.name, path, kind="ceiling_partial_candidate_frontier")
            point = _normalize_cell_outcome(
                cell,
                uid,
                ctx.idempotency_key,
                raw_outcome,
                sku_info=sku_info,
            )
            if is_preview:
                point.update(domain_outcome="preview", feasible=None, infeasible_reason=None)
        except TimeoutError:
            raise
        except CalibrationSkuMismatchError:
            raise
        except _CeilingSimWorkerError as exc:
            budget_exhausted = exc.error_code == "SIM_BUDGET_EXHAUSTED" or deadline.is_expired()
            if budget_exhausted:
                return _budget_exhausted()
            return UnitExecutionResult(
                state=UnitState.FAILED_RETRYABLE if exc.retryable else UnitState.FAILED_TERMINAL,
                failure_class=FailureClass.RETRYABLE_TRANSIENT if exc.retryable else FailureClass.TERMINAL_CONFIG,
                error_code=exc.error_code,
                message=str(exc),
            )

        config_artifacts = ()
        if isinstance(model_target.sim_input, Mapping) and (point.get("serving_plan") or point.get("infeasible_receipt")):
            config_dir = ctx.work_dir / "reproduction"
            config_path = config_dir / "config.json"
            config = model_target.sim_input
            atomic_write_text(config_path, json.dumps(config, ensure_ascii=False, sort_keys=True), mode=0o600)
            config_artifact = ctx.register_artifact("config.json", config_path, kind="model_reproduction_config")
            config_artifacts = (config_artifact,)
            point["reproduction"] = {"config": str(config_path), "config_sha256": config_artifact.sha256}
            for key, command in (("serving_plan", "repro_cmd"), ("infeasible_receipt", "suggested_cmd")):
                if receipt := point.get(key):
                    point[key] = bind_sim_reproduction(
                        receipt, command, config_path, weight_format=cell.quant, kv_cache_dtype=cell.kv_cache_dtype,
                    )
        point_text = json.dumps(point, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        point_path = ctx.work_dir / "cell_result.v1.json"
        atomic_write_text(point_path, point_text, mode=0o600)
        art = ctx.register_artifact(
            name=f"{uid}.cell_result.v1.json",
            path=point_path,
            kind="ceiling_cell",
            schema_version=_CELL_ARTIFACT_SCHEMA,
        )
        return UnitExecutionResult(
            state=UnitState.SUCCEEDED,
            artifacts=(art, *config_artifacts),
            domain_result=DomainResult(DomainVerdict.OK, ExitCode.OK) if point["feasible"] or is_preview else DomainResult(
                DomainVerdict.INFEASIBLE, ExitCode.DOMAIN_GATE_3,
                point.get("error_code") or "SIM_NO_ADMISSIBLE_PLACEMENT", point["infeasible_reason"],
            ),
            summary={
                "sku": cell.sku,
                "num_devices": cell.num_devices,
                "deployment_mode": cell.deployment_mode,
                "feasible": point["feasible"],
                "provenance": point["provenance"],
                "goodput_output_tps_per_die": point["metrics"]["goodput_output_tps_per_die"],
            },
        )

    return _execute


def _budget_exhausted() -> UnitExecutionResult:
    return UnitExecutionResult(
        state=UnitState.FAILED_RETRYABLE, failure_class=FailureClass.RETRYABLE_TRANSIENT,
        error_code="SIM_BUDGET_EXHAUSTED", message=_BUDGET_REMEDIATION,
        domain_result=DomainResult(
            DomainVerdict.PARTIAL, ExitCode.DOMAIN_GATE_3, "SIM_BUDGET_EXHAUSTED", _BUDGET_REMEDIATION,
        ),
    )


def _make_finalize_hook(
    *,
    model_target: ResolvedModelTarget,
    overlays_by_sku: Mapping[str, Mapping[str, Any]],
    skus: Sequence[str],
    deployment_modes: Sequence[str],
    contexts: Sequence[tuple[int, int]],
    solve_mode: str,
    out_dir: Path | None,
    out_json_file: Path | None,
    offload_info: Mapping[str, Any] | None = None,
) -> Callable[[sqlite3.Connection, Path, CampaignState, Mapping[str, int]], tuple[ArtifactRecord, ...]]:
    """[Cohesive-Pipeline] Aggregate persisted cell artifacts into atomic JSON, Markdown, and CSV outputs."""

    def _render_report(
        cell_artifacts: Iterable[tuple[str, str, str]],
        campaign_id: str,
        final_state: CampaignState,
        counts: Mapping[str, int],
        *,
        budget_exhausted: bool = False,
    ) -> tuple[str, str, str]:
        points: list[dict[str, Any]] = []
        seen_units: set[str] = set()
        load_warnings: list[str] = []
        for uid, path, digest in cell_artifacts:
            if uid in seen_units:
                continue
            seen_units.add(uid)
            try:
                raw = Path(path).read_bytes()
                if hashlib.sha256(raw).hexdigest() != digest:
                    raise CeilingUsageError(f"Ceiling cell digest mismatch for {uid}", error_code="CAMPAIGN_ARTIFACT_CORRUPT")
                parsed = json.loads(raw)
            except TimeoutError:
                raise
            except (OSError, json.JSONDecodeError) as exc:
                load_warnings.append(f"cell_artifact_unreadable:{uid}:{type(exc).__name__}")
                continue
            if isinstance(parsed, dict):
                points.append(parsed)

        enrich_pd_vs_colocated_analysis(points)
        pareto_frontier = compute_pareto_frontier(points)
        sku_matrix = compute_sku_comparison_matrix(points)

        cal_block, report_prov, cal_warnings = _build_report_calibration_overlay_block(overlays_by_sku, points)
        has_preview = any(pt.get("domain_outcome") == "preview" for pt in points)
        confidence_tier = "analytical_preview" if has_preview else "calibrated" if cal_block["applied"] else "causal_sim"
        if has_preview:
            report_prov = "analytical-roofline-preview"

        feasible_cnt = sum(1 for pt in points if pt.get("feasible"))
        infeasible_cnt = sum(1 for pt in points if pt.get("feasible") is False)
        offload_warnings = (
            [str(offload_info["notice"])]
            if isinstance(offload_info, Mapping) and offload_info.get("notice")
            else []
        )
        all_warnings = [*cal_warnings, *offload_warnings, *load_warnings]
        complete = final_state is CampaignState.SUCCEEDED and len(points) == counts["total"]
        infeasible = complete and bool(points) and infeasible_cnt == len(points)
        domain_outcome = "infeasible" if infeasible else "ok" if complete else "partial"
        if complete and has_preview:
            domain_outcome = "preview"
        model_report = model_target.to_report_dict()
        if model_target.source_kind == "catalog" and (
            model_target.total_params_b is None or model_target.active_params_b is None
        ):
            total, active, _ = _catalog_roofline_inputs(model_target.model_id)
            model_report.update(total_params_b=total / _BYTES_PER_GB, active_params_b=active / _BYTES_PER_GB)
        report: dict[str, Any] = {
            "schema": CEILING_REPORT_SCHEMA,
            "campaign_id": campaign_id,
            "generated_at_utc": _utc_now_iso(),
            "provenance": report_prov,
            "confidence_tier": confidence_tier,
            "solve_mode": solve_mode,
            "domain_outcome": domain_outcome,
            "dev_zero_ctx_verified": True,
            "model": model_report,
            "calibration_overlay": cal_block,
            "offload": dict(offload_info) if isinstance(offload_info, Mapping) else None,
            "grid_summary": {
                "total_cells": int(counts.get("total", len(points))),
                "succeeded": int(counts.get("succeeded", len(points))),
                "feasible": feasible_cnt,
                "infeasible_sla_or_hbm": infeasible_cnt,
                "failed_terminal": int(counts.get("failed_terminal", 0)),
                "failed_retryable": int(counts.get("failed_retryable", 0)),
                "pending": int(counts.get("pending", 0)),
                "skipped": int(counts.get("skipped", 0)),
                "skus": list(skus),
                "deployment_modes": list(deployment_modes),
                "contexts": [{"prompt_tokens": p, "output_tokens": o} for p, o in contexts],
            },
            "points": points,
            "pareto_frontier": pareto_frontier,
            "sku_comparison_matrix": sku_matrix,
            "warnings": all_warnings,
        }
        if budget_exhausted:
            report.update(status="partial_budget_exceeded", error_code="SIM_BUDGET_EXHAUSTED")
        elif infeasible:
            report.update(error_code=points[0].get("error_code"), infeasible_reason=points[0]["infeasible_reason"])

        report_text = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        return report_text, render_ceiling_summary_markdown(report), render_pareto_csv(points)

    def _before_finalize(
        conn: sqlite3.Connection,
        campaign_dir: Path,
        final_state: CampaignState,
        counts: Mapping[str, int],
    ) -> tuple[ArtifactRecord, ...]:
        camp_row = conn.execute("SELECT campaign_id, active_generation FROM campaigns LIMIT 1").fetchone()
        campaign_id = str(camp_row["campaign_id"]) if camp_row is not None else campaign_dir.name
        active_gen = int(camp_row["active_generation"]) if camp_row is not None else 1
        rows = conn.execute(
            """
            SELECT u.unit_id, a.path, a.sha256
            FROM work_units u
            JOIN artifacts a
              ON a.campaign_id = u.campaign_id AND a.unit_id = u.unit_id
            WHERE u.campaign_id = ?
              AND u.state = 'SUCCEEDED'
              AND a.kind = 'ceiling_cell'
              AND a.quarantined = 0
            ORDER BY u.unit_order, u.unit_id, a.created_at_utc DESC
            """,
            (campaign_id,),
        )
        budget_exhausted = conn.execute(
            "SELECT 1 FROM work_units WHERE campaign_id = ? AND state = 'FAILED_RETRYABLE' "
            "AND last_error_code = 'SIM_BUDGET_EXHAUSTED' LIMIT 1",
            (campaign_id,),
        ).fetchone() is not None
        report_text, summary_md, pareto_csv = _render_report(
            ((row["unit_id"], row["path"], row["sha256"]) for row in rows), campaign_id, final_state, counts,
            budget_exhausted=budget_exhausted,
        )

        digest = hashlib.sha256(report_text.encode("utf-8")).hexdigest()
        published_root = campaign_dir / "artifacts"
        art_root = published_root / "generations" / f"gen_{active_gen}" / digest
        outputs = (
            ("ceiling_report.v1.json", "ceiling_report", CEILING_REPORT_SCHEMA, report_text),
            ("ceiling_summary.md", "ceiling_summary", "mindie-workflow.ceiling-summary/1", summary_md),
            ("pareto_frontier.csv", "pareto_frontier_csv", "mindie-workflow.pareto-csv/1", pareto_csv),
        )
        for name, _, _, content in outputs:
            atomic_write_text(art_root / name, content, mode=0o600)
        for name, _, _, content in outputs:
            atomic_write_text(published_root / name, content, mode=0o600)
        if out_json_file is not None:
            atomic_write_text(out_json_file, report_text, mode=0o644)
        elif out_dir is not None:
            for name, _, _, content in outputs:
                atomic_write_text(out_dir / name, content, mode=0o644)

        now = _utc_now_iso()

        def _make_record(name: str, kind: str, schema_ver: str, text: str) -> ArtifactRecord:
            raw = text.encode("utf-8")
            return ArtifactRecord(
                artifact_id=f"art_campaign_{kind}_{uuid.uuid4().hex[:12]}",
                name=name,
                path=str(art_root / name),
                kind=kind,
                schema_version=schema_ver,
                location_type="local",
                sha256=hashlib.sha256(raw).hexdigest(),
                size_bytes=len(raw),
                generation=active_gen,
                unit_id=None,
                attempt_id=None,
                created_at_utc=now,
            )

        return tuple(_make_record(*output) for output in outputs)

    return _before_finalize


@dataclass(frozen=True, slots=True)
class _CeilingRunSummary(CampaignSummary):
    status: str = ""
    budget_s: float | None = None
    elapsed_s: float = 0.0
    c11_active: bool | None = None
    best_feasible_so_far: Mapping[str, Any] | None = None
    infeasible_receipt: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = CampaignSummary.to_dict(self)
        payload["status"] = self.status
        if self.status == "partial_budget_exceeded":
            payload.update(
                domain_outcome="partial", budget_exceeded=True, budget_s=self.budget_s, elapsed_s=self.elapsed_s,
                completed_candidates=self.counts["succeeded"], total_candidates=self.counts["total"],
                c11_active=self.c11_active, best_feasible_so_far=self.best_feasible_so_far,
                remediation=_BUDGET_REMEDIATION,
            )
        else:
            payload.update(domain_outcome="infeasible", infeasible_receipt=self.infeasible_receipt)
        return payload


def _domain_summary(summary: CampaignSummary, *, error_code: str, message: str, **receipt: Any) -> _CeilingRunSummary:
    base = {field.name: getattr(summary, field.name) for field in fields(CampaignSummary)}
    base.update(exit_code=ExitCode.DOMAIN_GATE_3, error_code=error_code, message=message)
    return _CeilingRunSummary(**base, **receipt)


def _best_completed_cell(summary: CampaignSummary, completed_units: set[str]) -> dict[str, Any] | None:
    best = None
    best_goodput = 0.0
    for artifact in summary.artifacts:
        if artifact.kind != "ceiling_cell" or artifact.unit_id not in completed_units:
            continue
        try:
            point = json.loads(Path(artifact.path).read_bytes())
        except TimeoutError:
            raise
        except (OSError, ValueError) as exc:
            _LOGGER.warning("Cannot read completed ceiling cell %s: %s", artifact.name, exc)
            continue
        if point.get("feasible") and (goodput := _point_goodput(point)) > best_goodput:
            best_goodput = goodput
            best = {key: point[key] for key in ("unit_id", "sku", "deployment_mode", "metrics")}
    return best


def run_model_ceiling(
    *,
    model: str | Path | ModelBlueprint | ResolvedModelTarget | Mapping[str, Any],
    sku: str | None = None,
    skus: Sequence[str] | str | None = None,
    deployment_mode: str = "colocated",
    num_devices: int | Sequence[int] | str = 8,
    contexts: Sequence[tuple[int, int] | str | Mapping[str, Any]] | str | None = None,
    ttft_sla_ms: float | Sequence[float | None] | str | None = _UNSET,
    tpot_sla_ms: float | Sequence[float | None] | str | None = _UNSET,
    quant: str | None = None,
    kv_cache_dtype: str | None = None,
    stack: str = DEFAULT_SERVING_STACK,
    mode: str | None = None,
    solve_mode: str | None = None,
    calibration_bundle: Path | str | Mapping[str, Any] | None = None,
    allow_cross_sku_overlay: bool = False,
    auto_calibration: bool = True,
    cann_version: str | None = None,
    calibration_data_home: Path | str | None = None,
    target: str = "auto",
    force_local: bool = False,
    allow_unverified_model: bool = False,
    offload_machines: Any = None,
    local_probe: Any = None,
    offload_remote_runner: Any = None,
    sim_timeout_s: float | None = None,
    budget_s: float | None = None,
    requested_workers: int | Literal["auto"] | None = None,
    allow_slow_local: bool = False,
    quiet: bool = False,
    out_dir: Path | str | None = None,
    options: WorkflowRunOptions | None = None,
    kernel: CampaignKernel | None = None,
    cell_evaluator: CellEvaluator | None = None,
    solve_kwargs: Mapping[str, Any] | None = None,
    **extra_kwargs: Any,
) -> CampaignSummary:
    """Run Workflow 3 (`model-ceiling`) pure-CPU resumable grid evaluation on `CampaignKernel`."""
    import mindie_agent.integrations.sim_adapter as sim_bridge

    sim_bridge.assert_dev_zero_ctx()
    if isinstance(options, ModelCeilingOptions):
        budget_s = budget_s if budget_s is not None else options.budget_s
        allow_slow_local = allow_slow_local or options.allow_slow_local
    explicit_budget = _resolve_budget_s(budget_s)
    resolved_out_dir, resolved_json_file, opts = _resolve_out_target_and_options(out_dir, options)
    effective_cross_sku = bool(allow_cross_sku_overlay or opts.allow_cross_sku_overlay)

    merged_solve_kw: dict[str, Any] = dict(solve_kwargs or {})
    for k, v in extra_kwargs.items():
        if v is not None:
            merged_solve_kw[k] = v

    spec, model_target, overlays_by_sku, sku_inventory, cells = build_model_ceiling_campaign_spec(
        model=model,
        sku=sku,
        skus=skus,
        deployment_mode=deployment_mode,
        num_devices=num_devices,
        contexts=contexts,
        ttft_sla_ms=ttft_sla_ms,
        tpot_sla_ms=tpot_sla_ms,
        quant=quant,
        kv_cache_dtype=kv_cache_dtype,
        stack=stack,
        mode=mode,
        solve_mode=solve_mode,
        calibration_bundle=calibration_bundle,
        allow_cross_sku_overlay=effective_cross_sku,
        auto_calibration=auto_calibration,
        cann_version=cann_version,
        calibration_data_home=calibration_data_home,
        target=target,
        force_local=force_local,
        allow_unverified_model=bool(allow_unverified_model),
        out_dir=out_dir,
        campaign_id=opts.campaign_id,
        max_failures=opts.max_failures,
        solve_kwargs=merged_solve_kw,
    )

    active_kernel = kernel if kernel is not None else CampaignKernel(opts.state_dir)
    if opts.dry_run:
        return active_kernel.preview(spec, opts)
    if opts.resume:
        active_kernel.preview(spec, opts)

    _, expanded_modes = validate_ceiling_deployment_mode(deployment_mode)
    parsed_skus = tuple(dict.fromkeys(c.sku for c in cells))
    parsed_contexts = tuple(dict.fromkeys((c.prompt_tokens, c.output_tokens) for c in cells))
    effective_mode = _normalize_solve_mode(mode, solve_mode)

    offload_policy: Any = None
    offload_decision: Any = None
    offload_info: dict[str, Any] | None = None
    if local_probe is None and effective_mode != _ANALYTICAL_PREVIEW_MODE and task_target() is None:
        from mindie_agent.offload.router import probe_local_environment

        local_probe = probe_local_environment(advisor_module=_CeilingSimAdvisor())
    c11_active = local_probe.c11_accel_active if local_probe is not None else None
    c11_ready = local_probe.c11_ready if local_probe is not None else None
    disable_accel = os.environ.get("MINDIE_SIM_DISABLE_ACCEL", "").strip().lower()
    accel_mode = os.environ.get("MINDIE_SIM_ACCEL", os.environ.get("MINDIE_SIM_ENGINE_BACKEND", "")).strip().lower()
    if disable_accel in {"1", "true", "yes", "on"} or accel_mode in {"python", "py", "off", "0"}:
        c11_active = False
        c11_ready = False
    if cell_evaluator is None and effective_mode != _ANALYTICAL_PREVIEW_MODE:
        from mindie_agent.offload.api import OffloadPolicy, WorkloadTier
        from mindie_agent.offload.router import OffloadRoutingError, route_workload

        worker_grant = requested_workers if requested_workers is not None else merged_solve_kw.get("granted_workers")
        if worker_grant is None:
            worker_grant = opts.workers if options is not None else "auto"
        offload_policy = OffloadPolicy(
            tier=WorkloadTier.T1,
            command_domain="workflow",
            command_name="model-ceiling",
            target=str(target or "auto"),
            force_local=bool(force_local),
            work_units=max(1, len(cells)),
            requested_jobs=worker_grant,
        )
        try:
            offload_decision = route_workload(offload_policy, local_probe=local_probe, machines=offload_machines)
        except OffloadRoutingError as exc:
            if exc.error_code != "HEAVY_LOCAL_WORKLOAD_GUARD" or not (allow_slow_local or explicit_budget is not None):
                raise
            offload_decision = route_workload(
                replace(offload_policy, force_local=True), local_probe=local_probe, machines=offload_machines,
            )
        if offload_decision.location == "remote":
            c11_active = None  # The local probe does not establish the remote worker backend.
            c11_ready = None
        elif len(cells) > 1:
            admission = sim_bridge.evaluate_preflight_admission(
                "model-ceiling", candidate_count=len(cells),
                safe_workers=min(spec.concurrency, opts.concurrency, offload_decision.resolved_jobs),
                c11_active=bool(c11_ready),
                allow_slow_local=allow_slow_local or force_local, budget_s=explicit_budget,
            )
            if not admission.ok:
                raise PreconditionError(
                    admission.error_code or admission.status,
                    f"Local compute insufficient for {admission.command} "
                    f"({admission.estimated_local_eta_s:g}s estimated).",
                    " ".join(admission.recommended_actions),
                )
        offload_info = {
            "location": offload_decision.location,
            "target_host": offload_decision.target_host,
            "resolved_jobs": offload_decision.resolved_jobs,
            "notice": offload_decision.notice,
            "reasons": list(offload_decision.reasons),
            "local_c11_ready": c11_ready,
        }

    effective_budget = explicit_budget if explicit_budget is not None else (
        _SLOW_CEILING_BUDGET_S if c11_ready is False else _DEFAULT_CEILING_BUDGET_S
    )
    cell_timeout = _resolve_cell_timeout_s(sim_timeout_s, c11_active=c11_ready)
    if offload_policy is not None:
        offload_policy = replace(offload_policy, outer_timeout_s=cell_timeout)
    started = time.monotonic()
    deadline = Deadline(started + effective_budget, cleanup_grace_s=_CELL_CLEANUP_GRACE_S)
    cells_by_uid = {unit.unit_id: cell for unit, cell in zip(spec.units, cells, strict=True)}
    executor = _make_ceiling_executor(
        cells_by_unit_id=cells_by_uid,
        model_target=model_target,
        overlays_by_sku=overlays_by_sku,
        sku_inventory=sku_inventory,
        calibration_bundle=calibration_bundle,
        allow_cross_sku_overlay=effective_cross_sku,
        cell_evaluator=cell_evaluator,
        solve_kwargs=merged_solve_kw,
        offload_decision=offload_decision,
        offload_policy=offload_policy,
        offload_remote_runner=offload_remote_runner,
        sim_timeout_s=cell_timeout,
        deadline=deadline,
    )
    finalize_hook = _make_finalize_hook(
        model_target=model_target,
        overlays_by_sku=overlays_by_sku,
        skus=parsed_skus,
        deployment_modes=expanded_modes,
        contexts=parsed_contexts,
        solve_mode=effective_mode,
        out_dir=resolved_out_dir,
        out_json_file=resolved_json_file,
        offload_info=offload_info,
    )
    completed_units: set[str] = set()
    loaded_progress = opts.campaign_id is None
    budget_stop = Event()
    with SimHeartbeatEmitter(
        "model-ceiling", total=len(cells), c11_active=c11_active, quiet=quiet,
        out_dir=resolved_out_dir,
    ) as progress:
        if loaded_progress:
            progress.update(0, len(cells), 0)

        def execute(ctx: UnitContext) -> UnitExecutionResult:
            nonlocal loaded_progress
            if not loaded_progress:
                # Read the persisted successes under the kernel's campaign lock.
                snapshot = inspect_campaign(ctx.campaign_dir, include_attempts=False)
                assert snapshot is not None
                completed_units.update(
                    unit["unit_id"] for unit in snapshot["units"] if unit["state"] == UnitState.SUCCEEDED.value
                )
                loaded_progress = True
                progress.update(len(completed_units), len(cells), 0)
            if deadline.is_expired():
                budget_stop.set()
                return _budget_exhausted()
            unit_id = ctx.unit_spec.unit_id
            completed_units.discard(unit_id)
            progress.update(len(completed_units), len(cells), 1)
            try:
                result = executor(ctx)
                if result.state is UnitState.SUCCEEDED:
                    completed_units.add(unit_id)
                elif result.error_code == "SIM_BUDGET_EXHAUSTED":
                    budget_stop.set()
                return result
            finally:
                progress.update(len(completed_units), len(cells), 0)

        summary = active_kernel.run(
            spec, execute, options=opts, stop_event=budget_stop, before_finalize_hook=finalize_hook,
        )
        progress.update(summary.counts["succeeded"], len(cells), 0)
        if summary.error_code == "SIM_BUDGET_EXHAUSTED":
            progress.fail("partial_budget_exceeded")
    if summary.error_code == "SIM_BUDGET_EXHAUSTED":
        return _domain_summary(
            summary, error_code=summary.error_code, message=summary.message,
            status="partial_budget_exceeded", budget_s=effective_budget, elapsed_s=time.monotonic() - started,
            c11_active=c11_active, best_feasible_so_far=_best_completed_cell(summary, completed_units),
        )
    return summary


def resume_model_ceiling(
    campaign_id: str,
    *,
    options: WorkflowRunOptions | None = None,
    out_dir: Path | str | None = None,
    kernel: CampaignKernel | None = None,
    cell_evaluator: CellEvaluator | None = None,
    target: str | None = None,
    force_local: bool | None = None,
    offload_machines: Any = None,
    local_probe: Any = None,
    offload_remote_runner: Any = None,
    sim_timeout_s: float | None = None,
    budget_s: float | None = None,
    requested_workers: int | Literal["auto"] | None = None,
    allow_slow_local: bool = False,
    quiet: bool = False,
    **extra_kwargs: Any,
) -> CampaignSummary:
    """Resume a persisted `model-ceiling` campaign skipping `SUCCEEDED` cells with zero duplicate compute."""
    import mindie_agent.integrations.sim_adapter as sim_bridge

    sim_bridge.assert_dev_zero_ctx()
    opts = options if options is not None else WorkflowRunOptions()
    active_kernel = kernel if kernel is not None else CampaignKernel(opts.state_dir)
    state_root = resolve_campaigns_root(opts.state_dir) if opts.state_dir is not None else active_kernel.state_dir
    cdir = state_root / campaign_id

    snap = inspect_campaign(cdir, include_attempts=False)
    if snap is None:
        raise CampaignNotFoundError(campaign_id, cdir)
    camp = snap["campaign"]
    wf_val = str(camp.get("workflow_type") or "")
    if wf_val != WORKFLOW_TYPE.value:
        raise CeilingUsageError(
            f"Campaign {campaign_id!r} has workflow_type={wf_val!r}, expected {WORKFLOW_TYPE.value!r}",
            error_code="CAMPAIGN_WORKFLOW_MISMATCH",
        )

    meta = _sealed_resume_metadata(
        camp, "resolved_model", "skus", "deployment_mode", "num_devices", "contexts",
        "ttft_sla_ms", "tpot_sla_ms", "stack", "solve_mode", "solve_kwargs",
    )
    model_meta = meta["resolved_model"]
    raw_ctxs = meta["contexts"]
    devices = meta["num_devices"]
    skus = meta["skus"]
    sku_requests = meta.get("sku_requests", skus)
    if (
        not isinstance(model_meta, Mapping) or not model_meta.get("sim_input")
        or not isinstance(skus, list) or not skus or any(not isinstance(sku, str) or not sku.strip() for sku in skus)
        or not isinstance(sku_requests, list) or not sku_requests
        or not isinstance(devices, list) or not devices or any(type(count) is not int or count <= 0 for count in devices)
        or not isinstance(raw_ctxs, list) or not raw_ctxs or any(
            not isinstance(pair, list) or len(pair) != 2 or any(type(n) is not int or n <= 0 for n in pair)
            for pair in raw_ctxs
        )
        or meta["deployment_mode"] not in VALID_DEPLOYMENT_MODES
        or meta["stack"] not in VALID_STACKS or meta["solve_mode"] not in VALID_SOLVE_MODES
        or not isinstance(meta["ttft_sla_ms"], list) or not isinstance(meta["tpot_sla_ms"], list)
        or not isinstance(meta["solve_kwargs"], Mapping)
    ):
        raise CampaignSpecMismatchError(
            campaign_id, "invalid resolved ceiling identity or geometry", error_code="CAMPAIGN_SPEC_INTEGRITY_ERROR",
        )
    try:
        model_arg = ResolvedModelTarget.from_metadata_dict(model_meta)
        resolved_skus = [_resolve_hardware_target(request)[0] for request in sku_requests]
    except (CeilingUsageError, KeyError, TypeError, ValueError) as exc:
        raise CampaignSpecMismatchError(
            campaign_id, "invalid sealed ceiling model or SKU", error_code="CAMPAIGN_SPEC_INTEGRITY_ERROR",
        ) from exc
    if list(dict.fromkeys(resolved_skus)) != skus:
        raise CampaignSpecMismatchError(
            campaign_id, "ceiling SKU requests do not match their sealed identities",
            error_code="CAMPAIGN_SPEC_INTEGRITY_ERROR",
        )

    cal_bundle: Any = meta.get("calibration_bundle_inline")
    if cal_bundle is None and meta.get("calibration_bundle_path"):
        cal_bundle = Path(str(meta["calibration_bundle_path"]))

    ctxs = tuple((pair[0], pair[1]) for pair in raw_ctxs)
    dep_mode = meta["deployment_mode"]
    ttft_raw = meta.get("ttft_sla_ms")
    tpot_raw = meta.get("tpot_sla_ms")

    def _restore_persisted_sla(raw: Any, *, irrelevant_for_mode: bool) -> Any:
        if not isinstance(raw, list):
            return _UNSET
        if not raw or all(item is None for item in raw):
            return () if irrelevant_for_mode else (tuple(raw) if raw else _UNSET)
        return tuple(raw)

    ttft_arg: Any = _restore_persisted_sla(ttft_raw, irrelevant_for_mode=(dep_mode == "pd_decode"))
    tpot_arg: Any = _restore_persisted_sla(tpot_raw, irrelevant_for_mode=(dep_mode == "pd_prefill"))

    eff_out = out_dir if out_dir is not None else meta.get("out_dir")
    eff_cross = bool(meta.get("allow_cross_sku_overlay", False) or opts.allow_cross_sku_overlay)
    resume_opts = replace(
        opts,
        campaign_id=campaign_id,
        resume=True,
        state_dir=state_root,
        allow_cross_sku_overlay=eff_cross,
    )
    if "deployment_mode" in extra_kwargs and validate_ceiling_deployment_mode(extra_kwargs["deployment_mode"])[0] != dep_mode:
        raise CampaignSpecMismatchError(campaign_id, "deployment mode differs from the sealed campaign")
    persisted_solve_kw = dict(meta.get("solve_kwargs") or {})
    campaign_inputs = {
        "model": model_arg, "skus": tuple(sku_requests), "deployment_mode": dep_mode,
        "num_devices": tuple(devices), "contexts": ctxs, "ttft_sla_ms": ttft_arg, "tpot_sla_ms": tpot_arg,
        "quant": meta.get("quant"), "kv_cache_dtype": meta.get("kv_cache_dtype"), "stack": meta["stack"],
        "solve_mode": meta["solve_mode"], "calibration_bundle": cal_bundle,
    }
    if "sku" in extra_kwargs:
        campaign_inputs.pop("skus")
        campaign_inputs["sku"] = extra_kwargs.pop("sku")
    for key in campaign_inputs.keys() & extra_kwargs.keys():
        campaign_inputs[key] = extra_kwargs.pop(key)
    persisted_solve_kw.update(extra_kwargs)
    eff_target, eff_force_local = _resolve_resume_placement(
        meta,
        target=target,
        force_local=force_local,
    )

    return run_model_ceiling(
        **campaign_inputs,
        allow_cross_sku_overlay=eff_cross,
        auto_calibration=bool(meta.get("auto_calibration", True)),
        cann_version=meta.get("cann_version"),
        target=eff_target,
        force_local=eff_force_local,
        offload_machines=offload_machines,
        local_probe=local_probe,
        offload_remote_runner=offload_remote_runner,
        sim_timeout_s=sim_timeout_s,
        budget_s=budget_s,
        requested_workers=requested_workers,
        allow_slow_local=allow_slow_local,
        quiet=quiet,
        out_dir=eff_out,
        options=resume_opts,
        kernel=active_kernel,
        cell_evaluator=cell_evaluator,
        solve_kwargs=persisted_solve_kw,
    )


def _registry_runner(options: WorkflowRunOptions, params: Mapping[str, Any]) -> CampaignSummary:
    if options.resume and options.campaign_id and "model" not in params:
        res_kw: dict[str, Any] = {
            "options": options,
            "out_dir": params.get("out_dir"),
            "cell_evaluator": params.get("cell_evaluator"),
        }
        for key in (
            "target",
            "force_local",
            "offload_machines",
            "local_probe",
            "offload_remote_runner",
            "sim_timeout_s",
            "budget_s",
            "requested_workers",
            "allow_slow_local",
            "quiet",
        ):
            if key in params and params[key] is not None:
                res_kw[key] = params[key]
        return resume_model_ceiling(options.campaign_id, **res_kw)
    ttft_val = params.get("ttft_sla_ms", _UNSET)
    tpot_val = params.get("tpot_sla_ms", _UNSET)
    return run_model_ceiling(
        model=params["model"],
        sku=params.get("sku"),
        skus=params.get("skus"),
        deployment_mode=str(params.get("deployment_mode", "colocated")),
        num_devices=params.get("num_devices", 8),
        contexts=params.get("contexts"),
        ttft_sla_ms=ttft_val,
        tpot_sla_ms=tpot_val,
        quant=params.get("quant"),
        kv_cache_dtype=params.get("kv_cache_dtype"),
        stack=str(params.get("stack", DEFAULT_SERVING_STACK)),
        mode=params.get("mode"),
        solve_mode=_ANALYTICAL_PREVIEW_MODE if params.get("analytical_preview") is True else params.get("solve_mode"),
        calibration_bundle=params.get("calibration_bundle"),
        allow_cross_sku_overlay=bool(params.get("allow_cross_sku_overlay", options.allow_cross_sku_overlay)),
        auto_calibration=bool(params.get("auto_calibration", True)),
        cann_version=params.get("cann_version"),
        target=str(params.get("target", "auto")),
        force_local=bool(params.get("force_local", False)),
        sim_timeout_s=params.get("sim_timeout_s"),
        budget_s=params.get("budget_s"),
        requested_workers=params.get("requested_workers"),
        allow_slow_local=bool(params.get("allow_slow_local", False)),
        quiet=bool(params.get("quiet", False)),
        out_dir=params.get("out_dir"),
        options=options,
        cell_evaluator=params.get("cell_evaluator"),
        solve_kwargs=params.get("solve_kwargs"),
    )


DEFAULT_WORKFLOW_REGISTRY.register(WORKFLOW_TYPE, _registry_runner)


def _run_sim_cell_worker_cli(argv: list[str]) -> int:
    """Isolated/remote worker entry point for bounded ceiling cell simulation."""
    import mindie_agent.integrations.sim_adapter as sim_bridge

    sim_bridge.install_parent_death_watchdog()
    req_doc: dict[str, Any]
    resp_path: Path | None = None
    if len(argv) == 3 and argv[0] == "--_sim-cell-worker":
        req_doc = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
        resp_path = Path(argv[2])
    elif len(argv) >= 2 and argv[0] == "--_sim-cell-worker-b64":
        req_doc = json.loads(base64.b64decode("".join(argv[1:])).decode("utf-8"))
    else:
        sys.stderr.write("Usage: model_ceiling --_sim-cell-worker <req.json> <resp.json>\n")
        return 2

    out_doc: dict[str, Any]
    try:
        sim_bridge.assert_dev_zero_ctx()
        with contextlib.ExitStack() as stack:
            cal_stage = req_doc.get("calibration_bundle_stage")
            if isinstance(cal_stage, Mapping):
                stage_tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="mindie-cal-stage-")))
                effective_cal_bundle: Any = str(_extract_calibration_bundle_stage(cal_stage, stage_tmp))
            else:
                effective_cal_bundle = req_doc.get("calibration_bundle")
            result = sim_bridge.run_sim_model_ceiling(
                req_doc["sim_input"],
                sku=str(req_doc["sku"]),
                deployment_mode=str(req_doc["deployment_mode"]),
                stack=str(req_doc["stack"]),
                calibration_bundle=effective_cal_bundle,
                allow_cross_sku_overlay=bool(req_doc.get("allow_cross_sku_overlay", False)),
                include_efficiency_4d=bool(req_doc.get("include_efficiency_4d", False)),
                efficiency_kwargs=req_doc.get("efficiency_kwargs"),
                **dict(req_doc.get("call_kwargs") or {}),
            )
        out_doc = {"ok": True, "result": result}
    except Exception as exc:
        fields = serialize_worker_error(exc)
        if isinstance(exc, CalibrationSkuMismatchError):
            fields["bundle_sku"] = exc.bundle_sku
        out_doc = {"ok": False, "error": fields}

    encoded = json.dumps(out_doc, ensure_ascii=False, separators=(",", ":"))
    if resp_path is not None:
        resp_path.write_text(encoded, encoding="utf-8")
    else:
        sys.stdout.write(encoded + "\n")
    return 0


if __name__ == "__main__":
    # The supervising workflow owns the total deadline. An inherited override
    # would start a separate clock inside each cell's sweep.
    os.environ.pop(_BUDGET_ENV, None)
    raise SystemExit(_run_sim_cell_worker_cli(sys.argv[1:]))
