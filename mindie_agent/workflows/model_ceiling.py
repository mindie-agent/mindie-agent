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
default 45s); serialized per campaign by `CampaignKernel` `campaign.lock`.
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
import uuid
from argparse import Namespace
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import cache, partial
from pathlib import Path
from typing import Any, Protocol, TypedDict

import mindie_agent.integrations.sim_adapter as sim_bridge
from mindie_agent.contracts.digest import canonical_bytes, canonical_sha256
from mindie_agent.core.api import Deadline
from mindie_agent.core.io import atomic_write_text, safe_read_bounded
from mindie_agent.core.outcome import EffectState, ExitCode, MindieCoreError, PreconditionError
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.core.result import rehydrate_worker_error, serialize_worker_error
from mindie_agent.integrations.profiler_adapter import _sim_export_services
from mindie_agent.workflows.api import (
    DEFAULT_WORKFLOW_REGISTRY,
    SUMMARY_MAX_BYTES,
    ArtifactRecord,
    CalibrationSkuMismatchError,
    CampaignError,
    CampaignNotFoundError,
    CampaignSpec,
    CampaignSpecMismatchError,
    CampaignState,
    CampaignSummary,
    FailureClass,
    ModelBlueprint,
    StageSpec,
    UnitContext,
    UnitExecutionResult,
    UnitState,
    WorkflowRunOptions,
    WorkflowType,
    WorkUnitSpec,
)
from mindie_agent.workflows.calibrate_stack import (
    _require_calibration_driver,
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
    inspect_campaign,
    resolve_campaigns_root,
    validate_workflow_model_target,
)

__all__ = (
    "CEILING_REPORT_SCHEMA",
    "KV_TRANSFER_HEADROOM_MIN_RATIO",
    "PD_RECOMMENDATION_MIN_RATIO",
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

VALID_DEPLOYMENT_MODES: tuple[str, ...] = (
    "colocated",
    "pd_disaggregated",
    "pd_prefill",
    "pd_decode",
    "compare_colocated_vs_pd",
)
VALID_STACKS: tuple[str, ...] = ("vllm-ascend", "mindie-llm", "sglang", "ideal-target")
VALID_SOLVE_MODES: tuple[str, ...] = ("analytical", "modeling", "simulation")

KV_TRANSFER_HEADROOM_MIN_RATIO: float = 1.15
PD_RECOMMENDATION_MIN_RATIO: float = 1.05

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
    stack: str = "vllm-ascend"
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
    except (TypeError, ValueError):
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
    cleaned = stack.strip().lower().replace("_", "-") if isinstance(stack, str) else ""
    aliases = {
        "vllm": "vllm-ascend",
        "vllm-ascend": "vllm-ascend",
        "mindie": "mindie-llm",
        "mindie-llm": "mindie-llm",
        "sglang": "sglang",
        "ideal": "ideal-target",
        "ideal-target": "ideal-target",
    }
    resolved = aliases.get(cleaned)
    if resolved is None:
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


@cache
def _hardware_catalog() -> dict[str, tuple[str, str | None]]:
    catalog = sim_bridge._execute_cli(Namespace(command="catalog", hardware=True))
    supported = {row["sku"] for row in sim_bridge.list_sim_hardware_skus()}
    targets: dict[str, tuple[str, str | None]] = {}
    for row in catalog["hardware"]:
        sku = row["sku"]
        if sku not in supported:
            continue
        targets[sku.lower()] = (sku, None)
        for declaration in row["aliases"]:
            alias, _, preset = declaration.partition(" (")
            targets[alias] = (sku, preset.removesuffix(")") or None)
    return targets


def _resolve_hardware_target(raw_sku: str) -> tuple[str, str | None]:
    token = "".join(raw_sku.lower().split())
    target = _hardware_catalog().get(token)
    if target is None:
        # The profiler catalog still carries legacy SKU spellings.
        from mindie_agent.integrations.profiler_adapter import resolve_hardware_sku

        canonical = resolve_hardware_sku(token)
        target = _hardware_catalog().get(canonical.lower()) if canonical else None
    if target is None:
        raise CeilingUsageError(f"Unsupported Ascend hardware SKU {raw_sku!r}.", error_code="UNSUPPORTED_SKU")
    return target


@cache
def _materialized_workflow_hardware(sku: str, topology_preset: str | None) -> dict[str, Any]:
    return _sim_export_services().compose_case(
        "qwen3-32b", sku, topology_preset=topology_preset,
        runtime_stack="raw-eager", va_recommended=False, prompt_tokens=8, output_tokens=2,
    )["machine"]


def _sim_case_report(case: Mapping[str, Any], command: str, **options: Any) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="mindie-workflow-case-") as stage:
        path = Path(stage) / "case.json"
        path.write_text(canonical_bytes(case).decode("ascii"), encoding="utf-8")
        return sim_bridge._execute_cli(Namespace(command=command, case=path, **options))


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
    if source_kind in ("local_checkpoint_dir", "local_config_file") and source_ref:
        sim_input: str | Mapping[str, Any] = source_ref
    elif catalog_model:
        sim_input = catalog_model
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
        total_params_b=round(total_p / 1e9, 3) if total_p and total_p > 0 else None,
        active_params_b=round(active_p / 1e9, 3) if active_p and active_p > 0 else None,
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
        parsed = json.loads(result.data.decode("utf-8"))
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
            bp = _inspect_local_checkpoint_lazily(candidate)
            return _extract_model_blueprint_target(
                bp.to_dict(),
                source_kind="local_checkpoint_dir",
                source_ref=str(candidate),
            )
        doc = _read_bounded_json_file(candidate, label="model_json")
        schema = str(doc.get("schema_version") or doc.get("schema") or "")
        if schema in {"mindie-model-blueprint/1", "mindie-workflow.model-blueprint/1"} or isinstance(
            doc.get("sim_config_projection"), Mapping
        ):
            return _extract_model_blueprint_target(
                doc,
                source_kind="model_blueprint_file",
                source_ref=str(candidate),
            )
        bp = _inspect_local_checkpoint_lazily(candidate)
        return _extract_model_blueprint_target(
            bp.to_dict(),
            source_kind="local_config_file",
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
    arch_family = str(
        matched_row.get("architecture_family")
        or matched_row.get("family")
        or matched_row.get("architecture")
        or "catalog"
    )
    total_b = _safe_float(matched_row.get("total_params_b") or matched_row.get("params_b"))
    active_b = _safe_float(matched_row.get("active_params_b"))

    return ResolvedModelTarget(
        model_id=raw_str,
        model_digest=canonical_sha256({"catalog_model_id": raw_str}),
        sim_input=raw_str,
        architecture_family=arch_family,
        total_params_b=total_b,
        active_params_b=active_b,
        source_kind="catalog",
        source_ref=raw_str,
    )


def _extract_bundle_sku_hint(
    calibration_bundle: Path | str | Mapping[str, Any],
) -> str | None:
    if isinstance(calibration_bundle, Mapping):
        doc: Mapping[str, Any] = calibration_bundle
    else:
        path = Path(calibration_bundle).expanduser()
        target = path / "calibration_bundle.v1.json" if path.is_dir() else path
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
        if isinstance(eff_bundle, Mapping):
            _require_calibration_driver(eff_bundle.get("target_stack") or eff_bundle.get("target") or {})
        else:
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


def _pick_default_parallel(num_devices: int, *, pinned: Mapping[str, Any] | None = None) -> dict[str, int]:
    if isinstance(pinned, Mapping):
        return {
            "tp": max(1, int(pinned.get("tp", 1) or 1)),
            "dp": max(1, int(pinned.get("dp", 1) or 1)),
            "ep": max(1, int(pinned.get("ep", 1) or 1)),
            "pp": max(1, int(pinned.get("pp", 1) or 1)),
            "pcp": max(1, int(pinned.get("pcp", 1) or 1)),
            "dcp": max(1, int(pinned.get("dcp", pinned.get("cp", 1)) or 1)),
        }
    tp = 1
    for cand in (8, 4, 2, 1):
        if num_devices >= cand and num_devices % cand == 0:
            tp = cand
            break
    dp = max(1, num_devices // tp)
    return {"tp": tp, "dp": dp, "ep": 1, "pp": 1, "pcp": 1, "dcp": 1}


def _extract_parallel_block(
    deployment_mode: str,
    best_cfg: Mapping[str, Any] | None,
    num_devices: int,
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
        p_dies = _safe_int(cfg.get("prefill_used_dies")) or max(1, num_devices // 4)
        d_dies = _safe_int(cfg.get("decode_used_dies")) or max(1, num_devices - p_dies)
        ratio = str(cfg.get("pd_ratio") or f"{p_dies}:{d_dies}")
        return {
            "colocated": None,
            "prefill": _clean_par(cfg.get("prefill_parallel"), p_dies),
            "decode": _clean_par(cfg.get("decode_parallel"), d_dies),
            "p_to_d_ratio": ratio,
        }

    used_dies = _safe_int(cfg.get("used_dies")) or num_devices
    par = _clean_par(cfg.get("parallel"), used_dies)
    if deployment_mode == "pd_prefill":
        return {"colocated": None, "prefill": par, "decode": None, "p_to_d_ratio": None}
    if deployment_mode == "pd_decode":
        return {"colocated": None, "prefill": None, "decode": par, "p_to_d_ratio": None}
    return {"colocated": par, "prefill": None, "decode": None, "p_to_d_ratio": None}


def _workflow_kv_transfer_bw(cell: CeilingGridCell) -> float:
    machine = _materialized_workflow_hardware(cell.sku, cell.topology_preset)
    return float(machine["transfer_channels"]["d2d_inter_node"]["effective_uni_bw_gbps"])


def _compute_pd_analysis_from_row(
    cell: CeilingGridCell,
    best_cfg: Mapping[str, Any] | None,
    ledger: Mapping[str, Any] | None,
    *,
    available_bw_override: float | None = None,
) -> dict[str, Any] | None:
    if cell.deployment_mode != "pd_disaggregated":
        return None
    cfg = best_cfg or {}
    led = ledger or {}
    avail_bw_gbps = (
        available_bw_override
        if available_bw_override is not None and available_bw_override > 0
        else _workflow_kv_transfer_bw(cell)
    )

    kv_per_seq_gib = _safe_float(led.get("kv_per_seq_gib"))
    if kv_per_seq_gib is None and isinstance(led.get("decode"), Mapping):
        kv_per_seq_gib = _safe_float(led["decode"].get("kv_per_seq_gib"))
    total_seq_len = max(1, cell.prompt_tokens + cell.output_tokens)
    kv_transfer_bytes: int | None = None
    if kv_per_seq_gib is not None and kv_per_seq_gib > 0.0:
        kv_transfer_bytes = int(
            round(kv_per_seq_gib * (1024**3) * (cell.prompt_tokens / float(total_seq_len)))
        )

    kv_transfer_ms = _safe_float(cfg.get("kv_transfer_ms_per_request"))
    prefill_rps = _safe_float(cfg.get("prefill_kv_rps")) or _safe_float(cfg.get("sustainable_rps"))
    req_bw_gbps: float | None = None
    if kv_transfer_bytes is not None and prefill_rps is not None and prefill_rps > 0.0:
        req_bw_gbps = round((prefill_rps * kv_transfer_bytes) / 1e9, 4)
    elif kv_transfer_ms is not None and kv_transfer_ms > 0.0 and prefill_rps is not None and prefill_rps > 0.0:
        req_bw_gbps = round(avail_bw_gbps * min(10.0, (kv_transfer_ms / 1000.0) * prefill_rps), 4)

    headroom_ratio: float | None = None
    if req_bw_gbps is not None and req_bw_gbps > 0.0:
        headroom_ratio = round(avail_bw_gbps / req_bw_gbps, 4)

    kv_bound = False
    if headroom_ratio is not None and headroom_ratio < KV_TRANSFER_HEADROOM_MIN_RATIO:
        kv_bound = True
    if kv_transfer_ms is not None and cell.ttft_sla_ms is not None and kv_transfer_ms > cell.ttft_sla_ms:
        kv_bound = True

    return {
        "kv_transfer_bytes_per_req": kv_transfer_bytes,
        "kv_transfer_ms_per_request": round(kv_transfer_ms, 6) if kv_transfer_ms is not None else None,
        "kv_transfer_required_bw_gbps": req_bw_gbps,
        "kv_transfer_available_bw_gbps": round(avail_bw_gbps, 3),
        "kv_transfer_headroom_ratio": headroom_ratio,
        "kv_transfer_bound": kv_bound,
        "colocated_baseline_tps_per_die": None,
        "pd_vs_colocated_goodput_ratio": None,
        "pd_recommended": None,
    }


def _evaluate_cell_analytical_via_bridge(
    cell: CeilingGridCell,
    model_target: ResolvedModelTarget,
    calibration_bundle: Path | str | Mapping[str, Any] | None,
    *,
    allow_cross_sku_overlay: bool,
    sku_info: Mapping[str, Any],
    solve_kwargs: Mapping[str, Any],
) -> AnalyticalCellOutcome:
    """[Cohesive-Pipeline] Fast real-`sim` analytical roofline + 4D efficiency via `sim_bridge.analyze_sim_efficiency_4d`."""
    sim_bridge.assert_dev_zero_ctx()
    base_par = _pick_default_parallel(cell.num_devices, pinned=solve_kwargs.get("pinned_parallel"))
    batch_size = max(1, int(solve_kwargs.get("batch_size") or solve_kwargs.get("max_sequences_per_dp") or 1))
    layers_override = solve_kwargs.get("layers")

    def _run_eff(phase: str, par: Mapping[str, int], tokens: int, context: int, seqs: int) -> dict[str, Any]:
        model = model_target.sim_input
        if isinstance(model, Mapping):
            model = (model.get("sim_config_projection") or {}).get("hf_config") or model
        options: dict[str, Any] = {
            **par,
            "role": f"pd_{phase}" if cell.deployment_mode != "colocated" else "colocated",
            "topology_preset": cell.topology_preset,
            "runtime_stack": cell.stack,
            "prompt_tokens": cell.prompt_tokens,
            "output_tokens": cell.output_tokens,
            "concurrency": seqs * par["dp"],
        }
        if cell.quant:
            options["quant"] = cell.quant
        if cell.kv_cache_dtype:
            options["kv_cache_dtype"] = cell.kv_cache_dtype
        if layers_override is not None:
            options["layers"] = int(layers_override)
        case = _sim_export_services().compose_case(model, cell.sku, **options)
        receipt = sim_bridge.evaluate_ceiling_step(
            case, sku=cell.sku, phase=phase, tokens=tokens, context=context, sequences=seqs,
            calibration_bundle=calibration_bundle, allow_cross_sku_overlay=allow_cross_sku_overlay,
        )
        eff = sim_bridge.analyze_sim_efficiency_4d(
            case,
            sku=cell.sku,
            calibration_bundle=calibration_bundle,
            allow_cross_sku_overlay=allow_cross_sku_overlay,
            phase=phase,
            tokens=tokens,
            context=context,
            sequences=seqs,
        )
        calibration = receipt.hardware_env.calibration_receipt
        if eff.get("calibration_overlay"):
            eff["calibration_overlay"]["applied"] = bool(calibration and calibration.applied)
            if not eff["calibration_overlay"]["applied"]:
                eff["provenance"] = "sim-builtin-baseline"
        return {**eff, "capacity": receipt.memory}

    prefill_eff: dict[str, Any] | None = None
    decode_eff: dict[str, Any] | None = None
    p_par = base_par
    d_par = base_par
    p_dies = cell.num_devices
    d_dies = cell.num_devices

    if cell.deployment_mode == "pd_disaggregated":
        if cell.num_devices < 2:
            hbm_cap = _safe_float(sku_info.get("memory_gib")) or 0.0
            return AnalyticalCellOutcome(
                feasible=False,
                infeasible_reason="pd_disaggregated_requires_at_least_2_devices",
                provenance="sim-builtin-baseline",
                parallel={"colocated": None, "prefill": None, "decode": None, "p_to_d_ratio": None},
                metrics={
                    "ttft_ms": None,
                    "tpot_ms": None,
                    "goodput_output_tps_per_die": 0.0,
                    "goodput_prefill_tps_per_die": 0.0,
                    "max_batch_feasible": 0,
                    "hbm_used_gib_per_die": None,
                    "hbm_capacity_gib_per_die": round(hbm_cap, 3) if hbm_cap > 0 else None,
                    "hbm_utilization": None,
                    "hbm_usable_gib_per_die": None,
                },
                roofline={"prefill": None, "decode": None},
                efficiency_4d={"prefill": None, "decode": None},
                top_bottleneck_families=[],
                pd_analysis=None,
                calibration_overlay=None,
            )
        p_dies = max(1, cell.num_devices // 4) if cell.num_devices >= 4 else max(1, cell.num_devices // 2)
        d_dies = max(1, cell.num_devices - p_dies)
        p_par = _pick_default_parallel(p_dies, pinned=solve_kwargs.get("pinned_prefill_parallel"))
        d_par = _pick_default_parallel(d_dies, pinned=solve_kwargs.get("pinned_decode_parallel"))
        prefill_eff = _run_eff("prefill", p_par, cell.prompt_tokens, 0, 1)
        decode_eff = _run_eff("decode", d_par, 1, cell.prompt_tokens, batch_size)
    elif cell.deployment_mode == "pd_prefill":
        prefill_eff = _run_eff("prefill", base_par, cell.prompt_tokens, 0, 1)
    elif cell.deployment_mode == "pd_decode":
        decode_eff = _run_eff("decode", base_par, 1, cell.prompt_tokens, batch_size)
    else:
        prefill_eff = _run_eff("prefill", base_par, cell.prompt_tokens, 0, 1)
        decode_eff = _run_eff("decode", base_par, 1, cell.prompt_tokens, batch_size)

    ttft_ms = _safe_float((prefill_eff or {}).get("roofline", {}).get("realized_ms"))
    tpot_ms = _safe_float((decode_eff or {}).get("roofline", {}).get("realized_ms"))

    phase_receipts = [eff for eff in (prefill_eff, decode_eff) if eff is not None]
    infeasible_reasons = [
        f"{eff['phase']}_hbm_oom" for eff in phase_receipts
        if not eff["capacity"].fits_hbm
    ]
    if ttft_ms is not None and cell.ttft_sla_ms is not None and ttft_ms > cell.ttft_sla_ms:
        infeasible_reasons.append(f"ttft_exceeds_sla({ttft_ms:.3f}ms>{cell.ttft_sla_ms:.3f}ms)")
    if tpot_ms is not None and cell.tpot_sla_ms is not None and tpot_ms > cell.tpot_sla_ms:
        infeasible_reasons.append(f"tpot_exceeds_sla({tpot_ms:.3f}ms>{cell.tpot_sla_ms:.3f}ms)")
    feasible = not infeasible_reasons

    prefill_rps = 1000.0 * p_par["dp"] / ttft_ms if feasible and ttft_ms else 0.0
    decode_rps = 1000.0 * batch_size * d_par["dp"] / tpot_ms if feasible and tpot_ms else 0.0
    output_tps = min(decode_rps, prefill_rps * cell.output_tokens) if cell.deployment_mode == "pd_disaggregated" else decode_rps
    goodput_out_tps_per_die = round(output_tps / cell.num_devices, 4)
    goodput_pre_tps_per_die = round(prefill_rps * cell.prompt_tokens / p_dies, 4)

    primary_eff = decode_eff or prefill_eff
    calibrated = next((eff for eff in phase_receipts if (eff.get("calibration_overlay") or {}).get("applied")), primary_eff)
    provenance = str(calibrated.get("provenance") or "sim-builtin-baseline")
    memory = max((eff["capacity"] for eff in phase_receipts), key=lambda receipt: receipt.total_used_bytes)
    hbm_cap_gib = memory.installed_hbm_bytes / (1 << 30)
    hbm_used = memory.total_used_bytes / (1 << 30)
    hbm_usable = memory.usable_hbm_budget_bytes / (1 << 30)

    parallel_block: dict[str, Any]
    if cell.deployment_mode == "pd_disaggregated":
        parallel_block = {
            "colocated": None,
            "prefill": {"dies": p_dies, **p_par},
            "decode": {"dies": d_dies, **d_par},
            "p_to_d_ratio": f"{p_dies}:{d_dies}",
        }
    elif cell.deployment_mode == "pd_prefill":
        parallel_block = {"colocated": None, "prefill": {"dies": cell.num_devices, **base_par}, "decode": None, "p_to_d_ratio": None}
    elif cell.deployment_mode == "pd_decode":
        parallel_block = {"colocated": None, "prefill": None, "decode": {"dies": cell.num_devices, **base_par}, "p_to_d_ratio": None}
    else:
        parallel_block = {"colocated": {"dies": cell.num_devices, **base_par}, "prefill": None, "decode": None, "p_to_d_ratio": None}

    pd_analysis: dict[str, Any] | None = None
    if cell.deployment_mode == "pd_disaggregated":
        avail_bw = float(solve_kwargs.get("kv_transfer_bw_gbps") or _workflow_kv_transfer_bw(cell))
        pd_analysis = {
            "kv_transfer_bytes_per_req": None,
            "kv_transfer_ms_per_request": None,
            "kv_transfer_required_bw_gbps": None,
            "kv_transfer_available_bw_gbps": round(avail_bw, 3),
            "kv_transfer_headroom_ratio": None,
            "kv_transfer_bound": False,
            "colocated_baseline_tps_per_die": None,
            "pd_vs_colocated_goodput_ratio": None,
            "pd_recommended": None,
        }

    return AnalyticalCellOutcome(
        feasible=feasible,
        infeasible_reason="; ".join(infeasible_reasons) if infeasible_reasons else None,
        provenance=provenance,
        parallel=parallel_block,
        metrics={
            "ttft_ms": round(ttft_ms, 6) if ttft_ms is not None else None,
            "tpot_ms": round(tpot_ms, 6) if tpot_ms is not None else None,
            "goodput_output_tps_per_die": goodput_out_tps_per_die,
            "goodput_prefill_tps_per_die": goodput_pre_tps_per_die,
            "max_batch_feasible": batch_size if feasible else 0,
            "hbm_used_gib_per_die": round(hbm_used, 3),
            "hbm_capacity_gib_per_die": round(hbm_cap_gib, 3) if hbm_cap_gib > 0 else None,
            "hbm_utilization": round(hbm_used / hbm_usable, 4) if hbm_usable else None,
            "hbm_usable_gib_per_die": round(hbm_usable, 3),
        },
        roofline={
            "prefill": dict(prefill_eff["roofline"]) if prefill_eff else None,
            "decode": dict(decode_eff["roofline"]) if decode_eff else None,
        },
        efficiency_4d={
            "prefill": dict(prefill_eff["efficiency_4d"]) if prefill_eff else None,
            "decode": dict(decode_eff["efficiency_4d"]) if decode_eff else None,
        },
        top_bottleneck_families=list(primary_eff.get("top_bottleneck_families") or ()),
        pd_analysis=pd_analysis,
        calibration_overlay=calibrated.get("calibration_overlay"),
    )


_DEFAULT_CEILING_CELL_TIMEOUT_S: float = 45.0


class _CeilingSimWorkerError(MindieCoreError):
    """Raised when a bounded or offloaded ceiling simulation cell crashes or times out."""

    def __init__(self, message: str, *, error_code: str, remediation: str | None = None) -> None:
        super().__init__(
            message,
            error_code=error_code,
            remediation=(
                remediation
                if remediation is not None
                else (
                    "Pass `--analytical-only` / `--mode analytical` for fast analytical roofline sizing, "
                    "offload to a remote Linux/Ascend server via `--target <alias>`, "
                    "or increase `MINDIE_WORKFLOW_SIM_TIMEOUT_S`."
                )
            ),
            reportable=False,
            exit_code=ExitCode.RUNTIME_ERROR,
        )


def _resolve_cell_timeout_s(explicit: float | None = None) -> float:
    if explicit is not None and math.isfinite(float(explicit)) and float(explicit) > 0:
        return float(explicit)
    raw_env = os.environ.get("MINDIE_WORKFLOW_SIM_TIMEOUT_S", "").strip()
    if raw_env:
        try:
            val = float(raw_env)
            if math.isfinite(val) and val > 0:
                return val
        except ValueError:
            pass
    return _DEFAULT_CEILING_CELL_TIMEOUT_S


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


def _invoke_ceiling_cell_isolated(
    req_payload: Mapping[str, Any],
    *,
    target_sku: str,
    timeout_s: float,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="mindie-ceil-sim-") as tmp_dir:
        req_path = Path(tmp_dir) / "req.json"
        resp_path = Path(tmp_dir) / "resp.json"
        req_path.write_text(
            json.dumps(req_payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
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
                deadline=Deadline.from_timeout(timeout_s),
                env_overrides=_build_ceiling_child_env(),
                max_capture_bytes=4 * 1024 * 1024,
            )
        )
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
    timeout_s: float,
) -> dict[str, Any]:
    from mindie_agent.offload.executor import execute_offloaded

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
    eff_policy = replace(offload_policy, outer_timeout_s=max(float(timeout_s) + 15.0, 30.0))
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
    sim_timeout_s: float | None = None,
) -> dict[str, Any]:
    """Run causal deployment ceiling via `sim_bridge.run_sim_model_ceiling` (remote or bounded isolated child)."""
    sim_bridge.assert_dev_zero_ctx()
    call_kw: dict[str, Any] = dict(solve_kwargs)
    call_kw.update(
        {
            "num_devices": cell.num_devices,
            "prompt_tokens": cell.prompt_tokens,
            "output_tokens": cell.output_tokens,
            "mode": cell.solve_mode,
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
    eff_timeout_s = _resolve_cell_timeout_s(sim_timeout_s)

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
        "include_efficiency_4d": False,
        "call_kwargs": call_kw,
    }
    if is_remote_offload:
        return _invoke_ceiling_cell_remote(
            req_payload,
            target_sku=cell.sku,
            offload_decision=offload_decision,
            offload_policy=offload_policy,
            offload_remote_runner=offload_remote_runner,
            timeout_s=eff_timeout_s,
        )
    return _invoke_ceiling_cell_isolated(
        req_payload,
        target_sku=cell.sku,
        timeout_s=eff_timeout_s,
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
    }
    families = [{**row, "exposed_ms": row["duration_ms"]} for row in receipt["top_families"]]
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
        type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in required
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
    if not isinstance(observed, Mapping) or any(role not in observed for role in roles):
        raise CeilingUsageError(
            f"Causal solve lacks memory capacity receipts for {', '.join(roles)}",
            error_code="CEILING_MEMORY_RECEIPTS_UNCONFIRMED",
        )
    receipts = tuple(observed[role] for role in roles)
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


def _normalize_cell_outcome(
    cell: CeilingGridCell,
    unit_id: str,
    unit_key: str,
    raw_outcome: AnalyticalCellOutcome | Mapping[str, Any],
    *,
    sku_info: Mapping[str, Any],
    solve_kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    """[Cohesive-Pipeline] Normalize either a `mindie-bridge.model-ceiling/1` envelope or direct point mapping."""
    default_prov = "sim-builtin-baseline"
    if isinstance(raw_outcome, Mapping) and isinstance(raw_outcome.get("solve"), Mapping):
        solve = raw_outcome["solve"]
        rec_dep = solve.get("recommended_deployment") if isinstance(solve.get("recommended_deployment"), Mapping) else {}
        best_cfg = rec_dep.get("best_configuration") if isinstance(rec_dep.get("best_configuration"), Mapping) else None
        ledger = solve.get("capacity_ledger") if isinstance(solve.get("capacity_ledger"), Mapping) else {}

        feasible = solve.get("feasible")
        if type(feasible) is not bool:
            raise CeilingUsageError("Causal solve lacks a feasibility verdict", error_code="INVALID_CEILING_OUTCOME")
        infeasible_reason: str | None = None
        if not feasible:
            if best_cfg and best_cfg.get("infeasible_reason"):
                infeasible_reason = str(best_cfg["infeasible_reason"])
            elif isinstance(rec_dep.get("infeasible_summary"), Sequence) and rec_dep["infeasible_summary"]:
                first_inf = rec_dep["infeasible_summary"][0]
                if isinstance(first_inf, Mapping) and first_inf.get("reason"):
                    infeasible_reason = str(first_inf["reason"])
            if not infeasible_reason:
                infeasible_reason = str(solve.get("deployment_outcome") or "infeasible_sla_or_hbm")

        best = best_cfg or {}
        ttft_ms = _cell_metric(best.get("ttft_ms"))
        tpot_ms = _cell_metric(best.get("effective_tpot_ms", best.get("decode_step_ms")))
        goodput_out = 0.0
        goodput_pre = 0.0
        batch = best.get("b_feasible")
        if feasible and cell.deployment_mode != "pd_prefill":
            output_metric = "decode_tps_per_die" if cell.deployment_mode == "pd_decode" else "e2e_tps_per_die"
            output_rate = best.get(output_metric)
            if output_rate is None and cell.deployment_mode == "colocated":
                output_rate = best.get("sustainable_tps_per_die")
            goodput_out = _cell_metric(output_rate)
        if feasible and cell.deployment_mode != "pd_decode":
            prefill_rps_die = _cell_metric(best.get("prefill_rps_per_die"))
            if prefill_rps_die is None:
                rate_key = "prefill_kv_rps" if cell.deployment_mode == "pd_disaggregated" else "sustainable_rps"
                dies_key = "prefill_used_dies" if cell.deployment_mode == "pd_disaggregated" else "used_dies"
                prefill_rps = _cell_metric(best.get(rate_key))
                prefill_dies = best.get(dies_key)
                if prefill_rps is not None and type(prefill_dies) is int and prefill_dies > 0:
                    prefill_rps_die = prefill_rps / prefill_dies
            goodput_pre = prefill_rps_die * cell.prompt_tokens if prefill_rps_die is not None else None
        _require_cell_metrics(cell, feasible=feasible, ttft=ttft_ms, tpot=tpot_ms,
                              prefill=goodput_pre, output=goodput_out, batch=batch)

        receipts = _ceiling_memory_receipts(cell, solve, feasible=feasible)
        memory = max(receipts, key=lambda receipt: receipt["total_used_bytes"], default=None)
        hbm_cap = _safe_float(ledger.get("hbm_capacity_gib")) or _safe_float(sku_info.get("memory_gib")) or 0.0
        hbm_used = hbm_usable = None
        if memory is not None:
            hbm_cap = memory["installed_hbm_bytes"] / (1 << 30)
            hbm_used = memory["total_used_bytes"] / (1 << 30)
            hbm_usable = memory["usable_hbm_budget_bytes"] / (1 << 30)
            if any(not receipt["fits_hbm"] for receipt in receipts):
                feasible = False
                infeasible_reason = "hbm_oom"
                goodput_out = goodput_pre = 0.0
        hbm_util = round(hbm_used / hbm_usable, 4) if hbm_used is not None and hbm_usable else None

        roofline_block, eff4d_block, top_fams = _winner_efficiency(solve)
        pd_analysis = _compute_pd_analysis_from_row(
            cell,
            best_cfg,
            ledger,
            available_bw_override=_safe_float(solve_kwargs.get("kv_transfer_bw_gbps")),
        )
        provenance = str(raw_outcome.get("provenance") or solve.get("provenance") or default_prov)
        return {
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
            "is_pareto_optimal": False,
            "provenance": provenance,
            "calibration_overlay": raw_outcome.get("calibration_overlay") or solve.get("calibration_overlay"),
            "parallel": _extract_parallel_block(cell.deployment_mode, best_cfg, cell.num_devices),
            "metrics": {
                "ttft_ms": round(ttft_ms, 6) if ttft_ms is not None else None,
                "tpot_ms": round(tpot_ms, 6) if tpot_ms is not None else None,
                "goodput_output_tps_per_die": round(goodput_out, 4),
                "goodput_prefill_tps_per_die": round(goodput_pre, 4),
                "max_batch_feasible": batch if feasible else 0,
                "hbm_used_gib_per_die": round(hbm_used, 3) if hbm_used is not None else None,
                "hbm_capacity_gib_per_die": round(hbm_cap, 3) if hbm_cap > 0 else None,
                "hbm_utilization": hbm_util,
                "hbm_usable_gib_per_die": round(hbm_usable, 3) if hbm_usable else None,
            },
            "roofline": roofline_block,
            "efficiency_4d": eff4d_block,
            "top_bottleneck_families": top_fams,
            "pd_analysis": pd_analysis,
        }

    if not isinstance(raw_outcome, AnalyticalCellOutcome) or type(raw_outcome.feasible) is not bool:
        raise CeilingUsageError(
            "Evaluator must return an analytical outcome or a causal solve receipt", error_code="INVALID_CEILING_OUTCOME",
        )
    metrics = raw_outcome.metrics
    required_fields = CeilingMetrics.__required_keys__
    if not isinstance(metrics, Mapping) or not required_fields <= metrics.keys():
        raise CeilingUsageError("Analytical outcome has incomplete metrics", error_code="INVALID_CEILING_OUTCOME")
    _require_cell_metrics(
        cell, feasible=raw_outcome.feasible, ttft=metrics["ttft_ms"], tpot=metrics["tpot_ms"],
        prefill=metrics["goodput_prefill_tps_per_die"], output=metrics["goodput_output_tps_per_die"],
        batch=metrics["max_batch_feasible"],
    )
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
    elif cell.deployment_mode == "pd_disaggregated":
        pd_block = _compute_pd_analysis_from_row(
            cell, None, None, available_bw_override=_safe_float(solve_kwargs.get("kv_transfer_bw_gbps")),
        )

    return {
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
        else _extract_parallel_block(cell.deployment_mode, None, cell.num_devices),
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
            ratio = round(pd_tps / base_tps, 4)
            pd_block["pd_vs_colocated_goodput_ratio"] = ratio
            pd_block["pd_recommended"] = ratio > PD_RECOMMENDATION_MIN_RATIO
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

    if (a.get("deployment_mode") == "pd_prefill") != (b.get("deployment_mode") == "pd_prefill"):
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
                a_tps = _safe_float(ma.get("goodput_output_tps_per_die"))
                b_tps = _safe_float(mb.get("goodput_output_tps_per_die"))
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
            "| SKU | Dies | Mode | Context | SLA (TTFT/TPOT ms) | Feasible | Parallel | TTFT (ms) | TPOT (ms) | Goodput (tok/s/die) | HBM (GiB) | Pareto |",
            "| --- | ---: | --- | --- | --- | :---: | --- | ---: | ---: | ---: | ---: | :---: |",
        ]
    )
    for pt in points:
        ctx = pt.get("context") or {}
        sla = pt.get("sla") or {}
        met = pt.get("metrics") or {}
        ctx_str = f"{ctx.get('prompt_tokens', '-')}:{ctx.get('output_tokens', '-')}"
        sla_str = f"{_fmt_num(sla.get('ttft_sla_ms'), 0)}/{_fmt_num(sla.get('tpot_sla_ms'), 1)}"
        hbm_str = f"{_fmt_num(met.get('hbm_used_gib_per_die'), 1)}/{_fmt_num(met.get('hbm_capacity_gib_per_die'), 0)}"
        lines.append(
            f"| {pt.get('sku')} | {pt.get('num_devices')} | {pt.get('deployment_mode')} | {ctx_str} | "
            f"{sla_str} | {'yes' if pt.get('feasible') else 'no'} | {_format_parallel_cell(pt.get('parallel'))} | "
            f"{_fmt_num(met.get('ttft_ms'), 2)} | {_fmt_num(met.get('tpot_ms'), 2)} | "
            f"{_fmt_num(_point_goodput(pt), 2)} | {hbm_str} | "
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
    stack: str = "vllm-ascend",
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
    sim_bridge.assert_dev_zero_ctx()
    norm_stack = _normalize_stack(stack)
    norm_solve_mode = _normalize_solve_mode(mode, solve_mode)
    raw_mode, expanded_modes = validate_ceiling_deployment_mode(deployment_mode)
    raw_skus = _parse_sku_tokens(sku, skus)
    sku_inventory = {row["sku"]: row for row in sim_bridge.list_sim_hardware_skus()}
    targets = tuple(dict.fromkeys(
        (name, preset or sku_inventory[name]["default_topology_preset"])
        for name, preset in map(_resolve_hardware_target, raw_skus)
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

    clean_quant = quant.strip() if isinstance(quant, str) and quant.strip() else None
    clean_kv = kv_cache_dtype.strip() if isinstance(kv_cache_dtype, str) and kv_cache_dtype.strip() else None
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
        "solve_kwargs": dict(solve_kwargs or {}),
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
    sim_timeout_s: float | None = None,
) -> Any:
    def _execute(ctx: UnitContext) -> UnitExecutionResult:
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
            if cell_evaluator is not None:
                raw_outcome = cell_evaluator(
                    cell,
                    model_target,
                    overlay,
                    allow_cross_sku_overlay=allow_cross_sku_overlay,
                    solve_kwargs=solve_kwargs,
                )
            elif cell.solve_mode == "analytical":
                raw_outcome = _evaluate_cell_analytical_via_bridge(
                    cell,
                    model_target,
                    effective_cell_bundle,
                    allow_cross_sku_overlay=allow_cross_sku_overlay,
                    sku_info=sku_info,
                    solve_kwargs=solve_kwargs,
                )
            else:
                raw_outcome = _evaluate_cell_causal_via_bridge(
                    cell,
                    model_target,
                    effective_cell_bundle,
                    allow_cross_sku_overlay=allow_cross_sku_overlay,
                    solve_kwargs=solve_kwargs,
                    offload_decision=offload_decision,
                    offload_policy=offload_policy,
                    offload_remote_runner=offload_remote_runner,
                    sim_timeout_s=sim_timeout_s,
                )
            point = _normalize_cell_outcome(
                cell,
                uid,
                ctx.idempotency_key,
                raw_outcome,
                sku_info=sku_info,
                solve_kwargs=solve_kwargs,
            )
        except TimeoutError:
            raise
        except CalibrationSkuMismatchError:
            raise
        except Exception as exc:
            err_code = str(getattr(exc, "error_code", None) or getattr(exc, "code", None) or type(exc).__name__)
            return UnitExecutionResult(
                state=UnitState.FAILED_TERMINAL,
                failure_class=FailureClass.TERMINAL_CONFIG,
                error_code=err_code,
                message=str(exc)[:1024],
                summary={"sku": cell.sku, "deployment_mode": cell.deployment_mode, "error_code": err_code},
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
            artifacts=(art,),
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
) -> Any:
    """[Cohesive-Pipeline] Aggregate persisted cell artifacts into atomic JSON, Markdown, and CSV outputs."""

    def _before_finalize(
        conn: sqlite3.Connection,
        campaign_dir: Path,
        _final_state: CampaignState,
        counts: Mapping[str, int],
    ) -> tuple[ArtifactRecord, ...]:
        camp_row = conn.execute(
            "SELECT campaign_id, active_generation FROM campaigns LIMIT 1"
        ).fetchone()
        campaign_id = str(camp_row["campaign_id"]) if camp_row is not None else campaign_dir.name
        active_gen = int(camp_row["active_generation"]) if camp_row is not None else 1

        # Load every SUCCEEDED unit's persisted cell_result.v1.json in deterministic unit order.
        rows = conn.execute(
            """
            SELECT u.unit_id, a.path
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
        ).fetchall()

        points: list[dict[str, Any]] = []
        seen_units: set[str] = set()
        load_warnings: list[str] = []
        for row in rows:
            uid = str(row["unit_id"])
            if uid in seen_units:
                continue
            seen_units.add(uid)
            cell_path = Path(str(row["path"]))
            try:
                parsed = json.loads(cell_path.read_text(encoding="utf-8"))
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
        if cal_block["applied"]:
            confidence_tier = "calibrated"
        elif solve_mode == "analytical":
            confidence_tier = "analytical_lower_bound"
        else:
            confidence_tier = "causal_sim"

        feasible_cnt = sum(1 for pt in points if pt.get("feasible"))
        infeasible_cnt = sum(1 for pt in points if not pt.get("feasible"))
        offload_warnings = (
            [str(offload_info["notice"])]
            if isinstance(offload_info, Mapping) and offload_info.get("notice")
            else []
        )
        all_warnings = [*cal_warnings, *offload_warnings, *load_warnings]

        report: dict[str, Any] = {
            "schema": CEILING_REPORT_SCHEMA,
            "campaign_id": campaign_id,
            "generated_at_utc": _utc_now_iso(),
            "provenance": report_prov,
            "confidence_tier": confidence_tier,
            "solve_mode": solve_mode,
            "dev_zero_ctx_verified": True,
            "model": model_target.to_report_dict(),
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

        report_text = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        summary_md = render_ceiling_summary_markdown(report)
        pareto_csv = render_pareto_csv(points)

        art_root = campaign_dir / "artifacts"
        report_path = art_root / "ceiling_report.v1.json"
        summary_path = art_root / "ceiling_summary.md"
        csv_path = art_root / "pareto_frontier.csv"

        atomic_write_text(report_path, report_text, mode=0o600)
        atomic_write_text(summary_path, summary_md, mode=0o600)
        atomic_write_text(csv_path, pareto_csv, mode=0o600)

        if out_json_file is not None:
            atomic_write_text(out_json_file, report_text, mode=0o644)
        elif out_dir is not None:
            atomic_write_text(out_dir / "ceiling_report.v1.json", report_text, mode=0o644)
            atomic_write_text(out_dir / "ceiling_summary.md", summary_md, mode=0o644)
            atomic_write_text(out_dir / "pareto_frontier.csv", pareto_csv, mode=0o644)

        now = _utc_now_iso()

        def _make_record(name: str, path: Path, kind: str, schema_ver: str, text: str) -> ArtifactRecord:
            raw = text.encode("utf-8")
            return ArtifactRecord(
                artifact_id=f"art_campaign_{kind}_{uuid.uuid4().hex[:12]}",
                name=name,
                path=str(path),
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

        return (
            _make_record("ceiling_report.v1.json", report_path, "ceiling_report", CEILING_REPORT_SCHEMA, report_text),
            _make_record("ceiling_summary.md", summary_path, "ceiling_summary", "mindie-workflow.ceiling-summary/1", summary_md),
            _make_record("pareto_frontier.csv", csv_path, "pareto_frontier_csv", "mindie-workflow.pareto-csv/1", pareto_csv),
        )

    return _before_finalize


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
    stack: str = "vllm-ascend",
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
    out_dir: Path | str | None = None,
    options: WorkflowRunOptions | None = None,
    kernel: CampaignKernel | None = None,
    cell_evaluator: CellEvaluator | None = None,
    solve_kwargs: Mapping[str, Any] | None = None,
    **extra_kwargs: Any,
) -> CampaignSummary:
    """Run Workflow 3 (`model-ceiling`) pure-CPU resumable grid evaluation on `CampaignKernel`."""
    sim_bridge.assert_dev_zero_ctx()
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

    _, expanded_modes = validate_ceiling_deployment_mode(deployment_mode)
    parsed_skus = tuple(dict.fromkeys(c.sku for c in cells))
    parsed_contexts = tuple(dict.fromkeys((c.prompt_tokens, c.output_tokens) for c in cells))
    effective_mode = _normalize_solve_mode(mode, solve_mode)

    offload_policy: Any = None
    offload_decision: Any = None
    offload_info: dict[str, Any] | None = None
    if effective_mode != "analytical" and cell_evaluator is None and not opts.dry_run:
        from mindie_agent.offload.api import OffloadPolicy, WorkloadTier
        from mindie_agent.offload.router import route_workload

        offload_policy = OffloadPolicy(
            tier=WorkloadTier.T1,
            command_domain="workflow",
            command_name="model-ceiling",
            target=str(target or "auto"),
            force_local=bool(force_local),
            work_units=max(1, len(cells)),
            outer_timeout_s=max(_resolve_cell_timeout_s(sim_timeout_s) + 15.0, 30.0),
        )
        offload_decision = route_workload(
            offload_policy,
            local_probe=local_probe,
            machines=offload_machines,
        )
        offload_info = {
            "location": offload_decision.location,
            "target_host": offload_decision.target_host,
            "resolved_jobs": offload_decision.resolved_jobs,
            "notice": offload_decision.notice,
            "reasons": list(offload_decision.reasons),
        }

    active_kernel = kernel if kernel is not None else CampaignKernel(opts.state_dir)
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
        sim_timeout_s=sim_timeout_s,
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
    return active_kernel.run(
        spec,
        executor,
        options=opts,
        before_finalize_hook=finalize_hook,
    )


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
    **extra_kwargs: Any,
) -> CampaignSummary:
    """Resume a persisted `model-ceiling` campaign skipping `SUCCEEDED` cells with zero duplicate compute."""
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
    persisted_solve_kw = dict(meta.get("solve_kwargs") or {})
    persisted_solve_kw.update(extra_kwargs)
    eff_target, eff_force_local = _resolve_resume_placement(
        meta,
        target=target,
        force_local=force_local,
    )

    return run_model_ceiling(
        model=model_arg,
        skus=tuple(sku_requests),
        deployment_mode=dep_mode,
        num_devices=tuple(devices),
        contexts=ctxs,
        ttft_sla_ms=ttft_arg,
        tpot_sla_ms=tpot_arg,
        quant=meta.get("quant"),
        kv_cache_dtype=meta.get("kv_cache_dtype"),
        stack=meta["stack"],
        solve_mode=meta["solve_mode"],
        calibration_bundle=cal_bundle,
        allow_cross_sku_overlay=eff_cross,
        auto_calibration=bool(meta.get("auto_calibration", True)),
        cann_version=meta.get("cann_version"),
        target=eff_target,
        force_local=eff_force_local,
        offload_machines=offload_machines,
        local_probe=local_probe,
        offload_remote_runner=offload_remote_runner,
        sim_timeout_s=sim_timeout_s,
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
        stack=str(params.get("stack", "vllm-ascend")),
        mode=params.get("mode"),
        solve_mode=params.get("solve_mode"),
        calibration_bundle=params.get("calibration_bundle"),
        allow_cross_sku_overlay=bool(params.get("allow_cross_sku_overlay", options.allow_cross_sku_overlay)),
        auto_calibration=bool(params.get("auto_calibration", True)),
        cann_version=params.get("cann_version"),
        target=str(params.get("target", "auto")),
        force_local=bool(params.get("force_local", False)),
        out_dir=params.get("out_dir"),
        options=options,
        cell_evaluator=params.get("cell_evaluator"),
        solve_kwargs=params.get("solve_kwargs"),
    )


DEFAULT_WORKFLOW_REGISTRY.register(WORKFLOW_TYPE, _registry_runner)


def _run_sim_cell_worker_cli(argv: list[str]) -> int:
    """Isolated/remote worker entry point for bounded ceiling cell simulation."""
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
    raise SystemExit(_run_sim_cell_worker_cli(sys.argv[1:]))
